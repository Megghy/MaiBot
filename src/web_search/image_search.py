"""受控的异步以图搜图供应商适配器。"""

from base64 import b64encode
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal, TypedDict
import asyncio
import json

from PIL import Image, ImageOps
import httpx

from src.common.http_client import get_shared_ssl_context_async

from .config import ImageSearchServiceConfig
from .models import WebSearchError

MAX_UPLOAD_BYTES = 450_000
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_PIXELS = 25_000_000
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class ReverseImageMatch(TypedDict):
    title: str
    url: str
    source: str
    thumbnail: str


@dataclass(frozen=True)
class ReverseImageResult:
    adapter: Literal["serpapi_lens", "google_vision"]
    matches: list[ReverseImageMatch]
    entities: list[dict[str, Any]]
    best_guess: list[str]
    fallback_used: bool
    raw_summary: str


def prepare_upload_image(image_bytes: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> tuple[bytes, str]:
    if not image_bytes:
        raise WebSearchError("以图搜图图片数据为空")
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise WebSearchError("以图搜图图片超过 2500 万像素")
            frame = ImageOps.exif_transpose(image)
            frame.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
            rgba = frame.convert("RGBA")
            flattened = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            output = BytesIO()
            flattened.save(output, format="JPEG", quality=85, optimize=True)
            jpeg = output.getvalue()
            while len(jpeg) > max_bytes and flattened.width > 1 and flattened.height > 1:
                scale = min(0.9, (max_bytes / len(jpeg)) ** 0.5 * 0.95)
                size = (max(1, int(flattened.width * scale)), max(1, int(flattened.height * scale)))
                if size == flattened.size:
                    break
                flattened = flattened.resize(size, Image.Resampling.LANCZOS)
                output = BytesIO()
                flattened.save(output, format="JPEG", quality=75, optimize=True)
                jpeg = output.getvalue()
    except WebSearchError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError):
        raise WebSearchError("以图搜图需要有效的图片数据") from None
    if len(jpeg) > max_bytes:
        raise WebSearchError(f"以图搜图图片压缩后仍超过 {max_bytes} 字节")
    return jpeg, "image/jpeg"


async def _request_json(client: httpx.AsyncClient, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
    async with client.stream(method, endpoint, **kwargs) as response:
        if not response.is_success:
            raise WebSearchError(f"以图搜图服务返回 HTTP {response.status_code}")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body.extend(chunk)
            if len(body) > MAX_RESPONSE_BYTES:
                raise WebSearchError("以图搜图服务响应超过 8 MiB 限制")
    try:
        payload = await asyncio.to_thread(json.loads, body)
    except ValueError:
        raise WebSearchError("以图搜图服务返回了无效 JSON") from None
    if not isinstance(payload, dict):
        raise WebSearchError("以图搜图服务响应必须是 JSON 对象")
    return payload


def _rows(payload: Mapping[str, Any], key: str) -> Iterator[dict[str, Any]]:
    rows = payload.get(key, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise WebSearchError("以图搜图服务返回了无效的结果列表")
    yield from rows


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _redact_secret(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {key: _redact_secret(item, secret) for key, item in value.items()}
    if isinstance(value, ReverseImageResult):
        return ReverseImageResult(
            adapter=value.adapter,
            matches=_redact_secret(value.matches, secret),
            entities=_redact_secret(value.entities, secret),
            best_guess=_redact_secret(value.best_guess, secret),
            fallback_used=value.fallback_used,
            raw_summary=_redact_secret(value.raw_summary, secret),
        )
    return value


def _strings(values: Iterator[Any], limit: int) -> list[str]:
    return list(dict.fromkeys(text for value in values if (text := _text(value))))[:limit]


def _matches(
    rows: Iterator[dict[str, Any]],
    *,
    url_key: str = "link",
    thumbnail_key: str = "thumbnail",
    limit: int = 8,
) -> list[ReverseImageMatch]:
    matches: list[ReverseImageMatch] = []
    seen = set()
    for row in rows:
        url = _text(row.get(url_key))
        if not url.startswith(("https://", "http://")) or url in seen:
            continue
        seen.add(url)
        matches.append(
            {
                "title": _text(row.get("title") or row.get("pageTitle")),
                "url": url,
                "source": _text(row.get("domain") or row.get("source")),
                "thumbnail": _text(row.get(thumbnail_key)),
            }
        )
        if len(matches) == limit:
            break
    return matches


def _check_serpapi(payload: Mapping[str, Any]) -> None:
    metadata = payload.get("search_metadata", {})
    if not isinstance(metadata, dict) or metadata.get("status", "Success") != "Success":
        raise WebSearchError("SerpApi 搜图失败")
    if "error" in payload and "hasn't returned any results for this query." not in _text(payload["error"]):
        raise WebSearchError("SerpApi 搜图失败")


def _raw_summary(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("search_metadata", {})
    parameters = payload.get("search_parameters", {})
    summary = {}
    if isinstance(metadata, Mapping):
        for key in ("status", "total_time_taken"):
            if key in metadata:
                summary[key] = metadata[key]
    if isinstance(parameters, Mapping):
        for key in ("engine", "hl", "country", "type"):
            if key in parameters:
                summary[key] = parameters[key]
    return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))


def _serpapi_entities(rows: Iterator[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("title", "name", "subtitle", "link", "kgmid")
    return [{key: row[key] for key in keys if key in row} for row in rows][:5]


class SerpApiLensAdapter:
    def __init__(self, settings: ImageSearchServiceConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport

    async def search(self, image_bytes: bytes) -> ReverseImageResult:
        jpeg, mime_type = prepare_upload_image(image_bytes)
        base_url = (self.settings.base_url or "https://serpapi.com").rstrip("/")
        async with httpx.AsyncClient(
            verify=await get_shared_ssl_context_async(),
            timeout=self.settings.timeout,
            transport=self.transport,
            follow_redirects=False,
        ) as client:
            uploaded = await _request_json(
                client,
                "POST",
                f"{base_url}/image",
                data={"api_key": self.settings.api_key},
                files={"image": ("query.jpg", jpeg, mime_type)},
            )
            image_id = _text(uploaded.get("image_id"))
            if "error" in uploaded or not image_id:
                raise WebSearchError("SerpApi 图片上传失败")

            endpoint = f"{base_url}/search.json"
            shared = {"api_key": self.settings.api_key, "image_id": image_id}
            lens = await _request_json(
                client,
                "GET",
                endpoint,
                params={**shared, "engine": "google_lens", "hl": self.settings.hl, "country": self.settings.country},
            )
            _check_serpapi(lens)
            visual = _matches(_rows(lens, "visual_matches"))
            organic = _matches(_rows(lens, "organic_results"), limit=5)
            matches = list({row["url"]: row for row in (*visual, *organic)}.values())
            fallback_used = False
            if not visual and self.settings.fallback_bing:
                bing = await _request_json(
                    client,
                    "GET",
                    endpoint,
                    params={
                        **shared,
                        "engine": "bing_reverse_image",
                        "mkt": f"{self.settings.hl.split('-', 1)[0]}-{self.settings.country.upper()}",
                    },
                )
                _check_serpapi(bing)
                matches = _matches(_rows(bing, "pages_with_this_image"), url_key="source", thumbnail_key="thumbnail")[
                    :8
                ]
                fallback_used = True
                summary = _raw_summary(bing)
            else:
                summary = _raw_summary(lens)
            best_guess = _strings((row.get("query") for row in _rows(lens, "related_content")), 5)
            return ReverseImageResult(
                adapter="serpapi_lens",
                matches=matches,
                entities=_serpapi_entities(_rows(lens, "knowledge_graph")),
                best_guess=best_guess,
                fallback_used=fallback_used,
                raw_summary=summary,
            )


class GoogleVisionWebAdapter:
    def __init__(self, settings: ImageSearchServiceConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport

    async def search(self, image_bytes: bytes) -> ReverseImageResult:
        jpeg, _ = prepare_upload_image(image_bytes)
        base_url = (self.settings.base_url or "https://vision.googleapis.com").rstrip("/")
        version_url = base_url if base_url.endswith("/v1") else f"{base_url}/v1"
        async with httpx.AsyncClient(
            verify=await get_shared_ssl_context_async(),
            timeout=self.settings.timeout,
            transport=self.transport,
            follow_redirects=False,
        ) as client:
            payload = await _request_json(
                client,
                "POST",
                f"{version_url}/images:annotate",
                headers={"X-Goog-Api-Key": self.settings.api_key},
                json={
                    "requests": [
                        {
                            "image": {"content": b64encode(jpeg).decode("ascii")},
                            "features": [{"type": "WEB_DETECTION", "maxResults": 10}],
                        }
                    ]
                },
            )
        responses = list(_rows(payload, "responses"))
        if "error" in payload or len(responses) != 1 or "error" in responses[0]:
            raise WebSearchError("Google Cloud Vision 搜图失败")
        detection = responses[0].get("webDetection", {})
        if not isinstance(detection, dict):
            raise WebSearchError("Google Cloud Vision 返回了无效的搜图结果")
        matches = _matches(_rows(detection, "pagesWithMatchingImages"), url_key="url")[:8]
        entities = [
            {key: row[key] for key in ("description", "score", "entityId") if key in row}
            for row in _rows(detection, "webEntities")
        ][:5]
        best_guess = _strings((row.get("label") for row in _rows(detection, "bestGuessLabels")), 5)
        summary = json.dumps(
            {"matches": len(matches), "entities": len(entities), "best_guess": len(best_guess)},
            separators=(",", ":"),
        )
        return ReverseImageResult(
            adapter="google_vision",
            matches=matches,
            entities=entities,
            best_guess=best_guess,
            fallback_used=False,
            raw_summary=summary,
        )


class ReverseImageSearchService:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport

    async def search(self, settings: ImageSearchServiceConfig, image_bytes: bytes) -> ReverseImageResult:
        if not settings.api_key.strip():
            raise WebSearchError("以图搜图服务缺少 API Key")
        settings = settings.model_copy(update={"api_key": settings.api_key.strip()})
        try:
            async with asyncio.timeout(settings.timeout):
                adapter = (
                    SerpApiLensAdapter(settings, self.transport)
                    if settings.adapter == "serpapi_lens"
                    else GoogleVisionWebAdapter(settings, self.transport)
                )
                result = await adapter.search(image_bytes)
                return _redact_secret(result, settings.api_key)
        except (TimeoutError, httpx.TimeoutException):
            raise WebSearchError("以图搜图服务请求超时") from None
        except httpx.HTTPError as exc:
            raise WebSearchError(f"以图搜图服务连接失败：{type(exc).__name__}") from None
