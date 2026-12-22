from io import BytesIO
from pathlib import Path
import asyncio
import base64
import json

from PIL import Image
from pydantic import ValidationError
import httpx
import pytest
import tomlkit

from src.config.config import (
    MODEL_CONFIG_VERSION,
    ModelConfig,
    config_manager,
    generate_new_config_file,
    load_config_from_file,
)
from src.config.default_model_config import create_default_model_config
from src.services.service_task_resolver import get_available_models
from src.web_search.config import (
    ImageSearchServiceConfig,
    ImageSearchTaskConfig,
    WebConfig,
    resolve_image_search_config,
)
from src.web_search.image_search import (
    MAX_UPLOAD_BYTES,
    ReverseImageResult,
    ReverseImageSearchService,
    prepare_upload_image,
)
from src.web_search.models import WebSearchError


@pytest.fixture
def image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGBA", (32, 24), (200, 0, 0, 20)).save(output, format="PNG")
    return output.getvalue()


def test_image_search_assignment_is_independent_from_model_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    config = create_default_model_config(ModelConfig)
    assert not resolve_image_search_config(config.web, config.model_task_config.image_search).enabled

    data = config.model_dump()
    data["web"]["image_services"] = {"vision": {"adapter": "google_vision", "api_key": "test-secret"}}
    data["web"]["image_search_daily_limit"] = 0
    data["model_task_config"]["image_search"]["model_list"] = ["vision"]
    assigned = ModelConfig.model_validate(data)
    runtime = resolve_image_search_config(assigned.web, assigned.model_task_config.image_search)
    assert runtime.enabled and runtime.daily_limit == 0
    assert isinstance(runtime.service, ImageSearchServiceConfig)
    assert runtime.service.adapter == "google_vision"
    assert runtime.service.timeout == 45
    assert runtime.service.hl == "zh-cn"
    assert runtime.service.country == "cn"
    assert runtime.service.fallback_bing is True
    assert not assigned.model_task_config.web_search.model_list
    monkeypatch.setattr(config_manager, "model_config", assigned)
    assert "planner" in get_available_models()
    assert "image_search" not in get_available_models()

    data["model_task_config"]["image_search"]["model_list"] = [assigned.models[0].name]
    with pytest.raises(ValidationError, match="不存在的以图搜图服务"):
        ModelConfig.model_validate(data)
    data["model_task_config"]["image_search"]["model_list"] = ["vision"]
    data["web"]["image_services"]["vision"]["api_key"] = " "
    with pytest.raises(ValidationError, match="缺少 api_key"):
        ModelConfig.model_validate(data)


def test_chat_memory_locked_config_fields() -> None:
    from src.config.official_configs import ChatMemoryConfig

    config = ChatMemoryConfig()
    assert config.image_embedding_task_name == "image_embedding"
    assert config.visual_image_threshold == 0.72
    assert config.web_enrichment_enabled is True
    assert config.web_enrichment_daily_limit == 5
    for field, value in (
        ("visual_image_threshold", -0.01),
        ("visual_image_threshold", 1.01),
        ("web_enrichment_daily_limit", -1),
        ("web_enrichment_daily_limit", 51),
    ):
        with pytest.raises(ValidationError):
            ChatMemoryConfig(**{field: value})


def test_upload_preparation_contract(image_bytes: bytes) -> None:
    prepared, mime_type = prepare_upload_image(image_bytes, max_bytes=50_000)
    assert mime_type == "image/jpeg"
    assert len(prepared) <= 50_000
    with Image.open(BytesIO(prepared)) as image:
        assert image.format == "JPEG"


def test_image_search_config_template_generation_and_upgrade(tmp_path: Path) -> None:
    path = tmp_path / "model_config.toml"
    generate_new_config_file(ModelConfig, path, MODEL_CONFIG_VERSION, True)
    document = tomlkit.parse(path.read_text(encoding="utf-8"))
    assert document["inner"]["version"] == MODEL_CONFIG_VERSION == "1.17.27"
    assert document["web"]["image_search_daily_limit"] == 20
    assert document["web"]["image_services"] == {}
    assert document["model_task_config"]["image_search"]["model_list"] == []

    document["inner"]["version"] = "1.17.26"
    del document["web"]["image_search_daily_limit"]
    del document["web"]["image_services"]
    del document["model_task_config"]["image_search"]
    path.write_text(tomlkit.dumps(document), encoding="utf-8")
    config, updated = load_config_from_file(ModelConfig, path, MODEL_CONFIG_VERSION, True)

    assert updated
    assert config.web.image_search_daily_limit == 20
    assert config.web.image_services == {}
    assert not config.model_task_config.image_search.model_list
    assert tomlkit.parse(path.read_text(encoding="utf-8"))["inner"]["version"] == MODEL_CONFIG_VERSION


@pytest.mark.parametrize("base_url", ["ftp://example.com", "https://@example.com", "https://example.com/?key=x"])
def test_image_search_service_validates_base_url(base_url: str) -> None:
    with pytest.raises(ValidationError, match="base_url"):
        ImageSearchServiceConfig(base_url=base_url)


def test_image_search_config_bounds() -> None:
    with pytest.raises(ValidationError):
        ImageSearchTaskConfig(model_list=["lens", "vision"])
    with pytest.raises(ValidationError):
        ImageSearchServiceConfig(timeout=181)
    with pytest.raises(ValidationError):
        WebConfig(image_search_daily_limit=201)
    with pytest.raises(ValidationError, match="服务名称"):
        WebConfig(image_services={" lens": ImageSearchServiceConfig()})


@pytest.mark.asyncio
async def test_lens_upload_and_search() -> None:
    pixels = bytes(range(256)) * (2048 * 768 * 3 // 256)
    with Image.frombytes("RGB", (2048, 768), pixels) as image:
        output = BytesIO()
        image.save(output, format="BMP")
    assert len(output.getvalue()) > MAX_UPLOAD_BYTES
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        assert request.url.host == "serpapi.com"
        if request.method == "POST":
            assert request.url.path == "/image"
            assert request.headers["Content-Type"].startswith("multipart/form-data;")
            assert b'name="api_key"\r\n\r\ntest-secret' in request.content
            start = request.content.index(b"\xff\xd8\xff")
            end = request.content.index(b"\xff\xd9\r\n--", start) + 2
            assert end - start <= MAX_UPLOAD_BYTES
            with Image.open(BytesIO(request.content[start:end])) as jpeg:
                assert jpeg.format == "JPEG"
            return httpx.Response(200, json={"image_id": "upload-id"})
        assert request.url.path == "/search.json"
        assert dict(request.url.params) == {
            "api_key": "test-secret",
            "engine": "google_lens",
            "image_id": "upload-id",
            "hl": "ja",
            "country": "jp",
        }
        hit = {"title": "来源", "link": "https://example.com/origin", "source": "示例"}
        return httpx.Response(
            200,
            json={"visual_matches": [hit], "knowledge_graph": [{"title": "识别实体"}], "organic_results": []},
        )

    settings = ImageSearchServiceConfig(api_key="test-secret", hl="ja", country="jp")
    result = await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, output.getvalue())
    assert calls == ["POST", "GET"]
    assert result == ReverseImageResult(
        adapter="serpapi_lens",
        entities=[{"title": "识别实体"}],
        best_guess=[],
        fallback_used=False,
        raw_summary="{}",
        matches=[{"title": "来源", "url": "https://example.com/origin", "source": "示例", "thumbnail": ""}],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_bing", [True, False])
async def test_bing_only_on_lens_no_matches(fallback_bing: bool, image_bytes: bytes) -> None:
    engines = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"image_id": "shared-id"})
        engine = request.url.params["engine"]
        engines.append(engine)
        assert request.url.params["image_id"] == "shared-id"
        if engine == "google_lens":
            return httpx.Response(
                200,
                json={
                    "search_metadata": {"status": "Success"},
                    "error": "Google Lens hasn't returned any results for this query.",
                },
            )
        assert request.url.params["mkt"] == "zh-CN"
        return httpx.Response(
            200,
            json={
                "pages_with_this_image": [
                    {"title": "Bing", "source": "https://example.com/bing", "domain": "example.com"}
                ],
            },
        )

    settings = ImageSearchServiceConfig(api_key="test-secret", fallback_bing=fallback_bing)
    result = await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)
    assert engines == (["google_lens", "bing_reverse_image"] if fallback_bing else ["google_lens"])
    assert bool(result.matches) == fallback_bing
    assert result.fallback_used is fallback_bing
    assert result.matches[0]["source"] == "example.com" if fallback_bing else not result.matches


@pytest.mark.asyncio
async def test_vision_web_detection(image_bytes: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://vision.example.com/proxy/v1/images:annotate"
        assert request.method == "POST"
        assert request.headers["X-Goog-Api-Key"] == "test-secret"
        payload = json.loads(request.content)["requests"][0]
        assert payload["features"][0]["type"] == "WEB_DETECTION"
        with Image.open(BytesIO(base64.b64decode(payload["image"]["content"]))) as jpeg:
            assert jpeg.size == (32, 24)
        return httpx.Response(
            200,
            json={
                "responses": [
                    {
                        "webDetection": {
                            "pagesWithMatchingImages": [{"pageTitle": "来源", "url": "https://example.com/vision"}],
                            "bestGuessLabels": [{"label": "梗图"}],
                            "webEntities": [{"description": "梗图"}, {"description": "原作"}],
                        }
                    }
                ]
            },
        )

    settings = ImageSearchServiceConfig(
        adapter="google_vision",
        api_key="test-secret",
        base_url="https://vision.example.com/proxy/v1/",
    )
    result = await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)
    assert result == ReverseImageResult(
        adapter="google_vision",
        entities=[{"description": "梗图"}, {"description": "原作"}],
        best_guess=["梗图"],
        fallback_used=False,
        raw_summary='{"matches":1,"entities":2,"best_guess":1}',
        matches=[{"title": "来源", "url": "https://example.com/vision", "source": "", "thumbnail": ""}],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 401])
async def test_lens_errors_do_not_expose_credentials_or_call_bing(status: int, image_bytes: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"image_id": "private-id"})
        assert request.url.params["engine"] == "google_lens"
        return httpx.Response(status, json={"error": "upstream details: test-secret private-id"})

    settings = ImageSearchServiceConfig(api_key="test-secret")
    with pytest.raises(WebSearchError) as exc_info:
        await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)
    assert "test-secret" not in str(exc_info.value)
    assert "private-id" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_vision_nested_error_is_reported(image_bytes: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"responses": [{"error": {"code": 3, "message": "private detail"}}]})

    settings = ImageSearchServiceConfig(adapter="google_vision", api_key="test-secret")
    with pytest.raises(WebSearchError, match="^Google Cloud Vision 搜图失败$"):
        await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)


@pytest.mark.asyncio
async def test_provider_echoed_api_key_is_redacted(image_bytes: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"image_id": "upload-id"})
        return httpx.Response(
            200,
            json={"visual_matches": [{"title": "test-secret leaked", "link": "https://example.com"}]},
        )

    settings = ImageSearchServiceConfig(api_key="test-secret", fallback_bing=False)
    result = await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)
    assert result.matches[0]["title"] == "[redacted] leaked"


@pytest.mark.asyncio
async def test_invalid_image_is_never_uploaded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid images must not reach the provider")

    settings = ImageSearchServiceConfig(api_key="test-secret")
    with pytest.raises(WebSearchError, match="有效的图片数据"):
        await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, b"invalid image")


@pytest.mark.asyncio
async def test_single_timeout_cancels_the_upload_search_chain(image_bytes: bytes) -> None:
    searching = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"image_id": "upload-id"})
        searching.set()
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()
        pytest.fail("Search should time out")

    settings = ImageSearchServiceConfig(api_key="test-secret", timeout=1.0)
    with pytest.raises(WebSearchError, match="请求超时"):
        await ReverseImageSearchService(httpx.MockTransport(handler)).search(settings, image_bytes)
    assert searching.is_set() and cancelled.is_set()
