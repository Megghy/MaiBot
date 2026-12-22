"""Planner 按需搜图，优先使用当前会话记忆与已缓存结果。"""

from datetime import datetime, time as datetime_time, timedelta, timezone
from dataclasses import asdict
from typing import Optional
import asyncio
import json
import re
import time

from src.common.logger import get_logger
from src.config.config import model_config
from src.core.tooling import ToolAnnotation, ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.context.image_attachment import (
    get_visual_description,
    get_visual_reference_properties,
    load_visual_bytes,
    resolve_context_media,
)
from src.maisaka.memory.chat_memory.service import ChatMemoryDisabledError, chat_memory_service
from src.maisaka.memory.chat_memory.store import ChatMemoryStore
from src.web_search.config import ImageSearchRuntimeConfig, resolve_image_search_config
from src.web_search.image_search import ReverseImageResult, ReverseImageSearchService
from src.web_search.models import WebSearchError

from .context import BuiltinToolRuntimeContext

TOOL_NAME = "reverse_image_search"
logger = get_logger("maisaka_builtin_reverse_image_search")
_PRIVATE_CAPTION = re.compile(
    r"实拍|自拍|亲友|合影|合照|监控|生活照|证件照|真实人物|人脸|俯拍|"
    r"日常.{0,6}照片|室内.{0,6}照片|照片拍摄于?|真人.{0,4}(?:照片|正脸|自拍|出镜)|"
    r"(?:微信|QQ|钉钉|飞书|短信|通话|聊天|私聊|群聊|对话|消息列表|手机屏幕?|iPhone|安卓|系统|电脑桌面|设置|支付|账单|银行|外卖|快递|物流|订单|购物).{0,8}(?:截图|截屏|界面|记录|详情)|"
    r"微信消息|微信聊天|QQ聊天|聊天记录|对话记录|消息列表|通话界面|系统闪信|"
    r"订单|账单|收据|发票|票据|快递单?|物流详情|运单号|收货地址|付款码|收款码|"
    r"二维码|条形码|证件|身份证|护照|银行卡|病历|个人信息|隐私|住址|家庭地址|密码|手机号|电话号码|邮箱|车牌|"
    r"\b(?:selfie|real person|private chat|chat log|chat screenshot|phone screenshot|order|invoice|receipt|"
    r"tracking number|shipping|QR code|barcode|ID card|passport|bank card|medical record|home address|"
    r"password|phone number|email|license plate)\b",
    re.IGNORECASE,
)
def image_search_settings() -> ImageSearchRuntimeConfig:
    return resolve_image_search_config(model_config.web, model_config.model_task_config.image_search)


def reverse_image_search_available() -> bool:
    return image_search_settings().enabled


def get_tool_spec(*, enabled: bool = True) -> ToolSpec:
    return ToolSpec(
        name=TOOL_NAME,
        description="根据当前群聊中的图片或表情包查找梗图，优先查询本群视觉记忆与已缓存的外部结果。",
        provider_name="maisaka_builtin",
        provider_type="builtin",
        annotation=ToolAnnotation(read_only=True, destructive=False, open_world=True),
        parameters_schema={
            "type": "object",
            "properties": {
                "msg_id": get_visual_reference_properties()["msg_id"],
                "media_index": {"type": "integer", "minimum": 0, "default": 0},
                "media_type": get_visual_reference_properties()["media_type"],
                "hint": {"type": "string", "description": "要核实的梗图或出处线索。"},
            },
            "required": ["msg_id"],
            "additionalProperties": False,
        },
        enabled=enabled,
    )


def is_private_image_caption(caption: str) -> bool:
    return not caption.strip() or bool(_PRIVATE_CAPTION.search(caption))


def _cached_result(store: ChatMemoryStore, image_hash: str, adapter: str) -> ReverseImageResult | None:
    rows = store.rows(
        "SELECT result_json FROM reverse_image_cache WHERE image_hash = ? AND adapter = ?", (image_hash, adapter)
    )
    return ReverseImageResult(**json.loads(rows[0]["result_json"])) if rows else None


def _reserve_search(store: ChatMemoryStore, session_id: str, adapter: str, image_hash: str, limit: int) -> bool:
    with store.transaction() as db:
        now = time.time()
        midnight = datetime.combine(datetime.fromtimestamp(now, timezone.utc).date(), datetime_time.min, timezone.utc)
        start, stop = midnight.timestamp(), (midnight + timedelta(days=1)).timestamp()
        # 在单个写事务内扣减配额，避免并发或适配器切换绕过会话上限。
        reserved = db.execute(
            """INSERT INTO reverse_image_usage(session_id, adapter, image_hash, created_at)
               SELECT ?, ?, ?, ? WHERE (
                   SELECT count(*) FROM reverse_image_usage WHERE session_id = ? AND created_at >= ? AND created_at < ?
               ) < ?""",
            (session_id, adapter, image_hash, now, session_id, start, stop, limit),
        )
        return reserved.rowcount == 1


def _save_result(store: ChatMemoryStore, image_hash: str, result: ReverseImageResult) -> None:
    with store.transaction() as db:
        db.execute(
            """INSERT INTO reverse_image_cache(image_hash, adapter, result_json, created_at) VALUES (?, ?, ?, ?)
               ON CONFLICT(image_hash, adapter) DO NOTHING""",
            (image_hash, result.adapter, json.dumps(asdict(result), ensure_ascii=False), time.time()),
        )


def _external_result(
    tool_ctx: BuiltinToolRuntimeContext, source: str, image_hash: str, media_type: str, result: ReverseImageResult,
) -> ToolExecutionResult:
    entries = [f"- {item['title']} {item['url']}" for item in result.matches]
    descriptors = list(dict.fromkeys([*result.best_guess, *(e["description"] for e in result.entities if e.get("description"))]))
    if descriptors:
        entries.append("候选标签：" + "、".join(descriptors))
    text = "外部搜图线索（需核实）：\n" + "\n".join(entries) if entries else "外部搜图未返回匹配线索。"
    text += (
        '\n确认这是需要记住的群梗后，可调用 manage_memory(action="remember_meme", '
        'title=..., new_content=..., source_msg_id=..., image_index=..., media_type=...) 保存。'
    )
    memory_hint = '确认后调用 manage_memory(action="remember_meme") 保存为群梗记忆。'
    return tool_ctx.build_success_result(
        TOOL_NAME, text,
        {**asdict(result), "source": source, "image_hash": image_hash, "media_type": media_type,
         "memory_hint": memory_hint},
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    del context
    runtime = tool_ctx.runtime
    settings = image_search_settings()
    if not settings.enabled or settings.service is None:
        return tool_ctx.build_failure_result(TOOL_NAME, "当前未启用以图搜图或聊天记忆。")
    if not runtime.chat_stream.is_group_session or not runtime.session_id:
        return tool_ctx.build_failure_result(TOOL_NAME, "以图搜图需要当前群聊会话。")
    try:
        image = resolve_context_media(
            runtime,
            invocation.arguments.get("msg_id", ""),
            invocation.arguments.get("media_index", 0),
            invocation.arguments.get("media_type", "auto"),
        )
        memory = chat_memory_service.require_runtime()
    except ChatMemoryDisabledError:
        return tool_ctx.build_failure_result(TOOL_NAME, "聊天记忆服务尚未就绪。")
    except ValueError as exc:
        return tool_ctx.build_failure_result(TOOL_NAME, str(exc))
    image_hash = image.binary_hash
    media_type = image.format_name
    if not image_hash:
        return tool_ctx.build_failure_result(TOOL_NAME, "目标图片缺少哈希。")

    service = settings.service
    session_id = runtime.session_id
    with memory.reading():
        store = memory.store
        from src.maisaka.memory.chat_memory.visual import search_visual_lore

        scores = await search_visual_lore(store, memory.cfg, session_id, [(media_type, image_hash)])
        if scores:
            rows = await asyncio.to_thread(store.memories, session_id, [("group_lore", lore_id) for lore_id in scores])
            hits = [dict(rows[("group_lore", lore_id)]) for lore_id in scores if ("group_lore", lore_id) in rows]
            hint = "本群视觉记忆：" + "；".join(f"{row['title']}（{row['content']}）" for row in hits)
            return tool_ctx.build_success_result(
                TOOL_NAME, hint,
                {"matches": [], "image_hash": image_hash, "media_type": media_type,
                 "source": "local_memory", "memory_hint": hint, "hits": hits},
            )
        cached = await asyncio.to_thread(_cached_result, store, image_hash, service.adapter)
        if cached is not None:
            return _external_result(tool_ctx, "cache", image_hash, media_type, cached)
        description = await asyncio.to_thread(get_visual_description, image)
        if is_private_image_caption(description) or _PRIVATE_CAPTION.search(str(invocation.arguments.get("hint") or "")):
            return tool_ctx.build_failure_result(TOOL_NAME, "无法根据视觉描述确认图片适合外部搜索。")
        try:
            image_bytes = await load_visual_bytes(image)
        except (OSError, ValueError) as exc:
            return tool_ctx.build_failure_result(TOOL_NAME, str(exc))
        if not image_bytes:
            return tool_ctx.build_failure_result(TOOL_NAME, "目标图片数据为空。")
        if not await asyncio.to_thread(_reserve_search, store, session_id, service.adapter, image_hash, settings.daily_limit):
            return tool_ctx.build_failure_result(TOOL_NAME, "本群今日的外部搜图次数已用完。")
        try:
            result = await ReverseImageSearchService().search(service, image_bytes)
        except WebSearchError as exc:
            logger.warning(f"外部搜图失败，adapter={service.adapter}: {exc}")
            return tool_ctx.build_failure_result(TOOL_NAME, str(exc))
        await asyncio.to_thread(_save_result, store, image_hash, result)
        return _external_result(tool_ctx, "external", image_hash, media_type, result)
