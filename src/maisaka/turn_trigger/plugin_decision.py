"""Plugin-owned turn decisions, executed by the session's single reasoning worker."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import io
import time
from typing import TYPE_CHECKING, Literal

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from sqlmodel import select

from src.common.data_models.message_component_data_model import (
    AtComponent,
    EmojiComponent,
    ForwardNodeComponent,
    ImageComponent,
    TextComponent,
    VoiceComponent,
)
from src.common.logger import get_logger
from src.config.config import global_config
from src.maisaka.context.history import build_session_message_visible_text
from src.maisaka.context.message_id_alias import to_display_message_id
from src.maisaka.context.messages import SessionBackedMessage
from src.maisaka.focus import focus_mode_manager
from src.maisaka.monitor.events import emit_turn_decision
from src.maisaka.visual.chat_history_refresher import (
    _has_pending_image_component,
    _is_vlm_task_configured,
    _refresh_pending_visual_components,
)
from src.plugin_runtime.host.hook_spec_registry import HookSpec
from src.plugin_runtime.host.message_utils import PluginMessageUtils
from src.plugin_runtime.integration import get_plugin_runtime_manager

if TYPE_CHECKING:
    from src.chat.message_receive.message import SessionMessage
    from src.maisaka.runtime import MaisakaHeartFlowChatting
    from src.maisaka.turn_trigger.scheduler import MessageTurnScheduler

HOOK_NAME = "maisaka.turn.decide"
IMAGE_PROCESSING_PLACEHOLDER = "[图片，识别中.....]"
logger = get_logger("maisaka_turn_scheduler")
PRIVATE_DIRECT_REPLY_REFERENCE = (
    "日常闲聊像熟人朋友随口打字一样简短干脆(单句2~10字, 或用空格/逗号分1~2个短句), "
    "不把对方原话总结成旁白, 不硬造复杂比喻; "
    "若遇正经问题咨询(含梗/笑点解析)或对线反击需展开说明时, 放开字数限制直接把结论与理由说透."
)
JEV_IMAGE_RECOGNITION_WAIT_TIMEOUT_SECONDS = 6.5
JEV_IMAGE_RECOGNITION_POLL_INTERVAL_SECONDS = 0.25


def _unified_retro_enabled(runtime: MaisakaHeartFlowChatting) -> bool:
    return bool(global_config.experimental.unified_retro_replyer) and not focus_mode_manager.is_enabled_for_session(
        runtime.session_id,
        is_group_chat=runtime.chat_stream.is_group_session,
    )


def _has_pending_emoji_component(components: list[object]) -> bool:
    for component in components:
        if isinstance(component, EmojiComponent):
            content = component.content.strip()
            if (not content or content == "[表情包]") and component.binary_hash and component.binary_data:
                return True
    return False


async def _wait_for_pending_visual_components(messages: list[SessionMessage]) -> None:
    if not _is_vlm_task_configured():
        return
    deadline = time.monotonic() + JEV_IMAGE_RECOGNITION_WAIT_TIMEOUT_SECONDS
    while True:
        still_pending = False
        for message in messages:
            raw_message = getattr(message, "raw_message", None)
            components = getattr(raw_message, "components", None) or []
            if not components:
                continue
            await asyncio.to_thread(_refresh_pending_visual_components, components)
            if _has_pending_image_component(components) or _has_pending_emoji_component(components):
                still_pending = True
        if not still_pending or time.monotonic() >= deadline:
            return
        await asyncio.sleep(JEV_IMAGE_RECOGNITION_POLL_INTERVAL_SECONDS)


class TurnDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    action: Literal["pass", "reply", "planner", "wait", "consume"] = "pass"
    message_id: str = ""
    reply_reference: str = ""
    context_message_ids: list[str] = Field(default_factory=list)
    recheck_after_seconds: float | None = Field(default=None, ge=1.0, le=3600.0)
    detail: str = ""
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_reply(self) -> TurnDecision:
        if self.action == "reply" and not self.message_id.strip():
            raise ValueError("reply requires message_id")
        return self


class TurnDecisionArguments(BaseModel):
    request: dict[str, JsonValue]
    result: TurnDecision


class TurnCompletionArguments(BaseModel):
    session_id: str
    result: TurnDecision
    sent: bool
    timestamp: float


def build_turn_decision_hook_specs() -> list[HookSpec]:
    return [
        HookSpec(
            name=HOOK_NAME,
            description="消息防抖后决定回复、等待、静默已读或进入 Planner；由核心串行执行。",
            parameters_schema=TurnDecisionArguments.model_json_schema(),
            default_timeout_ms=25000,
            allow_observe=False,
        ),
        HookSpec(
            name="maisaka.turn.completed",
            description="决策已经应用；sent 表示原生回复流程至少成功发送一条消息。",
            parameters_schema=TurnCompletionArguments.model_json_schema(),
            allow_observe=False,
            allow_kwargs_mutation=False,
        ),
    ]


def has_turn_decision_owner(runtime: MaisakaHeartFlowChatting) -> bool:
    count = get_plugin_runtime_manager().hook_dispatcher.count_blocking_subscribers(HOOK_NAME)
    if count > 1:
        raise RuntimeError("Only one plugin may own maisaka.turn.decide")
    return (
        count == 1
        and runtime._agent_state != runtime._STATE_WAIT
        and not runtime._is_reply_frequency_silent()
        and not runtime._is_planner_continuation_active()
    )


JEV_MAX_IMAGES = 2
JEV_RECENT_IMAGE_MESSAGE_WINDOW = 3
JEV_RECENT_IMAGE_MAX_AGE_SECONDS = 30.0
JEV_IMAGE_MIN_SIDE = 280
JEV_IMAGE_MAX_SIDE = 768
JEV_IMAGE_HARD_MAX_SIDE = 1568
JEV_LONG_IMAGE_ASPECT_RATIO = 2.5
_JEV_IMAGE_CACHE_LIMIT = 32
_JEV_IMAGE_ASSET_CACHE: OrderedDict[str, dict[str, str]] = OrderedDict()


def _encode_jev_image_asset(image_bytes: bytes) -> dict[str, str] | None:
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            img = ImageOps.exif_transpose(opened)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            w, h = img.size
            if w > 0 and h > int(w * JEV_LONG_IMAGE_ASPECT_RATIO):
                target_h = max(JEV_IMAGE_MIN_SIDE, int(round(w * JEV_LONG_IMAGE_ASPECT_RATIO)))
                half_h = target_h // 2
                top_part = img.crop((0, 0, w, half_h))
                bottom_part = img.crop((0, h - (target_h - half_h), w, h))
                stitched = Image.new("RGB", (w, target_h), (255, 255, 255))
                stitched.paste(top_part, (0, 0))
                stitched.paste(bottom_part, (0, half_h))
                img = stitched
                w, h = img.size

            if max(w, h) > JEV_IMAGE_MAX_SIDE:
                scale = JEV_IMAGE_MAX_SIDE / float(max(w, h))
                w = max(1, int(round(w * scale)))
                h = max(1, int(round(h * scale)))
                img = img.resize((w, h), Image.Resampling.LANCZOS)

            w, h = img.size
            if min(w, h) < JEV_IMAGE_MIN_SIDE:
                scale = JEV_IMAGE_MIN_SIDE / float(min(w, h))
                if max(w, h) * scale <= JEV_IMAGE_HARD_MAX_SIDE:
                    w = max(JEV_IMAGE_MIN_SIDE, int(round(w * scale)))
                    h = max(JEV_IMAGE_MIN_SIDE, int(round(h * scale)))
                    img = img.resize((w, h), Image.Resampling.LANCZOS)
                w, h = img.size
                if w < JEV_IMAGE_MIN_SIDE or h < JEV_IMAGE_MIN_SIDE:
                    canvas_w = max(w, JEV_IMAGE_MIN_SIDE)
                    canvas_h = max(h, JEV_IMAGE_MIN_SIDE)
                    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
                    canvas.paste(img, ((canvas_w - w) // 2, (canvas_h - h) // 2))
                    img = canvas

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
            return {
                "format": "jpeg",
                "data_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
    except Exception as exc:
        logger.debug(f"编码 JEV 图片资产失败: {exc}")
        return None


def _read_image_component_bytes(component: ImageComponent) -> bytes:
    if component.binary_data:
        return component.binary_data
    image_hash = (component.binary_hash or "").strip()
    if not image_hash:
        return b""
    try:
        from src.common.database.database import get_db_session
        from src.common.database.database_model import Images, ImageType
        from src.common.utils.path_utils import resolve_stored_image_path

        with get_db_session(auto_commit=False) as session:
            statement = select(Images).filter_by(image_hash=image_hash, image_type=ImageType.IMAGE).limit(1)
            if record := session.exec(statement).first():
                image_path = resolve_stored_image_path(record.full_path)
                if image_path.is_file():
                    return image_path.read_bytes()
    except Exception as exc:
        logger.debug(f"读取 JEV 图片原文件失败 hash={image_hash}: {exc}")
    return b""


def _get_or_encode_jev_image_asset(component: ImageComponent) -> dict[str, str] | None:
    image_hash = (component.binary_hash or "").strip()
    if image_hash and image_hash in _JEV_IMAGE_ASSET_CACHE:
        _JEV_IMAGE_ASSET_CACHE.move_to_end(image_hash)
        return _JEV_IMAGE_ASSET_CACHE[image_hash]

    raw_bytes = _read_image_component_bytes(component)
    asset = _encode_jev_image_asset(raw_bytes)
    if asset is not None and image_hash:
        _JEV_IMAGE_ASSET_CACHE[image_hash] = asset
        while len(_JEV_IMAGE_ASSET_CACHE) > _JEV_IMAGE_CACHE_LIMIT:
            _JEV_IMAGE_ASSET_CACHE.popitem(last=False)
    return asset


def _extract_clean_image_summary(raw_content: str) -> str:
    text = (raw_content or "").replace(IMAGE_PROCESSING_PLACEHOLDER, "").strip()
    if not text or text == "[图片]":
        return ""
    if text.startswith("[图片：") and text.endswith("]"):
        text = text[4:-1].strip()
    elif text.startswith("[图片:") and text.endswith("]"):
        text = text[4:-1].strip()
    text = " ".join(text.split())
    return text[:260]


def _format_jev_image_tag(asset_key: str | None, raw_content: str) -> str:
    summary = _extract_clean_image_summary(raw_content)
    if asset_key and summary:
        return f"[图片: {asset_key} | {summary}]"
    if asset_key:
        return f"[图片: {asset_key}]"
    if summary:
        return f"[图片: {summary}]"
    return "[图片]"


def _render_jev_message_text(
    message: SessionMessage,
    msg_comp_to_asset: dict[tuple[str, int], str],
) -> str:
    parts: list[str] = []
    for idx, component in enumerate(message.raw_message.components):
        if isinstance(component, TextComponent):
            parts.append(component.text)
        elif isinstance(component, AtComponent):
            target_name = (
                component.target_user_cardname
                or component.target_user_nickname
                or component.target_user_id
            )
            parts.append(f"@{target_name} ")
        elif isinstance(component, ImageComponent):
            asset_key = msg_comp_to_asset.get((message.message_id, idx))
            parts.append(_format_jev_image_tag(asset_key, component.content))
        elif isinstance(component, EmojiComponent):
            content = component.content.strip()
            parts.append(content if content else "[表情包]")
        elif isinstance(component, VoiceComponent):
            content = component.content.strip()
            parts.append(content if content else "[语音]")
        elif isinstance(component, ForwardNodeComponent):
            parts.append("[合并转发消息]")
    rendered = "".join(parts).strip()
    if rendered:
        return rendered
    fallback = (message.processed_plain_text or "").replace(IMAGE_PROCESSING_PLACEHOLDER, "[图片]").strip()
    return fallback


def _collect_jev_image_assets(
    recent_items: list[SessionBackedMessage],
    pending_messages: list[SessionMessage],
    now_ts: float,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]], dict[tuple[str, int], str]]:
    assets: dict[str, dict[str, str]] = {}
    msg_images: dict[str, list[str]] = {}
    msg_comp_to_asset: dict[tuple[str, int], str] = {}
    hash_to_key: dict[str, str] = {}

    quoted_ids = {
        str(msg.reply_to)
        for msg in pending_messages
        if getattr(msg, "reply_to", "")
    }
    eligible_recent_ids = set(quoted_ids)
    for item in recent_items[-JEV_RECENT_IMAGE_MESSAGE_WINDOW:]:
        if now_ts - item.timestamp.timestamp() <= JEV_RECENT_IMAGE_MAX_AGE_SECONDS:
            eligible_recent_ids.add(item.message_id)

    ordered_candidates: list[SessionMessage] = list(reversed(pending_messages))
    for item in reversed(recent_items):
        if item.message_id in eligible_recent_ids:
            ordered_candidates.append(item.original_message)

    selected_pairs: list[tuple[str, int, str, dict[str, str]]] = []
    seen_msg_comp: set[tuple[str, int]] = set()
    unique_hashes: set[str] = set()

    for candidate in ordered_candidates:
        components = getattr(getattr(candidate, "raw_message", None), "components", None) or []
        for idx, component in enumerate(components):
            if not isinstance(component, ImageComponent):
                continue
            pair_key = (candidate.message_id, idx)
            if pair_key in seen_msg_comp:
                continue
            img_hash = (component.binary_hash or "").strip() or f"{candidate.message_id}:{idx}"
            if img_hash not in unique_hashes and len(unique_hashes) >= JEV_MAX_IMAGES:
                continue
            asset = _get_or_encode_jev_image_asset(component)
            if asset is None:
                continue
            seen_msg_comp.add(pair_key)
            unique_hashes.add(img_hash)
            selected_pairs.append((candidate.message_id, idx, img_hash, asset))

    # 按消息在上下文中的自然顺序分配 img_1, img_2...
    for msg_id, idx, img_hash, asset in reversed(selected_pairs):
        asset_key = hash_to_key.get(img_hash)
        if asset_key is None:
            asset_key = f"img_{len(assets) + 1}"
            hash_to_key[img_hash] = asset_key
            assets[asset_key] = asset
        msg_comp_to_asset[(msg_id, idx)] = asset_key
        refs = msg_images.setdefault(msg_id, [])
        if asset_key not in refs:
            refs.append(asset_key)

    return assets, msg_images, msg_comp_to_asset


def build_turn_request(
    runtime: MaisakaHeartFlowChatting,
    messages: list[SessionMessage],
    *,
    curator_recheck: bool = False,
) -> dict[str, object]:
    stream = runtime.chat_stream
    now_ts = time.time()
    recent_items = [
        item
        for item in runtime._chat_history[-40:]
        if isinstance(item, SessionBackedMessage) and item.source in {"user", "guided_reply"}
    ]
    for item in recent_items:
        if _refresh_pending_visual_components(item.original_message.raw_message.components):
            item.visible_text = build_session_message_visible_text(item.original_message)
    for message in messages:
        _refresh_pending_visual_components(message.raw_message.components)

    assets, msg_images, msg_comp_to_asset = _collect_jev_image_assets(recent_items, messages, now_ts)

    pending_payloads: list[dict[str, object]] = []
    for message in messages:
        msg_dict = PluginMessageUtils._session_message_to_dict(message, include_binary_data=False)
        msg_dict["processed_plain_text"] = _render_jev_message_text(message, msg_comp_to_asset)
        if image_refs := msg_images.get(message.message_id):
            msg_dict["images"] = image_refs
        raw_components = msg_dict.get("components")
        if isinstance(raw_components, list):
            for idx, comp_dict in enumerate(raw_components):
                if not isinstance(comp_dict, dict) or comp_dict.get("type") != "image":
                    continue
                asset_key = msg_comp_to_asset.get((message.message_id, idx))
                raw_comp_content = str(comp_dict.get("content") or "")
                comp_dict["content"] = _format_jev_image_tag(asset_key, raw_comp_content)
        pending_payloads.append(msg_dict)

    return {
        "version": 1,
        "session_id": runtime.session_id,
        "platform": stream.platform,
        "group_id": stream.group_id or "",
        "is_group_session": stream.is_group_session,
        "bot_name": global_config.bot.nickname,
        "bot_aliases": [name.strip() for name in global_config.bot.alias_names if name and name.strip()],
        "personality": global_config.personality.personality,
        "forced": runtime._has_forced_turn_trigger() if messages else False,
        "curator_recheck": curator_recheck,
        "timestamp": now_ts,
        "last_reply_at": next((item.timestamp.timestamp() for item in reversed(runtime._chat_history)
                               if item.source == "guided_reply"), 0.0),
        "assets": assets,
        "pending_messages": pending_payloads,
        "recent_messages": [
            {
                "message_id": item.message_id,
                "sender_id": item.original_message.message_info.user_info.user_id,
                "sender": (item.original_message.message_info.user_info.user_cardname
                           or item.original_message.message_info.user_info.user_nickname),
                "reply_to": item.original_message.reply_to,
                "text": _render_jev_message_text(item.original_message, msg_comp_to_asset),
                "images": msg_images.get(item.message_id, []),
                "is_self": item.source == "guided_reply",
                "is_at": bool(item.original_message.is_at),
                "is_mentioned": bool(item.original_message.is_mentioned),
                "timestamp": item.timestamp.timestamp(),
            }
            for item in recent_items
        ],
    }


class PluginTurnDecision:
    def __init__(self, scheduler: MessageTurnScheduler) -> None:
        self._scheduler = scheduler
        self._runtime = scheduler._runtime
        self._waiting_message: SessionMessage | None = None
        self._recheck_due_at: float | None = None
        self._recheck_ready: bool = False

    def is_waiting_for_new_message(self) -> bool:
        return self._waiting_message is self._runtime.message_cache[-1]

    def arm_recheck(self, delay_seconds: float) -> None:
        delay = max(1.0, float(delay_seconds))
        self._recheck_due_at = time.monotonic() + delay
        self._recheck_ready = False
        self._scheduler._defer_plugin_recheck(delay)

    def clear_recheck(self) -> None:
        self._recheck_due_at = None
        self._recheck_ready = False

    def is_recheck_ready(self) -> bool:
        if self._recheck_ready:
            return True
        if self._recheck_due_at is not None and time.monotonic() >= self._recheck_due_at:
            self._recheck_ready = True
            self._recheck_due_at = None
            return True
        return False

    async def run(self) -> bool:
        """Return false only when the existing Planner turn should continue."""
        runtime = self._runtime
        if not has_turn_decision_owner(runtime):
            return False
        messages = list(runtime.message_cache[runtime._last_processed_index:])
        is_recheck = False
        if not messages:
            if not self.is_recheck_ready():
                runtime._mark_message_turn_unscheduled()
                return True
            is_recheck = True
        self.clear_recheck()
        stream = getattr(runtime, "chat_stream", None)
        if stream is not None and not stream.is_group_session:
            if not messages:
                runtime._mark_message_turn_unscheduled()
                return True
            decision = TurnDecision(
                action="reply",
                message_id=messages[-1].message_id,
                reply_reference=PRIVATE_DIRECT_REPLY_REFERENCE,
                detail="私聊直接回复",
                metadata={"provider": "direct", "conversation": "active"},
            )
            logger.info(f"{runtime.log_prefix} 私聊直接回复 待处理={len(messages)} target={decision.message_id}")
            await _record_turn_decision_event(runtime, decision, len(messages), 0.0)
            self._waiting_message = None
            await apply_decision(runtime, decision, messages, notify_plugin=False)
            return True
        index = runtime._last_processed_index
        started_at = time.perf_counter()
        stage_label = "正在巡检近期对话" if is_recheck else f"正在评估 {len(messages)} 条消息"
        runtime._update_stage_status("回复判定", stage_label)
        try:
            if messages:
                await _wait_for_pending_visual_components(messages)
            result = await get_plugin_runtime_manager().invoke_hook(
                HOOK_NAME,
                request=build_turn_request(runtime, messages, curator_recheck=is_recheck),
                result=TurnDecision().model_dump(),
            )
            if result.errors or result.aborted:
                raise RuntimeError(f"Turn decision failed: {result.errors}")
            decision = TurnDecision.model_validate(result.kwargs["result"])
        except BaseException:
            runtime._update_stage_status("空闲", "回复判定异常中断")
            raise
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        # New arrivals invalidate the whole batch, including uncommitted plugin state.
        if is_recheck:
            if index != runtime._last_processed_index or runtime._has_pending_messages():
                runtime._mark_message_turn_unscheduled()
                runtime._schedule_message_turn()
                return True
        elif index != runtime._last_processed_index or runtime.message_cache[-1] is not messages[-1]:
            runtime._mark_message_turn_unscheduled()
            runtime._schedule_message_turn()
            return True
        logger.info(f"{runtime.log_prefix} 插件判定={decision.action} 待处理={len(messages)} {decision.detail}")
        if decision.action == "pass":
            if not messages:
                runtime._mark_message_turn_unscheduled()
                runtime._update_stage_status("空闲", "巡检判定：保持沉默")
                return True
            should_stop = self._run_native_gate(len(messages))
            if should_stop:
                runtime._update_stage_status("空闲", "等待后续消息")
            return should_stop
        await _record_turn_decision_event(runtime, decision, len(messages), elapsed_ms)
        if decision.action == "planner":
            if _unified_retro_enabled(runtime):
                self._waiting_message = None
                await apply_decision(runtime, decision, messages)
                return True
            planner_target = None
            if not messages:
                if decision.message_id:
                    find_source = getattr(runtime, "find_source_message_by_id", None)
                    if callable(find_source):
                        planner_target = find_source(decision.message_id)
                elif runtime.message_cache:
                    planner_target = runtime.message_cache[-1]
                if planner_target is None:
                    logger.warning(
                        f"{runtime.log_prefix} 插件巡检转交 Planner 的目标消息不存在: {decision.message_id}"
                    )
                    runtime._mark_message_turn_unscheduled()
                    runtime._update_stage_status("空闲", "巡检判定：目标消息失效")
                    return True
            set_hint = getattr(runtime, "_set_pending_planner_decision_hint", None)
            if callable(set_hint):
                set_hint(_build_planner_decision_hint(decision))
            set_reply_ref = getattr(runtime, "_set_pending_planner_reply_reference", None)
            if callable(set_reply_ref):
                set_reply_ref(decision.reply_reference)
            set_target = getattr(runtime, "_set_pending_planner_target_message", None)
            if callable(set_target):
                set_target(planner_target)
            await complete_decision(runtime, decision, sent=False)
            return False
        if decision.action == "wait":
            if messages:
                self._waiting_message = messages[-1]
            runtime._mark_message_turn_unscheduled()
            runtime._update_stage_status("空闲", "回复判定：等待后续消息")
            await complete_decision(runtime, decision, sent=False)
            return True
        self._waiting_message = None
        await apply_decision(runtime, decision, messages)
        if (
            decision.action == "consume"
            and decision.recheck_after_seconds is not None
            and not runtime._has_pending_messages()
        ):
            self.arm_recheck(decision.recheck_after_seconds)
        return True

    def _run_native_gate(self, pending_count: int) -> bool:
        runtime = self._runtime
        result = self._scheduler._evaluate(pending_count)
        if result.should_trigger:
            return False
        runtime._mark_message_turn_unscheduled()
        if result.decision == "delay":
            runtime._defer_message_turn_check(result.delay_seconds)
        else:
            self._waiting_message = runtime.message_cache[-1]
        return True


async def apply_decision(
    runtime: MaisakaHeartFlowChatting,
    decision: TurnDecision,
    messages: list[SessionMessage],
    *,
    notify_plugin: bool = True,
) -> None:
    target = None
    unified_target_mode = _unified_retro_enabled(runtime)
    if decision.action == "reply" or (decision.action == "planner" and unified_target_mode):
        if decision.message_id:
            target = next((message for message in messages if message.message_id == decision.message_id), None)
        if target is None:
            find_source = getattr(runtime, "find_source_message_by_id", None)
            if callable(find_source) and decision.message_id:
                target = find_source(decision.message_id)
        if (
            target is None
            and unified_target_mode
            and decision.action == "planner"
        ):
            if messages:
                target = messages[-1]
            elif runtime.message_cache:
                target = runtime.message_cache[-1]
        if target is None and not unified_target_mode:
            raise ValueError("Turn decision reply target is outside the evaluated message batch")
        if target is None:
            logger.warning(f"{runtime.log_prefix} 插件判定目标消息不存在: {decision.message_id}")
            runtime._mark_message_turn_unscheduled()
            runtime._update_stage_status("空闲", "回复判定：目标消息失效")
            if notify_plugin:
                await complete_decision(runtime, decision, sent=False)
            return
    collected = runtime._collect_pending_messages() if messages else []
    runtime._consume_forced_turn_reason()
    try:
        if collected:
            await runtime._reasoning_engine._ingest_messages(collected)
            await runtime._reasoning_engine._emit_flow_step(
                "messages.merged", "接入新消息", f"插件判定接入 {len(messages)} 条消息。",
                cycle_id=runtime._cycle_counter,
            )
        sent = await reply_from_decision(runtime, decision, messages, target) if target is not None else False
        if target is None:
            if collected:
                from src.chat.heart_flow.heartFC_utils import CycleDetail

                await runtime._reasoning_engine._post_process_chat_history_after_cycle(
                    CycleDetail(cycle_id=runtime._cycle_counter), enable_compaction=False,
                )
            runtime._update_stage_status("空闲", "回复判定：静默已读" if collected else "巡检判定：保持沉默")
        if notify_plugin:
            await complete_decision(runtime, decision, sent=sent)
    finally:
        runtime._mark_message_turn_unscheduled()
        runtime._schedule_message_turn()


async def reply_from_decision(
    runtime: MaisakaHeartFlowChatting, decision: TurnDecision, messages: list[SessionMessage], target: SessionMessage
) -> bool:
    # Import here to keep the reasoning engine / scheduler dependency acyclic.
    from src.maisaka.reasoning_engine import CycleEnd, CycleRuntimeState

    engine = runtime._reasoning_engine
    runtime._enter_running_state()
    cycle, round_text = await engine._start_cycle_round(0)
    state = CycleRuntimeState(reply_target_message=target, planner_extra_lines=[decision.detail])
    try:
        await engine._refresh_visual_placeholders_for_cycle(cycle)
        await engine._post_process_chat_history_after_cycle(cycle, enable_compaction=False, consume_references=False)
        allowed_ids = set(decision.context_message_ids)
        memory_sources = [m for m in messages if m.message_id in allowed_ids] if allowed_ids else (messages or [target])
        memory = await engine._build_planner_injected_user_messages(
            profile_message=target,
            source_messages=memory_sources or [target],
            deferred_tools_reminder="",
            round_text=round_text,
        )
        emoji_mode = str(decision.metadata.get("emoji") or "none").strip()
        if emoji_mode == "emoji_only":
            return await engine._send_emoji_without_tool_call(
                cycle,
                state,
                reasoning=decision.detail,
                append=False,
            )
        reply_kwargs = {
            "use_supplement": False,
            "extra_info": "\n\n".join(item for item in memory if item.strip()),
            "context_message_ids": decision.context_message_ids,
        }
        if _unified_retro_enabled(runtime):
            reply_kwargs["unified_tool_mode"] = True
        await engine._reply_without_tool_call(decision.reply_reference, cycle, state, **reply_kwargs)
        if emoji_mode == "with_text" and state.direct_reply_sent:
            await engine._send_emoji_without_tool_call(
                cycle,
                state,
                reasoning=decision.detail,
                append=True,
            )
        return state.direct_reply_sent
    except BaseException:
        state.cycle_end = CycleEnd("turn_decision_error", "插件直接回复失败或取消。")
        raise
    finally:
        try:
            await engine._finalize_cycle(cycle_detail=cycle, round_index=0, state=state)
        finally:
            runtime._enter_stop_state()
            runtime._update_stage_status("空闲", state.cycle_end.detail)


def _build_planner_decision_hint(decision: TurnDecision) -> str:
    """将插件转交 Planner 时的判定上下文整理为一次性提示。"""

    meta = decision.metadata if isinstance(decision.metadata, dict) else {}
    provider = str(meta.get("provider") or "plugin").strip()
    lines = [
        f"【前置回复判定转交 Planner（来源={provider}）】",
    ]
    if decision.message_id:
        lines.append(f"- 建议优先回应消息 msg_id: {to_display_message_id(decision.message_id)}")
    lines.append(
        "- 执行要求: 请先判断当前对话与图片是否缺少必要事实、外部出处或更早上下文；"
        "如需核查，按需调用工具（如 web_search、web_fetch、reverse_image_search、query_chat_history、"
        "query_memory、query_person_profile 或可用 MCP 工具），拿到足以支撑接话的有效线索后应尽快调用 reply() 收口，"
        "不要在已有有效结果时反复换词重搜（仅在前次结果为空、明显跑偏或缺少关键细节时才追加检索）。"
        "若当前信息已足够直接接话，直接调用 reply() 即可；若核查后判断不适合发言可直接调用 stop()。"
        "调用 reply() 时系统会自动把你查到的工具结果转交回复器，reply_reference 仅可补充简短客观事实或留空，"
        "禁止输出回复风格、语气要求、话术建议或回复内容指导。"
    )
    return "\n".join(lines)


async def _record_turn_decision_event(
    runtime: MaisakaHeartFlowChatting,
    decision: TurnDecision,
    pending_count: int,
    fallback_duration_ms: float,
) -> None:
    meta = decision.metadata
    raw_elapsed = meta.get("elapsed_ms")
    duration_ms = float(raw_elapsed) if isinstance(raw_elapsed, (int, float)) and raw_elapsed > 0 else fallback_duration_ms
    probabilities = meta.get("probabilities")
    await emit_turn_decision(
        session_id=runtime.session_id,
        action=decision.action,
        target_message_id=decision.message_id,
        detail=decision.detail,
        pending_count=pending_count,
        duration_ms=duration_ms,
        provider=str(meta.get("provider") or ""),
        model_name=str(meta.get("model") or ""),
        tone=str(meta.get("tone") or ""),
        conversation=str(meta.get("conversation") or ""),
        probabilities=probabilities if isinstance(probabilities, dict) else {},
    )


async def complete_decision(runtime: MaisakaHeartFlowChatting, decision: TurnDecision, *, sent: bool) -> None:
    result = await get_plugin_runtime_manager().invoke_hook(
        "maisaka.turn.completed", session_id=runtime.session_id,
        result=decision.model_dump(), sent=sent, timestamp=time.time(),
    )
    if result.errors or result.aborted:
        raise RuntimeError(f"Turn completion notification failed: {result.errors}")
