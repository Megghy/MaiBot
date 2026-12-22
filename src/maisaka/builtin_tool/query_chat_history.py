"""query_chat_history 内置工具。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Optional

from src.chat.message_receive.message import SessionMessage
from src.chat.utils.utils import is_bot_self
from src.common.logger import get_logger
from src.common.message_repository import find_messages, resolve_session_user_ids_by_name
from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.context.message_id_alias import to_display_message_id
from src.maisaka.context.messages import ContentContextMessage
from src.maisaka.memory.chat_memory.service import chat_memory_service

from .context import BuiltinToolRuntimeContext

logger = get_logger("maisaka_builtin_query_chat_history")

DEFAULT_HISTORY_LIMIT = 40
MAX_HISTORY_LIMIT = 120
MAX_MESSAGE_TEXT_CHARS = 300

_TIME_FORMATS: tuple[tuple[str, bool], ...] = (
    ("%Y-%m-%d %H:%M:%S", False),
    ("%Y-%m-%d %H:%M", False),
    ("%Y-%m-%dT%H:%M:%S", False),
    ("%Y-%m-%dT%H:%M", False),
    ("%Y-%m-%d", True),
    ("%Y/%m/%d %H:%M:%S", False),
    ("%Y/%m/%d %H:%M", False),
    ("%Y/%m/%d", True),
)


def get_tool_spec() -> ToolSpec:
    """获取 query_chat_history 工具声明。"""

    return ToolSpec(
        name="query_chat_history",
        description=(
            "全历史范围查询当前会话的真实原始聊天记录（含日期时间、发言人、msg_id 与文本）。"
            "支持按指定日期/时间段（start_time / end_time）、指定用户历史最近发言（sender_name / user_id，自动关联曾用名）、"
            "关键词（keyword）或 msg_id 往前翻页检索。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": f"返回消息条数（默认 {DEFAULT_HISTORY_LIMIT}，最多 {MAX_HISTORY_LIMIT}）。",
                    "minimum": 1,
                    "maximum": MAX_HISTORY_LIMIT,
                    "default": DEFAULT_HISTORY_LIMIT,
                },
                "start_time": {
                    "type": "string",
                    "description": "可选。起始本地时间，支持 YYYY-MM-DD、YYYY-MM-DD HH:MM 或 YYYY/MM/DD（只写日期默认当天 00:00:00）。",
                },
                "end_time": {
                    "type": "string",
                    "description": "可选。结束本地时间，支持 YYYY-MM-DD、YYYY-MM-DD HH:MM 或 YYYY/MM/DD（只写日期默认当天 23:59:59）。",
                },
                "before_msg_id": {
                    "type": "string",
                    "description": "可选。从该 msg_id 之前开始往前翻；省略时按其他过滤条件从最新消息往前查。",
                },
                "sender_name": {
                    "type": "string",
                    "description": "可选。按群名片、昵称或曾用名查询指定用户的历史发言记录（会自动关联该用户的 user_id）。",
                },
                "user_id": {
                    "type": "string",
                    "description": "可选。按用户 ID（如 QQ 号）精确查询指定用户的历史最近发言记录。",
                },
                "keyword": {
                    "type": "string",
                    "description": "可选。全历史范围按关键词过滤消息正文（大小写不敏感）。",
                },
                "order": {
                    "type": "string",
                    "enum": ["latest", "earliest"],
                    "default": "latest",
                    "description": "命中超过 limit 条时的截取方向：latest 取最近 limit 条（默认）；earliest 从指定时间段开头取最早 limit 条。返回结果始终按时间正序排列。",
                },
            },
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
    )


def _normalize_limit(raw_limit: Any) -> int:
    try:
        limit = int(raw_limit if raw_limit is not None else DEFAULT_HISTORY_LIMIT)
    except (TypeError, ValueError):
        limit = DEFAULT_HISTORY_LIMIT
    return max(1, min(limit, MAX_HISTORY_LIMIT))


def _normalize_order(raw_order: Any) -> str:
    value = str(raw_order or "latest").strip().lower()
    return "earliest" if value == "earliest" else "latest"


def _parse_local_timestamp(raw_value: Any, *, end_of_day: bool = False) -> Optional[float]:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    for fmt, date_only in _TIME_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if date_only and end_of_day:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt.timestamp()
    raise ValueError(f"时间格式无效：{text}，请使用 YYYY-MM-DD 或 YYYY-MM-DD HH:MM。")


def _resolve_before_time_from_runtime(tool_ctx: BuiltinToolRuntimeContext, msg_id: str) -> Optional[float]:
    for item in reversed(tool_ctx.runtime._chat_history):
        if isinstance(item, ContentContextMessage) and item.message_id == msg_id:
            ts = getattr(item, "timestamp", None)
            if isinstance(ts, datetime):
                return ts.timestamp()
    return None


async def _resolve_user_ids_from_sender_name(session_id: str, sender_name: str) -> list[str]:
    uids = await asyncio.to_thread(resolve_session_user_ids_by_name, session_id, sender_name)
    if uids:
        return uids
    if chat_memory_service.is_enabled:
        try:
            payload = await chat_memory_service.query_person_profile(session_id, person_name=sender_name, limit=5)
            people = payload.get("people") or []
            resolved = [str(p.get("person_id") or "").strip() for p in people if str(p.get("person_id") or "").strip()]
            if resolved:
                return list(dict.fromkeys(resolved))
        except Exception as exc:
            logger.debug(f"从 chat_memory 补充解析用户 ID 失败 ({sender_name}): {exc}")
    return []


def _format_history_line(msg: SessionMessage) -> str:
    user_info = msg.message_info.user_info
    is_self = is_bot_self(msg.platform, user_info.user_id)
    raw_name = (user_info.user_cardname or user_info.user_nickname or user_info.user_id or "未知用户").strip()
    speaker = f"{raw_name}[BOT/我]" if is_self else raw_name
    ts_str = msg.timestamp.strftime("%Y-%m-%d %H:%M:%S") if isinstance(msg.timestamp, datetime) else ""
    disp_id = to_display_message_id(msg.message_id)
    text = (msg.processed_plain_text or "").replace("\r\n", " ").replace("\n", " ").strip()
    if not text:
        text = "[空消息]"
    elif len(text) > MAX_MESSAGE_TEXT_CHARS:
        text = f"{text[:MAX_MESSAGE_TEXT_CHARS]}..."
    return f"[{disp_id}] {ts_str} {speaker}: {text}"


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 query_chat_history 内置工具。"""

    del context
    session_id = str(tool_ctx.runtime.session_id or "").strip()
    if not session_id:
        return tool_ctx.build_failure_result(invocation.tool_name, "缺少当前会话标识，无法查询聊天记录。")

    args = invocation.arguments or {}
    limit = _normalize_limit(args.get("limit"))
    limit_mode = _normalize_order(args.get("order"))
    before_msg_id = str(args.get("before_msg_id") or "").strip()
    keyword = str(args.get("keyword") or "").strip()
    sender_name = str(args.get("sender_name") or "").strip()
    user_id = str(args.get("user_id") or "").strip()

    try:
        start_ts = _parse_local_timestamp(args.get("start_time"), end_of_day=False)
        end_ts = _parse_local_timestamp(args.get("end_time"), end_of_day=True)
    except ValueError as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, str(exc))

    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        return tool_ctx.build_failure_result(invocation.tool_name, "start_time 不能晚于 end_time。")

    before_time: Optional[float] = None
    if before_msg_id:
        before_time = _resolve_before_time_from_runtime(tool_ctx, before_msg_id)
        if before_time is None:
            matched = await asyncio.to_thread(
                find_messages,
                session_id=session_id,
                message_id=before_msg_id,
                limit=1,
            )
            if not matched:
                return tool_ctx.build_failure_result(
                    invocation.tool_name,
                    f"未找到指定的起始消息 msg_id={to_display_message_id(before_msg_id)}。",
                )
            before_time = matched[0].timestamp.timestamp()

    resolved_user_ids: list[str] = []
    if not user_id and sender_name:
        try:
            resolved_user_ids = await _resolve_user_ids_from_sender_name(session_id, sender_name)
        except Exception as exc:
            return tool_ctx.build_failure_result(invocation.tool_name, f"按名称解析用户失败：{exc}")

    find_kwargs: dict[str, Any] = {
        "session_id": session_id,
        "start_time": start_ts,
        "end_time": end_ts,
        "before_time": before_time,
        "limit": limit,
        "limit_mode": limit_mode,
        "filter_command": True,
    }
    if user_id:
        find_kwargs["user_id"] = user_id
    elif resolved_user_ids:
        find_kwargs["user_ids"] = resolved_user_ids
    elif sender_name:
        find_kwargs["sender_name"] = sender_name
    if keyword:
        find_kwargs["keyword"] = keyword

    selected = list(await asyncio.to_thread(find_messages, **find_kwargs))

    if not selected:
        return ToolExecutionResult(
            tool_name=invocation.tool_name,
            success=True,
            content="未查询到符合条件的历史聊天记录。",
            structured_content={"count": 0, "messages": []},
        )

    lines = [_format_history_line(msg) for msg in selected]
    header = f"以下为按时间正序返回的 {len(selected)} 条历史聊天记录："
    logger.info(
        f"{tool_ctx.runtime.log_prefix} 历史消息回看工具命中 {len(selected)} 条 "
        f"(limit={limit}, mode={limit_mode}, user={user_id or sender_name or '-'}, "
        f"start={args.get('start_time') or '-'}, end={args.get('end_time') or '-'}, before={before_msg_id or '-'})"
    )
    return ToolExecutionResult(
        tool_name=invocation.tool_name,
        success=True,
        content=f"{header}\n" + "\n".join(lines),
        structured_content={
            "count": len(selected),
            "start_time": str(args.get("start_time") or "").strip(),
            "end_time": str(args.get("end_time") or "").strip(),
            "before_msg_id": before_msg_id,
            "user_id": user_id,
            "resolved_user_ids": resolved_user_ids,
            "sender_name": sender_name,
            "keyword": keyword,
            "order": limit_mode,
        },
    )
