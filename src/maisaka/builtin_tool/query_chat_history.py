"""query_chat_history 内置工具。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Optional

from src.chat.message_receive.message import SessionMessage
from src.chat.utils.utils import is_bot_self
from src.common.logger import get_logger
from src.common.message_repository import find_messages
from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.context.message_id_alias import to_display_message_id
from src.maisaka.context.messages import ContentContextMessage

from .context import BuiltinToolRuntimeContext

logger = get_logger("maisaka_builtin_query_chat_history")

DEFAULT_HISTORY_LIMIT = 40
MAX_HISTORY_LIMIT = 120
FILTER_FETCH_LIMIT = 400
MAX_MESSAGE_TEXT_CHARS = 300


def get_tool_spec() -> ToolSpec:
    """获取 query_chat_history 工具声明。"""

    return ToolSpec(
        name="query_chat_history",
        description=(
            "回看当前会话更早之前的真实原始聊天记录（含时间、发言人、msg_id 与文本），"
            "用于在30条上下文不足、需要核对前因后果或查找前面谁说过什么时按需拉取。"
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
                "before_msg_id": {
                    "type": "string",
                    "description": "可选。从该 msg_id 之前开始往前翻；省略时从当前最新消息往前翻。",
                },
                "keyword": {
                    "type": "string",
                    "description": "可选。按关键词过滤历史消息正文（大小写不敏感）。",
                },
                "sender_name": {
                    "type": "string",
                    "description": "可选。按群名片或昵称过滤特定发言人的历史消息。",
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


def _resolve_before_time_from_runtime(tool_ctx: BuiltinToolRuntimeContext, msg_id: str) -> Optional[float]:
    for item in reversed(tool_ctx.runtime._chat_history):
        if isinstance(item, ContentContextMessage) and item.message_id == msg_id:
            ts = getattr(item, "timestamp", None)
            if isinstance(ts, datetime):
                return ts.timestamp()
    return None


def _format_history_line(msg: SessionMessage) -> str:
    user_info = msg.message_info.user_info
    is_self = is_bot_self(msg.platform, user_info.user_id)
    raw_name = (user_info.user_cardname or user_info.user_nickname or user_info.user_id or "未知用户").strip()
    speaker = f"{raw_name}[BOT/我]" if is_self else raw_name
    ts_str = msg.timestamp.strftime("%m-%d %H:%M:%S") if isinstance(msg.timestamp, datetime) else ""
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

    limit = _normalize_limit(invocation.arguments.get("limit"))
    before_msg_id = str(invocation.arguments.get("before_msg_id") or "").strip()
    keyword = str(invocation.arguments.get("keyword") or "").strip().lower()
    sender_name = str(invocation.arguments.get("sender_name") or "").strip().lower()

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

    fetch_limit = FILTER_FETCH_LIMIT if (keyword or sender_name) else limit
    raw_messages = await asyncio.to_thread(
        find_messages,
        session_id=session_id,
        before_time=before_time,
        limit=fetch_limit,
        limit_mode="latest",
        filter_command=True,
    )

    if keyword or sender_name:
        filtered: list[SessionMessage] = []
        for msg in raw_messages:
            user_info = msg.message_info.user_info
            names = f"{user_info.user_cardname or ''} {user_info.user_nickname or ''}".lower()
            text = (msg.processed_plain_text or "").lower()
            if sender_name and sender_name not in names:
                continue
            if keyword and keyword not in text:
                continue
            filtered.append(msg)
        selected = filtered[-limit:]
    else:
        selected = list(raw_messages)[-limit:]

    if not selected:
        return ToolExecutionResult(
            tool_name=invocation.tool_name,
            success=True,
            content="未查询到符合条件的更早聊天记录。",
            structured_content={"count": 0, "messages": []},
        )

    lines = [_format_history_line(msg) for msg in selected]
    header = f"以下为按时间正序返回的 {len(selected)} 条历史聊天记录："
    logger.info(
        f"{tool_ctx.runtime.log_prefix} 历史消息回看工具命中 {len(selected)} 条 "
        f"(limit={limit}, before={before_msg_id or '-'})"
    )
    return ToolExecutionResult(
        tool_name=invocation.tool_name,
        success=True,
        content=f"{header}\n" + "\n".join(lines),
        structured_content={
            "count": len(selected),
            "before_msg_id": before_msg_id,
            "keyword": keyword,
            "sender_name": sender_name,
        },
    )
