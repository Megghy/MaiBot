"""ChatMemory 人物画像注入服务。"""

from __future__ import annotations

from typing import Sequence

from src.chat.message_receive.message import SessionMessage
from src.config.config import global_config
from src.maisaka.memory.chat_memory import chat_memory_service


async def build_person_profile_injection_messages(
    *,
    anchor_message: SessionMessage,
    pending_messages: Sequence[SessionMessage] | None = None,
    session_id: str = "",
) -> list[str]:
    if not global_config.chat_memory.enabled:
        return []
    resolved_session_id = str(session_id or getattr(anchor_message, "session_id", "") or "").strip()
    if not resolved_session_id:
        return []
    return await chat_memory_service.build_baseline_injection(
        session_id=resolved_session_id,
        anchor_message=anchor_message,
        source_messages=pending_messages,
    )
