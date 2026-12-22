"""WebUI 聊天流显示名称。"""

from typing import Dict, List, Optional

from sqlmodel import Session, col, select

from src.common.database.database_model import ChatSession, Messages


def message_to_display_name(message: Messages) -> Optional[str]:
    """从消息记录中解析聊天显示名称。"""

    if message.group_id:
        return message.group_name or f"群聊{message.group_id}"
    private_name = message.user_cardname or message.user_nickname or (f"用户{message.user_id}" if message.user_id else None)
    return f"{private_name}的私聊" if private_name else None


def chat_session_to_display_name(chat_session: ChatSession) -> str:
    """从 ChatSession 记录中解析聊天显示名称。"""

    if chat_session.group_id:
        return chat_session.group_name or f"群聊{chat_session.group_id}"
    if chat_session.user_id:
        private_name = chat_session.user_cardname or chat_session.user_nickname or f"用户{chat_session.user_id}"
        return f"{private_name}的私聊"
    return chat_session.session_id[:20]


def get_latest_message_display_name(session_id: str, session: Session) -> Optional[str]:
    """读取指定聊天流的最新消息名称。"""

    message = session.exec(
        select(Messages).where(col(Messages.session_id) == session_id).order_by(col(Messages.timestamp).desc()).limit(1)
    ).first()
    return message_to_display_name(message) if message else None


def build_session_display_name_cache(
    session_ids: List[str], session: Session, include_message_fallback: bool = False
) -> Dict[str, str]:
    """批量构建聊天流显示名称缓存，避免列表接口逐条查询。"""

    unique_session_ids = list(dict.fromkeys(session_id for session_id in session_ids if session_id))
    if not unique_session_ids:
        return {}

    chat_sessions = session.exec(select(ChatSession).where(col(ChatSession.session_id).in_(unique_session_ids))).all()
    display_names = {chat.session_id: chat_session_to_display_name(chat) for chat in chat_sessions}

    for session_id in unique_session_ids:
        if session_id not in display_names:
            display_name = get_latest_message_display_name(session_id, session) if include_message_fallback else None
            display_names[session_id] = display_name or session_id[:20]

    return display_names
