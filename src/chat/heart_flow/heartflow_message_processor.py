from typing import TYPE_CHECKING

import traceback

from src.chat.heart_flow.heartflow_manager import heartflow_manager
from src.common.logger import get_logger
from src.common.utils.utils_message import MessageUtils

if TYPE_CHECKING:
    from src.chat.message_receive.message import SessionMessage

logger = get_logger("chat")


class HeartFCMessageReceiver:
    """心流处理器，负责处理接收到的消息并分发至会话运行时与记忆管道"""

    def __init__(self):
        pass

    async def process_message(self, message: "SessionMessage"):
        """处理接收到的原始消息数据"""
        try:
            userinfo = message.message_info.user_info
            group_info = message.message_info.group_info
            if userinfo is None or message.platform is None:
                raise ValueError("message userinfo or platform is missing")
            if userinfo.user_id is None or userinfo.user_nickname is None:
                raise ValueError("message userinfo id or nickname is missing")

            chat = None
            try:
                chat = await heartflow_manager.get_or_create_heartflow_chat(message.session_id)
            except Exception as e:
                logger.error(f"出现错误: {e}")

            await MessageUtils.store_message_to_db_async(message)

            if chat is not None:
                await chat.register_message(message)

            from src.maisaka.memory.chat_memory import chat_memory_service

            await chat_memory_service.enqueue_message(message)

            mes_name = group_info.group_name if group_info else "私聊"

            # INFO 保留单行预览，长链接和多行消息的完整正文留在 DEBUG。
            message_text = message.processed_plain_text or ""
            preview = " ".join(message_text.split())
            if len(preview) > 200:
                preview = f"{preview[:200]}…（共{len(message_text)}字，已截断）"
            logger.info(f"[{mes_name}] {userinfo.user_nickname}: {preview}")
            if preview != message_text:
                logger.debug(f"[{mes_name}] {userinfo.user_nickname} 完整消息: {message_text}")

        except Exception as e:
            logger.error(f"消息处理失败: {e}")
            print(traceback.format_exc())
