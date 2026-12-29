from typing import Iterator, Optional

from src.common.logger import get_logger
from src.config.config import global_config
from src.config.official_configs import PrivateReplyPauseRule

logger = get_logger("config_utils")


class ChatConfigUtils:
    @staticmethod
    def _iter_matching_chat_prompts(session_id: str, is_group_chat: Optional[bool]) -> Iterator[str]:
        try:
            from src.chat.message_receive.chat_manager import chat_manager

            chat_stream = chat_manager.get_session_by_session_id(session_id)
        except Exception as e:
            logger.debug(f"解析额外 Prompt 聊天流失败: session_id={session_id} error={e}")
            chat_stream = None

        for chat_prompt_item in global_config.chat.reply_style.chat_prompts:
            if hasattr(chat_prompt_item, "platform"):
                platform = str(chat_prompt_item.platform or "").strip()
                item_id = str(chat_prompt_item.item_id or "").strip()
                rule_type = str(chat_prompt_item.rule_type or "").strip()
                prompt_content = str(chat_prompt_item.prompt or "").strip()
            elif isinstance(chat_prompt_item, str):
                parts = chat_prompt_item.split(":", 3)
                if len(parts) != 4:
                    continue

                platform, item_id, rule_type, prompt_content = parts
                platform = platform.strip()
                item_id = item_id.strip()
                rule_type = rule_type.strip()
                prompt_content = prompt_content.strip()
            else:
                continue

            if not platform or not item_id or not prompt_content:
                continue

            if rule_type == "group":
                config_is_group = True
                target_attr = "group_id"
            elif rule_type == "private":
                config_is_group = False
                target_attr = "user_id"
            else:
                continue

            if is_group_chat is not None and config_is_group != is_group_chat:
                continue

            if chat_stream is not None:
                chat_stream_platform = str(chat_stream.platform or "").strip()
                chat_stream_target_id = str(getattr(chat_stream, target_attr) or "").strip()
                if chat_stream_platform == platform and chat_stream_target_id == item_id:
                    yield prompt_content
                    continue

            if session_id in ChatConfigUtils.resolve_existing_session_ids(platform, item_id, rule_type):
                yield prompt_content

    @staticmethod
    def get_chat_prompt_for_chat(session_id: str, is_group_chat: Optional[bool]) -> str:
        """根据聊天流 ID 获取匹配的额外 Prompt，允许同一聊天流配置多条。"""
        prompt_contents = ChatConfigUtils.get_chat_prompts_for_chat(session_id, is_group_chat)
        if not prompt_contents:
            return ""

        logger.debug(f"匹配到 {len(prompt_contents)} 条聊天额外 Prompt: session_id={session_id}")
        return "\n".join(prompt_contents)

    @staticmethod
    def get_chat_prompts_for_chat(session_id: str, is_group_chat: Optional[bool]) -> list[str]:
        """根据聊天流 ID 获取匹配的额外 Prompt 列表，允许同一聊天流配置多条。"""
        if not session_id or not global_config.chat.reply_style.chat_prompts:
            return []

        return list(ChatConfigUtils._iter_matching_chat_prompts(session_id, is_group_chat))

    @staticmethod
    def _target_values(target_item) -> tuple[str, str, str]:
        if isinstance(target_item, dict):
            platform = str(target_item.get("platform") or "").strip()
            item_id = str(target_item.get("item_id") or "").strip()
            rule_type = str(target_item.get("type") or target_item.get("rule_type") or "").strip()
            return platform, item_id, rule_type

        platform = str(target_item.platform or "").strip()
        item_id = str(target_item.item_id or "").strip()
        rule_type = str(getattr(target_item, "type", "") or getattr(target_item, "rule_type", "") or "").strip()
        return platform, item_id, rule_type

    @staticmethod
    def is_wildcard_target(target_item) -> bool:
        """判断配置目标是否包含 platform/item_id 通配符。"""
        platform, item_id, _ = ChatConfigUtils._target_values(target_item)
        return platform == "*" or item_id == "*"

    @staticmethod
    def _get_chat_stream(session_id: str):
        try:
            from src.chat.message_receive.chat_manager import chat_manager

            return chat_manager.get_session_by_session_id(session_id)
        except Exception as e:
            logger.debug(f"获取聊天流失败: session_id={session_id} error={e}")
            return None

    @staticmethod
    def _get_existing_chat_stream(session_id: str):
        try:
            from src.chat.message_receive.chat_manager import chat_manager

            return chat_manager.get_existing_session_by_session_id(session_id)
        except Exception as e:
            logger.debug(f"获取已存在聊天流失败: session_id={session_id} error={e}")
            return None

    @staticmethod
    def resolve_existing_session_ids(platform: str, item_id: str, rule_type: str) -> set[str]:
        """按配置目标解析系统已知的真实聊天流 ID。"""

        try:
            from src.chat.message_receive.chat_manager import chat_manager

            return chat_manager.resolve_session_ids_by_target(
                platform=str(platform or "").strip(),
                target_id=str(item_id or "").strip(),
                chat_type=str(rule_type or "").strip(),
            )
        except Exception as e:
            logger.debug(
                f"解析配置目标真实聊天流失败: platform={platform} item_id={item_id} rule_type={rule_type} error={e}"
            )
            return set()

    @staticmethod
    def _get_stream_id(platform: str, id_str: str, is_group: bool = False) -> Optional[str]:
        """解析已存在的真实聊天流 ID。

        保留该方法仅为旧调用兼容；不要在新代码中用它生成资源归属 ID。
        """

        chat_type = "group" if is_group else "private"
        session_ids = ChatConfigUtils.resolve_existing_session_ids(platform, id_str, chat_type)
        return next(iter(session_ids), None)

    @staticmethod
    def resolve_existing_session_ids(platform: str, item_id: str, rule_type: str) -> set[str]:
        """按配置目标解析系统已知的真实聊天流 ID。"""

        try:
            from src.chat.message_receive.chat_manager import chat_manager

            return chat_manager.resolve_session_ids_by_target(
                platform=str(platform or "").strip(),
                target_id=str(item_id or "").strip(),
                chat_type=str(rule_type or "").strip(),
            )
        except Exception as e:
            logger.debug(
                f"解析配置目标真实聊天流失败: platform={platform} item_id={item_id} rule_type={rule_type} error={e}"
            )
            return set()

    @staticmethod
    def get_target_session_ids_with_wildcards(target_item) -> set[str]:
        """获取配置目标对应的已知真实聊天流 ID，允许 platform/item_id 使用 * 通配。"""
        platform, item_id, rule_type = ChatConfigUtils._target_values(target_item)
        if not platform or not item_id:
            return set()

        if not ChatConfigUtils.is_wildcard_target(target_item):
            return ChatConfigUtils.get_target_session_ids(target_item)

        if rule_type == "group":
            target_attr = "group_id"
        elif rule_type == "private":
            target_attr = "user_id"
        else:
            return set()

        matched_session_ids: set[str] = set()
        try:
            from src.chat.message_receive.chat_manager import chat_manager

            for chat_stream in chat_manager.sessions.values():
                chat_stream_platform = str(chat_stream.platform or "").strip()
                chat_stream_target_id = str(getattr(chat_stream, target_attr) or "").strip()
                if not chat_stream_target_id:
                    continue
                if (platform == "*" or chat_stream_platform == platform) and (
                    item_id == "*" or chat_stream_target_id == item_id
                ):
                    matched_session_ids.add(chat_stream.session_id)
        except Exception as e:
            logger.debug(f"解析通配配置内存聊天流失败: platform={platform} item_id={item_id} error={e}")

        try:
            from sqlmodel import select

            from src.common.database.database import get_db_session
            from src.common.database.database_model import ChatSession

            with get_db_session() as session:
                statement = select(ChatSession)
                if platform != "*":
                    statement = statement.where(ChatSession.platform == platform)
                if item_id != "*":
                    statement = statement.where(getattr(ChatSession, target_attr) == item_id)
                for chat_session in session.exec(statement).all():
                    target_id = str(getattr(chat_session, target_attr) or "").strip()
                    if not target_id:
                        continue
                    matched_session_ids.add(chat_session.session_id)
        except Exception as e:
            logger.debug(f"解析通配配置数据库聊天流失败: platform={platform} item_id={item_id} error={e}")

        return matched_session_ids

    @staticmethod
    def target_matches_session(target_item, session_id: str, is_group_chat: Optional[bool] = None) -> bool:
        """判断 platform/item_id/rule_type 配置目标是否命中当前聊天流。"""
        if not session_id:
            return False

        platform, item_id, rule_type = ChatConfigUtils._target_values(target_item)
        if not platform or not item_id:
            return False

        if rule_type == "group":
            config_is_group = True
            target_attr = "group_id"
        elif rule_type == "private":
            config_is_group = False
            target_attr = "user_id"
        else:
            return False

        if is_group_chat is not None and config_is_group != is_group_chat:
            return False

        chat_stream = ChatConfigUtils._get_chat_stream(session_id)
        if chat_stream is not None:
            chat_stream_platform = str(chat_stream.platform or "").strip()
            chat_stream_target_id = str(getattr(chat_stream, target_attr) or "").strip()
            return chat_stream_platform == platform and chat_stream_target_id == item_id

        return session_id in ChatConfigUtils.resolve_existing_session_ids(platform, item_id, rule_type)

    @staticmethod
    def target_matches_session_with_wildcards(
        target_item,
        session_id: str,
        is_group_chat: Optional[bool] = None,
    ) -> bool:
        """判断配置目标是否命中当前聊天流，允许 platform/item_id 使用 * 通配。"""
        if not session_id:
            return False

        platform, item_id, rule_type = ChatConfigUtils._target_values(target_item)
        if not platform or not item_id:
            return False

        if rule_type == "group":
            config_is_group = True
            target_attr = "group_id"
        elif rule_type == "private":
            config_is_group = False
            target_attr = "user_id"
        else:
            return False

        if is_group_chat is not None and config_is_group != is_group_chat:
            return False

        chat_stream = ChatConfigUtils._get_chat_stream(session_id)
        if chat_stream is None:
            if ChatConfigUtils.is_wildcard_target(target_item):
                return False
            return ChatConfigUtils.target_matches_session(target_item, session_id, is_group_chat)

        chat_stream_platform = str(chat_stream.platform or "").strip()
        chat_stream_target_id = str(getattr(chat_stream, target_attr) or "").strip()
        if not chat_stream_target_id:
            return False

        platform_matches = platform == "*" or chat_stream_platform == platform
        item_matches = item_id == "*" or chat_stream_target_id == item_id
        return platform_matches and item_matches

    @staticmethod
    def get_target_session_ids(target_item) -> set[str]:
        """获取配置目标对应的已知真实聊天流 ID。"""
        platform, item_id, rule_type = ChatConfigUtils._target_values(target_item)
        if not platform or not item_id:
            return set()

        return ChatConfigUtils.resolve_existing_session_ids(platform, item_id, rule_type)

    @staticmethod
    def _resolve_is_group_chat(session_id: Optional[str]) -> Optional[bool]:
        if not session_id:
            return None

        try:
            from src.chat.message_receive.chat_manager import chat_manager

            chat_stream = chat_manager.get_session_by_session_id(session_id)
        except Exception as e:
            logger.debug(f"解析聊天流类型失败: session_id={session_id} error={e}")
            return None
        if chat_stream is None:
            return None
        return bool(chat_stream.is_group_session)

    @staticmethod
    def find_private_reply_pause_rule(session_id: Optional[str]) -> Optional[PrivateReplyPauseRule]:
        """只匹配已存在私聊的具体平台和用户，不使用旧频率规则。"""
        if not session_id:
            return None
        chat_stream = ChatConfigUtils._get_chat_stream(session_id)
        if chat_stream is None or chat_stream.is_group_session:
            return None
        return next(
            (
                rule
                for rule in global_config.chat.reply_timing.private_reply_pause_rules
                if rule.platform == chat_stream.platform and rule.item_id == chat_stream.user_id
            ),
            None,
        )

    @staticmethod
    def is_private_reply_paused(session_id: Optional[str]) -> bool:
        """返回单个私聊覆盖后的暂停状态；没有覆盖时跟随全局开关。"""
        rule = ChatConfigUtils.find_private_reply_pause_rule(session_id)
        return rule.paused if rule is not None else global_config.chat.reply_timing.private_reply_paused

    @staticmethod
    def get_talk_value(session_id: Optional[str], is_group_chat: Optional[bool] = None) -> float:
        if is_group_chat is None:
            is_group_chat = ChatConfigUtils._resolve_is_group_chat(session_id)

        if is_group_chat is False:
            return 0.0 if ChatConfigUtils.is_private_reply_paused(session_id) else 1.0

        return global_config.chat.reply_timing.talk_value


