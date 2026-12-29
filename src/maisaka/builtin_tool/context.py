"""Maisaka 内置工具执行上下文。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING

from src.chat.utils.utils import (
    ProcessedResponseSegment,
    process_llm_response,
    process_llm_response_segments,
    process_llm_response_segments_async,
)
from src.common.data_models.message_component_data_model import (
    AtComponent,
    ImageComponent,
    MessageSequence,
    TextComponent,
)
from src.common.logger import get_logger
from src.config.config import global_config
from src.core.tooling import ToolExecutionResult
from src.maisaka.context.image_attachment import resolve_context_image
from src.maisaka.context.message_id_alias import to_display_message_id
from src.plugin_runtime.integration import get_plugin_runtime_manager

if TYPE_CHECKING:
    from src.maisaka.reasoning_engine import MaisakaReasoningEngine
    from src.maisaka.runtime import MaisakaHeartFlowChatting

logger = get_logger("maisaka_builtin_context")


@dataclass
class PostProcessedReplyMessage:
    """一条待发送的后处理回复及其引用提示。"""

    sequence: MessageSequence
    quote_previous: bool = False


class BuiltinToolRuntimeContext:
    """为拆分后的内置工具提供统一运行时能力。"""

    def __init__(
        self,
        engine: "MaisakaReasoningEngine",
        runtime: "MaisakaHeartFlowChatting",
    ) -> None:
        self.engine = engine
        self.runtime = runtime

    @staticmethod
    def build_success_result(
        tool_name: str,
        content: str = "",
        structured_content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        post_history_messages: Optional[Sequence[Any]] = None,
        stop_after_execution: bool = False,
    ) -> ToolExecutionResult:
        """构造统一工具成功结果。"""

        return ToolExecutionResult(
            tool_name=tool_name,
            success=True,
            content=content,
            structured_content=structured_content,
            post_history_messages=list(post_history_messages or []),
            metadata=dict(metadata or {}),
            stop_after_execution=stop_after_execution,
        )

    @staticmethod
    def build_failure_result(
        tool_name: str,
        error_message: str,
        structured_content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolExecutionResult:
        """构造统一工具失败结果。"""

        return ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error_message=error_message,
            structured_content=structured_content,
            metadata=dict(metadata or {}),
        )

    @staticmethod
    def normalize_words(raw_words: Any) -> List[str]:
        """清洗黑话查询词条列表。"""

        if not isinstance(raw_words, list):
            return []

        normalized_words: List[str] = []
        seen_words: set[str] = set()
        for item in raw_words:
            if not isinstance(item, str):
                continue
            word = item.strip()
            if not word or word in seen_words:
                continue
            seen_words.add(word)
            normalized_words.append(word)
        return normalized_words

    @staticmethod
    def normalize_jargon_query_results(raw_results: Any) -> List[Dict[str, object]]:
        """规范化黑话查询结果列表。"""

        if not isinstance(raw_results, list):
            return []

        normalized_results: List[Dict[str, object]] = []
        for raw_item in raw_results:
            if not isinstance(raw_item, dict):
                continue
            word = str(raw_item.get("word") or "").strip()
            matches = raw_item.get("matches")
            normalized_matches: List[Dict[str, str]] = []
            if isinstance(matches, list):
                for match in matches:
                    if not isinstance(match, dict):
                        continue
                    content = str(match.get("content") or "").strip()
                    meaning = str(match.get("meaning") or "").strip()
                    if not content or not meaning:
                        continue
                    normalized_matches.append({"content": content, "meaning": meaning})

            normalized_results.append(
                {
                    "word": word,
                    "found": bool(raw_item.get("found", bool(normalized_matches))),
                    "matches": normalized_matches,
                }
            )
        return normalized_results

    @staticmethod
    def post_process_reply_text(
        reply_text: str,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[str]:
        """沿用回复链的文本后处理，执行分段清理。"""

        if skip_post_process:
            return [reply_text]

        processed_segments: List[str] = []
        for segment in process_llm_response(
            reply_text,
            enable_splitter=enable_splitter,
        ):
            normalized_segment = segment.strip()
            if normalized_segment:
                processed_segments.append(normalized_segment)

        if processed_segments:
            return processed_segments
        return [reply_text.strip()]

    @staticmethod
    def post_process_reply_segments(
        reply_text: str,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[ProcessedResponseSegment]:
        """执行文本后处理并输出分段结果。"""

        if skip_post_process:
            return [ProcessedResponseSegment(reply_text.strip())]

        processed_segments: List[ProcessedResponseSegment] = []
        for segment in process_llm_response_segments(
            reply_text,
            enable_splitter=enable_splitter,
        ):
            normalized_text = segment.text.strip()
            if normalized_text:
                processed_segments.append(
                    ProcessedResponseSegment(
                        normalized_text,
                        quote_previous=segment.quote_previous,
                        is_correction=segment.is_correction,
                    )
                )

        if processed_segments:
            return processed_segments
        return [ProcessedResponseSegment(reply_text.strip())]

    def post_process_reply_message_items(
        self,
        reply_text: str,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[PostProcessedReplyMessage]:
        """将纯文本回复处理为带发送提示的组件序列。"""

        return [
            PostProcessedReplyMessage(
                sequence=MessageSequence([TextComponent(segment.text)]),
                quote_previous=segment.quote_previous,
            )
            for segment in self.post_process_reply_segments(
                reply_text,
                skip_post_process=skip_post_process,
                enable_splitter=enable_splitter,
            )
        ]

    async def post_process_reply_message_sequences_async(
        self,
        reply_text: str,
        attachments: Optional[Dict[str, Any]] = None,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[MessageSequence]:
        """将 replyer 输出处理为可发送组件序列。"""

        items = await self.post_process_reply_message_items_async(
            reply_text,
            attachments,
            skip_post_process=skip_post_process,
            enable_splitter=enable_splitter,
        )
        return [item.sequence for item in items]

    def post_process_reply_message_sequences(
        self,
        reply_text: str,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[MessageSequence]:
        """将纯文本回复处理为可发送组件序列。"""

        return [
            item.sequence
            for item in self.post_process_reply_message_items(
                reply_text,
                skip_post_process=skip_post_process,
                enable_splitter=enable_splitter,
            )
        ]

    def _resolve_at_attachment(self, raw_target: Any) -> AtComponent:
        """把 attach_at 参数解析为对目标消息发送者的 at 组件。"""

        if isinstance(raw_target, dict):
            target_user_id = str(raw_target.get("user_id") or "").strip()
            target_message_id = str(raw_target.get("msg_id") or raw_target.get("message_id") or "").strip()
        else:
            target_user_id = ""
            target_message_id = str(raw_target or "").strip()

        if target_user_id:
            return AtComponent(target_user_id=target_user_id)

        target_message = self.runtime.find_source_message_by_id(target_message_id)
        if target_message is None:
            raise ValueError(f"无法解析 at 目标消息：msg_id={to_display_message_id(target_message_id)}")

        user_info = target_message.message_info.user_info
        return AtComponent(
            target_user_id=user_info.user_id,
            target_user_nickname=user_info.user_nickname,
            target_user_cardname=user_info.user_cardname,
        )

    async def _resolve_image_attachment(self, raw_attachment: Any) -> ImageComponent:
        """把 attach_pic 参数按消息或工具媒体索引解析为图片组件。"""

        if isinstance(raw_attachment, dict):
            target_message_id = str(
                raw_attachment.get("media_index")
                or raw_attachment.get("msg_id")
                or raw_attachment.get("message_id")
                or raw_attachment.get("source")
                or ""
            ).strip()
            raw_index = raw_attachment.get("index", raw_attachment.get("image_index", 0))
        else:
            target_message_id = str(raw_attachment or "").strip()
            raw_index = 0

        try:
            image_index = int(raw_index or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"图片序号无效：index={raw_index}") from exc

        return await resolve_context_image(self.runtime, target_message_id, image_index)

    @staticmethod
    def _normalize_attachment_list(raw_value: Any, argument_name: str) -> List[Any]:
        """将可重复附件参数规范化为列表。"""

        if raw_value is None or raw_value == "":
            return []
        if isinstance(raw_value, list):
            return raw_value
        if isinstance(raw_value, (str, dict)):
            return [raw_value]
        raise ValueError(f"{argument_name} 参数类型无效，应为字符串、对象或列表。")

    async def post_process_reply_message_items_async(
        self,
        reply_text: str,
        attachments: Optional[Dict[str, Any]] = None,
        *,
        skip_post_process: bool = False,
        enable_splitter: bool = True,
    ) -> List[PostProcessedReplyMessage]:
        """异步处理 replyer 正文和附件，并保留每条消息的发送提示。"""

        if skip_post_process:
            segments = [ProcessedResponseSegment(reply_text.strip())]
        else:
            segments = await process_llm_response_segments_async(
                reply_text,
                enable_splitter=enable_splitter,
            )
        items = [
            PostProcessedReplyMessage(
                sequence=MessageSequence([TextComponent(segment.text.strip())]),
                quote_previous=segment.quote_previous,
            )
            for segment in segments
            if segment.text.strip()
        ]
        attachment_args = dict(attachments or {})

        if attachment_args.get("attach_at") and not global_config.chat.enable_reply_at:
            raise ValueError("回复时 @ 用户已关闭，不能使用 attach_at。")

        at_components = [
            self._resolve_at_attachment(raw_target)
            for raw_target in self._normalize_attachment_list(attachment_args.get("attach_at"), "attach_at")
        ]
        image_components = [
            await self._resolve_image_attachment(raw_attachment)
            for raw_attachment in self._normalize_attachment_list(attachment_args.get("attach_pic"), "attach_pic")
        ]

        if not at_components and not image_components:
            return items

        if not items:
            raise ValueError("回复附件需要搭配非空的文字回复。")

        at_prefix_components = []
        for at_component in at_components:
            at_prefix_components.extend([at_component, TextComponent(" ")])

        items[0].sequence.components = at_prefix_components + items[0].sequence.components
        for image_component in image_components:
            items.append(PostProcessedReplyMessage(sequence=MessageSequence([image_component])))
        return items

    def get_runtime_manager(self) -> Any:
        """获取插件运行时管理器。"""

        return get_plugin_runtime_manager()
