from dataclasses import replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Tuple

import asyncio
import re
import time

from src.chat.message_receive.chat_manager import BotChatSession
from src.chat.message_receive.message import SessionMessage
from src.common.data_models.llm_service_data_models import LLMGenerationOptions, LLMResponseResult
from src.common.data_models.reply_generation_data_models import (
    GenerationMetrics,
    LLMCompletionResult,
    ReplyGenerationResult,
    build_reply_monitor_detail,
)
from src.common.logger import get_logger
from src.config.config import global_config
from src.config.model_configs import ModelInfo
from src.core.types import ActionInfo
from src.llm_models.payload_content.context_item import (
    AssistantMessageItem,
    CONTEXT_ITEM_SCHEMA_VERSION,
    ContextItem,
    ContextItemBuilder,
    ReasoningItem,
    RoleType,
    get_response_text,
    replace_output_projection,
)
from src.llm_models.payload_content.context_protocol import ContextProtocolMode
from src.llm_models.payload_content.context_snapshot import (
    serialize_context_items_snapshot,
)
from src.maisaka.context.messages import (
    LLMContextMessage,
    SessionBackedMessage,
)
from src.maisaka.display.prompt_cli_renderer import PromptCLIVisualizer
from src.maisaka.visual.deferred_images import defer_context_image_encoding
from src.maisaka.visual.mode_utils import resolve_enable_visual_planner
from src.plugin_runtime.hook_payloads import deserialize_prompt_items, serialize_prompt_items

if TYPE_CHECKING:
    from src.maisaka.unified_tools import UnifiedToolSession

from .retro_prompt import RetroReplyPromptMixin

logger = get_logger("replyer")

REPLYER_MAX_HOOK_RETRIES = 3
DUPLICATE_TARGET_REPLY_REMINDER_ARG = "_duplicate_target_reply_reminder"
MAX_UNIFIED_TOOL_ROUNDS = 3


class BaseMaisakaReplyGenerator(RetroReplyPromptMixin):
    """Maisaka replyer 的共享实现。"""

    def __init__(
        self,
        *,
        chat_stream: Optional[BotChatSession] = None,
        request_type: str = "maisaka.replyer",
        llm_client_cls: Any,
        load_prompt_func: Callable[..., str],
    ) -> None:
        self.chat_stream = chat_stream
        self.request_type = request_type
        self._llm_client_cls = llm_client_cls
        self._load_prompt = load_prompt_func
        self.express_model = llm_client_cls(
            task_name="replyer",
            request_type=request_type,
            session_id=getattr(chat_stream, "session_id", "") if chat_stream is not None else "",
        )

    def _build_personality_prompt(self) -> str:
        """构建 replyer 使用的人设提示。"""
        try:
            bot_name = global_config.bot.nickname
            alias_names = global_config.bot.alias_names
            bot_aliases = f"，也有人叫你{','.join(alias_names)}" if alias_names else ""

            prompt_personality = global_config.personality.personality.strip()
            if not prompt_personality:
                prompt_personality = "是人类。"

            return f"你的名字是{bot_name}{bot_aliases}。\n{prompt_personality}"
        except Exception as exc:
            logger.warning(f"构建 Maisaka 人设提示词失败: {exc}")
            return "你的名字是麦麦。\n是人类。"

    @staticmethod
    def _select_reply_style() -> str:
        """返回 replyer 使用的基础表达风格。"""
        return global_config.personality.reply_style

    @staticmethod
    def _normalize_content(content: str, limit: int = 500) -> str:
        normalized = " ".join((content or "").split())
        if len(normalized) > limit:
            return normalized[:limit] + "..."
        return normalized

    @staticmethod
    def _build_reply_reference_message(reply_reason: str, reply_reference: str) -> str:
        """有 reply reference 时只使用参考，否则使用 Planner 正文。"""

        normalized_reference = reply_reference.strip()
        if normalized_reference:
            return normalized_reference
        return reply_reason.strip()

    @staticmethod
    def _detect_leaked_thought_reason(response_text: str) -> str:
        """检测回复正文中是否意外泄漏了模型内部思考草稿或推理标记。"""
        stripped = (response_text or "").strip()
        if not stripped:
            return ""
        if re.match(r"^(?:h?thought|<thought>|<think>|thinking\s+process\s*:)\b", stripped, re.IGNORECASE):
            return "上一次回复正文以内部思考标记开头并泄漏了推理草稿，请只输出最终要发送的一句话，禁止输出任何思考过程或 thought 标记。"
        if re.search(r"</?(?:thought|think)>", stripped, re.IGNORECASE):
            return "上一次回复正文包含了思考标签，请只输出最终发送内容，不要包含 <thought> 或 <think> 标签。"
        if ("\n检查字数和要求：" in stripped or "\n就发这个！" in stripped) and len(stripped) > 80:
            return "上一次回复正文泄漏了多段自我检查草稿，请直接输出最终那一句回复。"
        return ""

    @defer_context_image_encoding(lambda items: items)
    def _build_request_messages(
        self,
        chat_history: List[LLMContextMessage],
        reply_message: Optional[SessionMessage],
        reply_reason: str,
        reply_requirements: str = "",
        stream_id: Optional[str] = None,
        enable_visual_message: bool = False,
        reply_tool_args: Optional[Dict[str, Any]] = None,
        think_level: int = 1,
    ) -> List[ContextItem]:
        return self._build_retro_request_messages(
            chat_history=chat_history,
            reply_message=reply_message,
            reply_reason=reply_reason,
            reply_requirements=reply_requirements,
            stream_id=stream_id,
            think_level=think_level,
            reply_tool_args=reply_tool_args,
            enable_visual_message=enable_visual_message,
        )

    async def _invoke_before_model_request_hook(
        self,
        *,
        request_messages: List[ContextItem],
        session_id: str,
        active_task_name: str,
        active_model_name: Optional[str],
        model_info: Optional[ModelInfo],
        attempt: int,
        retry_count: int,
        reply_message: Optional[SessionMessage],
        reply_reason: str,
        reply_tool_args: Dict[str, Any],
    ) -> List[ContextItem]:
        """触发 replyer 模型请求前 Hook，允许插件按 Item 改写请求。"""

        try:
            hook_result = await self._get_runtime_manager().invoke_hook(
                "maisaka.replyer.before_model_request",
                items=serialize_prompt_items(request_messages),
                item_schema_version=CONTEXT_ITEM_SCHEMA_VERSION,
                session_id=session_id,
                request_type=self.request_type,
                task_name=active_task_name,
                requested_model_name=active_model_name or "",
                selected_model_name=str(getattr(model_info, "name", "") or ""),
                selected_model_visual=bool(getattr(model_info, "visual", False)),
                attempt=attempt,
                retry_count=retry_count,
                max_retries=REPLYER_MAX_HOOK_RETRIES,
                reply_message_id=str(reply_message.message_id if reply_message is not None else ""),
                reply_reason=reply_reason or "",
                reply_tool_args=dict(reply_tool_args),
            )
        except Exception as exc:
            logger.warning(f"Maisaka 回复器 before_model_request Hook 调用失败，将继续使用当前请求消息: {exc}")
            return request_messages

        raw_items = hook_result.kwargs.get("items")
        if not isinstance(raw_items, list):
            return request_messages

        try:
            return deserialize_prompt_items(
                raw_items,
                item_schema_version=hook_result.kwargs.get("item_schema_version"),
                mode=ContextProtocolMode.REQUEST_CONTEXT,
                original_items=request_messages,
            )
        except Exception as exc:
            logger.warning(f"Hook maisaka.replyer.before_model_request 返回的 items 无法反序列化，已忽略: {exc}")
            return request_messages

    def _resolve_enable_visual_message(self, model_info: Optional[ModelInfo] = None) -> bool:
        """根据本次实际选中的回复模型，自动决定是否发送图片。"""
        return bool(model_info.visual) if model_info is not None else False

    def _resolve_session_id(self, stream_id: Optional[str]) -> str:
        if stream_id:
            return stream_id
        if self.chat_stream is not None:
            return self.chat_stream.session_id
        return ""

    @staticmethod
    def _coerce_hook_bool(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        normalized_value = str(value).strip().lower()
        if normalized_value in {"1", "true", "yes", "on", "retry"}:
            return True
        if normalized_value in {"0", "false", "no", "off", "continue"}:
            return False
        return default

    @staticmethod
    def _normalize_reply_tool_args(raw_value: Any) -> Dict[str, Any]:
        """规范化 reply 工具透传给 replyer 的额外参数。"""

        return dict(raw_value) if isinstance(raw_value, dict) else {}

    @staticmethod
    def _build_reply_requirements(extra_prompt: str, retry_constraints: List[str]) -> str:
        """构建 replyer 本轮额外回复要求。"""

        blocks: List[str] = []
        normalized_extra_prompt = extra_prompt.strip()
        if normalized_extra_prompt:
            blocks.append(f"【额外回复要求】\n{normalized_extra_prompt}")
        if retry_constraints:
            retry_lines = ["【重生成约束】"]
            retry_lines.extend(retry_constraints[-REPLYER_MAX_HOOK_RETRIES:])
            blocks.append("\n".join(retry_lines))
        return "\n\n".join(blocks)

    @staticmethod
    def _build_retry_constraint_sentence(retry_reason: str, rejected_response: str) -> str:
        normalized_reason = " ".join((retry_reason or "").split()).rstrip("。！？!?；;，,")
        if not normalized_reason:
            return ""

        normalized_response = " ".join((rejected_response or "").split()).replace('"', '\\"')
        return f'由于{normalized_reason}，之前生成的回复"{normalized_response}"不符合要求，你需要重新生成回复。'

    @staticmethod
    def _is_reasoning_only_response(generation_result: LLMResponseResult) -> bool:
        """判断模型是否仅返回了可续接的推理内容。"""

        has_reasoning = any(isinstance(item, ReasoningItem) for item in generation_result.output_items)
        has_visible_message = any(
            isinstance(item, AssistantMessageItem) and get_response_text((item,)).strip()
            for item in generation_result.output_items
        )
        response_completed = (
            generation_result.generation_trace is not None
            and generation_result.generation_trace.status == "completed"
        )
        return has_reasoning and not has_visible_message and response_completed

    @staticmethod
    def _build_response_continuation_items(generation_result: LLMResponseResult) -> List[ContextItem]:
        """提取第一次 Responses 响应的全部输出 Items，保持原始顺序和 replay。"""

        if not any(isinstance(item, ReasoningItem) for item in generation_result.output_items):
            raise ValueError("无法构造 Replyer 推理续写上下文")
        return list(generation_result.output_items)

    @staticmethod
    def _serialize_generation_attempts(generation_result: LLMResponseResult) -> List[Dict[str, Any]]:
        """将完整 Provider 调用链转换为可进入监控详情的普通字典。"""

        from src.llm_models.request_snapshot import serialize_generation_attempt

        return [serialize_generation_attempt(attempt) for attempt in generation_result.generation_attempts]

    async def _continue_reasoning_only_response(
        self,
        *,
        active_model: Any,
        request_messages: List[ContextItem],
        generation_result: LLMResponseResult,
        generation_options: LLMGenerationOptions,
    ) -> Tuple[LLMResponseResult, List[ContextItem]]:
        """将 reasoning-only 响应接回当前上下文，并使用同一模型续写一次。"""

        continuation_items = [
            *request_messages,
            *self._build_response_continuation_items(generation_result),
        ]

        async def continuation_context_factory(
            _client: object,
            _model_info: Optional[ModelInfo] = None,
        ) -> List[ContextItem]:
            return continuation_items

        continued_result = await active_model.generate_response_with_context(
            context_factory=continuation_context_factory,
            options=generation_options,
        )
        continued_result.generation_attempts = (
            *(
                replace(attempt, workflow_purpose="replyer.reasoning_initial")
                for attempt in generation_result.generation_attempts
            ),
            *(
                replace(attempt, workflow_purpose="replyer.reasoning_continuation")
                for attempt in continued_result.generation_attempts
            ),
        )
        return continued_result, continuation_items

    @staticmethod
    def _get_runtime_manager() -> Any:
        from src.plugin_runtime.integration import get_plugin_runtime_manager

        return get_plugin_runtime_manager()

    @staticmethod
    def _is_replyer_filtered_history_message(message: LLMContextMessage) -> bool:
        """判断 replyer 侧需要过滤掉的非真实聊天上下文。"""

        # user 角色不代表真实聊天：子代理结论、插件主动任务和焦点通知也使用该角色。
        # 只接收真实收发的 IM 消息（含复杂消息子类），避免新增内部消息类型时再次漏入。
        # 平台通知同样带有原始 IM 消息，必须根据原消息的通知标记统一排除。
        return not isinstance(message, SessionBackedMessage) or message.original_message.is_notify

    @classmethod
    def _should_keep_replyer_history_message(cls, message: LLMContextMessage) -> bool:
        """replyer 只接收真实聊天上下文，排除内部通知、模型输出、参考、工具结果和聊天回想。"""

        return not cls._is_replyer_filtered_history_message(message)

    def _persist_reply_preview(
        self, result: ReplyGenerationResult, *, stream_id: Optional[str], reply_reason: str
    ) -> None:
        """在持久化边界统一收集图片，返回给监控的数据不携带大块图片编码。"""
        if not global_config.debug.save_maisaka_reasoning:
            return
        if result.request_messages or result.output_items:
            # 同一次保存收集请求和输出图片，监控结果只保留已提交保存的图片引用。
            preview = PromptCLIVisualizer.build_prompt_preview_access(
                result.request_messages,
                category=self.request_type,
                chat_id=self._resolve_session_id(stream_id),
                request_kind=self.request_type,
                selection_reason=reply_reason,
                output_items=result.output_items,
                generation_attempts=result.generation_attempts,
                keep_base64=False,
            )
            result.request_messages = preview.payload["request_items"]
            result.output_items = preview.payload["output_items"]

    def _build_generation_options(self, model_name: Optional[str]) -> LLMGenerationOptions:
        """构建本次请求选项，供长文等专用 Replyer 明确指定生成模型。"""
        return LLMGenerationOptions(model_name=model_name)

    async def generate_reply_with_context(
        self,
        extra_info: str = "",
        reply_reason: str = "",
        available_actions: Optional[Dict[str, ActionInfo]] = None,
        chosen_actions: Optional[List[object]] = None,
        from_plugin: bool = True,
        stream_id: Optional[str] = None,
        reply_message: Optional[SessionMessage] = None,
        reply_time_point: Optional[float] = None,
        think_level: int = 1,
        unknown_words: Optional[List[str]] = None,
        log_reply: bool = True,
        chat_history: Optional[List[LLMContextMessage]] = None,
        reply_tool_args: Optional[Dict[str, Any]] = None,
        image_recognition_refresher: Optional[Callable[[List[LLMContextMessage]], Awaitable[int]]] = None,
        unified_tool_session: Optional["UnifiedToolSession"] = None,
    ) -> Tuple[bool, ReplyGenerationResult]:
        def finalize(success_value: bool) -> Tuple[bool, ReplyGenerationResult]:
            self._persist_reply_preview(result, stream_id=stream_id, reply_reason=reply_reason)
            result.monitor_detail = build_reply_monitor_detail(result)
            return success_value, result

        del available_actions
        del chosen_actions
        del extra_info
        del from_plugin
        del log_reply
        del reply_time_point
        del unknown_words

        result = ReplyGenerationResult()
        overall_started_at = time.perf_counter()
        if self.express_model is None:
            logger.error("回复模型未初始化")
            result.error_message = "回复模型尚未初始化"
            return finalize(False)

        active_reply_tool_args = self._normalize_reply_tool_args(reply_tool_args)
        plugin_reply_prompt = str(active_reply_tool_args.get("_plugin_reply_prompt", ""))
        if chat_history is None:
            result.error_message = "聊天历史为空"
            return finalize(False)

        # logger.info(
        #     f"Maisaka 回复器开始生成: 流={stream_id} 原因={reply_reason!r} "
        #     f"历史条数={len(chat_history)} 目标ID={reply_message.message_id if reply_message else None}"
        # )

        filtered_history = [message for message in chat_history if self._should_keep_replyer_history_message(message)]

        preview_chat_id = self._resolve_session_id(stream_id)
        retry_constraints: List[str] = []
        retry_reasons: List[str] = []
        retry_events: List[Dict[str, Any]] = []
        hook_rewrite_events: List[Dict[str, str]] = []
        retry_count = 0
        all_generation_attempts = []
        aggregate_prompt_tokens = 0
        aggregate_completion_tokens = 0
        aggregate_total_tokens = 0
        reasoning_continuation_count = 0
        reasoning_regeneration_requested = False
        retro_period_regeneration_requested = False
        default_task_name = str(getattr(self.express_model, "task_name", "") or "replyer").strip() or "replyer"
        unified_tool_records: List[Dict[str, Any]] = []

        while True:
            try:
                before_request_result = await self._get_runtime_manager().invoke_hook(
                    "maisaka.replyer.before_request",
                    session_id=preview_chat_id,
                    request_type=self.request_type,
                    task_name=default_task_name,
                    model_name="",
                    extra_prompt=plugin_reply_prompt,
                    attempt=retry_count + 1,
                    retry_count=retry_count,
                    max_retries=REPLYER_MAX_HOOK_RETRIES,
                    reply_message_id=str(reply_message.message_id if reply_message is not None else ""),
                    reply_reason=reply_reason or "",
                    reply_tool_args=dict(active_reply_tool_args),
                )
                before_request_kwargs = before_request_result.kwargs
                if isinstance(before_request_kwargs.get("reply_tool_args"), dict):
                    active_reply_tool_args = dict(before_request_kwargs["reply_tool_args"])
            except Exception as exc:
                logger.warning(f"Maisaka 回复器 before_request Hook 调用失败，将继续使用当前请求参数: {exc}")
                before_request_kwargs = {"extra_prompt": plugin_reply_prompt}

            active_task_name = str(before_request_kwargs.get("task_name") or default_task_name).strip()
            if not active_task_name:
                active_task_name = default_task_name
            active_model_name = str(before_request_kwargs.get("model_name") or "").strip() or None
            active_reply_requirements = self._build_reply_requirements(
                str(before_request_kwargs.get("extra_prompt") or ""),
                retry_constraints,
            )

            prompt_started_at = time.perf_counter()
            try:
                request_messages = self._build_request_messages(
                    chat_history=filtered_history,
                    reply_message=reply_message,
                    reply_reason=reply_reason or "",
                    reply_requirements=active_reply_requirements,
                    stream_id=stream_id,
                    reply_tool_args=active_reply_tool_args,
                    think_level=think_level,
                )
            except Exception as exc:
                import traceback

                logger.error(f"构建提示词失败: {exc}\n{traceback.format_exc()}")
                result.error_message = f"构建提示词失败: {exc}"
                result.metrics = GenerationMetrics(
                    overall_ms=round((time.perf_counter() - overall_started_at) * 1000, 2),
                )
                return finalize(False)

            prompt_ms = round((time.perf_counter() - prompt_started_at) * 1000, 2)
            prompt_preview = PromptCLIVisualizer.build_prompt_dump_text(request_messages)

            active_client_type = ""
            conversation_items: List[ContextItem] = []
            unified_tool_round = 0
            unified_tool_options = (
                await unified_tool_session.get_tool_definitions() if unified_tool_session is not None else None
            )
            base_request_messages: Optional[List[ContextItem]] = None

            async def context_factory(
                _client: object,
                model_info: Optional[ModelInfo] = None,
                reply_requirements_for_attempt: str = active_reply_requirements,
                active_task_name_for_attempt: str = active_task_name,
                active_model_name_for_attempt: Optional[str] = active_model_name,
                retry_count_for_attempt: int = retry_count,
                reply_tool_args_for_attempt: tuple[tuple[str, Any], ...] = tuple(active_reply_tool_args.items()),
            ) -> List[ContextItem]:
                nonlocal active_client_type, prompt_ms, prompt_preview, request_messages, base_request_messages
                if base_request_messages is not None:
                    full_request_messages = [*base_request_messages, *conversation_items]
                    request_messages = full_request_messages
                    prompt_preview = PromptCLIVisualizer.build_prompt_dump_text(full_request_messages)
                    return full_request_messages
                api_provider = getattr(_client, "api_provider", None)
                active_client_type = str(getattr(api_provider, "client_type", "") or "")
                prompt_started_at = time.perf_counter()
                enable_visual_message = self._resolve_enable_visual_message(model_info)
                # 视觉 planner 不等待识图；纯文本 replyer 在实际模型选定后补做相同的刷新和等待。
                if (
                    not enable_visual_message
                    and resolve_enable_visual_planner()
                    and image_recognition_refresher is not None
                ):
                    await image_recognition_refresher(chat_history)
                    filtered_history[:] = [
                        message for message in chat_history if self._should_keep_replyer_history_message(message)
                    ]
                # 视觉请求构建会解码、缩放和编码图片，在工作线程中执行，避免阻塞聊天事件循环。
                built_request_messages = await asyncio.to_thread(
                    self._build_request_messages,
                    chat_history=filtered_history,
                    reply_message=reply_message,
                    reply_reason=reply_reason or "",
                    reply_requirements=reply_requirements_for_attempt,
                    stream_id=stream_id,
                    enable_visual_message=enable_visual_message,
                    reply_tool_args=dict(reply_tool_args_for_attempt),
                    think_level=think_level,
                )
                request_messages = await self._invoke_before_model_request_hook(
                    request_messages=built_request_messages,
                    session_id=preview_chat_id,
                    active_task_name=active_task_name_for_attempt,
                    active_model_name=active_model_name_for_attempt,
                    model_info=model_info,
                    attempt=retry_count_for_attempt + 1,
                    retry_count=retry_count_for_attempt,
                    reply_message=reply_message,
                    reply_reason=reply_reason or "",
                    reply_tool_args=dict(reply_tool_args_for_attempt),
                )
                prompt_ms = round((time.perf_counter() - prompt_started_at) * 1000, 2)
                prompt_preview = PromptCLIVisualizer.build_prompt_dump_text(request_messages)
                base_request_messages = list(request_messages)
                return request_messages

            llm_started_at = time.perf_counter()
            try:
                active_model = self.express_model
                if active_task_name != default_task_name:
                    active_model = self._llm_client_cls(
                        task_name=active_task_name,
                        request_type=self.request_type,
                        session_id=preview_chat_id,
                    )
                generation_options = self._build_generation_options(active_model_name)
                if unified_tool_session is not None:
                    generation_options = replace(
                        generation_options,
                        tool_options=unified_tool_options,
                    )
                while True:
                    generation_result = await active_model.generate_response_with_context(
                        context_factory=context_factory,
                        options=generation_options,
                    )
                    aggregate_prompt_tokens += generation_result.prompt_tokens
                    aggregate_completion_tokens += generation_result.completion_tokens
                    aggregate_total_tokens += generation_result.total_tokens

                    if unified_tool_session is None or not generation_result.tool_calls:
                        break

                    has_skip_reply = any(call.func_name == "skip_reply" for call in generation_result.tool_calls)
                    if unified_tool_round >= MAX_UNIFIED_TOOL_ROUNDS - 1 and not has_skip_reply:
                        generation_result.tool_calls = []
                        break

                    round_attempts = tuple(
                        replace(attempt, workflow_attempt=retry_count + 1)
                        for attempt in generation_result.generation_attempts
                    )
                    all_generation_attempts.extend(round_attempts)
                    batch = await unified_tool_session.execute_tool_calls(
                        generation_result.tool_calls,
                        output_items=generation_result.output_items,
                    )
                    unified_tool_records.extend(batch.monitor_records)
                    if batch.abstained:
                        result.success = True
                        result.request_message_count = len(request_messages)
                        result.request_messages = serialize_context_items_snapshot(request_messages)
                        result.output_items = serialize_context_items_snapshot(
                            [*conversation_items, *generation_result.output_items]
                        )
                        generation_result.generation_attempts = tuple(all_generation_attempts)
                        result.generation_attempts = self._serialize_generation_attempts(generation_result)
                        result.completion = LLMCompletionResult(
                            request_prompt=prompt_preview,
                            response_text="",
                            reasoning_text=generation_result.reasoning or "",
                            model_name=generation_result.model_name or "",
                            tool_calls=generation_result.tool_calls or [],
                            prompt_tokens=aggregate_prompt_tokens,
                            completion_tokens=aggregate_completion_tokens,
                            total_tokens=aggregate_total_tokens,
                        )
                        result.metrics = GenerationMetrics(
                            prompt_ms=prompt_ms,
                            llm_ms=round((time.perf_counter() - llm_started_at) * 1000, 2),
                            overall_ms=round((time.perf_counter() - overall_started_at) * 1000, 2),
                        )
                        result.metrics.extra["abstained_by_tool"] = True
                        result.metrics.extra["unified_tool_calls"] = unified_tool_records
                        result.metrics.extra["replyer_aggregate_prompt_tokens"] = aggregate_prompt_tokens
                        result.metrics.extra["replyer_aggregate_completion_tokens"] = aggregate_completion_tokens
                        result.metrics.extra["replyer_aggregate_total_tokens"] = aggregate_total_tokens
                        return finalize(True)

                    conversation_items.extend(generation_result.output_items)
                    conversation_items.extend(batch.output_items)
                    unified_tool_round += 1
                    if unified_tool_round >= MAX_UNIFIED_TOOL_ROUNDS - 1:
                        unified_tool_options = None
                        conversation_items.append(
                            ContextItemBuilder()
                            .set_role(RoleType.User)
                            .add_text_content("工具结果已返回，请根据上述信息直接输出最终群聊回复，不要再调用工具。")
                            .build()
                        )
                    else:
                        unified_tool_options = await unified_tool_session.get_tool_definitions()
                    generation_options = replace(generation_options, tool_options=unified_tool_options)

                if (
                    reasoning_continuation_count == 0
                    and active_client_type == "openai_responses"
                    and self._is_reasoning_only_response(generation_result)
                ):
                    reasoning_continuation_count = 1
                    continuation_reasoning = generation_result.reasoning.strip()
                    continuation_model_name = generation_result.model_name.strip() or active_model_name
                    logger.warning(
                        "Maisaka 回复器仅收到推理内容，将在本次上下文中续写一次: "
                        f"session={preview_chat_id} model={continuation_model_name or 'unknown'} "
                        f"reasoning={self._normalize_content(continuation_reasoning, limit=300)!r}"
                    )
                    generation_result, request_messages = await self._continue_reasoning_only_response(
                        active_model=active_model,
                        request_messages=request_messages,
                        generation_result=generation_result,
                        generation_options=replace(
                            generation_options,
                            model_name=generation_result.model_name.strip() or active_model_name,
                        ),
                    )
                    prompt_preview = PromptCLIVisualizer.build_prompt_dump_text(request_messages)
                    aggregate_prompt_tokens += generation_result.prompt_tokens
                    aggregate_completion_tokens += generation_result.completion_tokens
                    aggregate_total_tokens += generation_result.total_tokens
                    logger.info(
                        "Maisaka 回复器推理续写完成: "
                        f"session={preview_chat_id} response={self._normalize_content(generation_result.response, limit=300)!r}"
                    )
                generation_result.generation_attempts = tuple(
                    replace(attempt, workflow_attempt=retry_count + 1)
                    for attempt in generation_result.generation_attempts
                )
                all_generation_attempts.extend(generation_result.generation_attempts)

            except Exception as exc:
                logger.exception("Maisaka 回复器调用失败")
                result.error_message = str(exc)
                result.metrics = GenerationMetrics(
                    prompt_ms=prompt_ms,
                    llm_ms=round((time.perf_counter() - llm_started_at) * 1000, 2),
                    overall_ms=round((time.perf_counter() - overall_started_at) * 1000, 2),
                )
                return finalize(False)

            result.completion.request_prompt = prompt_preview
            result.request_message_count = len(request_messages)
            # 内存中的结果只做序列化；图片引用在最终记录保存时统一生成。
            result.request_messages = serialize_context_items_snapshot(request_messages)
            llm_ms = round((time.perf_counter() - llm_started_at) * 1000, 2)
            response_text = (generation_result.response or "").strip()
            hook_original_response = response_text
            serialized_output_items = serialize_prompt_items([*conversation_items, *generation_result.output_items])

            try:
                after_response_result = await self._get_runtime_manager().invoke_hook(
                    "maisaka.replyer.after_response",
                    response=response_text,
                    output_items=serialized_output_items,
                    item_schema_version=CONTEXT_ITEM_SCHEMA_VERSION,
                    session_id=preview_chat_id,
                    request_type=self.request_type,
                    task_name=active_task_name,
                    requested_model_name=active_model_name or "",
                    attempt=retry_count + 1,
                    retry_count=retry_count,
                    max_retries=REPLYER_MAX_HOOK_RETRIES,
                    reply_message_id=str(reply_message.message_id if reply_message is not None else ""),
                    reply_tool_args=dict(active_reply_tool_args),
                    prompt_tokens=generation_result.prompt_tokens,
                    completion_tokens=generation_result.completion_tokens,
                    total_tokens=generation_result.total_tokens,
                )
                after_response_kwargs = after_response_result.kwargs
            except Exception as exc:
                logger.warning(f"Maisaka 回复器 after_response Hook 调用失败，将继续使用当前回复: {exc}")
                after_response_kwargs = {}
            final_output_items = generation_result.output_items
            raw_output_items = after_response_kwargs.get("output_items")
            if isinstance(raw_output_items, list) and raw_output_items != serialized_output_items:
                try:
                    final_output_items = tuple(
                        deserialize_prompt_items(
                            raw_output_items,
                            item_schema_version=after_response_kwargs.get("item_schema_version"),
                            mode=ContextProtocolMode.MODEL_OUTPUT,
                            original_items=generation_result.output_items,
                        )
                    )
                    response_text = get_response_text(final_output_items).strip()
                except Exception as exc:
                    logger.warning(
                        f"Hook maisaka.replyer.after_response 返回的 output_items 无法反序列化，已忽略: {exc}"
                    )
            elif "response" in after_response_kwargs:
                hook_modified_response = str(after_response_kwargs.get("response") or "").strip()
                final_output_items = replace_output_projection(
                    generation_result.output_items,
                    content=hook_modified_response,
                    replace_content=hook_modified_response != response_text,
                )
                if hook_modified_response != response_text:
                    rewrite_event = {
                        "attempt": str(retry_count + 1),
                        "before": hook_original_response,
                        "after": hook_modified_response,
                    }
                    hook_rewrite_events.append(rewrite_event)
                    logger.warning(
                        "Maisaka 回复器回复被 Hook 改写: "
                        f"session={preview_chat_id} attempt={retry_count + 1} "
                        f"before={self._normalize_content(hook_original_response, limit=300)!r} "
                        f"after={self._normalize_content(hook_modified_response, limit=300)!r}"
                    )
                response_text = hook_modified_response
            generation_result.output_items = tuple(final_output_items)
            retry_requested = self._coerce_hook_bool(after_response_kwargs.get("retry"), default=False)
            matched_regex = str(after_response_kwargs.get("matched_regex") or "").strip()
            matched_regex_pattern = str(after_response_kwargs.get("matched_regex_pattern") or "").strip()
            matched_regex_description = str(after_response_kwargs.get("matched_regex_description") or "").strip()
            retry_reason = str(after_response_kwargs.get("retry_reason") or "").strip()
            # 防止模型将内部思考草稿或 thought 标记直接泄漏到回复正文
            leaked_thought_reason = self._detect_leaked_thought_reason(response_text)
            if leaked_thought_reason:
                retry_requested = True
                retry_reason = "；".join(filter(None, (retry_reason, leaked_thought_reason)))
            # 复古回复偶尔会脱离话题询问句号；每次生成流程仅为这两种句式重生成一次。
            if (
                not retro_period_regeneration_requested
                and any(phrase in response_text for phrase in ("发个句号", "一个句号"))
                and retry_count < REPLYER_MAX_HOOK_RETRIES
            ):
                retro_period_regeneration_requested = True
                retry_requested = True
                retry_reason = "；".join(filter(None, (
                    retry_reason,
                    "上一次回复出现了异常的句号问话，请根据实际聊天内容重新生成回复。",
                )))
            # Chat 不回放推理项；纯推理且 Hook 未补正文时，复用重生成流程尝试一次。
            if (
                active_client_type == "openai"
                and not reasoning_regeneration_requested
                and not response_text
                and generation_result.output_items
                and all(isinstance(item, ReasoningItem) for item in generation_result.output_items)
                and retry_count < REPLYER_MAX_HOOK_RETRIES
            ):
                reasoning_regeneration_requested = True
                retry_requested = True
                retry_reason = "；".join(filter(None, (
                    retry_reason,
                    "上一次只返回了思考内容，正文为空。请生成要发送的回复正文，不要只输出思考过程。",
                )))
            if retry_requested and retry_count < REPLYER_MAX_HOOK_RETRIES:
                reason_parts = []
                if matched_regex:
                    reason_parts.append(f"命中规则: {matched_regex}")
                if matched_regex_description:
                    reason_parts.append(f"规则说明: {matched_regex_description}")
                if retry_reason:
                    reason_parts.append(retry_reason)
                if response_text:
                    reason_parts.append(f"被拦截回复: {response_text!r}")
                retry_log_reason = "；".join(reason_parts) or "Hook 请求重生成"
                retry_events.append(
                    {
                        "attempt": retry_count + 1,
                        "matched_regex": matched_regex,
                        "matched_regex_pattern": matched_regex_pattern,
                        "matched_regex_description": matched_regex_description,
                        "retry_reason": retry_reason,
                        "rejected_response": response_text,
                    }
                )
                retry_reasons.append(retry_log_reason)
                retry_constraint = self._build_retry_constraint_sentence(retry_reason, response_text)
                if retry_constraint:
                    retry_constraints.append(retry_constraint)
                retry_count += 1
                logger.warning(
                    "Maisaka 回复器触发重生成: "
                    f"session={preview_chat_id} attempt={retry_count} "
                    f"retry={retry_count}/{REPLYER_MAX_HOOK_RETRIES} "
                    f"constraint={'有' if retry_reason else '无'} "
                    f"rule={matched_regex or 'unknown'} "
                    f"pattern={matched_regex_pattern or 'unknown'} "
                    f"reason={retry_log_reason} "
                    f"rejected={self._normalize_content(response_text, limit=300)!r}"
                )
                continue
            if retry_requested:
                logger.warning(
                    f"Maisaka 回复器已达到重生成上限，将使用最后一次回复: "
                    f"session={preview_chat_id} retry={retry_count}/{REPLYER_MAX_HOOK_RETRIES} "
                    f"rule={matched_regex or 'unknown'} "
                    f"pattern={matched_regex_pattern or 'unknown'} "
                    f"response={self._normalize_content(response_text, limit=300)!r}"
                )
            break

        if leaked_thought_reason := self._detect_leaked_thought_reason(response_text):
            logger.error(
                "Maisaka 回复器在重试后仍检测到思考内容泄漏，已拦截发送: "
                f"session={preview_chat_id} reason={leaked_thought_reason} "
                f"response={self._normalize_content(response_text, limit=300)!r}"
            )
            response_text = ""

        generation_result.generation_attempts = tuple(all_generation_attempts)
        result.success = bool(response_text)
        result.output_items = serialize_context_items_snapshot([*conversation_items, *generation_result.output_items])
        result.generation_attempts = self._serialize_generation_attempts(generation_result)
        result.completion = LLMCompletionResult(
            request_prompt=prompt_preview,
            response_text=response_text,
            reasoning_text=generation_result.reasoning or "",
            model_name=generation_result.model_name or "",
            tool_calls=generation_result.tool_calls or [],
            prompt_tokens=generation_result.prompt_tokens,
            completion_tokens=generation_result.completion_tokens,
            total_tokens=generation_result.total_tokens,
        )
        result.metrics = GenerationMetrics(
            prompt_ms=prompt_ms,
            llm_ms=llm_ms,
            overall_ms=round((time.perf_counter() - overall_started_at) * 1000, 2),
            stage_logs=[
                f"prompt: {prompt_ms} ms",
                f"llm: {llm_ms} ms",
                f"reasoning_continuation: {reasoning_continuation_count}",
            ],
        )
        prompt_cache_hit_tokens = getattr(generation_result, "prompt_cache_hit_tokens", 0) or 0
        prompt_cache_miss_tokens = getattr(generation_result, "prompt_cache_miss_tokens", 0) or 0
        if prompt_cache_miss_tokens == 0 and prompt_cache_hit_tokens > 0:
            prompt_cache_miss_tokens = max(generation_result.prompt_tokens - prompt_cache_hit_tokens, 0)
        prompt_cache_total_tokens = prompt_cache_hit_tokens + prompt_cache_miss_tokens
        prompt_cache_hit_rate = (
            prompt_cache_hit_tokens / prompt_cache_total_tokens * 100 if prompt_cache_total_tokens > 0 else 0
        )
        result.metrics.extra["prompt_cache_hit_tokens"] = prompt_cache_hit_tokens
        result.metrics.extra["prompt_cache_miss_tokens"] = prompt_cache_miss_tokens
        result.metrics.extra["prompt_cache_hit_rate"] = round(prompt_cache_hit_rate, 2)
        result.metrics.extra["replyer_retry_count"] = retry_count
        result.metrics.extra["replyer_reasoning_continuation_count"] = reasoning_continuation_count
        result.metrics.extra["replyer_attempt_count"] = retry_count + reasoning_continuation_count + 1
        result.metrics.extra["replyer_aggregate_prompt_tokens"] = aggregate_prompt_tokens
        result.metrics.extra["replyer_aggregate_completion_tokens"] = aggregate_completion_tokens
        result.metrics.extra["replyer_aggregate_total_tokens"] = aggregate_total_tokens
        if unified_tool_records:
            result.metrics.extra["unified_tool_calls"] = unified_tool_records
        if retry_reasons:
            result.metrics.extra["replyer_retry_reasons"] = list(retry_reasons)
        if retry_events:
            result.metrics.extra["replyer_retry_events"] = list(retry_events)
        if retry_constraints:
            result.metrics.extra["replyer_retry_constraints"] = list(retry_constraints)
        if hook_rewrite_events:
            result.metrics.extra["replyer_hook_rewrite_events"] = list(hook_rewrite_events)
        logger.info(
            f"Replyer缓存 输入={generation_result.prompt_tokens} "
            f"命中={prompt_cache_hit_tokens} 未命中={prompt_cache_miss_tokens} "
            f"命中率={prompt_cache_hit_rate:.2f}%"
        )

        if not result.success:
            result.error_message = "回复器返回了空内容"
            logger.warning("Maisaka 回复器返回了空内容")
            return finalize(False)

        logger.info(
            f"回复生成完成 耗时={result.metrics.overall_ms / 1000:.2f}s "
            f"重生成={retry_count} 续写={reasoning_continuation_count}"
        )
        if retry_count > 0:
            logger.info(
                "Maisaka 回复器重生成完成: "
                f"session={preview_chat_id} attempts={retry_count + 1} "
                f"retry_count={retry_count} final={self._normalize_content(response_text, limit=300)!r}"
            )
        result.text_fragments = [response_text]
        return finalize(True)
