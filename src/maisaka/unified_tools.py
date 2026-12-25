"""Tool session used by the unified Retro Replyer."""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Sequence, TYPE_CHECKING

from src.core.tooling import (
    ToolAvailabilityContext,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolInvocation,
    ToolSpec,
)
from src.llm_models.payload_content.context_item import (
    ContextItem,
    ContextItemMeta,
    FunctionCallItem,
    FunctionCallOutputItem,
)
from src.llm_models.payload_content.tool_option import ToolCall

if TYPE_CHECKING:
    from src.maisaka.builtin_tool.context import BuiltinToolRuntimeContext


SKIP_REPLY_TOOL_NAME = "skip_reply"
UNIFIED_VISIBLE_TOOL_NAMES = frozenset(
    {
        "web_search",
        "web_fetch",
        "reverse_image_search",
        "query_chat_history",
        "query_memory",
        "query_person_profile",
        "manage_memory",
        "view_forward_message",
        "tool_search",
    }
)
UNIFIED_EXCLUDED_TOOL_NAMES = frozenset({"reply", "wait", "stop", "show_emoji_list", "send_emoji"})

_TUNED_DESCRIPTIONS = {
    SKIP_REPLY_TOOL_NAME: "放弃本次发言并保持沉默。仅用于：群友在互相聊天/明显接另一位群友的话头、刷屏复读队形、或实在没顺嘴可接的话。要发言时不要调用，直接输出文本。",
    "web_search": "联网搜客观事实：新AI模型/版本号、游戏版本平衡/角色强度、新闻或陌生热梗。同一主题只搜1次，拿到结果或查无此物后立刻作答，勿换词重搜。",
    "web_fetch": "抓取并阅读聊天记录中出现的指定网页 URL 正文内容。",
    "reverse_image_search": "以图搜梗：仅对上下文中认不出出处的新梗图/陌生角色图调用，普通日常截图/照片勿调用。",
    "query_chat_history": "查本群更早的原始聊天原文（如某人上次发过的链接/原话、某天聊过什么）。只查原始记录，不查长期记忆。",
    "query_memory": "查本群长期记忆库：群友交代记住的约定/计划/偏好、群梗与黑话词条。不用于翻原始聊天记录。",
    "query_person_profile": "查某位群友的个人档案（背景、外号/曾用名、常玩梗素材）。",
    "manage_memory": "修正/遗忘错误记忆或记录新群梗。仅用于群友认真纠错/要求遗忘/明确让记住新梗；开玩笑起哄不要调用。改删前需先查 memory_id。",
    "view_forward_message": "展开查看合并转发消息的完整内容。",
    "tool_search": "按关键词发现未展开的低频扩展工具（如文件读写、查QQ号、子代理等），平时勿调用。",
}


@dataclass(slots=True)
class UnifiedToolBatchResult:
    abstained: bool = False
    output_items: list[FunctionCallOutputItem] = field(default_factory=list)
    monitor_records: list[dict[str, Any]] = field(default_factory=list)


class UnifiedToolSession:
    """Expose compact tools and execute one unified replyer's tool round."""

    def __init__(
        self,
        tool_ctx: "BuiltinToolRuntimeContext",
        availability_context: ToolAvailabilityContext,
    ) -> None:
        self.tool_ctx = tool_ctx
        self.availability_context = availability_context
        self._deferred_specs: list[ToolSpec] = []
        self._discovered_tool_names: set[str] = set()

    async def get_tool_definitions(self) -> list[dict[str, Any]]:
        registry = self.tool_ctx.runtime._tool_registry
        specs = await registry.list_tools(self.availability_context) if registry is not None else []
        visible_specs: list[ToolSpec] = [self._skip_reply_spec()]
        deferred_specs: list[ToolSpec] = []
        for original_spec in specs:
            if original_spec.name in UNIFIED_EXCLUDED_TOOL_NAMES or original_spec.name == SKIP_REPLY_TOOL_NAME:
                continue
            if not original_spec.enabled:
                continue
            spec = deepcopy(original_spec)
            if spec.name in UNIFIED_VISIBLE_TOOL_NAMES or spec.name in self._discovered_tool_names:
                spec.description = _TUNED_DESCRIPTIONS.get(spec.name, spec.description)
                visible_specs.append(spec)
            else:
                deferred_specs.append(spec)
        self._deferred_specs = deferred_specs
        self.tool_ctx.runtime.update_deferred_tool_specs(deferred_specs)
        return [spec.to_llm_definition() for spec in visible_specs]

    async def execute_tool_calls(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        output_items: Sequence[ContextItem] = (),
    ) -> UnifiedToolBatchResult:
        calls = list(tool_calls)
        for tool_call in calls:
            if tool_call.func_name == SKIP_REPLY_TOOL_NAME:
                return UnifiedToolBatchResult(
                    abstained=True,
                    monitor_records=[
                        {
                            "tool_call_id": tool_call.call_id,
                            "tool_name": SKIP_REPLY_TOOL_NAME,
                            "tool_args": {},
                            "success": True,
                            "summary": "放弃本次发言并保持沉默。",
                            "detail": {"abstained": True},
                            "duration_ms": 0.0,
                        }
                    ],
                )

        execution_context = self._build_execution_context()
        results = await asyncio.gather(
            *(self._execute_one(tool_call, execution_context) for tool_call in calls)
        )
        turn_id_by_call_id = {
            item.tool_call.call_id: item.meta.logical_turn_id
            for item in output_items
            if isinstance(item, FunctionCallItem) and item.meta.logical_turn_id
        }
        fallback_turn_id = (
            str(getattr(self.tool_ctx.engine, "active_logical_turn_id", "") or "").strip()
            or self.availability_context.stream_id
            or self.availability_context.session_id
        )
        tool_output_items: list[FunctionCallOutputItem] = []
        monitor_records: list[dict[str, Any]] = []
        for tool_call, result, duration_ms in results:
            if tool_call.func_name == "tool_search" and result.success:
                structured = result.structured_content
                if isinstance(structured, dict):
                    matched = structured.get("matched_tool_names")
                    if isinstance(matched, (list, tuple, set)):
                        self._discovered_tool_names.update(str(name) for name in matched if str(name).strip())
            logical_turn_id = turn_id_by_call_id.get(tool_call.call_id) or fallback_turn_id
            tool_output_items.append(
                FunctionCallOutputItem(
                    meta=ContextItemMeta.create(logical_turn_id=logical_turn_id),
                    call_id=tool_call.call_id,
                    output=result.get_history_content(),
                    tool_name=tool_call.func_name,
                    success=result.success,
                )
            )
            monitor_records.append(self._build_monitor_record(tool_call, result, duration_ms))
        return UnifiedToolBatchResult(output_items=tool_output_items, monitor_records=monitor_records)

    async def _execute_one(
        self,
        tool_call: ToolCall,
        execution_context: ToolExecutionContext,
    ) -> tuple[ToolCall, ToolExecutionResult, float]:
        started_at = time.perf_counter()
        invocation = ToolInvocation(
            tool_name=tool_call.func_name,
            arguments=dict(tool_call.args or {}),
            call_id=tool_call.call_id,
            session_id=self.availability_context.session_id,
            stream_id=self.availability_context.stream_id,
            reasoning="",
        )
        registry = self.tool_ctx.runtime._tool_registry
        if registry is None:
            result = ToolExecutionResult(
                tool_name=tool_call.func_name,
                success=False,
                error_message="统一工具注册表尚未初始化。",
            )
        else:
            result = await registry.invoke(invocation, execution_context)
        duration_ms = (time.perf_counter() - started_at) * 1000
        return tool_call, result, duration_ms

    def _build_execution_context(self) -> ToolExecutionContext:
        build_context = getattr(self.tool_ctx.engine, "_build_tool_execution_context", None)
        if callable(build_context):
            return build_context(str(getattr(self.tool_ctx.engine, "last_reasoning_content", "") or ""))
        return ToolExecutionContext(
            session_id=self.availability_context.session_id,
            stream_id=self.availability_context.stream_id,
            reasoning=str(getattr(self.tool_ctx.engine, "last_reasoning_content", "") or ""),
            is_group_chat=self.availability_context.is_group_chat,
            group_id=self.availability_context.group_id,
            user_id=self.availability_context.user_id,
            platform=self.availability_context.platform,
        )

    @staticmethod
    def _skip_reply_spec() -> ToolSpec:
        return ToolSpec(
            name=SKIP_REPLY_TOOL_NAME,
            description=_TUNED_DESCRIPTIONS[SKIP_REPLY_TOOL_NAME],
            parameters_schema={"type": "object", "properties": {}, "required": []},
            provider_name="maisaka_unified",
            provider_type="builtin",
        )

    @staticmethod
    def _build_monitor_record(
        tool_call: ToolCall,
        result: ToolExecutionResult,
        duration_ms: float,
    ) -> dict[str, Any]:
        detail = result.metadata.get("monitor_detail")
        return {
            "tool_call_id": tool_call.call_id,
            "tool_name": tool_call.func_name,
            "tool_args": dict(tool_call.args or {}),
            "success": result.success,
            "error_message": result.error_message,
            "stop_after_execution": result.stop_after_execution,
            "duration_ms": round(duration_ms, 2),
            "summary": result.get_history_content(),
            "detail": detail,
        }
