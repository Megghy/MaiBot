from types import SimpleNamespace

import pytest

from src.core.tooling import ToolAvailabilityContext, ToolExecutionResult, ToolSpec
from src.llm_models.payload_content.context_item import (
    ContextItemBuilder,
    ContextItemMeta,
    ContextToolCall,
    FunctionCallItem,
    FunctionCallOutputItem,
    RoleType,
)
from src.llm_models.payload_content.context_protocol import (
    ContextProtocolMode,
    validate_context_items,
)
from src.llm_models.payload_content.tool_option import ToolCall
from src.maisaka.unified_tools import (
    SKIP_REPLY_TOOL_NAME,
    UnifiedToolSession,
)


class FakeRegistry:
    def __init__(self, specs):
        self.specs = specs
        self.calls = []

    async def list_tools(self, _context):
        return self.specs

    async def invoke(self, invocation, _context):
        self.calls.append(invocation.tool_name)
        if invocation.tool_name == "tool_search":
            return ToolExecutionResult(
                tool_name="tool_search",
                success=True,
                content="found",
                structured_content={"matched_tool_names": ["rare_tool"]},
            )
        return ToolExecutionResult(tool_name=invocation.tool_name, success=True, content=invocation.tool_name)


def make_session(specs):
    registry = FakeRegistry(specs)
    runtime = SimpleNamespace(_tool_registry=registry, discovered_tool_names=set(), update_deferred_tool_specs=lambda _: None)
    engine = SimpleNamespace(last_reasoning_content="", active_logical_turn_id="turn")
    ctx = SimpleNamespace(runtime=runtime, engine=engine)
    return UnifiedToolSession(ctx, ToolAvailabilityContext(session_id="s", stream_id="s")), registry


@pytest.mark.asyncio
async def test_unified_tool_filtering_and_disabled_specs():
    session, _ = make_session(
        [
            ToolSpec(name="web_search", description="long"),
            ToolSpec(name="reply", description="excluded"),
            ToolSpec(name="rare_tool", description="deferred"),
            ToolSpec(name="disabled", description="off", enabled=False),
        ]
    )
    definitions = await session.get_tool_definitions()
    names = {item["name"] for item in definitions}
    assert names == {SKIP_REPLY_TOOL_NAME, "web_search"}
    assert next(item for item in definitions if item["name"] == "web_search")["description"].startswith("联网搜客观事实")


@pytest.mark.asyncio
async def test_unified_tool_skip_reply_abstains_without_execution():
    session, registry = make_session([])
    result = await session.execute_tool_calls([ToolCall("skip", SKIP_REPLY_TOOL_NAME, {})])
    assert result.abstained is True
    assert registry.calls == []


@pytest.mark.asyncio
async def test_unified_tool_calls_are_concurrent_and_preserve_logical_turn_id():
    session, registry = make_session([ToolSpec(name="web_search", description="x")])
    call_items = [
        FunctionCallItem(
            meta=ContextItemMeta.create(logical_turn_id="provider-turn-xyz"),
            tool_call=ContextToolCall.create(call_id="a", func_name="web_search", args={}),
        ),
        FunctionCallItem(
            meta=ContextItemMeta.create(logical_turn_id="provider-turn-xyz"),
            tool_call=ContextToolCall.create(call_id="b", func_name="web_search", args={}),
        ),
    ]
    result = await session.execute_tool_calls(
        [ToolCall("a", "web_search", {}), ToolCall("b", "web_search", {})],
        output_items=call_items,
    )
    assert registry.calls == ["web_search", "web_search"]
    assert all(isinstance(item, FunctionCallOutputItem) for item in result.output_items)
    assert [item.call_id for item in result.output_items] == ["a", "b"]
    assert all(item.meta.logical_turn_id == "provider-turn-xyz" for item in result.output_items)
    request_items = [
        ContextItemBuilder().set_role(RoleType.User).add_text_content("hi").build(),
        *call_items,
        *result.output_items,
    ]
    validate_context_items(request_items, mode=ContextProtocolMode.REQUEST_CONTEXT)

    from src.llm_models.model_client.gemini_client import _convert_messages

    gemini_contents, _ = _convert_messages(request_items)
    assert [content.role for content in gemini_contents] == ["user", "model", "user"]
    assert len(gemini_contents[1].parts) == 2
    assert len(gemini_contents[2].parts) == 2
    assert all(part.function_response is not None for part in gemini_contents[2].parts)


@pytest.mark.asyncio
async def test_tool_search_expands_only_this_session():
    specs = [ToolSpec(name="tool_search", description="search"), ToolSpec(name="rare_tool", description="rare")]
    first, _ = make_session(specs)
    await first.get_tool_definitions()
    await first.execute_tool_calls([ToolCall("s", "tool_search", {})])
    expanded = {item["name"] for item in await first.get_tool_definitions()}
    assert "rare_tool" in expanded
    second, _ = make_session(specs)
    assert "rare_tool" not in {item["name"] for item in await second.get_tool_definitions()}
