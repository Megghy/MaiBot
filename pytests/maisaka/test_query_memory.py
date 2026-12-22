from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.maisaka.builtin_tool import query_memory


def test_query_memory_tool_declares_chat_memory_filters() -> None:
    spec = query_memory.get_tool_spec()
    assert spec.name == "query_memory"
    assert "target_type" in spec.parameters_schema["properties"]
    assert "respect_filter" not in spec.parameters_schema["properties"]


@pytest.mark.asyncio
async def test_query_memory_uses_chat_memory_and_preserves_target_reference(monkeypatch) -> None:
    search = AsyncMock(
        return_value={
            "mode": "hybrid",
            "hits": [
                {
                    "id": 42,
                    "target_type": "group_lore",
                    "title": "旧梗",
                    "content": "群里聊过的旧梗",
                    "status": "active",
                    "kind": "slang",
                    "aliases_json": '["旧称", "另一种称呼"]',
                }
            ],
        }
    )
    monkeypatch.setattr(query_memory.chat_memory_service, "search_memories", search)

    runtime = SimpleNamespace(session_id="session", log_prefix="[test]")
    tool_context = SimpleNamespace(
        runtime=runtime,
        build_failure_result=lambda name, error: {"success": False, "error": error},
        build_success_result=lambda name, content, **kwargs: {
            "success": True,
            "name": name,
            "content": content,
            **kwargs,
        },
    )
    invocation = SimpleNamespace(
        tool_name="query_memory",
        arguments={"query": "旧梗", "mode": "hybrid", "target_type": "group_lore"},
    )

    result = await query_memory.handle_tool(tool_context, invocation)

    assert result["success"] is True
    assert "[群共梗 | group_lore#42]" in result["content"]
    assert "旧梗（亦称：旧称 / 另一种称呼）" in result["content"]
    assert result["structured_content"]["backend"] == "chat_memory"
    assert result["structured_content"]["hits"][0]["aliases"] == ["旧称", "另一种称呼"]
    assert result["structured_content"]["hits"][0]["kind"] == "slang"
    assert "旧梗（亦称：旧称 / 另一种称呼）" in result["metadata"]["replyer_memory_reference"]
    search.assert_awaited_once_with(
        "session",
        query="旧梗",
        target_type="group_lore",
        person_name="",
        start_iso=None,
        end_iso=None,
        limit=6,
    )
