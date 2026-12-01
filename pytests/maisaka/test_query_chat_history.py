from datetime import datetime
from types import SimpleNamespace

import pytest

from src.maisaka.builtin_tool import BUILTIN_TOOL_ENTRIES, query_chat_history


def _msg(msg_id: str, ts: float, nickname: str, text: str, *, user_id: str = "u-1"):
    return SimpleNamespace(
        message_id=msg_id,
        platform="qq",
        timestamp=datetime.fromtimestamp(ts),
        processed_plain_text=text,
        message_info=SimpleNamespace(
            user_info=SimpleNamespace(user_id=user_id, user_nickname=nickname, user_cardname=nickname)
        ),
    )


def test_query_chat_history_is_registered_as_visible_action_tool() -> None:
    names = {entry.name: entry for entry in BUILTIN_TOOL_ENTRIES}
    assert "query_chat_history" in names
    assert names["query_chat_history"].stage == "action"
    assert names["query_chat_history"].visibility == "visible"


@pytest.mark.asyncio
async def test_query_chat_history_fetches_and_filters_earlier_messages(monkeypatch) -> None:
    history_rows = [
        _msg("m-101", 1764201000.0, "蛋白", "之前那家羽毛球馆周六关门了"),
        _msg("m-102", 1764201100.0, "奶龙", "哈哈哈哈草"),
        _msg("m-103", 1764201200.0, "蛋白", "所以我们改到奥体中心羽毛球馆了"),
    ]
    captured_kwargs: list[dict] = []

    def fake_find_messages(**kwargs):
        captured_kwargs.append(kwargs)
        if kwargs.get("message_id") == "m-104":
            return [_msg("m-104", 1764201300.0, "夜星", "现在去哪打")]
        return history_rows

    monkeypatch.setattr(query_chat_history, "find_messages", fake_find_messages)
    monkeypatch.setattr(query_chat_history, "is_bot_self", lambda platform, uid: False)

    runtime = SimpleNamespace(session_id="sess-1", log_prefix="[test]", _chat_history=[])
    tool_ctx = SimpleNamespace(
        runtime=runtime,
        build_failure_result=lambda name, err: {"error": err},
    )
    invocation = SimpleNamespace(
        tool_name="query_chat_history",
        arguments={"limit": 10, "before_msg_id": "m-104", "keyword": "羽毛球"},
    )
    res = await query_chat_history.handle_tool(tool_ctx, invocation)
    assert res.success is True
    assert res.structured_content["count"] == 2
    assert "奥体中心羽毛球馆" in res.content
    assert "哈哈哈哈草" not in res.content
    assert captured_kwargs[-1]["before_time"] == 1764201300.0
