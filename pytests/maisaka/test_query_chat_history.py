from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace

import msgpack
import pytest
from sqlmodel import Session, SQLModel, create_engine

from src.common import message_repository
from src.common.database.database_model import Messages
from src.maisaka.builtin_tool import BUILTIN_TOOL_ENTRIES, query_chat_history


@pytest.fixture
def sqlite_message_db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'messages.db'}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[Messages.__table__])

    @contextmanager
    def _get_db_session(auto_commit: bool = True):
        with Session(engine) as session:
            yield session
            if auto_commit:
                session.commit()

    monkeypatch.setattr(message_repository, "get_db_session", _get_db_session)
    monkeypatch.setattr(query_chat_history, "is_bot_self", lambda platform, uid: False)
    monkeypatch.setattr(
        query_chat_history,
        "chat_memory_service",
        SimpleNamespace(is_enabled=False),
    )

    def _insert(
        msg_id: str,
        ts: datetime,
        *,
        session_id: str = "sess-1",
        user_id: str = "u-1",
        nickname: str = "用户A",
        cardname: str | None = None,
        text: str = "hello",
        is_command: bool = False,
    ) -> None:
        with Session(engine) as session:
            session.add(
                Messages(
                    message_id=msg_id,
                    timestamp=ts,
                    platform="qq",
                    user_id=user_id,
                    user_nickname=nickname,
                    user_cardname=cardname if cardname is not None else nickname,
                    session_id=session_id,
                    is_command=is_command,
                    raw_content=msgpack.packb([]),
                    processed_plain_text=text,
                )
            )
            session.commit()

    return _insert


def _make_tool_ctx(session_id: str = "sess-1"):
    runtime = SimpleNamespace(session_id=session_id, log_prefix="[test]", _chat_history=[])
    return SimpleNamespace(
        runtime=runtime,
        build_failure_result=lambda name, err: SimpleNamespace(tool_name=name, success=False, content=err),
    )


def test_query_chat_history_is_registered_as_visible_action_tool() -> None:
    names = {entry.name: entry for entry in BUILTIN_TOOL_ENTRIES}
    assert "query_chat_history" in names
    assert names["query_chat_history"].stage == "action"
    assert names["query_chat_history"].visibility == "visible"

    props = query_chat_history.get_tool_spec().parameters_schema["properties"]
    for key in ("limit", "start_time", "end_time", "before_msg_id", "sender_name", "user_id", "keyword", "order"):
        assert key in props


@pytest.mark.asyncio
async def test_query_chat_history_date_range_and_order(sqlite_message_db) -> None:
    sqlite_message_db("m-1", datetime(2026, 12, 9, 23, 50, 0), text="12月9日夜聊")
    sqlite_message_db("m-2", datetime(2026, 12, 10, 9, 0, 0), text="12月10日早安")
    sqlite_message_db("m-3", datetime(2026, 12, 10, 14, 30, 0), text="12月10日下午聊模拟器")
    sqlite_message_db("m-4", datetime(2026, 12, 10, 22, 15, 0), text="12月10日晚上收尾")
    sqlite_message_db("m-5", datetime(2026, 12, 11, 8, 0, 0), text="12月11日新话题")

    ctx = _make_tool_ctx()

    # Date-only range includes entire day 2026-12-10
    res_day = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"start_time": "2026-12-10", "end_time": "2026-12-10"},
        ),
    )
    assert res_day.success is True
    assert res_day.structured_content["count"] == 3
    assert "12月10日早安" in res_day.content
    assert "12月10日晚上收尾" in res_day.content
    assert "12月9日夜聊" not in res_day.content
    assert "12月11日新话题" not in res_day.content

    # order="earliest" takes first 2 in range; "latest" takes last 2 in range
    res_early = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"start_time": "2026/12/10", "end_time": "2026/12/10", "limit": 2, "order": "earliest"},
        ),
    )
    assert res_early.structured_content["count"] == 2
    assert "12月10日早安" in res_early.content
    assert "12月10日下午聊模拟器" in res_early.content
    assert "12月10日晚上收尾" not in res_early.content

    res_late = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"start_time": "2026-12-10 10:00", "end_time": "2026-12-10 23:00", "limit": 1, "order": "latest"},
        ),
    )
    assert res_late.structured_content["count"] == 1
    assert "12月10日晚上收尾" in res_late.content


@pytest.mark.asyncio
async def test_query_chat_history_resolves_user_across_nickname_change_and_deep_history(sqlite_message_db) -> None:
    base = datetime(2026, 12, 1, 10, 0, 0)
    # User u-nailong spoke earlier under cardname "奶龙"
    sqlite_message_db(
        "m-old-nailong",
        base,
        user_id="u-nailong",
        nickname="OldNick",
        cardname="奶龙",
        text="火影止水加强了",
    )
    # Insert 450 unrelated messages from other users (beyond old 400-row cap)
    for idx in range(450):
        sqlite_message_db(
            f"m-noise-{idx}",
            base + timedelta(minutes=idx + 1),
            user_id="u-other",
            nickname="路人",
            text=f"日常水群消息 {idx}",
        )
    # Same user later changed nickname & cardname to "Maniac."
    sqlite_message_db(
        "m-new-nailong",
        base + timedelta(minutes=500),
        user_id="u-nailong",
        nickname="Maniac.",
        cardname="Maniac.",
        text="今天打了一局排位",
    )

    ctx = _make_tool_ctx()

    # Querying by latest name resolves canonical user_id and returns BOTH old & new messages
    res_by_name = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"sender_name": "Maniac.", "limit": 10},
        ),
    )
    assert res_by_name.success is True
    assert res_by_name.structured_content["count"] == 2
    assert res_by_name.structured_content["resolved_user_ids"] == ["u-nailong"]
    assert "火影止水加强了" in res_by_name.content
    assert "今天打了一局排位" in res_by_name.content

    # Direct user_id query also works
    res_by_uid = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"user_id": "u-nailong", "limit": 1},
        ),
    )
    assert res_by_uid.structured_content["count"] == 1
    assert "今天打了一局排位" in res_by_uid.content

    # Keyword SQL pushdown finds old message beyond 400 rows
    res_kw = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"keyword": "止水加强", "limit": 5},
        ),
    )
    assert res_kw.structured_content["count"] == 1
    assert "火影止水加强了" in res_kw.content


@pytest.mark.asyncio
async def test_query_chat_history_chat_memory_alias_fallback_and_validation(sqlite_message_db, monkeypatch) -> None:
    sqlite_message_db(
        "m-alias-1",
        datetime(2026, 12, 12, 15, 0, 0),
        user_id="1061179310",
        nickname="yhggeM",
        cardname="yhggeM",
        text="晚点上线修一下bug",
    )

    async def fake_query_person_profile(session_id: str, *, person_name: str = "", limit: int = 5):
        if person_name == "🌭":
            return {"people": [{"person_id": "1061179310", "person_name": "🌭"}]}
        return {"people": []}

    monkeypatch.setattr(
        query_chat_history,
        "chat_memory_service",
        SimpleNamespace(is_enabled=True, query_person_profile=fake_query_person_profile),
    )

    ctx = _make_tool_ctx()
    res = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(tool_name="query_chat_history", arguments={"sender_name": "🌭", "limit": 5}),
    )
    assert res.success is True
    assert res.structured_content["count"] == 1
    assert "晚点上线修一下bug" in res.content

    # Invalid time format & reversed range fail fast
    bad_fmt = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(tool_name="query_chat_history", arguments={"start_time": "昨天"}),
    )
    assert bad_fmt.success is False
    assert "时间格式无效" in bad_fmt.content

    bad_range = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"start_time": "2026-12-15", "end_time": "2026-12-10"},
        ),
    )
    assert bad_range.success is False
    assert "不能晚于" in bad_range.content

    # Empty user_ids never leaks unfiltered messages
    assert message_repository.find_messages(session_id="sess-1", user_ids=[]) == []


@pytest.mark.asyncio
async def test_query_chat_history_before_msg_id_and_sql_wildcards(sqlite_message_db) -> None:
    sqlite_message_db("m-100", datetime(2026, 12, 10, 10, 0, 0), text="降价100%了")
    sqlite_message_db("m-101", datetime(2026, 12, 10, 11, 0, 0), text="买了1000块的东西")
    sqlite_message_db("m-102", datetime(2026, 12, 10, 12, 0, 0), text="午饭吃什么")
    sqlite_message_db("m-103", datetime(2026, 12, 10, 13, 0, 0), text="下午继续摸鱼")

    ctx = _make_tool_ctx()

    # before_msg_id combined with start_time
    res_before = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"start_time": "2026-12-10 10:30", "before_msg_id": "m-103", "limit": 10},
        ),
    )
    assert res_before.success is True
    assert res_before.structured_content["count"] == 2
    assert "买了1000块的东西" in res_before.content
    assert "午饭吃什么" in res_before.content
    assert "降价100%了" not in res_before.content
    assert "下午继续摸鱼" not in res_before.content

    # SQL wildcard '%' is escaped literally ("100%" must not match "1000")
    res_wild = await query_chat_history.handle_tool(
        ctx,
        SimpleNamespace(
            tool_name="query_chat_history",
            arguments={"keyword": "100%", "limit": 10},
        ),
    )
    assert res_wild.success is True
    assert res_wild.structured_content["count"] == 1
    assert "降价100%了" in res_wild.content
    assert "买了1000块的东西" not in res_wild.content
