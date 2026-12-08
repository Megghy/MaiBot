from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import json
import sqlite3
import time

import httpx
import numpy as np
import pytest
import pytest_asyncio

from src.common.data_models.message_component_data_model import AtComponent, ReplyComponent
from src.config.official_configs import ChatMemoryConfig, ChatMemoryRerankConfig
from src.llm_models.exceptions import ModelAttemptFailed, RespNotOkException
from src.llm_models.payload_content.context_item import get_item_text
from src.llm_models.payload_content.resp_format import RespFormatType
from src.maisaka.memory.chat_memory import CHAT_MEMORY_BASELINE_MARKER, CHAT_MEMORY_RECALL_MARKER, ChatMemoryService
from src.maisaka.memory.chat_memory import historian, prompts, reranker, retriever, service
from src.maisaka.memory.chat_memory.dreamer import Dreamer
from src.maisaka.memory.chat_memory.historian import Historian, MemoryMessage, segment_windows, timestamp_text
from src.maisaka.memory.chat_memory.reranker import DashScopeReranker
from src.maisaka.memory.chat_memory.store import ChatMemoryStore, tokenize_for_fts

SID = "group-a"
TS = 1_700_000_000.0
EMAIL = "alice@example.com"
PHONE = "13800138000"
ID_CARD = "11010519491231002X"
HTTP_CLIENT = httpx.AsyncClient


@pytest.fixture
def store(tmp_path):
    db = ChatMemoryStore(tmp_path / "memory.db")
    yield db
    db.close()


@pytest.fixture
def cfg(tmp_path):
    return ChatMemoryConfig(
        enabled=True, db_path=str(tmp_path / "service.db"), window_max_messages=10, window_min_messages=5
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for module in (historian, retriever, service):
        monkeypatch.setattr(module, "is_bot_self", lambda platform, uid: uid == "bot")

    def forbidden(*args, **kwargs):
        pytest.fail("测试触发了未模拟的模型调用")

    monkeypatch.setattr(prompts, "LLMServiceClient", forbidden)
    monkeypatch.setattr(historian, "EmbeddingServiceClient", forbidden)
    monkeypatch.setattr(retriever, "EmbeddingServiceClient", forbidden)
    monkeypatch.setattr(reranker.httpx, "AsyncClient", forbidden)


def message(text="准备周末爬山", *, uid="a", ts=TS, components=()):
    return SimpleNamespace(
        session_id=SID,
        timestamp=ts,
        platform="qq",
        processed_plain_text=text,
        raw_message=SimpleNamespace(components=components),
        message_info=SimpleNamespace(user_info=SimpleNamespace(user_id=uid, user_nickname=f"昵称{uid}")),
    )


def set_llm(monkeypatch, effect):
    calls = []

    async def generate(factory, options, *, session_id):
        system, user = factory(None)
        calls.append((options, session_id, get_item_text(system), json.loads(get_item_text(user))))
        return SimpleNamespace(response=json.dumps(effect(calls[-1]), ensure_ascii=False))

    monkeypatch.setattr(
        prompts, "LLMServiceClient", lambda **kwargs: SimpleNamespace(generate_response_with_context=generate)
    )
    return calls


def set_embeddings(monkeypatch, vector=(1.0, 0.0), *, error=None):
    result = SimpleNamespace(embedding=list(vector), model_identifier="test-model")
    mock = AsyncMock(return_value=result, side_effect=error)
    for module in (historian, retriever):
        monkeypatch.setattr(module, "EmbeddingServiceClient", lambda **kwargs: SimpleNamespace(embed_text=mock))
    return mock


def summary(people=(), lore=()):
    return {
        "compartment": {"title": "爬山", "p1": f"聊周末爬山 {EMAIL}", "p2": PHONE, "p4": ID_CARD},
        "person_candidates": list(people),
        "lore_candidates": list(lore),
    }


def add_person(store, db, uid, category, content, *, status="active"):
    return store.insert(
        db,
        "person_memories",
        {
            "session_id": SID,
            "person_id": uid,
            "person_name": f"昵称{uid}",
            "category": category,
            "content": content,
            "status": status,
            "first_seen_at": "2026-01-01",
            "last_seen_at": "2026-01-01",
            "updated_at": "2026-01-01",
        },
    )


def add_candidates(store, *, count=1, kind="core", lore=False, ts=TS):
    ids = []
    with store.transaction() as db:
        for index in range(count):
            data = dict(
                session_id=SID,
                content=f"登山记录{index}",
                source_compartment_id=int(ts),
                observed_at=timestamp_text(ts),
                created_at=time.time(),
            )
            table = "lore_candidates" if lore else "person_candidates"
            data.update(
                {"title": "周末登山"}
                if lore
                else {
                    "person_id": "a",
                    "person_name": "昵称a",
                    "kind": kind,
                    "tone_tag": "joke" if kind == "banter" else "fact",
                }
            )
            ids.append(store.insert(db, table, data))
    return ids


def test_schema_wal_and_search(store):
    expected = {
        "compartments",
        "person_candidates",
        "person_memories",
        "lore_candidates",
        "group_lore",
        "memory_embeddings",
        "memory_fts",
        "session_meta",
    }
    assert expected <= {row[0] for row in store.rows("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert store.rows("PRAGMA journal_mode")[0][0] == "wal"
    assert store.rows("PRAGMA synchronous")[0][0] == 1
    assert store.rows("PRAGMA busy_timeout")[0][0] == 5000
    assert tokenize_for_fts("爱爬山 Python3 猫") == "爱爬 爬山 python3 猫"
    store.upsert_fts("compartment", 1, SID, "爱爬山 Python3")
    store.upsert_fts("compartment", 2, "other", "爬山")
    assert store.search_fts(SID, '* "爬山" : -', 10) == [("compartment", 1)]
    assert store.search_fts(SID, "PYTHON3", 10) == [("compartment", 1)]
    assert store.search_fts(SID, '""() -*', 10) == []
    store.upsert_fts("compartment", 1, SID, "做饭")
    assert store.search_fts(SID, "爬山", 10) == []
    store.upsert_embedding("compartment", 1, SID, "m", [3, 4])
    store.upsert_embedding("compartment", 2, SID, "m", [0, 2])
    store.upsert_embedding("compartment", 3, SID, "other", [3, 4])
    packed = store.rows("SELECT embedding FROM memory_embeddings WHERE target_id = 1")[0][0]
    np.testing.assert_allclose(np.frombuffer(packed, dtype=np.float32), [0.6, 0.8])
    assert store.search_vector(SID, "m", [3, 4], 2) == pytest.approx(
        {
            ("compartment", 1): 1.0,
            ("compartment", 2): 0.8,
        }
    )
    with pytest.raises(ValueError):
        store.upsert_embedding("compartment", 4, SID, "m", [0, 0])


@pytest.mark.parametrize("pii", [EMAIL, PHONE, ID_CARD, f"+86 {PHONE}"])
def test_sensitive_pii(pii):
    assert prompts.contains_sensitive_pii(pii)
    assert prompts.redact_sensitive_pii(f"联系方式 {pii}。") == "联系方式 [已隐去]。"
    assert not prompts.contains_sensitive_pii("2026-11-17")


def test_json_parse_and_repair():
    fence = "```"
    assert prompts.parse_llm_json(f'输出\n{fence}json\n{{"x": 1}}\n{fence}') == {"x": 1}
    assert prompts.parse_llm_json("{x: 1,}") == {"x": 1}
    with pytest.raises(ValueError):
        prompts.parse_llm_json('["x"]')


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported", [True, False])
async def test_retry_only_for_unsupported_json_mode(monkeypatch, unsupported):
    failure = RespNotOkException(400, "response_format is unsupported" if unsupported else "invalid model")
    generate = AsyncMock(
        side_effect=[ModelAttemptFailed("request failed", failure), SimpleNamespace(response='{"done": true}')],
    )
    monkeypatch.setattr(
        prompts, "LLMServiceClient", lambda **kw: SimpleNamespace(generate_response_with_context=generate)
    )
    if unsupported:
        assert await prompts.request_json("memory", "test", SID, "系统", {}) == {"done": True}
        assert generate.await_args_list[1].args[1].response_format is None
    else:
        with pytest.raises(ModelAttemptFailed):
            await prompts.request_json("memory", "test", SID, "系统", {})
        assert generate.await_count == 1
    first = generate.await_args_list[0].args[1]
    assert first.response_format.format_type is RespFormatType.JSON_OBJ
    assert (first.temperature, first.max_tokens) == (0.15, 4096)


@pytest.mark.asyncio
async def test_historian_windows_and_bot_privacy(store, cfg, monkeypatch):
    people = [
        {"uid": "a", "kind": "banter", "content": f"忘带登山鞋 {PHONE}", "tone_tag": "self_deprecation"},
        {"uid": "bot", "kind": "core", "content": "机器人爱爬山"},
        {"uid": "[BOT]", "kind": "core", "content": "机器人爱爬山"},
        {"uid": "absent", "kind": "core", "content": "不存在的成员"},
    ]
    llm = set_llm(monkeypatch, lambda args: summary(people, [{"title": EMAIL, "content": ID_CARD}]))
    embed = set_embeddings(monkeypatch, error=TimeoutError())
    times = [*range(10), *range(20, 25), 3600]
    messages = [MemoryMessage.from_message(message(ts=TS + t, uid="bot" if t == 1 else "a")) for t in times]
    windows = segment_windows(messages, cfg)
    assert [len(window) for window in windows] == [10, 5, 1]
    await Historian(store, cfg).process_window(SID, windows[0])
    assert llm[0][3][1]["uid"] == "[BOT]"
    candidates = store.rows("SELECT person_id, content, tone_tag FROM person_candidates")
    assert [tuple(row) for row in candidates] == [("a", "昵称a 忘带登山鞋 [已隐去]", "self_deprecation")]
    assert tuple(store.rows("SELECT p2, p4, msg_count FROM compartments")[0]) == ("[已隐去]", "[已隐去]", 10)
    assert tuple(store.rows("SELECT title, content FROM lore_candidates")[0]) == ("[已隐去]", "[已隐去]")
    assert store.search_fts(SID, "周末爬山", 5) == [("compartment", 1)]
    assert store.get_stats()["embeddings"] == 0
    assert embed.await_count == 1


@pytest.mark.asyncio
async def test_incremental_dreamer(store, cfg, monkeypatch):
    set_embeddings(monkeypatch)
    action = "ADD"
    target_id = None

    def plan(args):
        context = args[3]
        row = context["candidates"][0]
        op = dict(
            action=action,
            candidate_ids=[row["id"]],
            content=f"登山赛 {EMAIL}",
            category="CORE",
            importance=80,
            target_id=target_id,
        )
        return {"operations": [op]}

    set_llm(monkeypatch, plan)
    engine = Dreamer(store, cfg)
    add_candidates(store)
    assert (await engine.run(SID))["added"] == 1
    target_id = store.rows("SELECT id FROM person_memories")[0][0]
    action = "UPDATE"
    add_candidates(store, ts=TS + 1)
    assert (await engine.run(SID))["updated"] == 1
    row = store.rows("SELECT * FROM person_memories")[0]
    assert (row["id"], row["seen_count"], row["content"]) == (target_id, 2, "登山赛 [已隐去]")
    assert json.loads(row["provenance_json"]) == [int(TS), int(TS + 1)]
    action = "ARCHIVE"
    add_candidates(store)
    assert (await engine.run(SID))["archived"] == 1
    action = "DROP"
    add_candidates(store, count=2)
    report = await engine.run(SID)
    assert report["dropped"] == 2
    assert [row[0] for row in store.rows("SELECT status FROM person_candidates ORDER BY id")] == [
        "promoted",
        "promoted",
        "dropped",
        "dropped",
        "dropped",
    ]
    assert store.get_stats(SID)["archived_memories"] == 1
    assert store.search_fts(SID, "登山", 10) == [("person_memory", target_id)]


@pytest.mark.asyncio
async def test_dreamer_caps(store, cfg, monkeypatch):
    set_embeddings(monkeypatch)
    add_candidates(store, count=6)
    add_candidates(store, count=9, kind="banter")
    add_candidates(store, count=12, lore=True)

    def plan(args):
        return {
            "operations": [
                dict(
                    action="ADD",
                    candidate_ids=[c["id"]],
                    category=c.get("kind", "").upper(),
                    title=c.get("title", ""),
                    content=c["content"] * 15,
                    importance=c["id"],
                )
                for c in args[3]["candidates"]
            ]
        }

    set_llm(monkeypatch, plan)
    stats = await Dreamer(store, cfg).run(SID)
    assert (stats["promoted"], stats["archived"]) == (27, 5)
    counts = store.get_stats(SID)
    assert (counts["active_core"], counts["active_banter"], counts["active_lore"]) == (4, 8, 10)
    assert (counts["archived_memories"], counts["embeddings"]) == (3, 25)
    assert store.rows("SELECT count(*) FROM group_lore WHERE status = 'archived'")[0][0] == 2
    assert [
        row[0]
        for row in store.rows(
            "SELECT importance FROM person_memories WHERE category = 'CORE' AND status = 'archived' ORDER BY importance"
        )
    ] == [1, 2]
    banter = store.rows("SELECT content FROM person_memories WHERE category = 'BANTER'")
    assert all(len(row[0]) <= 38 and row[0].endswith("[梗]") for row in banter)
    assert not store.rows("""
        SELECT 1 FROM memory_fts WHERE target_type = 'group_lore'
        AND target_id IN (SELECT id FROM group_lore WHERE status = 'archived')
    """)


@pytest_asyncio.fixture
async def running(cfg, monkeypatch):
    monkeypatch.setattr(service, "global_config", SimpleNamespace(chat_memory=cfg))
    engine = ChatMemoryService()
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_baseline_core_participants_and_decay(running):
    store = running._runtime.store
    with store.transaction() as db:
        for uid in ("a", "b", "c", "bot", "other", "d"):
            add_person(store, db, uid, "CORE", f"核心{uid}")
        add_person(store, db, "a", "BANTER", "只用于召回的梗")
        add_person(store, db, "a", "CORE", "已归档", status="archived")
        for index in range(5):
            stamp = timestamp_text(TS + index)
            store.insert(
                db,
                "compartments",
                dict(
                    session_id=SID,
                    seq=index,
                    start_ts=stamp,
                    end_ts=stamp,
                    participants_json="{}",
                    title=f"标题{index}",
                    p1=f"全文{index}",
                    p2=f"中等{index}",
                    p4=f"精简{index}",
                    created_at=TS,
                ),
            )
    components = [AtComponent("b"), ReplyComponent("reply", target_message_sender_id="c"), AtComponent("bot")]
    result = await running.build_baseline_injection(
        session_id=SID,
        anchor_message=message(components=components),
        source_messages=[message(uid="d")],
    )
    assert len(result) == 1
    block = result[0]
    assert block.startswith(CHAT_MEMORY_BASELINE_MARKER)
    assert [block.index(f"核心{uid}") for uid in "abcd"] == sorted(block.index(f"核心{uid}") for uid in "abcd")
    for item in ("核心bot", "核心other", "只用于召回的梗", "已归档", "全文", "标题0"):
        assert item not in block
    assert all(text in block for text in ("中等4", "中等3", "精简2", "精简1"))
    assert "中等2" not in block and "精简4" not in block


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "哈哈哈哈！！",
        "早安",
        "晚安",
        "在吗",
        "收到",
        "确实",
        "真的假的",
        "今天天气不错",
        "[图片：猫] [表情包]",
        "@小李 哈哈哈",
    ],
)
async def test_trivial_recall_has_zero_calls(running, text):
    assert (
        await running.build_recall_injection(
            session_id=SID, anchor_message=message(text), recent_messages=[message("上回爬山的装备", ts=TS - 1)]
        )
        == ""
    )


def test_focus_augments_and_limits_text():
    query = retriever.build_focus_query(
        message("@小李 爬山装备 [图片：鞋]", ts=TS),
        (),
        [
            message("今天的菜单", ts=TS - 3),
            message("徒步鞋要防滑", ts=TS - 2),
            message("和小李去爬山", ts=TS - 1),
            message("机器人说的话", uid="bot", ts=TS - 0.5),
        ],
    )
    assert query == "爬山装备 和小李去爬山 徒步鞋要防滑"
    assert len(retriever.build_focus_query(message("登山" * 200), (), ())) == 240
    assert retriever.build_focus_query(message("爬山"), (), [message("上次的爬山装备", ts=TS - 1)]) == ""
    mixed = "哈" * 200 + "周末爬山"
    assert retriever.build_focus_query(message(mixed), (), ()) == mixed


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["rerank", "rerank_error", "embedding_error"])
async def test_hybrid_recall_threshold_and_archives(running, monkeypatch, mode):
    store = running._runtime.store
    with store.transaction() as db:
        archived = add_person(store, db, "a", "BANTER", "冬天爬山忘带登山鞋", status="archived")
        weak = add_person(store, db, "a", "CORE", "夏天爬山总爱下雨")
        vector_only = add_person(store, db, "a", "BANTER", "烤地瓜")
    for row_id, text, vector in [
        (archived, "冬天爬山忘带登山鞋", [1, 0]),
        (weak, "夏天爬山总爱下雨", [0, 1]),
        (vector_only, "烤地瓜", [0.6, 0.8]),
    ]:
        store.upsert_fts("person_memory", row_id, SID, text)
        store.upsert_embedding("person_memory", row_id, SID, "test-model", vector)
    store.upsert_fts("person_memory", 500, "other", "冬天爬山")
    embedding = set_embeddings(monkeypatch, error=TimeoutError() if mode == "embedding_error" else None)

    async def rank(query, docs):
        assert "冬天爬山" in query
        assert docs[0].endswith("冬天爬山忘带登山鞋")
        assert any("夏天爬山" in doc for doc in docs)
        if mode != "embedding_error":
            assert any("烤地瓜" in doc for doc in docs)
        return [0.63 if "冬天" in doc else 0.629 for doc in docs] if mode == "rerank" else None

    ranking = AsyncMock(side_effect=rank)
    monkeypatch.setattr(running._runtime.retriever.reranker, "rerank", ranking)
    anchor = message("还记得冬天爬山忘带登山鞋吗")
    result = await running.build_recall_injection(session_id=SID, anchor_message=anchor)
    assert result.startswith(CHAT_MEMORY_RECALL_MARKER)
    assert "[过往旧梗] 昵称a · 冬天爬山忘带登山鞋" in result
    assert ("夏天爬山" in result) == (mode == "embedding_error")
    assert ("烤地瓜" in result) == (mode == "rerank_error")
    assert result == await running.build_recall_injection(session_id=SID, anchor_message=anchor)
    assert (embedding.await_count, ranking.await_count) == (1, 1)


def test_reranker_key_resolution(monkeypatch):
    providers = [
        SimpleNamespace(name="OTHER", api_key=" other-key ", base_url="https://dashscope.example"),
        SimpleNamespace(name="aLiBaBa", api_key=" named-key ", base_url="https://example"),
    ]
    monkeypatch.setattr(reranker.config_manager, "get_model_config", lambda: SimpleNamespace(api_providers=providers))
    assert DashScopeReranker(ChatMemoryRerankConfig()).resolve_api_key() == "named-key"
    assert DashScopeReranker(ChatMemoryRerankConfig(provider_name="missing")).resolve_api_key() == "other-key"
    assert DashScopeReranker(ChatMemoryRerankConfig(api_key=" manual-key ")).resolve_api_key() == "manual-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_reranker_http(monkeypatch, failure):
    options = ChatMemoryRerankConfig(api_key="mock")
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            503 if failure else 200,
            json={"data": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]},
        )

    monkeypatch.setattr(
        reranker.httpx, "AsyncClient", lambda **kw: HTTP_CLIENT(transport=httpx.MockTransport(handle), **kw)
    )
    result = await DashScopeReranker(options).rerank("查询", ["甲", "乙"])
    assert result == (None if failure else [0.2, 0.9])
    assert len(requests) == 1
    assert str(requests[0].url) == options.endpoint and requests[0].method == "POST"
    assert requests[0].headers["Authorization"] == "Bearer mock"
    assert json.loads(requests[0].content) == {
        "model": options.model,
        "query": "查询",
        "documents": ["甲", "乙"],
        "top_n": 2,
        "return_documents": False,
    }


@pytest.mark.asyncio
async def test_service_lifecycle_reload_and_nonblocking_ingestion(cfg, monkeypatch, tmp_path):
    config = SimpleNamespace(chat_memory=cfg)
    register = []
    monkeypatch.setattr(service, "global_config", config)
    monkeypatch.setattr(
        service.config_manager,
        "register_reload_callback",
        lambda callback, *, sections: register.append((callback, sections)),
    )
    monkeypatch.setattr("src.maisaka.memory.chat_memory.store.get_instance_root", lambda: tmp_path)
    cfg.db_path = "first.db"
    started, resume = asyncio.Event(), asyncio.Event()
    llm = set_llm(monkeypatch, lambda args: summary())
    original = Historian.summarize

    async def gated(self, session_id, window):
        started.set()
        await resume.wait()
        return await original(self, session_id, window)

    monkeypatch.setattr(Historian, "summarize", gated)
    set_embeddings(monkeypatch)
    engine = ChatMemoryService()
    engine.register_config_reload_callback()
    engine.register_config_reload_callback()
    assert len(register) == 1 and register[0][1] == ("chat_memory",)
    try:
        await engine.start()
        runtime = engine._runtime
        await engine.start()
        assert engine._runtime is runtime
        await engine.enqueue_message(message("[表情包]"))
        private = message()
        private.message_info.group_info = None
        await engine.enqueue_message(private)
        for index in range(11):
            await engine.enqueue_message(message(ts=TS + index))
        await asyncio.wait_for(started.wait(), 2)
        assert engine.get_stats(SID)["compartments"] == 0
        resume.set()
        await asyncio.gather(*runtime.historian_tasks.values())
        assert engine.get_stats(SID)["compartments"] == 1
        assert engine.get_stats(SID)["embeddings"] == 1
        assert (await engine.run_dream_now(SID))["added"] == 0
        config.chat_memory = cfg.model_copy(update={"db_path": "second.db"})
        await asyncio.to_thread(lambda: asyncio.run(register[0][0]()))
        assert engine.get_stats()["compartments"] == 0
        with sqlite3.connect(tmp_path / "first.db") as previous:
            assert previous.execute("SELECT msg_count FROM compartments ORDER BY seq").fetchall() == [(10,)]
        assert len(llm) == 1
        config.chat_memory = cfg.model_copy(update={"enabled": False})
        await register[0][0]()
        assert engine.get_stats() == {}
    finally:
        resume.set()
        await engine.shutdown()
        await engine.shutdown()


@pytest.mark.asyncio
async def test_timer_flushes_window_and_schedules_dream(cfg, monkeypatch, running):
    cfg.dreamer_min_pending_candidates = 1
    set_embeddings(monkeypatch)
    consumed = asyncio.Event()
    runtime = running._runtime
    candidate = dict(uid="a", kind="core", content="昵称a 周末去爬山", tone_tag="fact")

    def plan(args):
        if isinstance(args[3], list):
            return summary([candidate])
        consumed.set()
        return {
            "operations": [
                {
                    "action": "ADD",
                    "candidate_ids": [args[3]["candidates"][0]["id"]],
                    "category": "CORE",
                    "content": candidate["content"],
                }
            ]
        }

    set_llm(monkeypatch, plan)
    for index in range(5):
        await running.enqueue_message(message(ts=TS + index))
    runtime.buffers[SID].last_arrival -= cfg.window_idle_minutes * 60 + 1
    runtime.wake.set()
    await asyncio.wait_for(consumed.wait(), 2)
    await asyncio.gather(*runtime.dream_tasks.values())
    assert running.get_stats(SID)["active_core"] == 1


@pytest.mark.asyncio
async def test_backfill_batches_and_resume(tmp_path, cfg, monkeypatch, store, capsys):
    from scripts import backfill_chat_memory as backfill

    source = tmp_path / "MaiBot.db"
    now = datetime.now()
    with sqlite3.connect(source) as db:
        db.execute("""CREATE TABLE mai_messages(id INTEGER PRIMARY KEY, timestamp TEXT, platform TEXT, user_id TEXT,
                   user_cardname TEXT, user_nickname TEXT, processed_plain_text TEXT, session_id TEXT, group_id TEXT)""")
        db.executemany(
            "INSERT INTO mai_messages VALUES (NULL, ?, 'qq', 'a', '群名片a', '昵称a', '周末爬山', ?, ?)",
            [
                ((now - timedelta(days=offset, seconds=index)).isoformat(sep=" "), sid, group)
                for sid, group, count in [(SID, "group", 15), ("small", "group", 5), ("private", None, 20)]
                for offset in (6, 2)
                for index in range(count)
            ],
        )
    assert backfill.read_sessions(source, now - timedelta(days=14), None) == [SID]
    options = SimpleNamespace(days=14, batch_days=4, session_id=None, concurrency=2)
    llm = set_llm(monkeypatch, lambda args: summary())
    set_embeddings(monkeypatch)
    await backfill.backfill(options, cfg, source, store.path, None)
    assert store.get_stats(SID)["compartments"] == 0
    assert not llm
    await backfill.backfill(options, cfg, source, store.path, store)
    assert [row[0] for row in store.rows("SELECT msg_count FROM compartments ORDER BY seq")] == [10, 5, 10, 5]
    assert "数据库统计" in capsys.readouterr().out
    await backfill.backfill(options, cfg, source, store.path, store)
    assert len(llm) == 4


@pytest.mark.asyncio
async def test_poison_window_drops_after_three_failures(cfg, monkeypatch, running):
    runtime = running._runtime
    attempts = 0

    async def flaky_summarize(self, session_id, window):
        nonlocal attempts
        attempts += 1
        if window[0].text == "毒丸窗口":
            raise RuntimeError("bad json")
        return await original(self, session_id, window)

    original = Historian.summarize
    monkeypatch.setattr(Historian, "summarize", flaky_summarize)
    set_llm(monkeypatch, lambda args: summary())
    set_embeddings(monkeypatch)

    poison = [historian.MemoryMessage(SID, TS, "qq", "a", "昵称a", "毒丸窗口")]
    healthy = [historian.MemoryMessage(SID, TS + 1, "qq", "a", "昵称a", "正常窗口")]
    runtime.windows[SID].extend([poison, healthy])

    for _ in range(3):
        runtime.window_retry_after.pop(SID, None)
        runtime._start_window_worker(SID)
        await asyncio.gather(*runtime.historian_tasks.values())

    assert attempts == 4
    assert running.get_stats(SID)["compartments"] == 1


@pytest.mark.asyncio
async def test_host_wiring_routes_to_chat_memory_when_enabled(monkeypatch):
    from src.maisaka import builtin_tool
    from src.maisaka.memory import heuristic_injector as hi_module
    from src.maisaka.memory import image_injector as img_module
    from src.maisaka.memory import person_profile as pp_module
    from src.maisaka.memory import chat_memory as cm_module

    fake_cfg = SimpleNamespace(
        chat_memory=SimpleNamespace(enabled=True),
        a_memorix=SimpleNamespace(
            plugin=SimpleNamespace(enabled=False),
            image_memory=SimpleNamespace(enabled=True),
            integration=SimpleNamespace(
                enable_person_profile_injection=True,
                heuristic_memory_recall_enabled=False,
                heuristic_memory_recall_window_size=20,
                enable_memory_query_tool=True,
                enable_person_profile_query_tool=True,
            ),
        ),
    )
    monkeypatch.setattr(pp_module, "global_config", fake_cfg)
    monkeypatch.setattr(hi_module, "global_config", fake_cfg)
    monkeypatch.setattr(img_module, "global_config", fake_cfg)
    monkeypatch.setattr(builtin_tool, "global_config", fake_cfg)

    baseline_mock = AsyncMock(return_value=[f"{CHAT_MEMORY_BASELINE_MARKER}\n昵称a · 成都"])
    recall_mock = AsyncMock(return_value=f"{CHAT_MEMORY_RECALL_MARKER}\n[熟人梗/细节] 昵称a · 爬山忘带鞋")
    monkeypatch.setattr(cm_module.chat_memory_service, "build_baseline_injection", baseline_mock)
    monkeypatch.setattr(cm_module.chat_memory_service, "build_recall_injection", recall_mock)

    anchor = message("周末去爬山吗")
    profile_blocks = await pp_module.build_person_profile_injection_messages(
        anchor_message=anchor, pending_messages=[anchor], session_id=SID
    )
    assert profile_blocks == [f"{CHAT_MEMORY_BASELINE_MARKER}\n昵称a · 成都"]
    baseline_mock.assert_awaited_once()

    monkeypatch.setattr(
        hi_module.chat_manager,
        "get_existing_session_by_session_id",
        lambda sid: SimpleNamespace(session_id=sid, platform="qq", is_group_session=True, group_id="g1", user_id=""),
    )
    monkeypatch.setattr(hi_module, "count_messages", lambda **kwargs: 5)
    monkeypatch.setattr(hi_module, "find_messages", lambda **kwargs: [anchor])
    injector = hi_module.HeuristicMemoryInjector()
    monkeypatch.setattr(injector, "_build_self_reply_history_section", lambda ctx: "")
    recall_msg = await injector.build_injection_message(session_id=SID, anchor_message=anchor, source_messages=[anchor])
    assert "爬山忘带鞋" in recall_msg
    recall_mock.assert_awaited_once()

    assert await img_module.image_memory_injector.build_injection_message(session_id=SID, source_messages=[anchor]) == ""
    assert not builtin_tool._get_query_memory_tool_spec().enabled
    assert not builtin_tool._get_query_person_profile_tool_spec().enabled
    assert not builtin_tool._get_query_image_memory_tool_spec().enabled


@pytest.mark.asyncio
async def test_concurrent_dreamers_do_not_double_promote(cfg, monkeypatch, store):
    with store.transaction() as db:
        comp_id = store.insert(
            db,
            "compartments",
            dict(
                session_id=SID,
                seq=1,
                start_ts=timestamp_text(TS),
                end_ts=timestamp_text(TS + 1),
                participants_json="{}",
                title="爬山",
                p1="详情",
                p2="简要",
                p4="短句",
                created_at=TS,
            ),
        )
        store.insert(
            db,
            "person_candidates",
            dict(
                session_id=SID,
                person_id="a",
                person_name="昵称a",
                kind="core",
                content="昵称a 常驻成都",
                tone_tag="fact",
                source_compartment_id=comp_id,
                observed_at=timestamp_text(TS + 1),
                created_at=TS,
            ),
        )
    set_embeddings(monkeypatch)
    barrier = asyncio.Event()
    calls = 0

    async def slow_plan(task_name, request_type, session_id, system, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            barrier.set()
        await barrier.wait()
        cid = data["candidates"][0]["id"]
        return {"operations": [{"action": "ADD", "candidate_ids": [cid], "category": "CORE", "content": "昵称a 常驻成都"}]}

    monkeypatch.setattr("src.maisaka.memory.chat_memory.dreamer.request_json", slow_plan)
    first, second = await asyncio.gather(Dreamer(store, cfg).run(SID), Dreamer(store, cfg).run(SID))
    assert first["added"] + second["added"] == 1
    assert store.get_stats(SID)["active_core"] == 1


@pytest.mark.asyncio
async def test_backfill_fills_history_even_after_recent_realtime_window(tmp_path, cfg, monkeypatch, store):
    from scripts import backfill_chat_memory as backfill

    source = tmp_path / "MaiBot.db"
    now = datetime.now()
    with store.transaction() as db:
        recent_start = timestamp_text((now - timedelta(hours=2)).timestamp())
        recent_end = timestamp_text((now - timedelta(hours=1)).timestamp())
        store.insert(
            db,
            "compartments",
            dict(
                session_id=SID,
                seq=1,
                start_ts=recent_start,
                end_ts=recent_end,
                participants_json="{}",
                title="实时窗口",
                p1="实时摘要",
                p2="实时简述",
                p4="实时",
                created_at=now.timestamp(),
            ),
        )
        db.execute(
            "INSERT INTO session_meta(session_id, last_seq, last_ingested_ts) VALUES (?, 1, ?)",
            (SID, (now - timedelta(hours=1)).timestamp()),
        )

    with sqlite3.connect(source) as db:
        db.execute("""CREATE TABLE mai_messages(id INTEGER PRIMARY KEY, timestamp TEXT, platform TEXT, user_id TEXT,
                   user_cardname TEXT, user_nickname TEXT, processed_plain_text TEXT, session_id TEXT, group_id TEXT)""")
        db.executemany(
            "INSERT INTO mai_messages VALUES (NULL, ?, 'qq', 'a', '群名片a', '昵称a', '历史讨论', ?, ?)",
            [
                ((now - timedelta(days=5, seconds=index)).isoformat(sep=" "), SID, "group")
                for index in range(12)
            ],
        )

    set_llm(monkeypatch, lambda args: summary())
    set_embeddings(monkeypatch)
    options = SimpleNamespace(days=14, batch_days=4, session_id=SID, concurrency=2)
    await backfill.backfill(options, cfg, source, store.path, store)
    stats = store.get_stats(SID)
    assert stats["compartments"] == 3
    assert stats["embeddings"] == 3
