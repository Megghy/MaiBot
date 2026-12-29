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
        "lore_updates": [],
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
        {"uid": "a", "kind": "banter", "content": f"昵称a 忘带登山鞋 {PHONE}", "tone_tag": "self_deprecation"},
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
    assert llm[0][3]["messages"][1]["uid"] == "[BOT]"
    candidates = store.rows("SELECT person_id, content, tone_tag FROM person_candidates")
    assert [tuple(row) for row in candidates] == [("a", "忘带登山鞋 [已隐去]", "self_deprecation")]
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
    cfg.max_group_lore = 24
    set_embeddings(monkeypatch)
    add_candidates(store, count=8)
    add_candidates(store, count=13, kind="banter")
    add_candidates(store, count=26, lore=True)

    def plan(args):
        return {
            "operations": [
                dict(
                    action="ADD",
                    candidate_ids=[c["id"]],
                    category=c.get("kind", "").upper(),
                    title=f"{c['title']}{c['id']}" if "title" in c else "",
                    origin=("出处" * 60) if "title" in c else "",
                    content=c["content"] * 80,
                    importance=c["id"],
                )
                for c in args[3]["candidates"]
            ]
        }

    set_llm(monkeypatch, plan)
    stats = await Dreamer(store, cfg).run(SID)
    assert (stats["promoted"], stats["archived"]) == (47, 5)
    counts = store.get_stats(SID)
    assert (counts["active_core"], counts["active_banter"], counts["active_lore"]) == (6, 12, cfg.max_group_lore)
    assert (counts["archived_memories"], counts["embeddings"]) == (3, 47)
    assert store.rows("SELECT count(*) FROM group_lore WHERE status = 'archived'")[0][0] == 2
    assert [
        row[0]
        for row in store.rows(
            "SELECT importance FROM person_memories WHERE category = 'CORE' AND status = 'archived' ORDER BY importance"
        )
    ] == [1, 2]
    core = store.rows("SELECT content FROM person_memories WHERE category = 'CORE'")
    assert all(len(row[0]) <= 48 for row in core)
    banter = store.rows("SELECT content FROM person_memories WHERE category = 'BANTER'")
    assert all(len(row[0]) <= 56 and row[0].endswith("[梗]") for row in banter)
    lore = store.rows("SELECT content, origin FROM group_lore")
    assert all(len(row[0]) == 320 and len(row[1]) == 80 for row in lore)
    # 归档的群共梗继续保留冷库索引，不因归档而丢失可检索性。
    assert len(
        store.rows("""
            SELECT 1 FROM memory_fts WHERE target_type = 'group_lore'
            AND target_id IN (SELECT id FROM group_lore WHERE status = 'archived')
        """)
    ) == 2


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
async def test_person_rename_syncs_display_name_fts_and_baseline(running):
    store = running._runtime.store
    with store.transaction() as db:
        core_id = add_person(store, db, "a", "CORE", "常驻成都")
        archived_id = add_person(store, db, "a", "BANTER", "爬山忘带鞋[梗]", status="archived")
        forgotten_id = add_person(store, db, "a", "BANTER", "不该再出现的秘密", status="forgotten")
        db.execute("DELETE FROM memory_fts WHERE target_type = 'person_memory' AND target_id = ?", (forgotten_id,))
        store.insert(
            db,
            "person_candidates",
            dict(
                session_id=SID,
                person_id="a",
                person_name="昵称a",
                kind="banter",
                content="买错尺码",
                tone_tag="joke",
                source_compartment_id=1,
                observed_at=timestamp_text(TS),
                created_at=TS,
            ),
        )
    store.upsert_embedding("person_memory", core_id, SID, "embed-v1", [1.0, 0.0, 0.0, 0.0])

    renamed_msg = message("今天改名了", uid="a")
    renamed_msg.message_info.user_info.user_cardname = "热狗新名"

    # Baseline immediately prefers live cardname even before enqueue sync runs.
    baseline = await running.build_baseline_injection(session_id=SID, anchor_message=renamed_msg)
    assert len(baseline) == 1
    assert "热狗新名 · 常驻成都" in baseline[0]

    # Enqueue syncs person_memories (active + archived), pending candidates, and FTS without resurrecting forgotten rows or dropping embeddings.
    await running.enqueue_message(renamed_msg)
    names = {
        row["id"]: row["person_name"]
        for row in store.rows("SELECT id, person_name FROM person_memories WHERE session_id = ? AND person_id = 'a'", (SID,))
    }
    assert names == {core_id: "热狗新名", archived_id: "热狗新名", forgotten_id: "昵称a"}
    cand_names = [row["person_name"] for row in store.rows("SELECT person_name FROM person_candidates WHERE person_id = 'a'")]
    assert cand_names == ["热狗新名"]
    fts_hits = store.search_fts(SID, "热狗新名", 5)
    assert ("person_memory", core_id) in fts_hits
    assert ("person_memory", archived_id) in fts_hits
    assert ("person_memory", forgotten_id) not in fts_hits
    assert store.get_stats(SID)["embeddings"] == 1

    # Missing nickname/cardname must not overwrite real person_name with raw uid.
    nameless_msg = message("无名消息", uid="a")
    nameless_msg.message_info.user_info.user_cardname = ""
    nameless_msg.message_info.user_info.user_nickname = ""
    await running.enqueue_message(nameless_msg)
    assert store.rows("SELECT person_name FROM person_memories WHERE id = ?", (core_id,))[0]["person_name"] == "热狗新名"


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
    assert query == "爬山装备 鞋 和小李去爬山 徒步鞋要防滑"
    assert len(retriever.build_focus_query(message("登山" * 300), (), ())) == 480
    assert (
        retriever.build_focus_query(message("爬山"), (), [message("上次的爬山装备", ts=TS - 1)])
        == "爬山 上次的爬山装备"
    )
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
        return [0.72 if "冬天" in doc else 0.629 for doc in docs] if mode == "rerank" else None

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

    async def gated(self, session_id, window, **kwargs):
        started.set()
        await resume.wait()
        return await original(self, session_id, window, **kwargs)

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
        if "messages" in args[3]:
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

    async def flaky_summarize(self, session_id, window, **kwargs):
        nonlocal attempts
        attempts += 1
        if window[0].text == "毒丸窗口":
            raise RuntimeError("bad json")
        return await original(self, session_id, window, **kwargs)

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
    from src.maisaka.memory import person_profile as pp_module
    from src.maisaka.memory import chat_memory as cm_module

    fake_cfg = SimpleNamespace(chat_memory=SimpleNamespace(enabled=True, window_max_messages=20))
    monkeypatch.setattr(pp_module, "global_config", fake_cfg)
    monkeypatch.setattr(hi_module, "global_config", fake_cfg)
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
    monkeypatch.setattr(hi_module, "find_messages", lambda **kwargs: [anchor])
    injector = hi_module.HeuristicMemoryInjector()
    monkeypatch.setattr(injector, "_build_self_reply_history_section", AsyncMock(return_value=""))
    recall_msg = await injector.build_injection_message(session_id=SID, anchor_message=anchor, source_messages=[anchor])
    assert "爬山忘带鞋" in recall_msg
    recall_mock.assert_awaited_once()

    assert builtin_tool._get_query_memory_tool_spec().enabled
    assert builtin_tool._get_query_person_profile_tool_spec().enabled
    assert builtin_tool._get_manage_memory_tool_spec().enabled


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


def test_common_tools_are_registered_as_visible() -> None:
    from src.maisaka import builtin_tool

    entries = {entry.name: entry for entry in builtin_tool.BUILTIN_TOOL_ENTRIES}
    assert entries["query_chat_history"].visibility == "visible"
    assert entries["view_forward_message"].visibility == "visible"
    assert entries["query_memory"].visibility == "visible"
    assert entries["query_person_profile"].visibility == "visible"
    assert entries["manage_memory"].visibility == "visible"


@pytest.mark.asyncio
async def test_chat_memory_query_memory_and_person_profile_tools(cfg, monkeypatch, store):
    from src.core.tooling import ToolExecutionResult, ToolInvocation
    from src.maisaka.builtin_tool import query_memory as qm_module
    from src.maisaka.builtin_tool import query_person_profile as qp_module
    from src.maisaka.memory.chat_memory.service import ChatMemoryService, _Runtime

    service = ChatMemoryService()
    runtime_obj = _Runtime(store, cfg)
    service._runtime = runtime_obj
    try:
        with store.transaction() as db:
            comp_id = store.insert(
                db,
                "compartments",
                dict(
                    session_id=SID,
                    seq=1,
                    start_ts=timestamp_text(TS - 3600),
                    end_ts=timestamp_text(TS),
                    participants_json='{"u1": "蛋白", "u2": "夜星"}',
                    title="羽毛球约球",
                    p1="蛋白和夜星约了周六去奥体中心打羽毛球",
                    p2="约周六奥体打球",
                    p4="约打球",
                    importance=70,
                    msg_count=20,
                    created_at=TS,
                ),
            )
            store._write_fts(db, "compartment", comp_id, SID, "羽毛球约球 蛋白和夜星约了周六去奥体中心打羽毛球")
            pm_core_id = store.insert(
                db,
                "person_memories",
                dict(
                    session_id=SID,
                    person_id="u1",
                    person_name="蛋白",
                    category="CORE",
                    content="蛋白常驻成都，喜欢打羽毛球",
                    importance=80,
                    seen_count=3,
                    status="active",
                    first_seen_at=timestamp_text(TS - 7200),
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                    provenance_json="[]",
                ),
            )
            store._write_fts(db, "person_memory", pm_core_id, SID, "蛋白 蛋白常驻成都，喜欢打羽毛球")
            pm_banter_id = store.insert(
                db,
                "person_memories",
                dict(
                    session_id=SID,
                    person_id="u1",
                    person_name="蛋白",
                    category="BANTER",
                    content="蛋白上周打球忘带球拍被群友狂笑",
                    importance=65,
                    seen_count=2,
                    status="active",
                    first_seen_at=timestamp_text(TS - 3600),
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                    provenance_json="[]",
                ),
            )
            store._write_fts(db, "person_memory", pm_banter_id, SID, "蛋白 蛋白上周打球忘带球拍被群友狂笑")
            lore_id = store.insert(
                db,
                "group_lore",
                dict(
                    session_id=SID,
                    title="空手羽神",
                    content="群里管打球忘带拍叫空手羽神",
                    importance=75,
                    seen_count=4,
                    status="active",
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                ),
            )
            store._write_fts(db, "group_lore", lore_id, SID, "空手羽神 群里管打球忘带拍叫空手羽神")

        set_embeddings(monkeypatch)
        monkeypatch.setattr(qm_module, "chat_memory_service", service)
        monkeypatch.setattr(qp_module, "chat_memory_service", service)

        tool_ctx = SimpleNamespace(
            runtime=SimpleNamespace(session_id=SID, log_prefix="[test]"),
            build_success_result=lambda name, content, structured_content=None, metadata=None: ToolExecutionResult(
                tool_name=name,
                success=True,
                content=content,
                structured_content=structured_content,
                metadata=metadata or {},
            ),
            build_failure_result=lambda name, error, structured_content=None: ToolExecutionResult(
                tool_name=name,
                success=False,
                content=error,
                error_message=error,
                structured_content=structured_content,
            ),
        )

        # 1. Semantic/FTS search with person filter
        res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_memory", arguments={"query": "羽毛球", "person_name": "蛋白"}),
        )
        assert res.success is True
        assert "羽毛球" in res.content
        assert res.metadata.get("replyer_memory_reference")

        # 2. Group lore browse without query
        lore_res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_memory", arguments={"target_type": "group_lore"}),
        )
        assert lore_res.success is True
        assert "空手羽神" in lore_res.content

        # 3. Time-range compartment browse
        day_str = datetime.fromtimestamp(TS).strftime("%Y/%m/%d")
        time_res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="query_memory",
                arguments={"mode": "time", "time_start": day_str, "time_end": day_str},
            ),
        )
        assert time_res.success is True
        assert "羽毛球约球" in time_res.content

        # 4. Person filter miss falls back to full-session query
        fb_res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_memory", arguments={"query": "空手羽神", "person_name": "不存在的人"}),
        )
        assert fb_res.success is True
        assert fb_res.structured_content["fallback_applied"] is True
        assert "空手羽神" in fb_res.content

        # 5. Person profile lookup
        prof_res = await qp_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_person_profile", arguments={"person_name": "蛋白"}),
        )
        assert prof_res.success is True
        assert "核心背景 CORE" in prof_res.content
        assert "常驻成都" in prof_res.content
        assert "忘带球拍" in prof_res.content

        # 6. Unknown person profile returns graceful empty result
        miss_res = await qp_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_person_profile", arguments={"person_name": "查无此人"}),
        )
        assert miss_res.success is True
        assert miss_res.structured_content["found"] is False

        # 7. Browse with person_name & target_type="all" covers person_memory + compartment
        browse_all = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(tool_name="query_memory", arguments={"person_name": "蛋白", "limit": 6}),
        )
        assert browse_all.success is True
        hit_types = {h["target_type"] for h in browse_all.structured_content["hits"]}
        assert {"person_memory", "compartment"}.issubset(hit_types)

        # 8. Date filtering is applied in SQL before LIMIT (older matching memory not truncated by newer ones)
        old_ts = TS - 10 * 86400
        with store.transaction() as db:
            old_id = store.insert(
                db,
                "person_memories",
                dict(
                    session_id=SID,
                    person_id="u1",
                    person_name="蛋白",
                    category="BANTER",
                    content="蛋白十天前立flag早起跑步",
                    importance=40,
                    seen_count=1,
                    status="active",
                    first_seen_at=timestamp_text(old_ts),
                    last_seen_at=timestamp_text(old_ts),
                    updated_at=timestamp_text(old_ts),
                    provenance_json="[]",
                ),
            )
            for idx in range(25):
                store.insert(
                    db,
                    "person_memories",
                    dict(
                        session_id=SID,
                        person_id="u1",
                        person_name="蛋白",
                        category="BANTER",
                        content=f"蛋白近期水群记录{idx}",
                        importance=90,
                        seen_count=5,
                        status="active",
                        first_seen_at=timestamp_text(TS),
                        last_seen_at=timestamp_text(TS),
                        updated_at=timestamp_text(TS),
                        provenance_json="[]",
                    ),
                )
        old_day = datetime.fromtimestamp(old_ts).strftime("%Y/%m/%d")
        old_res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="query_memory",
                arguments={
                    "target_type": "person_memory",
                    "person_name": "蛋白",
                    "time_start": old_day,
                    "time_end": old_day,
                },
            ),
        )
        assert old_res.success is True
        assert any(h["id"] == old_id for h in old_res.structured_content["hits"])

        # 9. Supplemented person memory gets real vector score in vector-only mode
        store.upsert_embedding("person_memory", pm_core_id, SID, "test-embed", [1.0, 0.0, 0.0, 0.0])
        store.upsert_embedding("group_lore", lore_id, SID, "test-embed", [1.0, 0.0, 0.0, 0.0])
        monkeypatch.setattr(runtime_obj.cfg.rerank, "enabled", False)
        monkeypatch.setattr(
            store,
            "search_vector",
            lambda sid, model_id, vec, lim: {("group_lore", lore_id): 0.99},
        )
        monkeypatch.setattr(
            runtime_obj.retriever,
            "_embed_query",
            AsyncMock(return_value=("test-embed", [1.0, 0.0, 0.0, 0.0])),
        )
        vec_res = await qm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="query_memory",
                arguments={"query": "完全不命中fts的词xyz", "person_name": "蛋白"},
            ),
        )
        assert vec_res.success is True
        assert any(h["id"] == pm_core_id for h in vec_res.structured_content["hits"])
    finally:
        await runtime_obj.close()


@pytest.mark.asyncio
async def test_chat_memory_manage_memory_correct_forget_and_isolation(cfg, monkeypatch, store):
    from src.core.tooling import ToolExecutionResult, ToolInvocation
    from src.maisaka.builtin_tool import manage_memory as mm_module
    from src.maisaka.memory.chat_memory.admin import ChatMemoryAdmin
    from src.maisaka.memory.chat_memory.service import ChatMemoryService, _Runtime

    service = ChatMemoryService()
    runtime_obj = _Runtime(store, cfg)
    service._runtime = runtime_obj
    try:
        with store.transaction() as db:
            comp_id = store.insert(
                db,
                "compartments",
                dict(
                    session_id=SID,
                    seq=1,
                    start_ts=timestamp_text(TS - 1200),
                    end_ts=timestamp_text(TS),
                    participants_json='{"u1": "蛋白"}',
                    title="误记片段",
                    p1="蛋白买了显卡5090",
                    p2="买了5090",
                    p4="买显卡",
                    importance=60,
                    msg_count=10,
                    created_at=TS,
                ),
            )
            store._write_fts(db, "compartment", comp_id, SID, "误记片段 蛋白买了显卡5090")
            pm_id = store.insert(
                db,
                "person_memories",
                dict(
                    session_id=SID,
                    person_id="u1",
                    person_name="蛋白",
                    category="CORE",
                    content="蛋白常驻上海",
                    importance=80,
                    seen_count=2,
                    status="active",
                    first_seen_at=timestamp_text(TS - 3600),
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                    provenance_json="[]",
                ),
            )
            store._write_fts(db, "person_memory", pm_id, SID, "蛋白 蛋白常驻上海")
            other_pm_id = store.insert(
                db,
                "person_memories",
                dict(
                    session_id="other-session",
                    person_id="u9",
                    person_name="路人",
                    category="CORE",
                    content="路人常驻北京",
                    importance=80,
                    seen_count=1,
                    status="active",
                    first_seen_at=timestamp_text(TS),
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                    provenance_json="[]",
                ),
            )
            lore_id = store.insert(
                db,
                "group_lore",
                dict(
                    session_id=SID,
                    title="旧群梗",
                    content="群里误以为周二维护",
                    importance=70,
                    seen_count=2,
                    status="active",
                    last_seen_at=timestamp_text(TS),
                    updated_at=timestamp_text(TS),
                ),
            )
            store._write_fts(db, "group_lore", lore_id, SID, "旧群梗 群里误以为周二维护")

        set_embeddings(monkeypatch)
        monkeypatch.setattr(mm_module, "global_config", SimpleNamespace(chat_memory=SimpleNamespace(enabled=True)))
        monkeypatch.setattr(mm_module, "chat_memory_service", service)

        tool_ctx = SimpleNamespace(
            runtime=SimpleNamespace(session_id=SID, log_prefix="[test]"),
            build_success_result=lambda name, content, structured_content=None, metadata=None: ToolExecutionResult(
                tool_name=name,
                success=True,
                content=content,
                structured_content=structured_content,
                metadata=metadata or {},
            ),
            build_failure_result=lambda name, error, structured_content=None: ToolExecutionResult(
                tool_name=name,
                success=False,
                content=error,
                error_message=error,
                structured_content=structured_content,
            ),
        )

        # 1. Correct person_memory -> FTS & profile reflect new content
        c_pm = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={
                    "action": "correct",
                    "target_type": "person_memory",
                    "memory_id": pm_id,
                    "new_content": "蛋白常驻成都",
                    "reason": "本人纠正城市",
                },
            ),
        )
        assert c_pm.success is True
        assert "蛋白常驻成都" in c_pm.content
        prof = await service.query_person_profile(SID, person_name="蛋白")
        assert prof["people"][0]["core"] == ["蛋白常驻成都"]

        # 2. Correct compartment -> p1/p2/p4 and title updated
        c_comp = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={
                    "action": "correct",
                    "target_type": "compartment",
                    "memory_id": comp_id,
                    "new_title": "显卡讨论",
                    "new_content": "蛋白只是云评5090并没有买",
                },
            ),
        )
        assert c_comp.success is True
        comp_row = store.rows("SELECT title, p1, p2, p4 FROM compartments WHERE id = ?", (comp_id,))[0]
        assert comp_row["title"] == "显卡讨论"
        assert comp_row["p1"] == "蛋白只是云评5090并没有买"
        assert comp_row["p2"] == "蛋白只是云评5090并没有买"

        # 3. Cross-session isolation blocks editing/forgetting another session's memory
        cross_res = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={"action": "forget", "target_type": "person_memory", "memory_id": other_pm_id},
            ),
        )
        assert cross_res.success is False
        assert store.rows("SELECT status FROM person_memories WHERE id = ?", (other_pm_id,))[0]["status"] == "active"

        # 4. Soft-forget person_memory removes it from FTS, embeddings, profile, and search
        f_pm = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={"action": "forget", "target_type": "person_memory", "memory_id": pm_id},
            ),
        )
        assert f_pm.success is True
        assert store.rows("SELECT status FROM person_memories WHERE id = ?", (pm_id,))[0]["status"] == "forgotten"
        assert store.rows("SELECT 1 FROM memory_fts WHERE target_type='person_memory' AND target_id=?", (pm_id,)) == []
        assert (await service.query_person_profile(SID, person_name="蛋白"))["found"] is False
        admin = ChatMemoryAdmin(store)
        default_items, _ = admin.person_memories(SID, None, None, None, "", 1, 20)
        assert all(item["id"] != pm_id for item in default_items)
        forgotten_items, _ = admin.person_memories(SID, None, None, "forgotten", "", 1, 20)
        assert any(item["id"] == pm_id for item in forgotten_items)

        # 5. Restoring forgotten person_memory via ChatMemoryAdmin rebuilds FTS
        restore_mut = admin.set_status("person_memory", pm_id, "active")
        assert len(restore_mut.items) == 1
        assert store.rows("SELECT 1 FROM memory_fts WHERE target_type='person_memory' AND target_id=?", (pm_id,))

        # 6. Soft-forget group_lore & hard-forget compartment (dropping linked pending candidates)
        with store.transaction() as db:
            pc_id = store.insert(
                db,
                "person_candidates",
                dict(
                    session_id=SID,
                    person_id="u1",
                    person_name="蛋白",
                    kind="banter",
                    content="蛋白买了5090",
                    tone_tag="fact",
                    source_compartment_id=comp_id,
                    observed_at=timestamp_text(TS),
                    status="pending",
                    created_at=TS,
                ),
            )
            lc_id = store.insert(
                db,
                "lore_candidates",
                dict(
                    session_id=SID,
                    title="误记梗",
                    content="来自误记片段的候选梗",
                    importance=60,
                    source_compartment_id=comp_id,
                    observed_at=timestamp_text(TS),
                    status="pending",
                    created_at=TS,
                ),
            )

        # Reject float memory_id instead of silently truncating
        bad_id_res = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={"action": "forget", "target_type": "group_lore", "memory_id": float(lore_id) + 0.9},
            ),
        )
        assert bad_id_res.success is False
        assert store.rows("SELECT status FROM group_lore WHERE id = ?", (lore_id,))[0]["status"] == "active"

        f_lore = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={"action": "forget", "target_type": "group_lore", "memory_id": lore_id},
            ),
        )
        assert f_lore.success is True
        assert store.rows("SELECT status FROM group_lore WHERE id = ?", (lore_id,))[0]["status"] == "forgotten"

        f_comp = await mm_module.handle_tool(
            tool_ctx,
            ToolInvocation(
                tool_name="manage_memory",
                arguments={"action": "forget", "target_type": "compartment", "memory_id": comp_id},
            ),
        )
        assert f_comp.success is True
        assert store.rows("SELECT 1 FROM compartments WHERE id = ?", (comp_id,)) == []
        assert store.rows("SELECT status FROM person_candidates WHERE id = ?", (pc_id,))[0]["status"] == "dropped"
        assert store.rows("SELECT status FROM lore_candidates WHERE id = ?", (lc_id,))[0]["status"] == "dropped"
    finally:
        await runtime_obj.close()


@pytest.mark.asyncio
async def test_dream_failure_exponential_backoff(running, monkeypatch):
    from src.maisaka.memory.chat_memory import service as service_module

    runtime = running._runtime
    now = 1000.0
    monkeypatch.setattr(service_module.time, "monotonic", lambda: now)

    async def boom(self, session_id):
        raise ValueError("bad json payload")

    monkeypatch.setattr(service_module.Dreamer, "run", boom)
    expected_delays = [30, 60, 120, 240, 300, 300]
    for expected in expected_delays:
        res = await runtime._start_dream(SID)
        assert res == {"failed": 1}
        assert runtime.retry_after[SID] == pytest.approx(now + expected)

    async def ok(self, session_id):
        return {"added": 0}

    monkeypatch.setattr(service_module.Dreamer, "run", ok)
    assert await runtime._start_dream(SID) == {"added": 0}
    assert SID not in runtime.dream_failures
    assert SID not in runtime.retry_after


def test_admin_enforces_caps_on_create_and_restore(store):
    from src.maisaka.memory.chat_memory.admin import ChatMemoryAdmin

    admin = ChatMemoryAdmin(store, caps=(2, 2, 1))
    m1 = admin.create(
        "person_memory",
        {"session_id": SID, "person_id": "a", "person_name": "甲", "category": "CORE", "content": "一条", "importance": 60},
    )
    m2 = admin.create(
        "person_memory",
        {"session_id": SID, "person_id": "a", "person_name": "甲", "category": "CORE", "content": "二条", "importance": 70},
    )
    m3 = admin.create(
        "person_memory",
        {"session_id": SID, "person_id": "a", "person_name": "甲", "category": "CORE", "content": "三条", "importance": 90},
    )
    assert m3.row["status"] == "active"
    statuses = {
        row["id"]: row["status"]
        for row in store.rows("SELECT id, status FROM person_memories WHERE session_id = ? AND person_id = 'a'", (SID,))
    }
    assert statuses == {m1.row["id"]: "archived", m2.row["id"]: "active", m3.row["id"]: "active"}

    # Low-importance lore archived by cap=1 still keeps cold-archive indexing for future recall.
    l1 = admin.create("group_lore", {"session_id": SID, "title": "高分梗", "content": "内容1", "importance": 90})
    l2 = admin.create("group_lore", {"session_id": SID, "title": "低分梗", "content": "内容2", "importance": 40})
    assert l1.row["status"] == "active"
    assert l2.row["status"] == "archived"
    assert l2.items == [(("group_lore", l2.row["id"]), "term: 低分梗\ndefinition: 内容2")]
    restored = admin.set_status("group_lore", l2.row["id"], "active")
    assert restored.row["status"] == "archived"
    assert restored.items == []


def test_decay_eviction_and_passive_fade(store):
    from datetime import timezone

    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)

    def iso(days_ago: int) -> str:
        return (now - timedelta(days=days_ago)).isoformat(timespec="microseconds")

    with store.transaction() as db:
        # BANTER cap=2: stale one-off (imp=70, 50d) loses to fresh (imp=60, 1d) and classic (imp=70, seen=6, 50d).
        stale_banter = store.insert(
            db,
            "person_memories",
            {
                "session_id": SID, "person_id": "a", "person_name": "甲", "category": "BANTER",
                "content": "旧一次性梗", "importance": 70, "seen_count": 1, "status": "active",
                "first_seen_at": iso(50), "last_seen_at": iso(50), "updated_at": iso(50),
            },
        )
        classic_banter = store.insert(
            db,
            "person_memories",
            {
                "session_id": SID, "person_id": "a", "person_name": "甲", "category": "BANTER",
                "content": "高频经典梗", "importance": 70, "seen_count": 6, "status": "active",
                "first_seen_at": iso(90), "last_seen_at": iso(50), "updated_at": iso(50),
            },
        )
        fresh_banter = store.insert(
            db,
            "person_memories",
            {
                "session_id": SID, "person_id": "a", "person_name": "甲", "category": "BANTER",
                "content": "昨天的新梗", "importance": 60, "seen_count": 1, "status": "active",
                "first_seen_at": iso(1), "last_seen_at": iso(1), "updated_at": iso(1),
            },
        )
        # CORE decays very slowly: 180-day imp=80 still beats fresh imp=60, and never passively fades under cap.
        old_core = store.insert(
            db,
            "person_memories",
            {
                "session_id": SID, "person_id": "a", "person_name": "甲", "category": "CORE",
                "content": "长期居住地", "importance": 80, "seen_count": 1, "status": "active",
                "first_seen_at": iso(180), "last_seen_at": iso(180), "updated_at": iso(180),
            },
        )
        weak_core = store.insert(
            db,
            "person_memories",
            {
                "session_id": SID, "person_id": "a", "person_name": "甲", "category": "CORE",
                "content": "次要背景", "importance": 60, "seen_count": 1, "status": "active",
                "first_seen_at": iso(1), "last_seen_at": iso(1), "updated_at": iso(1),
            },
        )
        # group_lore passive fade under cap=10: 120-day imp=60 (score 18 < 25) fades while 1d imp=65 stays active.
        faded_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "古早群梗", "content": "四个月前的一句玩笑",
                "importance": 60, "seen_count": 1, "status": "active",
                "last_seen_at": iso(120), "updated_at": iso(120),
            },
        )
        recent_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "近期群梗", "content": "昨天的新共梗",
                "importance": 65, "seen_count": 1, "status": "active",
                "last_seen_at": iso(1), "updated_at": iso(1),
            },
        )
        store._write_fts(db, "group_lore", faded_lore, SID, "古早群梗 四个月前的一句玩笑")
        archived = store.enforce_caps(db, SID, core=1, banter=2, lore=10, now=now)

    assert archived == 3
    p_status = {row["id"]: row["status"] for row in store.rows("SELECT id, status FROM person_memories")}
    assert p_status == {
        stale_banter: "archived",
        classic_banter: "active",
        fresh_banter: "active",
        old_core: "active",
        weak_core: "archived",
    }
    l_status = {row["id"]: row["status"] for row in store.rows("SELECT id, status FROM group_lore")}
    assert l_status == {faded_lore: "archived", recent_lore: "active"}
    assert store.search_fts(SID, "古早群梗", 5) == [("group_lore", faded_lore)]

    # Hibernating session without explicit `now` uses its own latest timestamp so memories do not rot.
    idle_sid = "idle-group"
    with store.transaction() as db:
        idle_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": idle_sid, "title": "休眠群梗", "content": "半年前聊过的梗",
                "importance": 55, "seen_count": 1, "status": "active",
                "last_seen_at": iso(180), "updated_at": iso(180),
            },
        )
        assert store.enforce_caps(db, idle_sid, core=6, banter=12, lore=24) == 0
    assert store.rows("SELECT status FROM group_lore WHERE id = ?", (idle_lore,))[0][0] == "active"


@pytest.mark.asyncio
async def test_tiered_recall_compartment_decay_and_reactivation(running, monkeypatch):
    from datetime import timezone

    store = running._runtime.store
    running._runtime.cfg.max_group_lore = 1
    now = datetime.now(timezone.utc)

    def iso(days_ago: int) -> str:
        return (now - timedelta(days=days_ago)).isoformat(timespec="microseconds")

    with store.transaction() as db:
        active_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "旧活跃梗", "content": "两个月前的奶茶梗",
                "importance": 65, "seen_count": 1, "status": "active",
                "last_seen_at": iso(50), "updated_at": iso(50),
            },
        )
        archived_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "烧烤老梗", "content": "陈烧烤其实没有烧烤",
                "importance": 70, "seen_count": 1, "status": "archived",
                "last_seen_at": iso(70), "updated_at": iso(70),
            },
        )
        old_comp = store.insert(
            db,
            "compartments",
            {
                "session_id": SID, "seq": 1, "start_ts": iso(95), "end_ts": iso(95),
                "participants_json": "{}", "title": "三个月前闲聊烧烤",
                "p1": "大家随口提了一嘴烧烤", "p2": "随口提烧烤", "p4": "提烧烤",
                "importance": 50, "msg_count": 10, "created_at": time.time() - 95 * 86400,
            },
        )
        fresh_comp = store.insert(
            db,
            "compartments",
            {
                "session_id": SID, "seq": 2, "start_ts": iso(2), "end_ts": iso(2),
                "participants_json": "{}", "title": "前天约烧烤",
                "p1": "大家前天商量周末去吃烧烤", "p2": "商量周末吃烧烤", "p4": "约烧烤",
                "importance": 50, "msg_count": 10, "created_at": time.time() - 2 * 86400,
            },
        )
    for target_type, row_id, text in [
        ("group_lore", active_lore, "旧活跃梗 两个月前的奶茶梗"),
        ("group_lore", archived_lore, "烧烤老梗 陈烧烤其实没有烧烤"),
        ("compartment", old_comp, "三个月前闲聊烧烤 大家随口提了一嘴烧烤"),
        ("compartment", fresh_comp, "前天约烧烤 大家前天商量周末去吃烧烤"),
    ]:
        store.upsert_fts(target_type, row_id, SID, text)
        store.upsert_embedding(target_type, row_id, SID, "test-model", [1.0, 0.0])

    set_embeddings(monkeypatch)

    # 1) Tiered thresholds + compartment age penalty:
    # archived_lore=0.71 (<0.72) filtered, old_comp=0.66 (-0.06 -> 0.60 < 0.63) filtered, fresh_comp=0.66 passes.
    async def rank_mid(query, docs):
        scores = []
        for doc in docs:
            if "陈烧烤" in doc:
                scores.append(0.71)
            elif "随口提了一嘴" in doc:
                scores.append(0.66)
            elif "前天商量" in doc:
                scores.append(0.66)
            else:
                scores.append(0.40)
        return scores

    monkeypatch.setattr(running._runtime.retriever.reranker, "rerank", rank_mid)
    preview_mid = await running.recall_preview(SID, "周末去吃陈烧烤")
    assert "陈烧烤" not in preview_mid["injection"]
    assert "随口提了一嘴" not in preview_mid["injection"]
    assert "前天商量周末去吃烧烤" in preview_mid["injection"]

    # 2) Preview with high score (0.85) recalls [过往群梗] but MUST NOT mutate DB status.
    async def rank_high(query, docs):
        return [0.85 if "陈烧烤" in doc else 0.40 for doc in docs]

    monkeypatch.setattr(running._runtime.retriever.reranker, "rerank", rank_high)
    preview_high = await running.recall_preview(SID, "陈烧烤真的没有烧烤吗")
    assert "[过往群梗] 烧烤老梗 · 陈烧烤其实没有烧烤" in preview_high["injection"]
    assert store.rows("SELECT status, seen_count FROM group_lore WHERE id = ?", (archived_lore,))[0][0] == "archived"

    # 3) Live recall with high score (0.85 >= 0.78) reactivates archived_lore and rotates stale active_lore out (cap=1).
    anchor = message("陈烧烤真的没有烧烤吗")
    recalled = await running.build_recall_injection(session_id=SID, anchor_message=anchor)
    assert "[过往群梗] 烧烤老梗 · 陈烧烤其实没有烧烤" in recalled
    rows = {
        row["id"]: (row["status"], row["seen_count"])
        for row in store.rows("SELECT id, status, seen_count FROM group_lore")
    }
    assert rows[archived_lore] == ("active", 2)
    assert rows[active_lore][0] == "archived"


@pytest.mark.asyncio
async def test_dreamer_reactivates_matched_archived_memory(store, cfg, monkeypatch):
    set_embeddings(monkeypatch)
    with store.transaction() as db:
        archived_person = add_person(store, db, "a", "BANTER", "忘带登山鞋被嘲笑[梗]", status="archived")
        unrelated_person = add_person(store, db, "a", "BANTER", "半夜吃螺蛳粉[梗]", status="archived")
        archived_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "陈烧烤梗", "content": "陈烧烤其实没有烧烤",
                "importance": 70, "seen_count": 2, "status": "archived",
                "last_seen_at": "2026-01-01", "updated_at": "2026-01-01",
            },
        )
        unrelated_lore = store.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "奶茶梗", "content": "摇奶茶要手摇",
                "importance": 70, "seen_count": 1, "status": "archived",
                "last_seen_at": "2026-01-01", "updated_at": "2026-01-01",
            },
        )
    store.upsert_fts("person_memory", archived_person, SID, "昵称a 忘带登山鞋被嘲笑[梗]")
    store.upsert_fts("person_memory", unrelated_person, SID, "昵称a 半夜吃螺蛳粉[梗]")
    store.upsert_fts("group_lore", archived_lore, SID, "陈烧烤梗 陈烧烤其实没有烧烤")
    store.upsert_fts("group_lore", unrelated_lore, SID, "奶茶梗 摇奶茶要手摇")

    with store.transaction() as db:
        p_cand = store.insert(
            db,
            "person_candidates",
            {
                "session_id": SID, "person_id": "a", "person_name": "昵称a", "kind": "banter",
                "content": "又一次忘带登山鞋", "tone_tag": "joke", "source_compartment_id": 10,
                "observed_at": timestamp_text(TS + 100), "created_at": TS + 100,
            },
        )
        l_cand = store.insert(
            db,
            "lore_candidates",
            {
                "session_id": SID, "title": "陈烧烤", "content": "群里又在玩陈烧烤没有烧烤的梗",
                "importance": 75, "source_compartment_id": 10,
                "observed_at": timestamp_text(TS + 100), "created_at": TS + 100,
            },
        )

    seen_existing_ids: dict[str, set[int]] = {}

    def plan(args):
        payload = args[3]
        if "person_id" in payload["candidates"][0]:
            seen_existing_ids["person"] = {row["id"] for row in payload["existing"]}
            return {"operations": [{"action": "KEEP", "target_id": archived_person, "candidate_ids": [p_cand]}]}
        seen_existing_ids["lore"] = {row["id"] for row in payload["existing"]}
        return {
            "operations": [
                {
                    "action": "UPDATE",
                    "target_id": archived_lore,
                    "candidate_ids": [l_cand],
                    "title": "陈烧烤梗",
                    "content": "陈烧烤其实没有烧烤，群里反复玩梗",
                    "importance": 78,
                }
            ]
        }

    set_llm(monkeypatch, plan)
    stats = await Dreamer(store, cfg).run(SID)
    assert stats["kept"] == 1 and stats["updated"] == 1 and stats["added"] == 0
    # Only FTS-matched archived rows were passed to Dreamer; unrelated archived rows were omitted to save tokens.
    assert seen_existing_ids["person"] == {archived_person}
    assert seen_existing_ids["lore"] == {archived_lore}
    p_row = store.rows("SELECT status, seen_count FROM person_memories WHERE id = ?", (archived_person,))[0]
    assert (p_row["status"], p_row["seen_count"]) == ("active", 2)
    l_row = store.rows("SELECT status, seen_count, content FROM group_lore WHERE id = ?", (archived_lore,))[0]
    assert (l_row["status"], l_row["seen_count"]) == ("active", 3)
    assert "反复玩梗" in l_row["content"]


@pytest.mark.asyncio
async def test_codex_review_edge_cases_fts_backfill_and_concurrent_reactivation(tmp_path, cfg, monkeypatch):
    from datetime import timezone

    db_path = tmp_path / "legacy.db"
    legacy = ChatMemoryStore(db_path)
    with legacy.transaction() as db:
        lore_id = legacy.insert(
            db,
            "group_lore",
            {
                "session_id": SID, "title": "旧版归档群梗", "content": "旧版归档时删除了FTS索引",
                "importance": 70, "seen_count": 1, "status": "archived",
                "last_seen_at": "2026-01-01", "updated_at": "2026-01-01",
            },
        )
        # Flood 20 active compartments with the same keyword to verify SQL-level filtering before LIMIT.
        for idx in range(20):
            cid = legacy.insert(
                db,
                "compartments",
                {
                    "session_id": SID, "seq": idx + 1, "start_ts": "2026-02-01", "end_ts": "2026-02-01",
                    "participants_json": "{}", "title": f"旧版归档群梗讨论{idx}",
                    "p1": "大家聊旧版归档群梗", "p2": "聊群梗", "p4": "群梗",
                    "importance": 50, "msg_count": 5, "created_at": TS + idx,
                },
            )
            legacy._write_fts(db, "compartment", cid, SID, f"旧版归档群梗讨论{idx} 大家聊旧版归档群梗")
    # Simulate legacy DB where archived group_lore has no FTS row yet.
    assert not legacy.rows("SELECT 1 FROM memory_fts WHERE target_type='group_lore' AND target_id=?", (lore_id,))
    legacy.close()

    # Reopening automatically backfills missing FTS idempotently.
    reopened = ChatMemoryStore(db_path)
    try:
        assert len(reopened.rows("SELECT 1 FROM memory_fts WHERE target_type='group_lore' AND target_id=?", (lore_id,))) == 1
        hits = reopened.search_archived_fts(SID, "group_lore", "旧版归档群梗", 3)
        assert [row["id"] for row in hits] == [lore_id]

        # Concurrent live reactivation during Dreamer LLM call must not lose seen_count or roll back last_seen_at.
        set_embeddings(monkeypatch)
        with reopened.transaction() as db:
            cand_id = reopened.insert(
                db,
                "lore_candidates",
                {
                    "session_id": SID, "title": "旧版归档群梗", "content": "又提到了旧版归档群梗",
                    "importance": 75, "source_compartment_id": 1,
                    "observed_at": "2026-02-10T00:00:00+00:00", "created_at": TS + 100,
                },
            )

        live_ts = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

        def plan_with_concurrent_reactivation(_args):
            # Simulate live recall reactivating lore_id while Dreamer waits for LLM response.
            reopened.reactivate_memories(SID, [("group_lore", lore_id)], 6, 12, 24, now=live_ts)
            return {"operations": [{"action": "KEEP", "target_id": lore_id, "candidate_ids": [cand_id]}]}

        set_llm(monkeypatch, plan_with_concurrent_reactivation)
        stats = await Dreamer(reopened, cfg).run(SID)
        assert stats["kept"] == 1
        row = reopened.rows("SELECT status, seen_count, last_seen_at FROM group_lore WHERE id = ?", (lore_id,))[0]
        assert row["status"] == "active"
        # 1 initial + 1 live reactivation + 1 Dreamer candidate = 3 (not overwritten back to 2)
        assert row["seen_count"] == 3
        assert row["last_seen_at"] == live_ts.isoformat(timespec="microseconds")
    finally:
        reopened.close()
