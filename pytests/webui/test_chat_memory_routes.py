from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest_asyncio

from src.config.official_configs import ChatMemoryConfig
from src.maisaka.memory.chat_memory import service as service_module
from src.maisaka.memory.chat_memory.historian import timestamp_text
from src.maisaka.memory.chat_memory.retriever import Retriever
from src.maisaka.memory.chat_memory import retriever as retriever_module
from src.maisaka.memory.chat_memory.store import ChatMemoryStore
from src.webui.dependencies import require_auth
from src.webui.routers import chat_memory as router_module

SID = "test-group"


class EmptyDbSession:
    def exec(self, statement):
        return SimpleNamespace(all=lambda: [])


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    store = ChatMemoryStore(tmp_path / "chat-memory.db")
    cfg = ChatMemoryConfig(enabled=True, db_path=str(store.path))
    runtime = service_module._Runtime(store, cfg)
    service_module.chat_memory_service._runtime = runtime
    monkeypatch.setattr(router_module, "get_db_session", lambda: nullcontext(EmptyDbSession()))
    monkeypatch.setattr(router_module, "index_embeddings", _index_embeddings)
    app = FastAPI()
    app.include_router(router_module.router, prefix="/api/webui")
    app.dependency_overrides[require_auth] = lambda: "test"
    client = TestClient(app)
    yield client, store, runtime
    client.close()
    service_module.chat_memory_service._runtime = None
    await runtime.close()


async def _index_embeddings(store, cfg, session_id, items):
    for key, _text in items:
        store.upsert_embedding(*key, session_id, "test-model", [1.0, 0.0])


def _seed_compartment(store: ChatMemoryStore) -> int:
    with store.transaction() as db:
        return store.insert(db, "compartments", {
            "session_id": SID, "seq": 1, "start_ts": timestamp_text(1_700_000_000),
            "end_ts": timestamp_text(1_700_000_001), "participants_json": '{"a":"阿甲"}',
            "title": "周末爬山", "p1": "阿甲去爬山", "p2": "周末安排", "p4": "爬山梗",
            "importance": 50, "msg_count": 2, "created_at": 1_700_000_001,
        })


def _assert_indexes(store: ChatMemoryStore, target_type: str, row_id: int, expected: bool) -> None:
    fts = store.rows("SELECT 1 FROM memory_fts WHERE target_type = ? AND target_id = ?", (target_type, row_id))
    vectors = store.rows("SELECT 1 FROM memory_embeddings WHERE target_type = ? AND target_id = ?", (target_type, row_id))
    assert bool(fts) is expected
    assert bool(vectors) is expected


def test_status_and_disabled(api, monkeypatch):
    client, store, _runtime = api
    response = client.get("/api/webui/chat-memory/status")
    assert response.status_code == 200
    assert response.json()["enabled"] is True
    service_module.chat_memory_service._runtime = None
    disabled = client.get("/api/webui/chat-memory/status").json()
    assert disabled["enabled"] is False
    assert disabled["stats"] == {}
    assert disabled["db_path"].endswith("chat_memory.db")
    for method, path in (("get", "/sessions"), ("get", "/compartments?session_id=x"),
                         ("get", "/people?session_id=x"), ("get", "/person-memories?session_id=x"),
                         ("get", "/lore?session_id=x"), ("get", "/candidates?session_id=x"),
                         ("post", "/recall-preview"), ("post", "/person-memories"), ("patch", "/person-memories/1"),
                         ("post", "/person-memories/1/archive"), ("post", "/person-memories/1/restore"),
                         ("delete", "/person-memories/1"), ("post", "/lore"), ("patch", "/lore/1"),
                         ("post", "/lore/1/archive"), ("post", "/lore/1/restore"), ("delete", "/lore/1"),
                         ("patch", "/compartments/1"), ("delete", "/compartments/1"),
                         ("post", "/candidates/person/1/drop"), ("post", "/sessions/x/dream"),
                         ("post", "/sessions/x/flush"), ("delete", "/sessions/x")):
        body = {"session_id": "x", "query": "hello"}
        if path == "/person-memories":
            body = {"session_id": "x", "person_id": "p", "person_name": "n", "category": "CORE", "content": "a"}
        elif path == "/lore":
            body = {"session_id": "x", "title": "t", "content": "a"}
        elif path in ("/person-memories/1", "/lore/1", "/compartments/1"):
            body = {"content": "a"}
        response = client.request(method.upper(), "/api/webui/chat-memory" + path, json=body if method in ("post", "patch") else None)
        assert response.status_code == 409
    service_module.chat_memory_service._runtime = _runtime


def test_reads_and_memory_lifecycle(api):
    client, store, _runtime = api
    compartment_id = _seed_compartment(store)
    created = client.post("/api/webui/chat-memory/person-memories", json={
        "session_id": SID, "person_id": "a", "person_name": "阿甲", "category": "CORE", "content": "喜欢爬山",
    })
    assert created.status_code == 200
    person_id = created.json()["id"]
    _assert_indexes(store, "person_memory", person_id, True)
    assert client.get(f"/api/webui/chat-memory/compartments?session_id={SID}").json()["items"][0]["candidate_counts"] == {"person": 0, "lore": 0}
    assert client.get(f"/api/webui/chat-memory/people?session_id={SID}").json()["items"][0]["person_name"] == "阿甲"
    assert client.get(f"/api/webui/chat-memory/person-memories?session_id={SID}&person_id=a").json()["total"] == 1
    edited = client.patch(f"/api/webui/chat-memory/person-memories/{person_id}", json={"content": "喜欢徒步"})
    assert edited.status_code == 200
    assert store.search_fts(SID, "徒步", 5) == [("person_memory", person_id)]
    archived = client.post(f"/api/webui/chat-memory/person-memories/{person_id}/archive")
    assert archived.json()["status"] == "archived"
    _assert_indexes(store, "person_memory", person_id, True)
    assert client.post(f"/api/webui/chat-memory/person-memories/{person_id}/restore").json()["status"] == "active"
    lore = client.post("/api/webui/chat-memory/lore", json={"session_id": SID, "title": "登山梗", "content": "阿甲忘带水"})
    lore_id = lore.json()["id"]
    assert client.get(f"/api/webui/chat-memory/lore?session_id={SID}").json()["total"] == 1
    client.post(f"/api/webui/chat-memory/lore/{lore_id}/archive")
    _assert_indexes(store, "group_lore", lore_id, True)
    client.post(f"/api/webui/chat-memory/lore/{lore_id}/restore")
    _assert_indexes(store, "group_lore", lore_id, True)
    assert client.patch(f"/api/webui/chat-memory/lore/{lore_id}", json={"title": "徒步梗"}).status_code == 200
    _assert_indexes(store, "group_lore", lore_id, True)
    assert client.delete(f"/api/webui/chat-memory/lore/{lore_id}").json() == {"deleted": 1}
    assert client.delete(f"/api/webui/chat-memory/person-memories/{person_id}").json() == {"deleted": 1}
    _assert_indexes(store, "group_lore", lore_id, False)
    _assert_indexes(store, "person_memory", person_id, False)
    assert client.patch(f"/api/webui/chat-memory/compartments/{compartment_id}", json={"title": "徒步"}).status_code == 200
    assert store.search_fts(SID, "徒步", 5) == [("compartment", compartment_id)]
    assert client.delete(f"/api/webui/chat-memory/compartments/{compartment_id}").json() == {"deleted": 1}


def test_candidates_sessions_and_dream(api):
    client, store, runtime = api
    compartment = _seed_compartment(store)
    with store.transaction() as db:
        candidate_id = store.insert(db, "person_candidates", {
            "session_id": SID, "person_id": "a", "person_name": "阿甲", "kind": "core", "content": "爱爬山",
            "tone_tag": "fact", "source_compartment_id": compartment, "observed_at": timestamp_text(1_700_000_001),
            "created_at": 1_700_000_001,
        })
    rows = client.get(f"/api/webui/chat-memory/candidates?session_id={SID}&kind=person").json()
    assert rows["items"][0]["category"] == "core"
    session = client.get("/api/webui/chat-memory/sessions").json()["items"][0]
    assert session["session_id"] == SID
    assert session["chat_name"] == SID
    assert set(session["runtime"]) == {"buffered_messages", "queued_windows", "summarizing", "dreaming", "window_failures"}
    assert client.post(f"/api/webui/chat-memory/candidates/person/{candidate_id}/drop").json()["status"] == "dropped"
    assert client.post(f"/api/webui/chat-memory/candidates/person/{candidate_id}/drop").status_code == 409
    assert set(client.post(f"/api/webui/chat-memory/sessions/{SID}/dream").json()["result"]) == {
        "added", "updated", "kept", "archived", "promoted", "dropped",
    }


def test_flush_reset_and_recall_preview(api, monkeypatch):
    client, store, runtime = api
    _seed_compartment(store)
    async def embedding_search(_session_id, _query, _limit):
        return {("compartment", 1): 0.9}
    monkeypatch.setattr(Retriever, "_embedding_search", lambda self, session_id, query, limit: embedding_search(session_id, query, limit))
    monkeypatch.setattr(runtime.retriever.reranker, "rerank", lambda query, docs: _rerank_scores(len(docs)))
    preview = client.post("/api/webui/chat-memory/recall-preview", json={"session_id": SID, "query": "爬山安排"})
    assert preview.status_code == 200
    hit = preview.json()["hits"][0]
    assert hit["selected"] is True
    assert hit["id"] == 1
    assert "爬山" in preview.json()["injection"]
    monkeypatch.setattr(retriever_module, "build_focus_query", lambda *_args: "爬山安排")
    assert preview.json()["injection"] == asyncio.run(runtime.retriever.recall(SID, None, [], []))
    runtime.retriever.cfg.rerank.enabled = False
    assert runtime.retriever.cfg.fallback_vector_threshold <= 0.9
    message = SimpleNamespace(session_id=SID, timestamp=1.0, platform="qq", person_id="a", person_name="阿甲", text="消息")
    from src.maisaka.memory.chat_memory.historian import WindowBuffer
    runtime.buffers[SID] = WindowBuffer()
    runtime.buffers[SID].messages.append(message)
    monkeypatch.setattr(runtime, "submit", lambda session_id, windows: runtime.windows[session_id].extend(windows))
    assert client.post(f"/api/webui/chat-memory/sessions/{SID}/flush").json() == {"flushed_messages": 1}
    assert len(runtime.windows[SID]) == 1
    assert client.delete(f"/api/webui/chat-memory/sessions/{SID}").json() == {"reset": True}
    assert runtime.snapshot(SID)["buffered_messages"] == 0
    assert runtime.snapshot(SID)["queued_windows"] == 0
    assert store.get_stats(SID)["compartments"] == 0


async def _rerank_scores(count):
    return [0.9] * count
