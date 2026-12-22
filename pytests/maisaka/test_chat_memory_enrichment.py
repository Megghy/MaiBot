from __future__ import annotations

from types import SimpleNamespace
import json

import pytest

from src.maisaka.memory.chat_memory import enrichment
from src.maisaka.memory.chat_memory.store import ChatMemoryStore
from src.web_search.models import SearchHit, SearchResult

SID = "enrichment-group"


@pytest.fixture
def store(tmp_path):
    memory = ChatMemoryStore(tmp_path / "enrichment.db")
    yield memory
    memory.close()


@pytest.fixture
def cfg():
    return SimpleNamespace(web_enrichment_enabled=True, web_enrichment_daily_limit=5, historian_task_name="memory")


def add_lore(store, *, title="异鼠", kind="meme", origin="", confidence=0.5, enriched_at=""):
    values = {
        "session_id": SID,
        "title": title,
        "content": "群友对土拨鼠梗图的称呼",
        "kind": kind,
        "origin": origin,
        "confidence": confidence,
        "aliases_json": json.dumps(["AI土拨鼠"], ensure_ascii=False),
        "keywords_json": "[]",
        "visual_cues_json": json.dumps(["咧嘴土拨鼠", "得吃哈哈币"], ensure_ascii=False),
        "usage_example": "",
        "importance": 60,
        "seen_count": 1,
        "status": "active",
        "last_seen_at": "2026-12-22T00:00:00+00:00",
        "updated_at": "2026-12-22T00:00:00+00:00",
        "enrichment_status": "",
        "enriched_at": enriched_at,
    }
    with store.transaction() as db:
        row_id = store.insert(db, "group_lore", values)
    return dict(store.rows("SELECT * FROM group_lore WHERE id = ?", (row_id,))[0])


class FakeWebService:
    def __init__(self, results=None):
        self.calls = []
        self.results = results or [SearchHit("异鼠出处", "https://example.com", "来源说明", "释义说明")]

    async def execute(self, config, invocation):
        self.calls.append(invocation)
        return SearchResult(query=invocation.arguments["query"], results=self.results)


def response(matched=True):
    return {
        "matched": matched,
        "origin": "《三角洲行动》梗图",
        "content": "群友用异鼠称呼咧嘴土拨鼠梗图",
        "aliases": ["异鼠图"],
        "keywords": ["土拨鼠"],
        "confidence": 0.92,
    }


@pytest.mark.asyncio
async def test_matched_enrichment_updates_fields_and_reindexes(store, cfg, monkeypatch):
    row = add_lore(store)
    service = FakeWebService()

    async def request(*args):
        assert args[0] == cfg.historian_task_name
        assert args[1] == "chat_memory_enrich"
        return response()

    monkeypatch.setattr(enrichment, "request_json", request)
    config = SimpleNamespace(enabled=True)

    result = await enrichment.enrich_lore_row(store, cfg, SID, row, web_service=service, web_config=config)

    assert result["enriched"] is True
    assert result["status"] == "enriched"
    assert result["row"]["origin"] == "《三角洲行动》梗图"
    assert result["row"]["confidence"] == 0.92
    assert result["row"]["aliases"] == ["AI土拨鼠", "异鼠图"]
    assert service.calls[0].arguments["max_results"] == 5
    indexed = store.rows("SELECT text FROM memory_fts WHERE target_type = 'group_lore' AND target_id = ?", (row["id"],))
    assert "三角" in indexed[0]["text"]


@pytest.mark.asyncio
async def test_no_match_only_updates_status_and_utc_timestamp(store, cfg, monkeypatch):
    row = add_lore(store)
    before = row["content"]
    async def request(*args):
        return {"matched": False}

    monkeypatch.setattr(enrichment, "request_json", request)
    result = await enrichment.enrich_lore_row(
        store, cfg, SID, row, web_service=FakeWebService(), web_config=SimpleNamespace(enabled=True)
    )

    assert result["status"] == "no_match"
    assert result["row"]["content"] == before
    assert result["row"]["enriched_at"].endswith("+00:00")


@pytest.mark.asyncio
async def test_daily_limit_uses_group_lore_enriched_at(store, cfg, monkeypatch):
    cfg.web_enrichment_daily_limit = 1
    monkeypatch.setattr(enrichment, "_utc_today", lambda: "2026-12-22")
    add_lore(store, title="已有补全", enriched_at="2026-12-22T01:00:00+00:00", kind="slang")
    row = add_lore(store)

    result = await enrichment.enrich_lore_row(
        store, cfg, SID, row, web_service=FakeWebService(), web_config=SimpleNamespace(enabled=True)
    )

    assert result["status"] == "daily_limit"
    assert result["row"]["enriched_at"] == ""


@pytest.mark.asyncio
async def test_pending_is_limited_filtered_and_continues_after_error(store, cfg, monkeypatch):
    rows = [add_lore(store, title=f"梗{i}") for i in range(3)]
    calls = []

    async def enrich_one(memory, config, session_id, row):
        calls.append(row["id"])
        if row["id"] == rows[1]["id"]:
            raise RuntimeError("expected per-row failure")
        return {"enriched": True, "status": "enriched", "row": row}

    monkeypatch.setattr(enrichment, "enrich_lore_row", enrich_one)

    await enrichment.enrich_pending(store, cfg, SID, [rows[1]["id"], rows[2]["id"], rows[0]["id"]])

    assert calls == [rows[2]["id"], rows[1]["id"]]


def test_query_uses_title_and_short_visual_cues_without_pii():
    row = {
        "title": "异鼠",
        "visual_cues": ["咧嘴土拨鼠", "得吃哈哈币", "多余线索"],
    }

    query = enrichment.build_enrichment_query(row)

    assert query == "异鼠 咧嘴土拨鼠 得吃哈哈币 梗 出处"
    assert len(query) <= 100
    assert "13800138000" not in enrichment.build_enrichment_query({"title": "13800138000", "visual_cues": []})


@pytest.mark.asyncio
async def test_disabled_and_force_requires_enabled_web_config(store, cfg):
    row = add_lore(store)
    cfg.web_enrichment_enabled = False

    ordinary = await enrichment.enrich_lore_row(
        store, cfg, SID, row, web_service=FakeWebService(), web_config=SimpleNamespace(enabled=True)
    )
    forced = await enrichment.enrich_lore_row(
        store, cfg, SID, row, force=True, web_service=FakeWebService(), web_config=SimpleNamespace(enabled=False)
    )

    assert ordinary["status"] == "skipped"
    assert forced["status"] == "disabled"
