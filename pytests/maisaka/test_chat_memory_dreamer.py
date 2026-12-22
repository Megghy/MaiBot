from unittest.mock import AsyncMock
import json

import pytest

from src.config.official_configs import ChatMemoryConfig
from src.maisaka.memory.chat_memory import dreamer
from src.maisaka.memory.chat_memory.dreamer import Dreamer
from src.maisaka.memory.chat_memory.store import ChatMemoryStore


@pytest.mark.asyncio
async def test_dreamer_reviews_dirty_lore_without_candidates(tmp_path, monkeypatch):
    store = ChatMemoryStore(tmp_path / "memory.db")
    try:
        with store.transaction() as db:
            lore_id = store.insert(
                db,
                "group_lore",
                {
                    "session_id": "group-a",
                    "title": "异鼠",
                    "content": "很长的旧释义",
                    "importance": 60,
                    "seen_count": 1,
                    "status": "active",
                    "last_seen_at": "2026-12-22T00:00:00+00:00",
                    "updated_at": "2026-12-22T00:00:00+00:00",
                    "canonical_key": "异鼠",
                    "kind": "meme",
                    "aliases_json": json.dumps(["AI土拨鼠"], ensure_ascii=False),
                    "visual_cues_json": json.dumps(["咧嘴"], ensure_ascii=False),
                    "usage_example": "dy都是异鼠",
                    "confidence": 0.8,
                    "needs_review": 1,
                    "provenance_json": "[]",
                },
            )

        async def review(task_name, request_type, session_id, system, payload):
            assert payload["candidates"] == []
            assert payload["existing"][0]["id"] == lore_id
            return {
                "operations": [
                    {
                        "action": "UPDATE",
                        "target_id": lore_id,
                        "candidate_ids": [],
                        "title": "异鼠",
                        "content": "《三角洲行动》AI土拨鼠梗图的群内称呼",
                        "kind": "meme",
                        "aliases": ["AI土拨鼠"],
                        "visual_cues": ["咧嘴"],
                        "usage_example": "dy都是异鼠",
                        "confidence": 0.9,
                        "importance": 70,
                    }
                ]
            }

        monkeypatch.setattr(dreamer, "request_json", review)
        monkeypatch.setattr(dreamer, "index_embeddings", AsyncMock())
        stats = await Dreamer(store, ChatMemoryConfig()).run("group-a")

        row = store.rows("SELECT * FROM group_lore WHERE id = ?", (lore_id,))[0]
        indexed = store.rows(
            "SELECT text FROM memory_fts WHERE target_type = 'group_lore' AND target_id = ?", (lore_id,)
        )[0]["text"]
        assert stats["updated"] == 1
        assert row["needs_review"] == 0
        assert row["content"] == "《三角洲行动》AI土拨鼠梗图的群内称呼"
        assert "土拨" in indexed
        assert "definition" in indexed
    finally:
        store.close()


@pytest.mark.asyncio
async def test_dreamer_merges_lore_aliases_and_preserves_provenance(tmp_path, monkeypatch):
    store = ChatMemoryStore(tmp_path / "memory.db")
    try:
        with store.transaction() as db:
            ids = []
            for title, source in (("异鼠", 1), ("AI土拨鼠", 2)):
                ids.append(
                    store.insert(
                        db,
                        "group_lore",
                        {
                            "session_id": "group-a",
                            "title": title,
                            "content": "群聊中对同一梗图的称呼",
                            "importance": 60,
                            "seen_count": 2,
                            "status": "active",
                            "last_seen_at": "2026-12-22T00:00:00+00:00",
                            "updated_at": "2026-12-22T00:00:00+00:00",
                            "canonical_key": title,
                            "kind": "meme",
                            "aliases_json": "[]",
                            "visual_cues_json": "[]",
                            "usage_example": "",
                            "confidence": 0.8,
                            "needs_review": 1,
                            "provenance_json": json.dumps([source]),
                        },
                    )
                )

        async def merge(task_name, request_type, session_id, system, payload):
            assert payload["candidates"] == []
            return {
                "operations": [
                    {
                        "action": "MERGE",
                        "target_id": ids[0],
                        "source_ids": [ids[1]],
                        "candidate_ids": [],
                        "title": "异鼠",
                        "content": "群聊中对同一梗图的称呼",
                        "kind": "meme",
                        "aliases": ["AI土拨鼠"],
                        "visual_cues": [],
                        "usage_example": "",
                        "confidence": 0.8,
                        "importance": 60,
                    }
                ]
            }

        monkeypatch.setattr(dreamer, "request_json", merge)
        monkeypatch.setattr(dreamer, "index_embeddings", AsyncMock())
        stats = await Dreamer(store, ChatMemoryConfig()).run("group-a")

        rows = store.rows("SELECT * FROM group_lore ORDER BY id")
        assert stats["merged"] == 1
        assert [row["id"] for row in rows] == [ids[0]]
        assert json.loads(rows[0]["aliases_json"]) == ["AI土拨鼠"]
        assert json.loads(rows[0]["provenance_json"]) == [1, 2]
        assert store.rows(
            "SELECT count(*) FROM memory_fts WHERE target_type = 'group_lore' AND target_id = ?", (ids[1],)
        )[0][0] == 0
    finally:
        store.close()
