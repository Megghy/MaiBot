from __future__ import annotations

from types import SimpleNamespace
import json

import pytest

from src.common.data_models.message_component_data_model import EmojiComponent, ImageComponent
from src.config.official_configs import ChatMemoryConfig
from src.maisaka.memory.chat_memory import historian, prompts
from src.maisaka.memory.chat_memory.historian import Historian, MemoryMessage
from src.maisaka.memory.chat_memory.store import ChatMemoryStore
from src.llm_models.payload_content.context_item import get_item_text

SID = "historian-group"
TS = 1_700_000_000.0


@pytest.fixture
def store(tmp_path):
    memory = ChatMemoryStore(tmp_path / "historian.db")
    yield memory
    memory.close()


@pytest.fixture
def cfg(tmp_path):
    return ChatMemoryConfig(enabled=True, db_path=str(tmp_path / "historian.db"))


def message(text: str, *, uid: str = "member", timestamp: float = TS) -> MemoryMessage:
    return MemoryMessage(SID, timestamp, "qq", uid, f"昵称{uid}", text)


def test_image_description_is_retained_as_memory_message():
    raw = SimpleNamespace(
        session_id=SID,
        timestamp=TS,
        platform="qq",
        processed_plain_text="[图片：站立咧嘴大笑的土拨鼠]",
        message_info=SimpleNamespace(
            user_info=SimpleNamespace(user_id="member", user_cardname="", user_nickname="昵称member")
        ),
    )
    empty = SimpleNamespace(**{**vars(raw), "processed_plain_text": "[图片]"})

    assert MemoryMessage.from_message(raw).text == "[图片：站立咧嘴大笑的土拨鼠]"
    assert MemoryMessage.from_message(empty) is None
    empty.raw_message = SimpleNamespace(components=[ImageComponent(binary_hash="a"), EmojiComponent(binary_hash="b")])
    assert MemoryMessage.from_message(empty).media_refs == (("image", "a"), ("emoji", "b"))


def set_response(monkeypatch, response):
    requests = []

    async def generate(factory, options, *, session_id):
        system, user = factory(None)
        requests.append((get_item_text(system), json.loads(get_item_text(user))))
        return SimpleNamespace(response=json.dumps(response, ensure_ascii=False))

    monkeypatch.setattr(
        prompts, "LLMServiceClient", lambda **kwargs: SimpleNamespace(generate_response_with_context=generate)
    )
    monkeypatch.setattr(historian, "is_bot_self", lambda platform, uid: uid == "bot")
    return requests


def response(*, updates=(), candidates=()):
    return {
        "compartment": {"title": "异鼠梗图", "p1": "群友给土拨鼠图命名为异鼠", "p2": "群友讨论异鼠", "p4": "群友命名异鼠"},
        "person_candidates": [],
        "lore_candidates": list(candidates),
        "lore_updates": list(updates),
    }


@pytest.mark.asyncio
async def test_historian_keeps_image_description_and_overlap_read_only(store, cfg, monkeypatch):
    requests = set_response(monkeypatch, response())
    image = Historian(store, cfg)
    summary = await image.summarize(
        SID,
        [message("dy都是异鼠谁能绷住")],
        overlap_context=[message("[图片：站立咧嘴大笑的土拨鼠]", timestamp=TS - 1)],
    )

    payload = requests[0][1]
    assert payload["messages"][0]["text"] == "dy都是异鼠谁能绷住"
    assert payload["overlap_context"][0]["visual_descriptions"] == ["站立咧嘴大笑的土拨鼠"]
    assert summary.compartment["msg_count"] == 1
    assert summary.compartment["start_ts"] == summary.compartment["end_ts"]


@pytest.mark.asyncio
async def test_window_local_refs_are_resolved_without_exposing_hashes(store, cfg, monkeypatch):
    lore = dict(title="异鼠", content="土拨鼠梗图", kind="meme", confidence=0.92)
    requests = set_response(monkeypatch, response(
        updates=[dict(lore, action="create", media_refs=["img_2", "img_42"])],
        candidates=[dict(lore, title="鼠鼠", media_refs=["img_1"])],
    ))
    current = MemoryMessage(SID, TS, "qq", "a", "甲", "异鼠[图片：站立]", (("image", "hash-current"),))
    previous = MemoryMessage(SID, TS - 1, "qq", "b", "乙", "[表情包：大笑]", (("emoji", "hash-old"),))
    worker = Historian(store, cfg)
    summary = await worker.summarize(SID, [current], overlap_context=[previous])
    data = requests[0][1]
    assert data["messages"][0]["media_refs"] == ["img_1"]
    assert data["overlap_context"][0]["media_refs"] == ["img_2"]
    assert "hash-" not in str(data)
    worker.commit(SID, summary)
    assert [tuple(row) for row in store.rows("SELECT media_type,image_hash,caption FROM lore_visual_assets")] == [
        ("emoji", "hash-old", "大笑")
    ]
    assert json.loads(store.rows("SELECT media_refs_json FROM lore_candidates")[0][0]) == [["image", "hash-current", "站立"]]


@pytest.mark.asyncio
async def test_historian_lore_updates_use_contract_and_commit_directly(store, cfg, monkeypatch):
    payload = {
        "action": "create",
        "title": "异鼠",
        "content": "《三角洲行动》咧嘴土拨鼠梗图的群内称呼",
        "kind": "meme",
        "aliases": ["AI土拨鼠"],
        "visual_cues": ["站立咧嘴大笑", "得吃哈哈币"],
        "usage_example": "dy都是异鼠谁能绷住",
        "confidence": 0.95,
        "importance": 75,
    }
    requests = set_response(monkeypatch, response(updates=[payload]))
    historian_instance = Historian(store, cfg)
    summary = await historian_instance.summarize(
        SID, [message("dy都是异鼠谁能绷住 [图片：咧嘴大笑的土拨鼠]")]
    )
    assert "evidence_ids" not in requests[0][1]
    assert summary.lore_updates[0]["action"] == "create"

    indexed = historian_instance.commit(SID, summary)
    row = store.rows("SELECT * FROM group_lore WHERE session_id = ?", (SID,))[0]
    assert row["title"] == "异鼠"
    assert json.loads(row["aliases_json"]) == ["AI土拨鼠"]
    assert ("group_lore", row["id"]) in dict(indexed)
    assert store.search_fts(SID, "哈哈币", 5) == [("group_lore", row["id"])]

    revise = {**payload, "action": "revise", "target_id": row["id"], "content": "修订后的异鼠释义"}
    set_response(monkeypatch, response(updates=[revise]))
    revised = await historian_instance.summarize(SID, [message("异鼠现在也指群友的新配音梗")])
    historian_instance.commit(SID, revised)
    updated = store.rows("SELECT content, needs_review FROM group_lore WHERE id = ?", (row["id"],))[0]
    assert tuple(updated) == ("修订后的异鼠释义", 1)


@pytest.mark.asyncio
async def test_historian_lore_candidate_stays_pending(store, cfg, monkeypatch):
    candidate = {"title": "旧梗", "content": "群友偶尔提到的桥段", "kind": "gag", "confidence": 0.95}
    set_response(monkeypatch, response(candidates=[candidate]))
    historian_instance = Historian(store, cfg)
    summary = await historian_instance.summarize(SID, [message("又聊到旧梗")])

    historian_instance.commit(SID, summary)
    rows = store.rows("SELECT title, content, kind, status FROM lore_candidates")
    assert [tuple(row) for row in rows] == [("旧梗", "群友偶尔提到的桥段", "gag", "pending")]
    assert store.rows("SELECT id FROM group_lore") == []


@pytest.mark.asyncio
async def test_historian_touch_keeps_definition_and_refreshes_usage(store, cfg, monkeypatch):
    with store.transaction() as db:
        status, key, _ = store.upsert_group_lore_lexicon(
            db,
            SID,
            "create",
            {
                "title": "异鼠",
                "content": "早期群内定义",
                "kind": "meme",
                "aliases": [],
                "visual_cues": [],
                "usage_example": "dy都是异鼠",
                "confidence": 0.9,
                "importance": 70,
            },
            observed_at="2026-01-01T00:00:00+00:00",
            source_compartment_id=1,
        )
    assert status == "created"
    assert key is not None

    set_response(
        monkeypatch,
        response(updates=[{"action": "touch", "target_id": key[1]}]),
    )
    historian_instance = Historian(store, cfg)
    summary = await historian_instance.summarize(SID, [message("又是异鼠")])
    historian_instance.commit(SID, summary)

    row = store.rows("SELECT content, seen_count, status FROM group_lore WHERE id = ?", (key[1],))[0]
    assert tuple(row) == ("早期群内定义", 2, "active")
