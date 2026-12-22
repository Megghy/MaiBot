from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from src.maisaka.memory.chat_memory.store import ChatMemoryStore, clean_lore_tags, normalize_lore_key


def test_migrate_duplicate_old_lore_and_repair_index(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE group_lore(id INTEGER PRIMARY KEY, session_id TEXT, title TEXT, content TEXT,
            importance INTEGER, seen_count INTEGER, status TEXT, last_seen_at TEXT, updated_at TEXT);
        CREATE VIRTUAL TABLE memory_fts USING fts5(target_type UNINDEXED,target_id UNINDEXED,session_id UNINDEXED,text);
        INSERT INTO memory_fts VALUES('group_lore',1,'s','stale');
        INSERT INTO group_lore VALUES(1,'s','Ａ-I，鼠','土拨鼠',60,1,'active','','');
        INSERT INTO group_lore VALUES(2,'s','ai鼠','原型',60,1,'archived','','');
        INSERT INTO group_lore VALUES(3,'t','AI鼠','别群',60,1,'active','','');
    """)
    db.close()
    for _ in range(2):
        store = ChatMemoryStore(path)
        rows = store.rows("SELECT * FROM group_lore ORDER BY id")
        assert [row["canonical_key"] for row in rows] == ["ai鼠", "ai鼠#2", "ai鼠"]
        assert all(row["confidence"] == 0.5 and row["kind"] == "gag" for row in rows)
        assert store.search_fts("s", "土拨鼠", 5) == [("group_lore", 1)]
        assert not store.search_fts("s", "stale", 5)
        assert len(store.match_lore_for_text("s", "AI 鼠")) == 2
        with pytest.raises(sqlite3.IntegrityError), store.transaction() as db:
            db.execute("UPDATE group_lore SET canonical_key = 'ai鼠' WHERE id = 2")
        store.close()


@pytest.fixture
def store(tmp_path):
    instance = ChatMemoryStore(tmp_path / "memory.db")
    yield instance
    instance.close()


def write(store, action, source, **payload):
    with store.transaction() as db:
        return store.upsert_group_lore_lexicon(
            db, "s", action, payload, observed_at=f"2026-01-0{source}T00:00:00+00:00", source_compartment_id=source
        )


def test_lexicon_evolution(store):
    assert normalize_lore_key("ＡＩ·異 鼠！") == "ai異鼠"
    assert clean_lore_tags(["  AI鼠 ", "ＡＩ鼠", "？", "第二"]) == ["AI鼠", "第二"]
    _, key, doc = write(store, "create", 1, title="异鼠", content="鼠", aliases=["土拨鼠"], visual_cues=["蓝帽"])
    assert "蓝帽" in doc and store.pending_sessions()[0]["pending_count"] == 1
    _, merged, doc = write(store, "create", 2, title="土拨鼠", content="联机暗号", aliases=["异兽"])
    assert merged == key and "土拨鼠；异兽" in doc
    store.upsert_embedding(*key, "s", "model", [1, 0])
    with store.transaction() as db:
        db.execute("UPDATE group_lore SET status = 'archived'")
    assert write(store, "touch", 3, target_id=key[1], content="误写") == ("touched", None, None)
    assert store.rows("SELECT * FROM memory_embeddings")
    row = store.find_exact_lore_matches("s", "异兽")[0]
    assert row["seen_count"] == 3 and row["content"] == "联机暗号"
    _, revised, doc = write(store, "revise", 4, title="异兽", visual_cues=["红帽"], content="修正")
    assert revised == key and "蓝帽" not in doc and "红帽" in doc
    assert not store.rows("SELECT * FROM memory_embeddings")
    assert store.missing_embedding_items("s") == [(key, doc)]
    assert store.match_lore_for_text("s", "红帽")[0]["id"] == key[1]
    assert not store.search_fts("s", "蓝帽", 5)
    assert json.loads(store.list_group_lore("s")[0]["provenance_json"]) == [1, 2, 3, 4]
    with store.transaction() as db:
        db.execute("UPDATE group_lore SET status = 'forgotten'")
    for action in ("create", "revise", "touch"):
        assert write(store, action, 5, title="土拨鼠", content="错误")[0] == "skipped"
    assert not store.list_group_lore("s", include_archived=True)


@pytest.mark.parametrize("capacity", [2, 10])
def test_ambiguous_alias_and_decay(store, capacity):
    for kind in ("slang", "meme", "gag"):
        write(store, "create", 1, title=kind, content="定义", kind=kind, aliases=["共享"])
    assert write(store, "create", 2, title="共享", content="有歧义")[0] == "candidate"
    assert len(store.rows("SELECT * FROM lore_candidates")) == 1
    with store.transaction() as db:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=100 if capacity == 10 else 10)
        store.enforce_caps(db, "s", 10, 10, capacity, now=now)
    assert {row["kind"] for row in store.list_group_lore("s")} == {"slang", "meme"}
