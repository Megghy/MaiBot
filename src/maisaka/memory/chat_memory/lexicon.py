from collections.abc import Mapping, Sequence
from typing import Any
import json
import sqlite3
import string
import unicodedata


LORE_CONTENT_LIMIT = 320
LORE_ORIGIN_LIMIT = 80
LORE_INDEX_TAG_LIMIT = 12
LORE_VISUAL_ASSET_LIMIT = 3
LORE_TAG_FIELDS = {"aliases": LORE_INDEX_TAG_LIMIT, "keywords": LORE_INDEX_TAG_LIMIT, "visual_cues": 8}


def normalize_lore_key(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold()
        if not char.isspace() and char not in string.punctuation and not unicodedata.category(char).startswith("P")
    )


def clean_lore_tags(items: Sequence[str], *, limit: int = 8, max_len: int = 32) -> list[str]:
    tags = {}
    for item in items:
        if len(tags) >= limit:
            break
        tag = item.strip()[:max_len]
        if key := normalize_lore_key(tag):
            tags.setdefault(key, tag)
    return list(tags.values())


def build_canonical_lore_document(row: Mapping[str, Any]) -> str:
    data = dict(row)

    def tags(name: str) -> str:
        column = name + "_json"
        return "；".join(json.loads(data[column]) if column in data else data.get(name, []))

    fields = {
        "term": data["title"],
        "aliases": tags("aliases"),
        "definition": data["content"],
        "visual_cues": tags("visual_cues"),
        "usage_example": data.get("usage_example", ""),
        "origin": data.get("origin", ""),
        "keywords": tags("keywords"),
    }
    return "\n".join(f"{name}: {value}" for name, value in fields.items() if value)


def migrate_lexicon(db: sqlite3.Connection) -> None:
    shared = {
        "kind": "TEXT NOT NULL DEFAULT 'gag'",
        "aliases_json": "TEXT NOT NULL DEFAULT '[]'",
        "visual_cues_json": "TEXT NOT NULL DEFAULT '[]'",
        "usage_example": "TEXT NOT NULL DEFAULT ''",
        "confidence": "REAL NOT NULL DEFAULT 0.5",
        "origin": "TEXT NOT NULL DEFAULT ''",
        "keywords_json": "TEXT NOT NULL DEFAULT '[]'",
    }
    lore = {
        **shared,
        "canonical_key": "TEXT NOT NULL DEFAULT ''",
        "needs_review": "INTEGER NOT NULL DEFAULT 0",
        "provenance_json": "TEXT NOT NULL DEFAULT '[]'",
        "enrichment_status": "TEXT NOT NULL DEFAULT ''",
        "enriched_at": "TEXT NOT NULL DEFAULT ''",
    }
    candidates = {**shared, "media_refs_json": "TEXT NOT NULL DEFAULT '[]'"}
    for table, columns in [("group_lore", lore), ("lore_candidates", candidates)]:
        existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
        missing = columns.keys() - existing
        for name in sorted(missing):
            db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {columns[name]}")
        if missing and table == "group_lore":
            db.execute("DELETE FROM memory_fts WHERE target_type = 'group_lore'")
            db.execute("DELETE FROM memory_embeddings WHERE target_type = 'group_lore'")
    rows = db.execute("SELECT id, session_id, title FROM group_lore WHERE canonical_key = '' ORDER BY id").fetchall()
    if rows:
        taken = set(map(tuple, db.execute("SELECT session_id, canonical_key FROM group_lore WHERE canonical_key != ''")))
        for row in rows:
            key = normalize_lore_key(row["title"])
            if (row["session_id"], key) in taken:
                key += f"#{row['id']}"
            taken.add((row["session_id"], key))
            db.execute("UPDATE group_lore SET canonical_key = ? WHERE id = ?", (key, row["id"]))
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_group_lore_session_canonical "
               "ON group_lore(session_id, canonical_key) WHERE canonical_key != ''")


def resolve_lore_rows(db: sqlite3.Connection, session_id: str, payload: Mapping[str, Any]) -> list[sqlite3.Row]:
    if target_id := payload.get("target_id"):
        return db.execute("SELECT * FROM group_lore WHERE session_id = ? AND id = ?", (session_id, target_id)).fetchall()
    key = normalize_lore_key(payload.get("title", "")) or payload.get("canonical_key")
    if not key:
        return []
    rows = db.execute("SELECT * FROM group_lore WHERE session_id = ?", (session_id,)).fetchall()
    direct = [row for row in rows if (row["canonical_key"] or normalize_lore_key(row["title"])) == key]
    return direct or [row for row in rows if any(normalize_lore_key(tag) == key for tag in json.loads(row["aliases_json"]))]


def lore_fields(payload: Mapping[str, Any], previous: Mapping[str, Any], *, merge: bool) -> dict[str, Any]:
    content = payload.get("content", previous.get("content", ""))[:LORE_CONTENT_LIMIT]
    if merge and len(previous["content"]) >= len(content):
        content = previous["content"]
    fields = {
        "title": (previous.get("title") or payload["title"])[:48],
        "content": content,
        "origin": payload.get("origin", previous.get("origin", ""))[:LORE_ORIGIN_LIMIT],
        "kind": payload.get("kind", previous.get("kind", "gag")),
        "usage_example": payload.get("usage_example", previous.get("usage_example", ""))[:120],
        "confidence": payload.get("confidence", previous.get("confidence", 0.5)),
        "importance": payload.get("importance", previous.get("importance", 60)),
    }
    if merge:
        fields["origin"] = fields["origin"] or previous["origin"]
        fields["usage_example"] = fields["usage_example"] or previous["usage_example"]
        for name in ("importance", "confidence"):
            fields[name] = max(fields[name], previous[name])
    for name, limit in LORE_TAG_FIELDS.items():
        column = name + "_json"
        old = json.loads(previous.get(column, "[]"))
        tags = old + payload.get(name, []) if merge else payload.get(name, old)
        fields[column] = json.dumps(clean_lore_tags(tags, limit=limit), ensure_ascii=False)
    return fields
