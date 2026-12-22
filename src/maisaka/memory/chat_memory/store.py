from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
import json
import math
import re
import sqlite3
import time

import numpy as np

from src.common.paths import get_instance_root
from .lexicon import (
    LORE_VISUAL_ASSET_LIMIT,
    build_canonical_lore_document,
    clean_lore_tags as clean_lore_tags,
    lore_fields,
    migrate_lexicon,
    normalize_lore_key,
    resolve_lore_rows,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS compartments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
    start_ts TEXT NOT NULL, end_ts TEXT NOT NULL, participants_json TEXT NOT NULL,
    title TEXT NOT NULL, p1 TEXT NOT NULL, p2 TEXT NOT NULL, p4 TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 50, msg_count INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS compartments_session_seq ON compartments(session_id, seq);
CREATE INDEX IF NOT EXISTS compartments_session_time ON compartments(session_id, end_ts DESC);
CREATE TABLE IF NOT EXISTS person_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, person_id TEXT NOT NULL,
    person_name TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL, tone_tag TEXT NOT NULL DEFAULT 'fact',
    source_compartment_id INTEGER NOT NULL, observed_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS person_candidates_session_status ON person_candidates(session_id, status);
CREATE TABLE IF NOT EXISTS person_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, person_id TEXT NOT NULL,
    person_name TEXT NOT NULL, category TEXT NOT NULL, content TEXT NOT NULL, importance INTEGER NOT NULL DEFAULT 60,
    seen_count INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'active',
    first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    provenance_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS person_memories_session_status ON person_memories(session_id, status);
CREATE INDEX IF NOT EXISTS person_memories_session_person ON person_memories(session_id, person_id, status);
CREATE TABLE IF NOT EXISTS lore_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 60, source_compartment_id INTEGER NOT NULL, observed_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS lore_candidates_session_status ON lore_candidates(session_id, status);
CREATE TABLE IF NOT EXISTS group_lore (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 60, seen_count INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'active',
    last_seen_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS group_lore_session_status ON group_lore(session_id, status);
CREATE TABLE IF NOT EXISTS lore_visual_assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    lore_id INTEGER NOT NULL REFERENCES group_lore(id) ON DELETE CASCADE,
    media_type TEXT NOT NULL DEFAULT 'image', image_hash TEXT NOT NULL, caption TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'historian', created_at REAL NOT NULL, UNIQUE(lore_id, image_hash)
);
CREATE INDEX IF NOT EXISTS lore_visual_assets_session_hash ON lore_visual_assets(session_id, image_hash);
CREATE INDEX IF NOT EXISTS lore_visual_assets_lore_id ON lore_visual_assets(lore_id);
CREATE TABLE IF NOT EXISTS visual_embeddings (
    image_hash TEXT NOT NULL, media_type TEXT NOT NULL DEFAULT 'image', model_key TEXT NOT NULL,
    embedding BLOB NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY(image_hash, model_key)
);
CREATE INDEX IF NOT EXISTS visual_embeddings_model ON visual_embeddings(model_key);
CREATE TABLE IF NOT EXISTS reverse_image_cache (
    image_hash TEXT NOT NULL, adapter TEXT NOT NULL, result_json TEXT NOT NULL,
    created_at REAL NOT NULL, PRIMARY KEY(image_hash, adapter)
);
CREATE TABLE IF NOT EXISTS reverse_image_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, adapter TEXT NOT NULL,
    image_hash TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS reverse_image_usage_session_time ON reverse_image_usage(session_id, created_at);
CREATE TABLE IF NOT EXISTS memory_embeddings (
    target_type TEXT NOT NULL, target_id INTEGER NOT NULL, session_id TEXT NOT NULL,
    model_id TEXT NOT NULL, embedding BLOB NOT NULL, PRIMARY KEY(target_type, target_id, model_id)
);
CREATE INDEX IF NOT EXISTS embeddings_session_model ON memory_embeddings(session_id, model_id);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(target_type UNINDEXED, target_id UNINDEXED, session_id UNINDEXED, text);
CREATE TABLE IF NOT EXISTS session_meta (
    session_id TEXT PRIMARY KEY, last_seq INTEGER NOT NULL DEFAULT 0,
    last_dream_at REAL NOT NULL DEFAULT 0, last_ingested_ts REAL NOT NULL DEFAULT 0
);
"""
_TOKENS_RE = re.compile(r"[a-zA-Z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+")
_MEMORY_ROWS = """
    SELECT 'person_memory' AS target_type, id, person_name AS title, content, status,
           coalesce(nullif(last_seen_at, ''), updated_at) AS ref_ts,
           category AS kind, '[]' AS aliases_json, '[]' AS visual_cues_json, '' AS usage_example,
           NULL AS confidence, 0 AS needs_review, '' AS origin, '[]' AS keywords_json
    FROM person_memories WHERE session_id = ? AND status IN ('active', 'archived')
    UNION ALL
    SELECT 'group_lore', id, title, content, status,
           coalesce(nullif(last_seen_at, ''), updated_at) AS ref_ts,
           kind, aliases_json, visual_cues_json, usage_example, confidence, needs_review, origin, keywords_json
    FROM group_lore WHERE session_id = ? AND status IN ('active', 'archived')
    UNION ALL
    SELECT 'compartment', id, title, p1, 'active', end_ts AS ref_ts, NULL, '[]', '[]', '', NULL, 0, '', '[]'
    FROM compartments WHERE session_id = ?
"""
_CAP_ORDER = "importance DESC, seen_count DESC, updated_at DESC, id DESC"
_DECAY_PER_DAY = {"CORE": 0.05, "BANTER": 0.45, "slang": 0.08, "meme": 0.12, "gag": 0.45}
_FREQ_WEIGHT = 6.0
_PASSIVE_FADE_MIN_AGE_DAYS = 60.0
_PASSIVE_FADE_FLOOR = 25.0


def parse_memory_timestamp(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def memory_age_days(ts: str | None, now: datetime) -> float:
    parsed = parse_memory_timestamp(ts)
    if parsed is None:
        return 0.0
    ref = now.astimezone(timezone.utc) if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    return max(0.0, (ref - parsed).total_seconds() / 86400.0)


def effective_strength(
    importance: int,
    seen_count: int,
    last_seen_at: str | None,
    *,
    kind: str,
    now: datetime,
) -> float:
    decay_rate = _DECAY_PER_DAY.get(kind, _DECAY_PER_DAY["BANTER"])
    freq_bonus = _FREQ_WEIGHT * math.log2(max(1, int(seen_count)))
    return float(importance) + freq_bonus - decay_rate * memory_age_days(last_seen_at, now)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

type MemoryKey = tuple[str, int]
type RowData = dict[str, Any]
type LoreMediaRef = tuple[str, str, str]


def _index_document(row: sqlite3.Row) -> str:
    if row["target_type"] == "group_lore":
        return build_canonical_lore_document(dict(row))
    return f"{row['title']} {row['content']}"


def resolve_db_path(db_path: str) -> Path:
    path = Path(db_path).expanduser()
    return (path if path.is_absolute() else get_instance_root() / path).resolve()


def tokenize_for_fts(text: str) -> str:
    tokens: list[str] = []
    for word in _TOKENS_RE.findall(text.lower()):
        if word.isascii() or len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(a + b for a, b in zip(word, word[1:], strict=False))
    return " ".join(tokens)


def normalize_vector(embedding: Sequence[float]) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(vector.astype(np.float64))
    if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError("聊天记忆向量必须是一维有限非零向量")
    return np.asarray(vector / norm, dtype=np.float32)


class ChatMemoryStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.executescript(
                "PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;"
            )
            self._db.executescript(_SCHEMA)
            with self.transaction() as db:
                migrate_lexicon(db)
            self._repair_missing_fts()
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    @staticmethod
    def insert(db: sqlite3.Connection, table: str, values: RowData) -> int:
        columns = ", ".join(values)
        binds = ", ".join("?" for _ in values)
        row = db.execute(f"INSERT INTO {table} ({columns}) VALUES ({binds}) RETURNING id", tuple(values.values()))
        return row.fetchone()[0]

    @staticmethod
    def update(db: sqlite3.Connection, table: str, row_id: int, values: RowData) -> None:
        assignments = ", ".join(f"{column} = ?" for column in values)
        db.execute(f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), row_id))

    @staticmethod
    def _write_fts(db: sqlite3.Connection, target_type: str, target_id: int, session_id: str, text: str) -> None:
        db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", (target_type, target_id))
        db.execute(
            "INSERT INTO memory_fts VALUES (?, ?, ?, ?)", (target_type, target_id, session_id, tokenize_for_fts(text))
        )

    def _repair_missing_fts(self) -> int:
        with self.transaction() as db:
            indexed = {(row[0], row[1]) for row in db.execute("SELECT target_type, target_id FROM memory_fts").fetchall()}
            rows = db.execute(
                """
                SELECT 'person_memory' AS target_type, id, session_id, person_name AS title, content,
                       NULL AS aliases_json, NULL AS visual_cues_json, NULL AS usage_example,
                       NULL AS origin, NULL AS keywords_json
                FROM person_memories WHERE status IN ('active', 'archived')
                UNION ALL
                SELECT 'group_lore', id, session_id, title, content, aliases_json, visual_cues_json, usage_example,
                       origin, keywords_json
                FROM group_lore WHERE status IN ('active', 'archived')
                UNION ALL
                SELECT 'compartment', id, session_id, title, p1, NULL, NULL, NULL, NULL, NULL
                FROM compartments
                """
            ).fetchall()
            missing = [
                (row["target_type"], row["id"], row["session_id"], tokenize_for_fts(_index_document(row)))
                for row in rows
                if (row["target_type"], row["id"]) not in indexed
            ]
            if not missing:
                return 0
            db.executemany("INSERT INTO memory_fts VALUES (?, ?, ?, ?)", missing)
            return len(missing)

    def search_archived_fts(
        self,
        session_id: str,
        target_type: str,
        text: str,
        limit: int,
        *,
        person_id: str = "",
        exclude_ids: Sequence[int] = (),
    ) -> list[dict[str, Any]]:
        tokens = dict.fromkeys(tokenize_for_fts(text).split())
        if not tokens:
            return []
        query = " OR ".join(f'"{token}"' for token in tokens)
        exclude_clause = ""
        exclude_params: list[Any] = []
        if exclude_ids:
            binds = ", ".join("?" for _ in exclude_ids)
            exclude_clause = f" AND t.id NOT IN ({binds})"
            exclude_params = list(exclude_ids)
        if target_type == "person_memory":
            rows = self.rows(
                f"SELECT t.* FROM memory_fts AS f "
                f"JOIN person_memories AS t ON f.target_type = 'person_memory' AND f.target_id = t.id "
                f"WHERE f.memory_fts MATCH ? AND f.session_id = ? "
                f"AND t.session_id = ? AND t.person_id = ? AND t.status = 'archived'{exclude_clause} "
                f"ORDER BY f.rank, f.rowid LIMIT ?",
                (query, session_id, session_id, person_id, *exclude_params, limit),
            )
        elif target_type == "group_lore":
            rows = self.rows(
                f"SELECT t.* FROM memory_fts AS f "
                f"JOIN group_lore AS t ON f.target_type = 'group_lore' AND f.target_id = t.id "
                f"WHERE f.memory_fts MATCH ? AND f.session_id = ? "
                f"AND t.session_id = ? AND t.status = 'archived'{exclude_clause} "
                f"ORDER BY f.rank, f.rowid LIMIT ?",
                (query, session_id, session_id, *exclude_params, limit),
            )
        else:
            return []
        return [dict(row) for row in rows]

    def upsert_fts(self, target_type: str, target_id: int, session_id: str, text: str) -> None:
        with self.transaction() as db:
            self._write_fts(db, target_type, target_id, session_id, text)

    def reindex_text(self, db: sqlite3.Connection, key: MemoryKey, session_id: str, text: str) -> None:
        self._write_fts(db, *key, session_id, text)
        db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)

    def insert_lore_candidate(
        self, db: sqlite3.Connection, session_id: str, payload: RowData, *, observed_at: str, source_compartment_id: int
    ) -> int:
        return self.insert(db, "lore_candidates", {
            **lore_fields(payload, {}, merge=False), "session_id": session_id, "observed_at": observed_at,
            "media_refs_json": json.dumps(payload.get("media_refs", []), ensure_ascii=False),
            "source_compartment_id": source_compartment_id, "created_at": time.time(),
        })

    def attach_visual_asset(
        self, session_id: str, lore_id: int, media_type: str, image_hash: str,
        caption: str = "", source: str = "historian",
    ) -> int | None:
        with self.transaction() as db:
            assets = self.attach_visual_assets_in_tx(db, session_id, lore_id, [(media_type, image_hash, caption)], source)
            return assets.get(image_hash)

    def attach_visual_assets_in_tx(
        self, db: sqlite3.Connection, session_id: str, lore_id: int, refs: Sequence[LoreMediaRef], source: str,
    ) -> dict[str, int]:
        if not refs or not db.execute(
            "SELECT 1 FROM group_lore WHERE id = ? AND session_id = ? AND status IN ('active', 'archived')",
            (lore_id, session_id),
        ).fetchone():
            return {}
        existing = dict(db.execute("SELECT image_hash, id FROM lore_visual_assets WHERE lore_id = ?", (lore_id,)))
        attached = {}
        for media_type, image_hash, caption in refs:
            if image_hash not in existing and len(existing) < LORE_VISUAL_ASSET_LIMIT:
                existing[image_hash] = self.insert(db, "lore_visual_assets", dict(
                    session_id=session_id, lore_id=lore_id, media_type=media_type, image_hash=image_hash,
                    caption=caption, source=source, created_at=time.time(),
                ))
            if image_hash in existing:
                attached[image_hash] = existing[image_hash]
        return attached

    def merge_visual_assets_in_tx(self, db: sqlite3.Connection, lore_id: int, source_ids: Sequence[int]) -> None:
        if not source_ids:
            return
        binds = ", ".join("?" for _ in source_ids)
        hashes = {row[0] for row in db.execute("SELECT image_hash FROM lore_visual_assets WHERE lore_id = ?", (lore_id,))}
        sources = db.execute(
            f"SELECT id, image_hash FROM lore_visual_assets WHERE lore_id IN ({binds}) ORDER BY id", source_ids,
        ).fetchall()
        attached_ids = {row["id"] for row in db.execute("SELECT id FROM group_lore WHERE id = ?", (lore_id,))}
        if not attached_ids:
            return
        for asset_id, image_hash in sources:
            if len(hashes) >= LORE_VISUAL_ASSET_LIMIT:
                break
            if image_hash not in hashes:
                db.execute("UPDATE lore_visual_assets SET lore_id = ? WHERE id = ?", (lore_id, asset_id))
                hashes.add(image_hash)

    def find_lore_by_image_hash(self, session_id: str, image_hash: str) -> list[RowData]:
        rows = self.rows(
            f"SELECT lore.* FROM lore_visual_assets AS asset JOIN group_lore AS lore "
            f"ON lore.id = asset.lore_id AND lore.session_id = asset.session_id "
            f"WHERE asset.session_id = ? AND asset.image_hash = ? AND lore.status IN ('active', 'archived') "
            f"ORDER BY status = 'active' DESC, {_CAP_ORDER}",
            (session_id, image_hash),
        )
        return [dict(row) for row in rows]

    def has_visual_assets(self, session_id: str) -> bool:
        return bool(self.rows(
            "SELECT 1 FROM lore_visual_assets AS asset JOIN group_lore AS lore "
            "ON lore.id = asset.lore_id AND lore.session_id = asset.session_id "
            "WHERE asset.session_id = ? AND lore.status IN ('active', 'archived') LIMIT 1",
            (session_id,),
        ))

    def visual_assets(self, lore_ids: Sequence[int]) -> dict[int, list[RowData]]:
        if not lore_ids:
            return {}
        binds = ", ".join("?" for _ in lore_ids)
        rows = self.rows(
            "SELECT lore_id, id, media_type, image_hash, caption, source, created_at FROM lore_visual_assets "
            f"WHERE lore_id IN ({binds}) ORDER BY id", lore_ids,
        )
        assets: dict[int, list[RowData]] = {}
        for row in rows:
            asset = dict(row)
            assets.setdefault(asset.pop("lore_id"), []).append(asset)
        return assets

    def delete_visual_asset(self, row_id: int, asset_id: int) -> str | None:
        with self.transaction() as db:
            row = db.execute(
                "DELETE FROM lore_visual_assets WHERE lore_id = ? AND id = ? RETURNING session_id", (row_id, asset_id),
            ).fetchone()
            return row["session_id"] if row else None

    def upsert_group_lore_lexicon(
        self, db: sqlite3.Connection, session_id: str, action: str, payload: RowData, *, observed_at: str,
        source_compartment_id: int,
    ) -> tuple[str, MemoryKey | None, str | None]:
        if action not in ("create", "revise", "touch"):
            raise ValueError(f"未知群梗操作：{action}")
        matches = resolve_lore_rows(db, session_id, payload)
        if any(row["status"] == "forgotten" for row in matches):
            return "skipped", None, None
        if len(matches) > 1 and action != "touch":
            self.insert_lore_candidate(db, session_id, payload, observed_at=observed_at,
                                       source_compartment_id=source_compartment_id)
            return "candidate", None, None
        if len(matches) != 1 and action != "create":
            return "skipped", None, None
        old = dict(matches[0]) if matches else {}
        provenance = json.loads(old.get("provenance_json", "[]"))
        if source_compartment_id not in provenance:
            provenance.append(source_compartment_id)
        values = {
            "status": "active", "last_seen_at": observed_at, "seen_count": old.get("seen_count", 0) + 1,
            "provenance_json": json.dumps(provenance),
        }
        if action == "touch":
            self.update(db, "group_lore", old["id"], values)
            self.attach_visual_assets_in_tx(db, session_id, old["id"], payload.get("media_refs", ()), "historian")
            return "touched", None, None
        values.update(lore_fields(payload, old, merge=bool(old) and action == "create"))
        values.update(needs_review=1, updated_at=observed_at)
        if old:
            row_id = old["id"]
            self.update(db, "group_lore", row_id, values)
        else:
            values.update(session_id=session_id, canonical_key=normalize_lore_key(values["title"]))
            row_id = self.insert(db, "group_lore", values)
        self.attach_visual_assets_in_tx(db, session_id, row_id, payload.get("media_refs", ()), "historian")
        key = ("group_lore", row_id)
        document = build_canonical_lore_document(values)
        self.reindex_text(db, key, session_id, document)
        return "revised" if old else "created", key, document

    def _exact_lore(self, session_id: str, text: str, *, active_only: bool) -> list[RowData]:
        needle = normalize_lore_key(text)
        minimum = 2 if active_only else 1
        if len(needle) < minimum:
            return []
        status = "status = 'active'" if active_only else "status IN ('active', 'archived')"
        rows = self.rows(f"SELECT * FROM group_lore WHERE session_id = ? AND {status} ORDER BY {_CAP_ORDER}", (session_id,))
        found = []
        for row in rows:
            terms = [normalize_lore_key(row["title"]), *map(normalize_lore_key, json.loads(row["aliases_json"]))]
            if not active_only:
                terms.append(row["canonical_key"])
            length = max((len(term) for term in terms if len(term) >= minimum and term in needle), default=0)
            if length:
                found.append((length, dict(row)))
        return [item for _, item in sorted(found, key=lambda match: -match[0])]

    def find_exact_lore_matches(self, session_id: str, text: str, limit: int = 2) -> list[RowData]:
        return self._exact_lore(session_id, text, active_only=True)[:limit]

    def match_lore_for_text(self, session_id: str, text: str, limit: int = 5) -> list[RowData]:
        exact = self._exact_lore(session_id, text, active_only=False)[:limit]
        if len(exact) == limit:
            return exact
        tokens = dict.fromkeys(tokenize_for_fts(text).split())
        if not tokens:
            return exact
        query = " OR ".join(f'"{token}"' for token in tokens)
        rows = self.rows(
            "SELECT t.* FROM memory_fts f JOIN group_lore t ON f.target_type = 'group_lore' AND f.target_id = t.id "
            "WHERE f.memory_fts MATCH ? AND f.session_id = ? AND t.session_id = ? AND t.status IN ('active','archived') "
            "ORDER BY f.rank, f.rowid LIMIT ?", (query, session_id, session_id, limit),
        )
        seen = {row["id"] for row in exact}
        return (exact + [dict(row) for row in rows if row["id"] not in seen])[:limit]

    def sync_person_name_in_tx(
        self, db: sqlite3.Connection, session_id: str, person_id: str, person_name: str
    ) -> int:
        if not person_id or not person_name or person_name == person_id:
            return 0
        rows = db.execute(
            "SELECT id, content FROM person_memories "
            "WHERE session_id = ? AND person_id = ? AND status IN ('active', 'archived') AND person_name != ?",
            (session_id, person_id, person_name),
        ).fetchall()
        if rows:
            db.execute(
                "UPDATE person_memories SET person_name = ? "
                "WHERE session_id = ? AND person_id = ? AND status IN ('active', 'archived') AND person_name != ?",
                (person_name, session_id, person_id, person_name),
            )
            for row in rows:
                self._write_fts(db, "person_memory", row["id"], session_id, f"{person_name} {row['content']}")
        cand_cursor = db.execute(
            "UPDATE person_candidates SET person_name = ? "
            "WHERE session_id = ? AND person_id = ? AND status = 'pending' AND person_name != ?",
            (person_name, session_id, person_id, person_name),
        )
        return len(rows) + (cand_cursor.rowcount or 0)

    def sync_person_name(self, session_id: str, person_id: str, person_name: str) -> int:
        if not person_id or not person_name:
            return 0
        with self.transaction() as db:
            return self.sync_person_name_in_tx(db, session_id, person_id, person_name)

    def upsert_embedding(
        self, target_type: str, target_id: int, session_id: str, model_id: str, embedding: Sequence[float]
    ) -> None:
        packed = normalize_vector(embedding).tobytes()
        with self.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO memory_embeddings VALUES (?, ?, ?, ?, ?)",
                (target_type, target_id, session_id, model_id, packed),
            )

    def search_fts(self, session_id: str, text: str, limit: int) -> list[MemoryKey]:
        tokens = dict.fromkeys(tokenize_for_fts(text).split())
        if not tokens:
            return []
        query = " OR ".join(f'"{token}"' for token in tokens)
        rows = self.rows(
            "SELECT target_type, target_id FROM memory_fts WHERE memory_fts MATCH ? AND session_id = ? "
            "ORDER BY rank, rowid LIMIT ?",
            (query, session_id, limit),
        )
        return [(row[0], row[1]) for row in rows]

    def search_vector(
        self, session_id: str, model_id: str, embedding: Sequence[float], limit: int
    ) -> dict[MemoryKey, float]:
        vector = normalize_vector(embedding)
        rows = self.rows(
            "SELECT target_type, target_id, embedding FROM memory_embeddings WHERE session_id = ? AND model_id = ? "
            "AND length(embedding) = ? ORDER BY target_type, target_id",
            (session_id, model_id, vector.nbytes),
        )
        if not rows:
            return {}
        matrix = np.frombuffer(b"".join(row[2] for row in rows), dtype=np.float32).reshape(len(rows), vector.size)
        scores = matrix @ vector
        top = np.argsort(-scores, kind="stable")[:limit]
        return {(rows[i][0], rows[i][1]): float(scores[i]) for i in top}

    def score_vector_keys(
        self, session_id: str, model_id: str, embedding: Sequence[float], keys: Sequence[MemoryKey]
    ) -> dict[MemoryKey, float]:
        if not keys:
            return {}
        vector = normalize_vector(embedding)
        binds = ", ".join("(?, ?)" for _ in keys)
        params = [value for key in keys for value in key]
        rows = self.rows(
            f"SELECT target_type, target_id, embedding FROM memory_embeddings "
            f"WHERE session_id = ? AND model_id = ? AND length(embedding) = ? "
            f"AND (target_type, target_id) IN (VALUES {binds})",
            (session_id, model_id, vector.nbytes, *params),
        )
        if not rows:
            return {}
        matrix = np.frombuffer(b"".join(row[2] for row in rows), dtype=np.float32).reshape(len(rows), vector.size)
        scores = matrix @ vector
        return {(rows[i][0], rows[i][1]): float(scores[i]) for i in range(len(rows))}

    def memories(self, session_id: str, keys: Sequence[MemoryKey]) -> dict[MemoryKey, sqlite3.Row]:
        if not keys:
            return {}
        binds = ", ".join("(?, ?)" for _ in keys)
        params = [value for key in keys for value in key]
        rows = self.rows(
            f"SELECT * FROM ({_MEMORY_ROWS}) WHERE (target_type, id) IN (VALUES {binds})",
            (session_id, session_id, session_id, *params),
        )
        return {(row["target_type"], row["id"]): row for row in rows}

    def memory_details(self, session_id: str, keys: Sequence[MemoryKey]) -> dict[MemoryKey, dict[str, Any]]:
        if not keys:
            return {}
        grouped: dict[str, list[int]] = {}
        for target_type, target_id in keys:
            grouped.setdefault(target_type, []).append(target_id)
        results: dict[MemoryKey, dict[str, Any]] = {}
        if ids := grouped.get("person_memory"):
            binds = ", ".join("?" for _ in ids)
            rows = self.rows(
                f"SELECT id, person_id, person_name, category, content, importance, seen_count, status, "
                f"first_seen_at, last_seen_at, updated_at "
                f"FROM person_memories WHERE session_id = ? AND status IN ('active', 'archived') AND id IN ({binds})",
                (session_id, *ids),
            )
            for row in rows:
                item = dict(row)
                item["target_type"] = "person_memory"
                item["title"] = item["person_name"]
                results[("person_memory", row["id"])] = item
        if ids := grouped.get("group_lore"):
            binds = ", ".join("?" for _ in ids)
            rows = self.rows(
                f"SELECT * "
                f"FROM group_lore WHERE session_id = ? AND status IN ('active', 'archived') AND id IN ({binds})",
                (session_id, *ids),
            )
            for row in rows:
                item = dict(row)
                item["target_type"] = "group_lore"
                results[("group_lore", row["id"])] = item
        if ids := grouped.get("compartment"):
            binds = ", ".join("?" for _ in ids)
            rows = self.rows(
                f"SELECT id, seq, start_ts, end_ts, participants_json, title, p1, p2, p4, importance, msg_count "
                f"FROM compartments WHERE session_id = ? AND id IN ({binds})",
                (session_id, *ids),
            )
            for row in rows:
                item = dict(row)
                item["target_type"] = "compartment"
                item["content"] = item["p1"]
                item["status"] = "active"
                results[("compartment", row["id"])] = item
        return results

    def list_compartments(
        self,
        session_id: str,
        *,
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        where = ["session_id = ?"]
        params: list[Any] = [session_id]
        if start_iso:
            where.append("end_ts >= ?")
            params.append(start_iso)
        if end_iso:
            where.append("start_ts <= ?")
            params.append(end_iso)
        rows = self.rows(
            f"SELECT id, seq, start_ts, end_ts, participants_json, title, p1, p2, p4, importance, msg_count "
            f"FROM compartments WHERE {' AND '.join(where)} ORDER BY end_ts DESC, seq DESC LIMIT ?",
            (*params, limit),
        )
        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["target_type"] = "compartment"
            item["content"] = item["p1"]
            item["status"] = "active"
            items.append(item)
        return items

    def list_group_lore(
        self,
        session_id: str,
        *,
        include_archived: bool = False,
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        status_clause = "status IN ('active', 'archived')" if include_archived else "status = 'active'"
        where = ["session_id = ?", status_clause]
        params: list[Any] = [session_id]
        ts_expr = "coalesce(nullif(last_seen_at, ''), updated_at)"
        if start_iso:
            where.append(f"{ts_expr} != '' AND {ts_expr} >= ?")
            params.append(start_iso)
        if end_iso:
            where.append(f"{ts_expr} != '' AND {ts_expr} <= ?")
            params.append(end_iso)
        order = f"status = 'active' DESC, {_CAP_ORDER}" if include_archived else _CAP_ORDER
        rows = self.rows(
            f"SELECT * "
            f"FROM group_lore WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?",
            (*params, limit),
        )
        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["target_type"] = "group_lore"
            items.append(item)
        return items

    def find_person_memories(
        self,
        session_id: str,
        *,
        person_id: str = "",
        person_name: str = "",
        include_archived: bool = True,
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        status_clause = "status IN ('active', 'archived')" if include_archived else "status = 'active'"
        order_clause = (
            f"status = 'active' DESC, CASE category WHEN 'CORE' THEN 0 ELSE 1 END, {_CAP_ORDER}"
        )
        time_clauses: list[str] = []
        time_params: list[Any] = []
        ts_expr = "coalesce(nullif(last_seen_at, ''), updated_at)"
        if start_iso:
            time_clauses.append(f"{ts_expr} != '' AND {ts_expr} >= ?")
            time_params.append(start_iso)
        if end_iso:
            time_clauses.append(f"{ts_expr} != '' AND {ts_expr} <= ?")
            time_params.append(end_iso)
        time_sql = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""

        clean_id = person_id.strip()
        clean_name = person_name.strip()
        if clean_id:
            rows = self.rows(
                f"SELECT id, person_id, person_name, category, content, importance, seen_count, status, "
                f"first_seen_at, last_seen_at, updated_at "
                f"FROM person_memories WHERE session_id = ? AND person_id = ? AND {status_clause}{time_sql} "
                f"ORDER BY {order_clause} LIMIT ?",
                (session_id, clean_id, *time_params, limit),
            )
        elif clean_name:
            rows = self.rows(
                f"SELECT id, person_id, person_name, category, content, importance, seen_count, status, "
                f"first_seen_at, last_seen_at, updated_at "
                f"FROM person_memories WHERE session_id = ? "
                f"AND (person_id = ? OR person_name = ? COLLATE NOCASE) AND {status_clause}{time_sql} "
                f"ORDER BY {order_clause} LIMIT ?",
                (session_id, clean_name, clean_name, *time_params, limit),
            )
            if not rows:
                pattern = f"%{_escape_like(clean_name)}%"
                rows = self.rows(
                    f"SELECT id, person_id, person_name, category, content, importance, seen_count, status, "
                    f"first_seen_at, last_seen_at, updated_at "
                    f"FROM person_memories WHERE session_id = ? "
                    f"AND person_name LIKE ? ESCAPE '\\' COLLATE NOCASE AND {status_clause}{time_sql} "
                    f"ORDER BY {order_clause} LIMIT ?",
                    (session_id, pattern, *time_params, limit),
                )
        else:
            rows = self.rows(
                f"SELECT id, person_id, person_name, category, content, importance, seen_count, status, "
                f"first_seen_at, last_seen_at, updated_at "
                f"FROM person_memories WHERE session_id = ? AND {status_clause}{time_sql} "
                f"ORDER BY {order_clause} LIMIT ?",
                (session_id, *time_params, limit),
            )
        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["target_type"] = "person_memory"
            item["title"] = item["person_name"]
            items.append(item)
        return items

    def _session_reference_time(
        self,
        db: sqlite3.Connection,
        session_id: str,
        person_rows: Sequence[sqlite3.Row],
        lore_rows: Sequence[sqlite3.Row],
        now: datetime | None = None,
    ) -> datetime:
        if now is not None:
            return now.astimezone(timezone.utc) if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        timestamps: list[datetime] = []
        for row in (*person_rows, *lore_rows):
            if (dt := parse_memory_timestamp(row["last_seen_at"] or row["updated_at"])) is not None:
                timestamps.append(dt)
        comp = db.execute(
            "SELECT max(end_ts) AS latest FROM compartments WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if comp is not None and (dt := parse_memory_timestamp(comp["latest"])) is not None:
            timestamps.append(dt)
        return max(timestamps) if timestamps else datetime.now(timezone.utc)

    @staticmethod
    def _select_archive_ids(
        rows: Sequence[sqlite3.Row],
        *,
        cap: int,
        ref_now: datetime,
        allow_passive_fade: bool,
    ) -> list[int]:
        scored = []
        for row in rows:
            ref_ts = row["last_seen_at"] or row["updated_at"]
            score = effective_strength(row["importance"], row["seen_count"], ref_ts, kind=row["kind"], now=ref_now)
            age = memory_age_days(ref_ts, ref_now)
            scored.append((score, age, row))
        scored.sort(
            key=lambda item: (
                round(item[0], 6),
                item[2]["importance"],
                item[2]["seen_count"],
                item[2]["updated_at"],
                item[2]["id"],
            ),
            reverse=True,
        )
        return [
            row["id"]
            for idx, (score, age, row) in enumerate(scored)
            if idx >= cap or (allow_passive_fade and age >= _PASSIVE_FADE_MIN_AGE_DAYS and score < _PASSIVE_FADE_FLOOR)
        ]

    def enforce_caps(
        self,
        db: sqlite3.Connection,
        session_id: str,
        core: int,
        banter: int,
        lore: int,
        *,
        now: datetime | None = None,
    ) -> int:
        person_rows = db.execute(
            "SELECT id, person_id, category AS kind, importance, seen_count, last_seen_at, updated_at "
            "FROM person_memories WHERE session_id = ? AND status = 'active'",
            (session_id,),
        ).fetchall()
        lore_rows = db.execute(
            "SELECT id, kind, importance, seen_count, last_seen_at, updated_at "
            "FROM group_lore WHERE session_id = ? AND status = 'active'",
            (session_id,),
        ).fetchall()
        ref_now = self._session_reference_time(db, session_id, person_rows, lore_rows, now=now)

        grouped_people: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for row in person_rows:
            grouped_people.setdefault((row["person_id"], row["kind"]), []).append(row)

        archive_person_ids: list[int] = []
        for (_pid, category), items in grouped_people.items():
            archive_person_ids.extend(
                self._select_archive_ids(
                    items,
                    cap=core if category == "CORE" else banter,
                    ref_now=ref_now,
                    allow_passive_fade=category != "CORE",
                )
            )
        archive_lore_ids = self._select_archive_ids(
            lore_rows,
            cap=lore,
            ref_now=ref_now,
            allow_passive_fade=True,
        )

        archived_count = 0
        if archive_person_ids:
            binds = ", ".join("?" for _ in archive_person_ids)
            archived_count += db.execute(
                f"UPDATE person_memories SET status = 'archived' WHERE id IN ({binds})",
                archive_person_ids,
            ).rowcount
        if archive_lore_ids:
            binds = ", ".join("?" for _ in archive_lore_ids)
            archived_count += db.execute(
                f"UPDATE group_lore SET status = 'archived' WHERE id IN ({binds})",
                archive_lore_ids,
            ).rowcount
        return archived_count

    def reactivate_memories(
        self,
        session_id: str,
        keys: Sequence[MemoryKey],
        core: int,
        banter: int,
        lore: int,
        *,
        now: datetime | None = None,
    ) -> list[MemoryKey]:
        if not keys:
            return []
        ref_now = (
            now.astimezone(timezone.utc)
            if now is not None and now.tzinfo is not None
            else (now.replace(tzinfo=timezone.utc) if now is not None else datetime.now(timezone.utc))
        )
        now_iso = ref_now.isoformat(timespec="microseconds")
        touched: list[MemoryKey] = []
        with self.transaction() as db:
            for target_type, target_id in dict.fromkeys(keys):
                if target_type == "person_memory":
                    table = "person_memories"
                elif target_type == "group_lore":
                    table = "group_lore"
                else:
                    continue
                cursor = db.execute(
                    f"UPDATE {table} SET status = 'active', seen_count = seen_count + 1, "
                    f"last_seen_at = ?, updated_at = ? "
                    f"WHERE session_id = ? AND id = ? AND status = 'archived'",
                    (now_iso, now_iso, session_id, target_id),
                )
                if cursor.rowcount:
                    touched.append((target_type, target_id))
            if not touched:
                return []
            self.enforce_caps(db, session_id, core, banter, lore, now=ref_now)
            still_active: list[MemoryKey] = []
            for target_type, target_id in touched:
                table = "person_memories" if target_type == "person_memory" else "group_lore"
                row = db.execute(
                    f"SELECT status FROM {table} WHERE session_id = ? AND id = ?",
                    (session_id, target_id),
                ).fetchone()
                if row is not None and row["status"] == "active":
                    still_active.append((target_type, target_id))
            return still_active

    def missing_embedding_items(self, session_id: str) -> list[tuple[MemoryKey, str]]:
        rows = self.rows(
            f"""
            SELECT m.*
            FROM ({_MEMORY_ROWS}) AS m
            WHERE NOT EXISTS (
                SELECT 1 FROM memory_embeddings AS e
                WHERE e.session_id = ? AND e.target_type = m.target_type AND e.target_id = m.id
            )
            """,
            (session_id, session_id, session_id, session_id),
        )
        return [((row["target_type"], row["id"]), _index_document(row)) for row in rows]

    def compartment_ranges(self, session_id: str) -> list[tuple[float, float]]:
        from datetime import datetime

        rows = self.rows("SELECT start_ts, end_ts FROM compartments WHERE session_id = ? ORDER BY start_ts", (session_id,))
        return [
            (datetime.fromisoformat(row["start_ts"]).timestamp(), datetime.fromisoformat(row["end_ts"]).timestamp())
            for row in rows
        ]

    def pending_sessions(self) -> list[sqlite3.Row]:
        return self.rows("""
            SELECT pending.session_id, count(*) AS pending_count,
                   coalesce(nullif(session_meta.last_dream_at, 0), min(created_at)) AS last_dream_at
            FROM (
                SELECT session_id, created_at FROM person_candidates WHERE status = 'pending'
                UNION ALL SELECT session_id, created_at FROM lore_candidates WHERE status = 'pending'
                UNION ALL SELECT session_id, unixepoch(updated_at) FROM group_lore
                WHERE status = 'active' AND needs_review = 1
            ) AS pending LEFT JOIN session_meta USING (session_id)
            GROUP BY pending.session_id
        """)

    def get_stats(self, session_id: str = "") -> dict[str, int]:
        counts = {
            "compartments": ("compartments", "1"),
            "pending_person_candidates": ("person_candidates", "status = 'pending'"),
            "pending_lore_candidates": ("lore_candidates", "status = 'pending'"),
            "active_core": ("person_memories", "status = 'active' AND category = 'CORE'"),
            "active_banter": ("person_memories", "status = 'active' AND category = 'BANTER'"),
            "archived_memories": ("person_memories", "status = 'archived'"),
            "active_lore": ("group_lore", "status = 'active'"),
            "embeddings": ("memory_embeddings", "1"),
        }
        scope = "AND session_id = ?" if session_id else ""
        projections = [
            f"(SELECT count(*) FROM {table} WHERE {condition} {scope}) AS {key}"
            for key, (table, condition) in counts.items()
        ]
        params = (session_id,) * len(counts) if session_id else ()
        stats = dict(self.rows("SELECT " + ", ".join(projections), params)[0])
        stats["pending_candidates"] = stats["pending_person_candidates"] + stats["pending_lore_candidates"]
        return stats

    def reset(self, session_id: str = "") -> None:
        with self.transaction() as db:
            for table in (
                "memory_fts",
                "memory_embeddings",
                "person_candidates",
                "lore_candidates",
                "person_memories",
                "group_lore",
                "compartments",
                "session_meta",
            ):
                if session_id:
                    db.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
                else:
                    db.execute(f"DELETE FROM {table}")
