from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any
import re
import sqlite3

import numpy as np

from src.common.paths import get_instance_root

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
    SELECT 'person_memory' AS target_type, id, person_name AS title, content, status
    FROM person_memories WHERE session_id = ? AND status IN ('active', 'archived')
    UNION ALL
    SELECT 'group_lore', id, title, content, status FROM group_lore WHERE session_id = ? AND status = 'active'
    UNION ALL
    SELECT 'compartment', id, title, p1, 'active' FROM compartments WHERE session_id = ?
"""
_CAP_ORDER = "importance DESC, seen_count DESC, updated_at DESC, id DESC"

type MemoryKey = tuple[str, int]
type RowData = dict[str, Any]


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
            self._db.executescript("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
            self._db.executescript(_SCHEMA)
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

    def upsert_fts(self, target_type: str, target_id: int, session_id: str, text: str) -> None:
        with self.transaction() as db:
            self._write_fts(db, target_type, target_id, session_id, text)

    def reindex_text(self, db: sqlite3.Connection, key: MemoryKey, session_id: str, text: str) -> None:
        self._write_fts(db, *key, session_id, text)
        db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)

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

    def enforce_caps(self, db: sqlite3.Connection, session_id: str, core: int, banter: int, lore: int) -> int:
        people = db.execute(
            f"""
            UPDATE person_memories SET status = 'archived' WHERE id IN (
                SELECT id FROM (
                    SELECT id, category, row_number() OVER (PARTITION BY person_id, category ORDER BY {_CAP_ORDER}) AS n
                    FROM person_memories WHERE session_id = ? AND status = 'active'
                ) WHERE n > CASE category WHEN 'CORE' THEN ? ELSE ? END
            )
        """,
            (session_id, core, banter),
        ).rowcount
        groups = db.execute(
            f"""
            UPDATE group_lore SET status = 'archived' WHERE id IN (
                SELECT id FROM group_lore WHERE session_id = ? AND status = 'active'
                ORDER BY {_CAP_ORDER} LIMIT -1 OFFSET ?
            )
        """,
            (session_id, lore),
        ).rowcount
        self.remove_archived_lore_indexes(db, session_id)
        return people + groups

    @staticmethod
    def remove_archived_lore_indexes(db: sqlite3.Connection, session_id: str) -> None:
        for table in ("memory_embeddings", "memory_fts"):
            db.execute(
                f"""DELETE FROM {table} WHERE target_type = 'group_lore' AND session_id = ? AND target_id IN (
                SELECT id FROM group_lore WHERE session_id = ? AND status = 'archived'
            )""",
                (session_id, session_id),
            )

    def missing_embedding_items(self, session_id: str) -> list[tuple[MemoryKey, str]]:
        rows = self.rows(
            f"""
            SELECT m.target_type, m.id, m.title, m.content
            FROM ({_MEMORY_ROWS}) AS m
            WHERE NOT EXISTS (
                SELECT 1 FROM memory_embeddings AS e
                WHERE e.session_id = ? AND e.target_type = m.target_type AND e.target_id = m.id
            )
            """,
            (session_id, session_id, session_id, session_id),
        )
        return [((row["target_type"], row["id"]), f"{row['title']} {row['content']}") for row in rows]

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
