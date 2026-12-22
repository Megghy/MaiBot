from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
import json
import sqlite3

from .lexicon import (
    LORE_CONTENT_LIMIT,
    LORE_ORIGIN_LIMIT,
    LORE_TAG_FIELDS,
    build_canonical_lore_document,
    clean_lore_tags,
    normalize_lore_key,
)
from .store import ChatMemoryStore, MemoryKey

_TABLES = {"person_memory": "person_memories", "group_lore": "group_lore", "compartment": "compartments"}


class MissingRowError(LookupError):
    pass


class CandidateConflictError(ValueError):
    pass


class LoreConflictError(ValueError):
    pass


class LoreTitleError(ValueError):
    pass


@dataclass(slots=True)
class Mutation:
    row: dict[str, Any]
    session_id: str
    items: list[tuple[MemoryKey, str]]


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for field in ("participants", "provenance", "aliases", "keywords", "visual_cues", "media_refs"):
        column = f"{field}_json"
        if column in result:
            result[field] = json.loads(result.pop(column))
    return result


def _candidate_dict(row: sqlite3.Row, kind: str) -> Dict[str, Any]:
    item = _row_dict(row)
    item["category" if kind == "person" else "lore_kind"] = item["kind"]
    item["kind"] = kind
    return item


def _lore_values(
    db: sqlite3.Connection, session_id: str, values: Dict[str, Any], previous: sqlite3.Row | None = None,
) -> Dict[str, Any]:
    result = dict(values)
    if "title" in result:
        key = normalize_lore_key(result["title"])
        if not key:
            raise LoreTitleError("群梗标题需要包含可检索的文字")
        if previous is None or key != normalize_lore_key(previous["title"]):
            existing = db.execute(
                "SELECT id FROM group_lore WHERE session_id = ? AND canonical_key = ?",
                (session_id, key),
            ).fetchone()
            if existing is not None and (previous is None or existing["id"] != previous["id"]):
                raise LoreConflictError("本会话已存在同名群梗")
            result["canonical_key"] = key
    for field, limit in (("origin", LORE_ORIGIN_LIMIT), ("content", LORE_CONTENT_LIMIT)):
        if field in result:
            result[field] = result[field][:limit]
    for field, limit in LORE_TAG_FIELDS.items():
        if field in result:
            result[f"{field}_json"] = json.dumps(clean_lore_tags(result.pop(field), limit=limit), ensure_ascii=False)
    return result


class ChatMemoryAdmin:
    def __init__(self, store: ChatMemoryStore, caps: tuple[int, int, int] | None = None) -> None:
        self.store = store
        self.caps = caps

    def sessions(self, runtime_ids: list[str]) -> list[dict[str, Any]]:
        rows = self.store.rows("""
            SELECT session_id, max(last_ingested_ts) AS last_ingested_ts,
                   max(last_dream_at) AS last_dream_at
            FROM (
                SELECT session_id, 0.0 AS last_ingested_ts, 0.0 AS last_dream_at FROM compartments
                UNION ALL SELECT session_id, 0.0, 0.0 FROM person_memories
                UNION ALL SELECT session_id, 0.0, 0.0 FROM group_lore
                UNION ALL SELECT session_id, 0.0, 0.0 FROM person_candidates
                UNION ALL SELECT session_id, 0.0, 0.0 FROM lore_candidates
                UNION ALL SELECT session_id, last_ingested_ts, last_dream_at FROM session_meta
            ) GROUP BY session_id
        """)
        metadata = {row["session_id"]: dict(row) for row in rows}
        for session_id in runtime_ids:
            metadata.setdefault(session_id, {"session_id": session_id, "last_ingested_ts": 0.0, "last_dream_at": 0.0})
        sessions = []
        for session_id, meta in metadata.items():
            people_count = self.store.rows("""
                SELECT count(*) AS n FROM (
                    SELECT person_id FROM person_memories WHERE session_id = ?
                    UNION SELECT person_id FROM person_candidates WHERE session_id = ? AND status = 'pending'
                )
            """, (session_id, session_id))[0]["n"]
            sessions.append({**meta, "people_count": people_count})
        return sorted(sessions, key=lambda item: item["last_ingested_ts"], reverse=True)

    def compartments(self, session_id: str, search: str, page: int, page_size: int) -> tuple[list[dict[str, Any]], int]:
        where = "session_id = ?"
        params: list[Any] = [session_id]
        if search:
            where += " AND (title LIKE ? COLLATE NOCASE OR p1 LIKE ? COLLATE NOCASE OR p2 LIKE ? COLLATE NOCASE OR p4 LIKE ? COLLATE NOCASE)"
            params.extend([f"%{search}%"] * 4)
        total = self.store.rows(f"SELECT count(*) AS n FROM compartments WHERE {where}", params)[0]["n"]
        rows = self.store.rows(
            f"SELECT * FROM compartments WHERE {where} ORDER BY end_ts DESC, seq DESC LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        items = []
        for row in rows:
            item = _row_dict(row)
            counts = self.store.rows("""
                SELECT
                  (SELECT count(*) FROM person_candidates WHERE source_compartment_id = ? AND status = 'pending') AS person,
                  (SELECT count(*) FROM lore_candidates WHERE source_compartment_id = ? AND status = 'pending') AS lore
            """, (row["id"], row["id"]))[0]
            item["candidate_counts"] = dict(counts)
            items.append(item)
        return items, total

    def people(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.store.rows("""
            WITH people AS (
                SELECT person_id FROM person_memories WHERE session_id = ?
                UNION SELECT person_id FROM person_candidates WHERE session_id = ? AND status = 'pending'
            )
            SELECT p.person_id,
              coalesce((SELECT person_name FROM person_memories m WHERE m.session_id = ? AND m.person_id = p.person_id ORDER BY updated_at DESC, id DESC LIMIT 1),
                       (SELECT person_name FROM person_candidates c WHERE c.session_id = ? AND c.person_id = p.person_id ORDER BY observed_at DESC, id DESC LIMIT 1)) AS person_name,
              coalesce(sum(m.category = 'CORE' AND m.status = 'active'), 0) AS core,
              coalesce(sum(m.category = 'BANTER' AND m.status = 'active'), 0) AS banter,
              coalesce(sum(m.status = 'archived'), 0) AS archived,
              (SELECT count(*) FROM person_candidates c WHERE c.session_id = ? AND c.person_id = p.person_id AND c.status = 'pending') AS pending,
              max(max(coalesce(m.last_seen_at, ''), coalesce(
                  (SELECT max(observed_at) FROM person_candidates c
                   WHERE c.session_id = ? AND c.person_id = p.person_id AND c.status = 'pending'), ''
              ))) AS last_seen_at
            FROM people p LEFT JOIN person_memories m ON m.session_id = ? AND m.person_id = p.person_id
            GROUP BY p.person_id ORDER BY (core + banter) DESC, last_seen_at DESC
        """, (session_id, session_id, session_id, session_id, session_id, session_id, session_id))
        return [dict(row) for row in rows]

    def person_memories(
        self, session_id: str, person_id: str | None, category: str | None, status: str | None,
        search: str, page: int, page_size: int,
    ) -> tuple[list[dict[str, Any]], int]:
        where = ["session_id = ?"]
        params: list[Any] = [session_id]
        for column, value in (("person_id", person_id), ("category", category), ("status", status)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        if status is None:
            where.append("status != 'forgotten'")
        if search:
            where.append("(content LIKE ? COLLATE NOCASE OR person_name LIKE ? COLLATE NOCASE)")
            params.extend((f"%{search}%", f"%{search}%"))
        return self._page(
            "person_memories", " AND ".join(where), params,
            "status = 'active' DESC, CASE category WHEN 'CORE' THEN 0 ELSE 1 END, importance DESC, seen_count DESC, updated_at DESC, id DESC",
            page, page_size,
        )

    def lore(
        self, session_id: str, status: str | None, search: str, page: int, page_size: int,
        *, kind: str | None = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        where, params = ["session_id = ?"], [session_id]
        if status is not None:
            where.append("status = ?")
            params.append(status)
        else:
            where.append("status != 'forgotten'")
        if kind is not None:
            where.append("kind = ?")
            params.append(kind)
        if search:
            where.append(
                "(title LIKE ? OR content LIKE ? OR origin LIKE ? OR usage_example LIKE ? "
                "OR EXISTS (SELECT 1 FROM json_each(aliases_json) WHERE value LIKE ?) "
                "OR EXISTS (SELECT 1 FROM json_each(keywords_json) WHERE value LIKE ?) "
                "OR EXISTS (SELECT 1 FROM json_each(visual_cues_json) WHERE value LIKE ?))"
            )
            params.extend([f"%{search}%"] * 7)
        items, total = self._page(
            "group_lore", " AND ".join(where), params,
            "status = 'active' DESC, importance DESC, seen_count DESC, updated_at DESC, id DESC",
            page, page_size,
        )
        assets = self.store.visual_assets([item["id"] for item in items])
        for item in items:
            item["visual_assets"] = assets.get(item["id"], [])
        return items, total

    def _page(
        self, table: str, condition: str, params: list[Any], order: str, page: int, page_size: int,
    ) -> tuple[list[dict[str, Any]], int]:
        total = self.store.rows(f"SELECT count(*) AS n FROM {table} WHERE {condition}", params)[0]["n"]
        rows = self.store.rows(
            f"SELECT * FROM {table} WHERE {condition} ORDER BY {order} LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        return [_row_dict(row) for row in rows], total

    def candidates(
        self, session_id: str, kind: str | None, status: str | None, page: int, page_size: int,
    ) -> tuple[list[dict[str, Any]], int]:
        kinds = [
            (item_kind, table)
            for item_kind, table in (("person", "person_candidates"), ("lore", "lore_candidates"))
            if kind is None or kind == item_kind
        ]
        items = []
        for item_kind, table in kinds:
            condition, params = "session_id = ?", [session_id]
            if status is not None:
                condition += " AND status = ?"
                params.append(status)
            for row in self.store.rows(
                f"SELECT * FROM {table} WHERE {condition} ORDER BY observed_at DESC, id DESC", params
            ):
                items.append(_candidate_dict(row, item_kind))
        items.sort(key=lambda item: (item["observed_at"], item["id"]), reverse=True)
        total = len(items)
        offset = (page - 1) * page_size
        return items[offset : offset + page_size], total

    def create(self, target_type: str, values: dict[str, Any]) -> Mutation:
        table = _TABLES[target_type]
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        if target_type == "person_memory":
            values = {**values, "status": "active", "seen_count": 1, "first_seen_at": now,
                      "last_seen_at": now, "updated_at": now, "provenance_json": "[]"}
        elif target_type == "group_lore":
            values = {**values, "status": "active", "seen_count": 1, "last_seen_at": now, "updated_at": now}
        else:
            raise ValueError(f"Unsupported create target: {target_type}")
        with self.store.transaction() as db:
            if target_type == "group_lore":
                values = _lore_values(db, values["session_id"], values)
            row_id = self.store.insert(db, table, values)
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            session_id = row["session_id"]
            key, text = self._memory_text(target_type, row)
            self.store.reindex_text(db, key, session_id, text)
            if self.caps is not None:
                self.store.enforce_caps(db, session_id, *self.caps)
                row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            return Mutation(_row_dict(row), session_id, [(key, text)])

    def update(self, target_type: str, row_id: int, values: dict[str, Any]) -> Mutation:
        table = _TABLES[target_type]
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise MissingRowError
            session_id = row["session_id"]
            if target_type == "group_lore":
                values = _lore_values(db, session_id, values, row)
            values["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            self.store.update(db, table, row_id, values)
            updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            key, text = self._memory_text(target_type, updated)
            if updated["status"] == "forgotten":
                return Mutation(_row_dict(updated), session_id, [])
            self.store.reindex_text(db, key, session_id, text)
            if self.caps is not None and updated["status"] == "active":
                self.store.enforce_caps(db, session_id, *self.caps)
                updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            return Mutation(_row_dict(updated), session_id, [(key, text)])

    def set_status(self, target_type: str, row_id: int, status: str) -> Mutation:
        table = _TABLES[target_type]
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise MissingRowError
            previous_status = row["status"]
            session_id = row["session_id"]
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            if status == "active" and previous_status != "active":
                db.execute(
                    f"UPDATE {table} SET status = ?, last_seen_at = ?, updated_at = ? WHERE id = ?",
                    (status, now, now, row_id),
                )
            else:
                db.execute(f"UPDATE {table} SET status = ?, updated_at = ? WHERE id = ?", (status, now, row_id))
            key, text = self._memory_text(target_type, row)
            if status == "forgotten":
                db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", key)
                db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)
                items = []
            elif previous_status == "forgotten":
                self.store.reindex_text(db, key, session_id, text)
                items = [(key, text)]
            else:
                items = []
            if status == "active" and self.caps is not None:
                self.store.enforce_caps(db, session_id, *self.caps)
            updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            return Mutation(_row_dict(updated), session_id, items)

    def correct_in_session(
        self,
        session_id: str,
        target_type: str,
        row_id: int,
        *,
        content: str,
        title: str = "",
    ) -> Mutation:
        if target_type not in _TABLES:
            raise ValueError(f"Unsupported target_type: {target_type}")
        clean_content = " ".join(content.split()).strip()
        if not clean_content:
            raise ValueError("修正后的记忆内容不能为空")
        clean_title = " ".join(title.split()).strip()
        table = _TABLES[target_type]
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ? AND session_id = ?", (row_id, session_id)).fetchone()
            if row is None:
                raise MissingRowError
            if target_type in ("person_memory", "group_lore") and row["status"] == "forgotten":
                raise MissingRowError
            if target_type == "compartment":
                values: dict[str, Any] = {
                    "p1": clean_content,
                    "p2": clean_content[:120],
                    "p4": clean_content[:48],
                }
                if clean_title:
                    values["title"] = clean_title
                self.store.update(db, table, row_id, values)
                updated = db.execute("SELECT * FROM compartments WHERE id = ?", (row_id,)).fetchone()
                key: MemoryKey = ("compartment", row_id)
                text = f"{updated['title']} {updated['p1']}"
                self.store.reindex_text(db, key, session_id, text)
                return Mutation(_row_dict(updated), session_id, [(key, text)])

            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            values = {"content": clean_content, "updated_at": now}
            if target_type == "group_lore":
                if clean_title:
                    values["title"] = clean_title
                values = _lore_values(db, session_id, values, row)
            self.store.update(db, table, row_id, values)
            updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            key, text = self._memory_text(target_type, updated)
            self.store.reindex_text(db, key, session_id, text)
            return Mutation(_row_dict(updated), session_id, [(key, text)])

    def forget_in_session(self, session_id: str, target_type: str, row_id: int) -> Mutation:
        if target_type not in _TABLES:
            raise ValueError(f"Unsupported target_type: {target_type}")
        table = _TABLES[target_type]
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ? AND session_id = ?", (row_id, session_id)).fetchone()
            if row is None:
                raise MissingRowError
            key: MemoryKey = (target_type, row_id)
            if target_type == "compartment":
                db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", key)
                db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)
                db.execute(
                    "UPDATE person_candidates SET status = 'dropped' "
                    "WHERE session_id = ? AND source_compartment_id = ? AND status = 'pending'",
                    (session_id, row_id),
                )
                db.execute(
                    "UPDATE lore_candidates SET status = 'dropped' "
                    "WHERE session_id = ? AND source_compartment_id = ? AND status = 'pending'",
                    (session_id, row_id),
                )
                db.execute("DELETE FROM compartments WHERE id = ?", (row_id,))
                return Mutation({"id": row_id, "title": row["title"], "deleted": True}, session_id, [])
            if row["status"] == "forgotten":
                raise MissingRowError
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            db.execute(f"UPDATE {table} SET status = 'forgotten', updated_at = ? WHERE id = ?", (now, row_id))
            db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", key)
            db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)
            updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            return Mutation(_row_dict(updated), session_id, [])

    def delete(self, target_type: str, row_id: int) -> Mutation:
        table = _TABLES[target_type]
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise MissingRowError
            session_id = row["session_id"]
            db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", (target_type, row_id))
            db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", (target_type, row_id))
            db.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,))
            return Mutation({"deleted": 1}, session_id, [])

    def drop_candidate(self, kind: str, row_id: int) -> Mutation:
        table = "person_candidates" if kind == "person" else "lore_candidates"
        with self.store.transaction() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise MissingRowError
            if row["status"] != "pending":
                raise CandidateConflictError
            db.execute(f"UPDATE {table} SET status = 'dropped' WHERE id = ?", (row_id,))
            updated = db.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
            return Mutation(_candidate_dict(updated, kind), row["session_id"], [])

    def edit_compartment(self, row_id: int, values: dict[str, Any]) -> Mutation:
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM compartments WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise MissingRowError
            self.store.update(db, "compartments", row_id, values)
            updated = db.execute("SELECT * FROM compartments WHERE id = ?", (row_id,)).fetchone()
            session_id = updated["session_id"]
            key = ("compartment", row_id)
            text = f"{updated['title']} {updated['p1']}"
            self.store.reindex_text(db, key, session_id, text)
            return Mutation(_row_dict(updated), session_id, [(key, text)])

    @staticmethod
    def _memory_text(target_type: str, row: sqlite3.Row) -> tuple[MemoryKey, str]:
        key = (target_type, row["id"])
        if target_type == "group_lore":
            return key, build_canonical_lore_document(dict(row))
        return key, f"{row['person_name']} {row['content']}"
