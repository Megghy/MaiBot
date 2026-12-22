from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import asyncio
import json
import sqlite3
import time

from src.config.official_configs import ChatMemoryConfig

from .historian import index_embeddings
from .prompts import (
    build_dreamer_lore_system_prompt,
    build_dreamer_person_system_prompt,
    clean_text,
    importance,
    request_json,
    response_items,
)
from .store import ChatMemoryStore, MemoryKey, RowData


@dataclass(slots=True)
class DreamBatch:
    memory_table: str
    candidate_table: str
    target_type: str
    candidates: dict[int, RowData]
    existing: dict[int, RowData]
    operations: list[RowData]


def _memory_values(batch: DreamBatch, operation: RowData, old: RowData, sources: list[RowData]) -> RowData:
    content = clean_text(operation.get("content"))
    if batch.target_type == "person_memory":
        category = clean_text(operation.get("category", old.get("category"))).upper()
        if category not in ("CORE", "BANTER") or not content:
            return {}
        joke = content.endswith("[梗]") or any(row["tone_tag"] != "fact" for row in sources)
        if category == "BANTER" and joke:
            content = content.removesuffix("[梗]").rstrip()[:53] + "[梗]"
        return dict(category=category, content=content[: 48 if category == "CORE" else 56])
    title = clean_text(operation.get("title", old.get("title")))
    if content and title:
        return dict(title=title[:48], content=content[:64])
    return {}


def _provenance(old: RowData, sources: list[RowData]) -> str:
    ids = json.loads(old.get("provenance_json", "[]"))
    return json.dumps(list(dict.fromkeys([*ids, *(row["source_compartment_id"] for row in sources)])))


def _observation_values(batch: DreamBatch, old: RowData, sources: list[RowData]) -> RowData:
    timestamps = [row["observed_at"] for row in sources]
    if old:
        timestamps.append(old["last_seen_at"])
    values = dict(seen_count=old.get("seen_count", 0) + len(sources), last_seen_at=max(timestamps))
    if batch.target_type == "person_memory":
        latest = max(sources, key=lambda row: (row["observed_at"], row["id"]))
        values.update(person_name=latest["person_name"], provenance_json=_provenance(old, sources))
        if not old:
            values.update(person_id=latest["person_id"], first_seen_at=min(timestamps))
    return values


class Dreamer:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg

    async def _collect(self, session_id: str) -> list[DreamBatch]:
        people, lore = await asyncio.to_thread(self._snapshot, session_id)
        cfg = self.cfg
        person_prompt = build_dreamer_person_system_prompt(cfg.max_core_per_person, cfg.max_banter_per_person)
        result = []
        for candidates, existing in people:
            result.append(
                await self._plan(
                    session_id,
                    "person_memories",
                    "person_candidates",
                    "person_memory",
                    person_prompt,
                    candidates,
                    existing,
                )
            )
        if lore[0]:
            result.append(
                await self._plan(
                    session_id,
                    "group_lore",
                    "lore_candidates",
                    "group_lore",
                    build_dreamer_lore_system_prompt(cfg.max_group_lore),
                    *lore,
                )
            )
        return result

    def _matched_archived_person(
        self, session_id: str, person_id: str, candidates: list[RowData], active_ids: set[int], limit: int = 3
    ) -> list[RowData]:
        query = " ".join(row["content"] for row in candidates if row.get("content"))
        if not query:
            return []
        return self.store.search_archived_fts(
            session_id,
            "person_memory",
            query,
            limit,
            person_id=person_id,
            exclude_ids=tuple(active_ids),
        )

    def _matched_archived_lore(
        self, session_id: str, candidates: list[RowData], active_ids: set[int], limit: int = 5
    ) -> list[RowData]:
        query = " ".join(f"{row.get('title', '')} {row.get('content', '')}" for row in candidates)
        if not query.strip():
            return []
        return self.store.search_archived_fts(
            session_id,
            "group_lore",
            query,
            limit,
            exclude_ids=tuple(active_ids),
        )

    def _snapshot(self, session_id: str) -> tuple[list[tuple], tuple]:
        people: dict[str, list[RowData]] = {}
        for row in self.store.rows(
            "SELECT * FROM person_candidates WHERE session_id = ? AND status = 'pending' ORDER BY observed_at, id",
            (session_id,),
        ):
            people.setdefault(row["person_id"], []).append(dict(row))
        existing: dict[str, list[RowData]] = {}
        for row in self.store.rows(
            "SELECT * FROM person_memories WHERE session_id = ? AND status = 'active' ORDER BY id", (session_id,)
        ):
            existing.setdefault(row["person_id"], []).append(dict(row))
        lore = list(
            map(
                dict,
                self.store.rows(
                    "SELECT * FROM lore_candidates WHERE session_id = ? AND status = 'pending' ORDER BY observed_at, id",
                    (session_id,),
                ),
            )
        )
        group = list(
            map(
                dict,
                self.store.rows(
                    "SELECT * FROM group_lore WHERE session_id = ? AND status = 'active' ORDER BY id", (session_id,)
                ),
            )
        )
        person_batches: list[tuple[list[RowData], list[RowData]]] = []
        for uid, rows in people.items():
            active_rows = existing.get(uid, [])
            active_ids = {row["id"] for row in active_rows}
            archived_hits = self._matched_archived_person(session_id, uid, rows, active_ids)
            person_batches.append((rows, [*active_rows, *archived_hits]))
        if lore:
            active_lore_ids = {row["id"] for row in group}
            group = [*group, *self._matched_archived_lore(session_id, lore, active_lore_ids)]
        return person_batches, (lore, group)

    async def _plan(
        self,
        session_id: str,
        memory_table: str,
        candidate_table: str,
        target_type: str,
        prompt: str,
        candidates: list[RowData],
        existing: list[RowData],
    ) -> DreamBatch:
        response = await request_json(
            self.cfg.dreamer_task_name,
            "chat_memory_dreamer",
            session_id,
            prompt,
            {"candidates": candidates, "existing": existing},
        )
        return DreamBatch(
            memory_table,
            candidate_table,
            target_type,
            {row["id"]: row for row in candidates},
            {row["id"]: row for row in existing},
            list(response_items(response, "operations")),
        )

    def _apply_operation(
        self,
        db: sqlite3.Connection,
        session_id: str,
        batch: DreamBatch,
        operation: RowData,
        pending: dict[int, RowData],
        now: str,
    ) -> tuple[str, MemoryKey | None]:
        action = clean_text(operation.get("action")).upper()
        target_id = operation.get("target_id")
        old = batch.existing.get(target_id, {}) if type(target_id) is int else {}
        if action == "ARCHIVE" and old and old["status"] == "active":
            self.store.update(db, batch.memory_table, target_id, {"status": "archived", "updated_at": now})
            old["status"] = "archived"
            return "archived", None
        if action not in ("ADD", "UPDATE", "KEEP") or not pending:
            return "", None
        if action != "ADD" and (not old or old["status"] not in ("active", "archived")):
            return "", None
        values: RowData = {}
        if action != "KEEP":
            values = _memory_values(batch, operation, old, list(pending.values()))
            if not values:
                return "", None
            values["importance"] = importance(operation.get("importance"), old.get("importance", 60))
        if action != "ADD" and old["status"] == "archived":
            values["status"] = "active"
        values.update(_observation_values(batch, old, list(pending.values())), updated_at=now)
        if action == "ADD":
            target_id = self.store.insert(db, batch.memory_table, dict(session_id=session_id, **values))
        else:
            self.store.update(db, batch.memory_table, target_id, values)
            old.update(values)
        # KEEP can change the displayed nickname and therefore the search document.
        key = (batch.target_type, target_id)
        return {"ADD": "added", "UPDATE": "updated", "KEEP": "kept"}[action], key

    def _apply_batch(
        self,
        db: sqlite3.Connection,
        session_id: str,
        batch: DreamBatch,
        now: str,
        stats: dict[str, int],
    ) -> list[MemoryKey]:
        if not batch.candidates:
            return []
        candidate_ids = tuple(batch.candidates)
        binds = ", ".join("?" for _ in candidate_ids)
        live_candidates: set[int] = set()
        if batch.target_type == "person_memory":
            for row in db.execute(
                f"SELECT id, person_name FROM {batch.candidate_table} "
                f"WHERE session_id = ? AND status = 'pending' AND id IN ({binds})",
                (session_id, *candidate_ids),
            ).fetchall():
                cid = row[0]
                live_candidates.add(cid)
                batch.candidates[cid]["person_name"] = row[1]
        else:
            live_candidates = {
                row[0]
                for row in db.execute(
                    f"SELECT id FROM {batch.candidate_table} WHERE session_id = ? AND status = 'pending' AND id IN ({binds})",
                    (session_id, *candidate_ids),
                ).fetchall()
            }
        if not live_candidates:
            return []
        if batch.target_type == "person_memory":
            latest = max(
                (batch.candidates[cid] for cid in live_candidates),
                key=lambda row: (row["observed_at"], row["id"]),
            )
            self.store.sync_person_name_in_tx(db, session_id, latest["person_id"], latest["person_name"])
        if batch.existing:
            existing_ids = tuple(batch.existing)
            existing_binds = ", ".join("?" for _ in existing_ids)
            live_rows = {
                row["id"]: dict(row)
                for row in db.execute(
                    f"SELECT * FROM {batch.memory_table} "
                    f"WHERE session_id = ? AND status IN ('active', 'archived') AND id IN ({existing_binds})",
                    (session_id, *existing_ids),
                ).fetchall()
            }
            for eid, row in batch.existing.items():
                if eid in live_rows:
                    row.clear()
                    row.update(live_rows[eid])
                else:
                    row["status"] = "forgotten"

        statuses = {}
        changed = []
        for operation in batch.operations:
            ids = operation.get("candidate_ids")
            pending = (
                {
                    cid: batch.candidates[cid]
                    for cid in ids
                    if type(cid) is int and cid in live_candidates and cid not in statuses
                }
                if isinstance(ids, list)
                else {}
            )
            outcome, key = self._apply_operation(db, session_id, batch, operation, pending, now)
            if outcome:
                stats[outcome] += 1
            if key is not None:
                changed.append(key)
                statuses.update(dict.fromkeys(pending, "promoted"))
            if clean_text(operation.get("action")).upper() == "DROP":
                statuses.update(dict.fromkeys(pending, "dropped"))
        final = [(statuses.get(cid, "dropped"), cid) for cid in live_candidates]
        db.executemany(f"UPDATE {batch.candidate_table} SET status = ? WHERE id = ? AND status = 'pending'", final)
        for status, _ in final:
            stats[status] += 1
        return changed

    def _commit(self, session_id: str, batches: list[DreamBatch], stats: dict[str, int]) -> list[tuple[MemoryKey, str]]:
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self.store.transaction() as db:
            keys = [key for batch in batches for key in self._apply_batch(db, session_id, batch, now, stats)]
            stats["archived"] += self.store.enforce_caps(
                db, session_id, self.cfg.max_core_per_person, self.cfg.max_banter_per_person, self.cfg.max_group_lore
            )
            rows = self.store.memories(session_id, list(dict.fromkeys(keys)))
            items = [(key, f"{row['title']} {row['content']}") for key, row in rows.items()]
            for key, text in items:
                self.store.reindex_text(db, key, session_id, text)
            db.execute(
                """
                INSERT INTO session_meta(session_id, last_dream_at) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET last_dream_at = excluded.last_dream_at
            """,
                (session_id, time.time()),
            )
        return items

    async def run(self, session_id: str) -> dict[str, int]:
        batches = await self._collect(session_id)
        stats = dict.fromkeys(("added", "updated", "kept", "archived", "promoted", "dropped"), 0)
        items = await asyncio.to_thread(self._commit, session_id, batches, stats)
        missing = await asyncio.to_thread(self.store.missing_embedding_items, session_id)
        to_index = list(dict.fromkeys([*items, *missing]))
        await index_embeddings(self.store, self.cfg, session_id, to_index)
        return stats
