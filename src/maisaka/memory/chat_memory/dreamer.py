from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import asyncio
import json
import sqlite3
import time

from src.config.official_configs import ChatMemoryConfig

from .historian import index_embeddings, index_visual_assets
from .lexicon import LORE_CONTENT_LIMIT, LORE_ORIGIN_LIMIT, LORE_TAG_FIELDS
from .prompts import (
    build_dreamer_lore_system_prompt,
    build_dreamer_person_system_prompt,
    clean_text,
    importance,
    request_json,
    response_items,
)
from .store import (
    ChatMemoryStore,
    MemoryKey,
    RowData,
    build_canonical_lore_document,
    clean_lore_tags,
    normalize_lore_key,
    resolve_lore_rows,
)

_LORE_REVIEW_FIELDS = (
    "title",
    "canonical_key",
    "content",
    "origin",
    "kind",
    "aliases_json",
    "keywords_json",
    "visual_cues_json",
    "usage_example",
    "importance",
    "confidence",
    "needs_review",
)


@dataclass(slots=True)
class DreamBatch:
    memory_table: str
    candidate_table: str
    target_type: str
    candidates: dict[int, RowData]
    existing: dict[int, RowData]
    operations: list[RowData]


def _person_values(operation: RowData, old: RowData, sources: list[RowData]) -> RowData:
    content = clean_text(operation.get("content"))
    category = clean_text(operation.get("category", old.get("category"))).upper()
    if category not in ("CORE", "BANTER") or not content:
        return {}
    joke = content.endswith("[梗]") or any(row["tone_tag"] != "fact" for row in sources)
    if category == "BANTER" and joke:
        content = content.removesuffix("[梗]").rstrip()[:53] + "[梗]"
    return dict(category=category, content=content[: 48 if category == "CORE" else 56])


def _provenance(old: RowData, sources: list[RowData]) -> str:
    ids = json.loads(old.get("provenance_json", "[]"))
    return json.dumps(list(dict.fromkeys([*ids, *(row["source_compartment_id"] for row in sources)])))


def _person_observations(old: RowData, sources: list[RowData]) -> RowData:
    timestamps = [row["observed_at"] for row in sources]
    if old:
        timestamps.append(old["last_seen_at"])
    latest = max(sources, key=lambda row: (row["observed_at"], row["id"]))
    values = dict(
        seen_count=old.get("seen_count", 0) + len(sources),
        last_seen_at=max(timestamps),
        person_name=latest["person_name"],
        provenance_json=_provenance(old, sources),
    )
    if not old:
        values.update(person_id=latest["person_id"], first_seen_at=min(timestamps))
    return values


def _lore_payload(row: RowData) -> RowData:
    fields = (
        "id", "title", "content", "origin", "kind", "usage_example", "importance", "confidence", "status", "needs_review",
    )
    return {
        **{field: row[field] for field in fields if field in row},
        **{field: json.loads(row[f"{field}_json"]) for field in LORE_TAG_FIELDS},
    }


def _operation_ids(operation: RowData, field: str) -> tuple[int, ...]:
    ids = operation.get(field)
    if not isinstance(ids, list):
        return ()
    return tuple(dict.fromkeys(row_id for row_id in ids if type(row_id) is int))


def _lore_labels(labels: list[str], *, excluding: str = "", limit: int = 8, max_len: int = 32) -> str:
    cleaned = [clean_text(value) for value in labels]
    return json.dumps(
        clean_lore_tags(
            [label for label in cleaned if normalize_lore_key(label) != excluding], limit=limit, max_len=max_len
        ),
        ensure_ascii=False,
    )


def _lore_values(operation: RowData, reference: RowData, merged: list[RowData]) -> RowData:
    title = clean_text(operation.get("title", reference["title"]))[:48]
    canonical_key = normalize_lore_key(title)
    content = clean_text(operation.get("content"))[:LORE_CONTENT_LIMIT]
    kind = clean_text(operation.get("kind", reference["kind"])).lower()
    if not canonical_key or not content or kind not in ("slang", "meme", "gag"):
        return {}
    labels = {
        name: operation[name] if name in operation else [
            label for row in (reference, *merged) for label in json.loads(row[f"{name}_json"])
        ]
        for name in LORE_TAG_FIELDS
    }
    confidence = operation.get("confidence", reference["confidence"])
    if not all(isinstance(items, list) for items in labels.values()):
        return {}
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        return {}
    old_titles = [row["title"] for row in merged]
    if merged:
        old_titles.append(reference["title"])
    origin = next((row["origin"] for row in (reference, *merged) if row["origin"]), "")
    return dict(
        title=title,
        canonical_key=canonical_key,
        content=content,
        origin=clean_text(operation.get("origin", origin))[:LORE_ORIGIN_LIMIT],
        kind=kind,
        aliases_json=_lore_labels(
            [*old_titles, *labels["aliases"]], excluding=canonical_key, limit=LORE_TAG_FIELDS["aliases"], max_len=48
        ),
        keywords_json=_lore_labels(labels["keywords"], limit=LORE_TAG_FIELDS["keywords"]),
        visual_cues_json=_lore_labels(labels["visual_cues"]),
        usage_example=clean_text(operation.get("usage_example", reference["usage_example"]))[:120],
        confidence=confidence,
        importance=importance(operation.get("importance"), reference["importance"]),
    )


def _lore_observations(existing: list[RowData], candidates: list[RowData]) -> RowData:
    timestamps = [row["last_seen_at"] for row in existing] + [row["observed_at"] for row in candidates]
    provenance = dict.fromkeys(
        [source_id for row in existing for source_id in json.loads(row["provenance_json"])]
        + [row["source_compartment_id"] for row in candidates]
    )
    return dict(
        seen_count=sum(row["seen_count"] for row in existing) + len(candidates),
        last_seen_at=max(timestamps),
        provenance_json=json.dumps(list(provenance)),
    )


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
        if lore[0] or any(row["needs_review"] for row in lore[1]):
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
        query = " ".join(
            " ".join((row["title"], row["content"], *json.loads(row["aliases_json"]))) for row in candidates
        )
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
                    "SELECT * FROM group_lore WHERE session_id = ? "
                    "AND (status = 'active' OR (status = 'archived' AND needs_review = 1)) "
                    "ORDER BY needs_review DESC, id",
                    (session_id,),
                ),
            )
        )
        person_batches: list[tuple[list[RowData], list[RowData]]] = []
        for uid, rows in people.items():
            active_rows = existing.get(uid, [])
            active_ids = {row["id"] for row in active_rows}
            archived_hits = self._matched_archived_person(session_id, uid, rows, active_ids)
            person_batches.append((rows, [*active_rows, *archived_hits]))
        review_rows = [row for row in group if row["needs_review"]]
        if lore or review_rows:
            existing_ids = {row["id"] for row in group}
            group.extend(self._matched_archived_lore(session_id, [*lore, *review_rows], existing_ids))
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
        payload = {"candidates": candidates, "existing": existing}
        if target_type == "group_lore":
            payload = {key: [_lore_payload(row) for row in rows] for key, rows in payload.items()}
        response = await request_json(
            self.cfg.dreamer_task_name,
            "chat_memory_dreamer",
            session_id,
            prompt,
            payload,
        )
        return DreamBatch(
            memory_table,
            candidate_table,
            target_type,
            {row["id"]: row for row in candidates},
            {row["id"]: row for row in existing},
            list(response_items(response, "operations")),
        )

    def _apply_person_operation(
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
            values = _person_values(operation, old, list(pending.values()))
            if not values:
                return "", None
            values["importance"] = importance(operation.get("importance"), old.get("importance", 60))
        if action != "ADD" and old["status"] == "archived":
            values["status"] = "active"
        values.update(_person_observations(old, list(pending.values())), updated_at=now)
        if action == "ADD":
            target_id = self.store.insert(db, batch.memory_table, dict(session_id=session_id, **values))
        else:
            self.store.update(db, batch.memory_table, target_id, values)
            old.update(values)
        # KEEP can change the displayed nickname and therefore the search document.
        key = (batch.target_type, target_id)
        return {"ADD": "added", "UPDATE": "updated", "KEEP": "kept"}[action], key

    def _apply_person_batch(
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
        live_candidates = set()
        for row in db.execute(
            f"SELECT id, person_name FROM {batch.candidate_table} "
            f"WHERE session_id = ? AND status = 'pending' AND id IN ({binds})",
            (session_id, *candidate_ids),
        ):
            cid = row["id"]
            live_candidates.add(cid)
            batch.candidates[cid]["person_name"] = row["person_name"]
        if not live_candidates:
            return []
        latest = max((batch.candidates[cid] for cid in live_candidates), key=lambda row: (row["observed_at"], row["id"]))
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
            pending = {
                cid: batch.candidates[cid]
                for cid in _operation_ids(operation, "candidate_ids")
                if cid in live_candidates and cid not in statuses
            }
            outcome, key = self._apply_person_operation(db, session_id, batch, operation, pending, now)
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

    def _add_lore(
        self, db: sqlite3.Connection, session_id: str, operation: RowData, pending: list[RowData], now: str
    ) -> tuple[str, int | None, bool]:
        if not pending or not (values := _lore_values(operation, pending[-1], [])):
            return "", None, False
        matches = resolve_lore_rows(db, session_id, values)
        if len(matches) > 1 or (matches and matches[0]["status"] == "forgotten"):
            return "", None, False
        if matches:
            old = dict(matches[0])
            observations = _lore_observations([old], pending)
            self.store.update(db, "group_lore", old["id"], dict(**observations, status="active", updated_at=now))
            return "kept", old["id"], False
        values.update(_lore_observations([], pending), updated_at=now)
        row_id = self.store.insert(db, "group_lore", dict(session_id=session_id, **values))
        return "added", row_id, True

    def _review_lore(
        self,
        db: sqlite3.Connection,
        session_id: str,
        operation: RowData,
        action: str,
        old: RowData,
        merged: list[RowData],
        pending: list[RowData],
        now: str,
    ) -> tuple[str, int | None, bool]:
        row_id = old["id"]
        values = dict(needs_review=0, updated_at=now)
        if action == "ARCHIVE" and old["status"] == "active":
            self.store.update(db, "group_lore", row_id, dict(**values, status="archived"))
            return "archived", row_id, False
        if action not in ("UPDATE", "KEEP", "MERGE"):
            return "", None, False
        if not pending and not any(row["needs_review"] for row in (old, *merged)):
            return "", None, False
        if action != "KEEP":
            fields = _lore_values(operation, old, merged)
            if not fields:
                return "", None, False
            retained_ids = {row_id, *(row["id"] for row in merged)}
            if any(row["id"] not in retained_ids for row in resolve_lore_rows(db, session_id, fields)):
                if fields["canonical_key"] != normalize_lore_key(old["title"]):
                    return "", None, False
                fields["canonical_key"] = old["canonical_key"]
            values.update(fields)
        values.update(_lore_observations([old, *merged], pending))
        if pending or any(row["status"] == "active" for row in merged):
            values["status"] = "active"
        self.store.merge_visual_assets_in_tx(db, row_id, [row["id"] for row in merged])
        for row in merged:
            key = ("group_lore", row["id"])
            db.execute("DELETE FROM memory_fts WHERE target_type = ? AND target_id = ?", key)
            db.execute("DELETE FROM memory_embeddings WHERE target_type = ? AND target_id = ?", key)
            db.execute("DELETE FROM group_lore WHERE id = ?", (row["id"],))
        self.store.update(db, "group_lore", row_id, values)
        changed = build_canonical_lore_document(old) != build_canonical_lore_document({**old, **values})
        return {"UPDATE": "updated", "KEEP": "kept", "MERGE": "merged"}[action], row_id, changed

    def _apply_lore_batch(
        self, db: sqlite3.Connection, session_id: str, batch: DreamBatch, now: str, stats: dict[str, int],
        visual_lore_ids: set[int],
    ) -> list[MemoryKey]:
        candidates = {
            row["id"]: dict(row)
            for row in db.execute("SELECT * FROM lore_candidates WHERE session_id = ? AND status = 'pending'", (session_id,))
            if row["id"] in batch.candidates
        }
        # Recalling a lore entry may update its observations while Dreamer is planning.
        # Only edits to the reviewed content invalidate the plan.
        existing = {
            row["id"]: dict(row)
            for row in db.execute(
                "SELECT * FROM group_lore WHERE session_id = ? AND status IN ('active', 'archived')", (session_id,)
            )
            if row["id"] in batch.existing
            and all(row[field] == batch.existing[row["id"]][field] for field in _LORE_REVIEW_FIELDS)
        }
        if not candidates and not any(row["needs_review"] for row in existing.values()):
            return []
        statuses: dict[int, str] = {}
        changed: list[MemoryKey] = []
        invalidated = batch.existing.keys() - existing.keys()
        for operation in batch.operations:
            action = clean_text(operation.get("action")).upper()
            candidate_ids = _operation_ids(operation, "candidate_ids")
            available = [cid for cid in candidate_ids if cid in candidates and cid not in statuses]
            pending = [candidates[cid] for cid in available]
            target_id = operation.get("target_id")
            source_ids = _operation_ids(operation, "source_ids") if action == "MERGE" else ()
            if action == "DROP":
                statuses.update(dict.fromkeys(available, "dropped"))
                continue
            if any(cid not in candidates for cid in candidate_ids if cid in batch.candidates):
                statuses.update(dict.fromkeys(available, "pending"))
                continue
            if candidate_ids and not available:
                continue
            referenced = {target_id, *source_ids} if type(target_id) is int else set(source_ids)
            if referenced & invalidated:
                statuses.update(dict.fromkeys(available, "pending"))
                continue
            if action == "ADD":
                outcome, row_id, reindex = self._add_lore(db, session_id, operation, pending, now)
            elif type(target_id) is int and target_id in existing and (
                action != "MERGE" or (source_ids and all(sid != target_id and sid in existing for sid in source_ids))
            ):
                # Earlier ADD operations may have observed the same entry through an alias.
                old = dict(db.execute("SELECT * FROM group_lore WHERE id = ?", (target_id,)).fetchone())
                merged = [
                    dict(db.execute("SELECT * FROM group_lore WHERE id = ?", (source_id,)).fetchone())
                    for source_id in source_ids
                ]
                outcome, row_id, reindex = self._review_lore(
                    db, session_id, operation, action, old, merged, pending, now
                )
                if outcome:
                    for source_id in source_ids:
                        del existing[source_id]
            else:
                continue
            if row_id is None:
                continue
            stats[outcome] += 1
            if reindex:
                changed.append(("group_lore", row_id))
            if outcome != "archived":
                statuses.update(dict.fromkeys(available, "promoted"))
                refs = [ref for row in pending for ref in json.loads(row["media_refs_json"])]
                if action == "MERGE" or self.store.attach_visual_assets_in_tx(
                    db, session_id, row_id, refs, "dreamer"
                ):
                    visual_lore_ids.add(row_id)
        final = [(statuses.get(cid, "dropped"), cid) for cid in candidates if statuses.get(cid) != "pending"]
        db.executemany("UPDATE lore_candidates SET status = ? WHERE id = ?", final)
        for status, _ in final:
            stats[status] += 1
        return changed

    def _commit(
        self, session_id: str, batches: list[DreamBatch], stats: dict[str, int],
    ) -> tuple[list[tuple[MemoryKey, str]], set[int]]:
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        visual_lore_ids: set[int] = set()
        with self.store.transaction() as db:
            keys = []
            for batch in batches:
                if batch.target_type == "group_lore":
                    keys.extend(self._apply_lore_batch(db, session_id, batch, now, stats, visual_lore_ids))
                else:
                    keys.extend(self._apply_person_batch(db, session_id, batch, now, stats))
            stats["archived"] += self.store.enforce_caps(
                db, session_id, self.cfg.max_core_per_person, self.cfg.max_banter_per_person, self.cfg.max_group_lore
            )
            rows = self.store.memory_details(session_id, list(dict.fromkeys(keys)))
            items = [
                (key, build_canonical_lore_document(row) if key[0] == "group_lore" else f"{row['title']} {row['content']}")
                for key, row in rows.items()
            ]
            for key, text in items:
                self.store.reindex_text(db, key, session_id, text)
            db.execute(
                """
                INSERT INTO session_meta(session_id, last_dream_at) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET last_dream_at = excluded.last_dream_at
            """,
                (session_id, time.time()),
            )
        return items, visual_lore_ids

    async def run(self, session_id: str) -> dict[str, int]:
        batches = await self._collect(session_id)
        stats = dict.fromkeys(("added", "updated", "kept", "archived", "merged", "promoted", "dropped"), 0)
        items, visual_lore_ids = await asyncio.to_thread(self._commit, session_id, batches, stats)
        missing = await asyncio.to_thread(self.store.missing_embedding_items, session_id)
        to_index = list(dict.fromkeys([*items, *missing]))
        await index_embeddings(self.store, self.cfg, session_id, to_index)
        await index_visual_assets(self.store, self.cfg, session_id, sorted(visual_lore_ids))
        return stats
