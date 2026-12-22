from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
import asyncio
import json
import re
import time

from src.common.data_models.message_component_data_model import AtComponent
from src.common.logger import get_logger
from src.config.official_configs import ChatMemoryConfig
from src.services.bot_account_service import is_bot_self
from src.services.embedding_service import EmbeddingServiceClient

from .historian import MEDIA_PLACEHOLDER_RE, message_timestamp
from .prompts import clean_text
from .reranker import DashScopeReranker
from .store import ChatMemoryStore, MemoryKey, memory_age_days, normalize_vector

logger = get_logger("chat_memory")
CHAT_MEMORY_RECALL_MARKER = "【关联记忆与梗点-内部参考】"
TRIVIAL_INPUT_RE = re.compile(
    r"(?:(?>哈+|嘿+|呵+|嘻+|嗯+|啊+|哦+|喔+|233+|lol|lmao|"
    r"早安|晚安|午安|早上好|晚上好|大家好|你好|在吗|在么|收到|确实|真的假的|"
    r"好的|好吧|行吧|可以|我懂了|知道了|没问题|谢谢|不客气|okay|ok|"
    r"今天天气(?:不错|很好|真好|好热|好冷|怎么样)?)[呀啊哦呢嘛吧啦吗]*+)++",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"[@＠][^\s，。！？、；：,.!?;:：@\[\]]+")
_VISIBLE_CHARS_RE = re.compile(r"[\W_]+")
_TAGS = {"person_memory": "[熟人梗/细节]", "group_lore": "[群共梗]", "compartment": "[历史片段]"}
_ARCHIVED_TAGS = {"person_memory": "[过往旧梗]", "group_lore": "[过往群梗]"}
_COMPARTMENT_GRACE_DAYS = 30.0
_COMPARTMENT_DECAY_PER_DAY = 0.001
_COMPARTMENT_MAX_PENALTY = 0.06
_ARCHIVED_VECTOR_MARGIN = 0.08


def _compartment_age_penalty(ref_ts: str | None, now: datetime) -> float:
    age_days = memory_age_days(ref_ts, now)
    if age_days <= _COMPARTMENT_GRACE_DAYS:
        return 0.0
    return min(_COMPARTMENT_MAX_PENALTY, (age_days - _COMPARTMENT_GRACE_DAYS) * _COMPARTMENT_DECAY_PER_DAY)


def _query_text(message: Any) -> str:
    text = MEDIA_PLACEHOLDER_RE.sub("", clean_text(message.processed_plain_text))
    for component in getattr(getattr(message, "raw_message", None), "components", ()):
        if isinstance(component, AtComponent):
            label = component.target_user_cardname or component.target_user_nickname or component.target_user_id
            text = text.replace(f"@{label}", " ")
    return " ".join(_MENTION_RE.sub(" ", text).split())


def _is_trivial(text: str) -> bool:
    meaningful = _VISIBLE_CHARS_RE.sub("", text)
    return len(meaningful) < 4 or TRIVIAL_INPUT_RE.fullmatch(meaningful) is not None


def _message_texts(messages: Sequence[Any]) -> list[tuple[float, str]]:
    results = []
    for message in messages:
        uid = str(message.message_info.user_info.user_id)
        if (text := _query_text(message)) and not is_bot_self(message.platform, uid):
            results.append((message_timestamp(message.timestamp), text))
    return sorted(dict.fromkeys(results), key=lambda item: item[0], reverse=True)


def build_focus_query(
    anchor_message: Any | None, source_messages: Sequence[Any], recent_messages: Sequence[Any]
) -> str:
    focus = _message_texts([anchor_message, *source_messages] if anchor_message is not None else source_messages)
    query = " ".join(dict.fromkeys(text for _, text in focus))
    if _is_trivial(query):
        return ""
    meaningful = _VISIBLE_CHARS_RE.sub("", query)
    if len(meaningful) < 12:
        oldest_focus = focus[-1][0]
        preceding = [text for ts, text in _message_texts(recent_messages) if ts < oldest_focus]
        query = " ".join(list(dict.fromkeys([query, *preceding]))[:3])
    return query[:240]


def reciprocal_rank_fusion(*rankings: Sequence[MemoryKey]) -> list[MemoryKey]:
    scores: dict[MemoryKey, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class Retriever:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg
        self.reranker = DashScopeReranker(cfg.rerank)
        self._cache: OrderedDict[tuple[str, str], tuple[float, str]] = OrderedDict()

    def invalidate(self, session_id: str) -> None:
        for key in list(self._cache):
            if key[0] == session_id:
                del self._cache[key]

    async def recall(
        self,
        session_id: str,
        anchor_message: Any | None,
        source_messages: Sequence[Any],
        recent_messages: Sequence[Any],
    ) -> str:
        query = await asyncio.to_thread(build_focus_query, anchor_message, source_messages, recent_messages)
        if not query:
            return ""
        key = (session_id, query.casefold())
        entry = self._cache.get(key)
        if entry is not None and entry[0] > time.monotonic():
            self._cache.move_to_end(key)
            return entry[1]
        result = await self._search(session_id, query)
        if ttl := self.cfg.recall_cache_ttl_seconds:
            self._cache[key] = (time.monotonic() + ttl, result)
            self._cache.move_to_end(key)
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
        return result

    async def _embed_query(self, session_id: str, query: str) -> tuple[str, Any] | None:
        try:
            client = EmbeddingServiceClient(task_name=self.cfg.embedding_task_name, request_type="chat_memory_recall")
            result = await client.embed_text(query, session_id=session_id)
            normalized = normalize_vector(result.embedding)
        except Exception as exc:
            logger.warning(f"聊天记忆召回向量不可用: {type(exc).__name__}")
            return None
        return result.model_identifier, normalized

    async def _embedding_search(self, session_id: str, query: str, limit: int) -> dict[MemoryKey, float] | None:
        embedded = await self._embed_query(session_id, query)
        if embedded is None:
            return None
        model_id, vector = embedded
        return await asyncio.to_thread(self.store.search_vector, session_id, model_id, vector, limit)

    async def _search_pipeline(
        self,
        session_id: str,
        query: str,
        *,
        allow_reactivate: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        limit = self.cfg.rerank.candidate_limit
        vector, fts = await asyncio.gather(
            self._embedding_search(session_id, query, limit),
            asyncio.to_thread(self.store.search_fts, session_id, query, limit),
        )
        keys = reciprocal_rank_fusion(list(vector or ()), fts)[:limit]
        rows = await asyncio.to_thread(self.store.memories, session_id, keys)
        keys = [key for key in keys if key in rows]
        if not keys:
            mode = "vector" if vector else "fts"
            return {"query": query, "mode": mode, "hits": [], "injection": ""}
        ref_now = now or datetime.now(timezone.utc)
        fused_keys = keys
        documents = [f"{rows[key]['title']} {rows[key]['content']}" for key in keys]
        scores = await self.reranker.rerank(query, documents) if self.cfg.rerank.enabled else None
        score_by_key: dict[MemoryKey, float] = {}
        effective_by_key: dict[MemoryKey, float] = {}
        if scores is not None:
            score_by_key = dict(zip(keys, scores, strict=True))
            active_floor = self.cfg.rerank.threshold
            archived_floor = max(active_floor, self.cfg.rerank.archived_threshold)
            reactivate_floor = max(archived_floor, self.cfg.rerank.reactivate_threshold)
            for key in keys:
                penalty = _compartment_age_penalty(rows[key]["ref_ts"], ref_now) if key[0] == "compartment" else 0.0
                effective_by_key[key] = score_by_key[key] - penalty
            ranked = sorted(keys, key=effective_by_key.__getitem__, reverse=True)
            selected = [
                key
                for key in ranked
                if effective_by_key[key] >= (archived_floor if rows[key]["status"] == "archived" else active_floor)
            ]
            mode = "rerank"
        elif vector:
            active_floor = self.cfg.fallback_vector_threshold
            archived_floor = min(1.0, active_floor + _ARCHIVED_VECTOR_MARGIN)
            reactivate_floor = 1.1
            for key in vector:
                if key in rows:
                    penalty = (
                        _compartment_age_penalty(rows[key]["ref_ts"], ref_now) if key[0] == "compartment" else 0.0
                    )
                    effective_by_key[key] = vector[key] - penalty
            ranked = sorted(effective_by_key, key=effective_by_key.__getitem__, reverse=True)
            selected = [
                key
                for key in ranked
                if effective_by_key[key] >= (archived_floor if rows[key]["status"] == "archived" else active_floor)
            ]
            mode = "vector"
        else:
            reactivate_floor = 1.1
            selected = [key for key in fts if key in rows]
            mode = "fts"
        chosen = selected[: self.cfg.max_recall_items]
        selected_set = set(chosen)
        reactivated_set: set[MemoryKey] = set()
        if allow_reactivate and mode == "rerank":
            to_reactivate = [
                key
                for key in chosen
                if key[0] in ("person_memory", "group_lore")
                and rows[key]["status"] == "archived"
                and score_by_key[key] >= reactivate_floor
            ]
            if to_reactivate:
                reactivated = await asyncio.to_thread(
                    self.store.reactivate_memories,
                    session_id,
                    to_reactivate,
                    self.cfg.max_core_per_person,
                    self.cfg.max_banter_per_person,
                    self.cfg.max_group_lore,
                    now=ref_now,
                )
                if reactivated:
                    reactivated_set = set(reactivated)
                    self.invalidate(session_id)
        lines = []
        hits = []
        fts_rank = {key: index for index, key in enumerate(fts, 1)}
        for key in fused_keys:
            row = rows[key]
            hits.append({
                "target_type": key[0],
                "id": key[1],
                "title": row["title"],
                "content": row["content"],
                "status": row["status"],
                "vector_score": vector.get(key) if vector else None,
                "fts_rank": fts_rank.get(key),
                "rerank_score": score_by_key.get(key) if scores is not None else None,
                "effective_score": effective_by_key.get(key),
                "selected": key in selected_set,
                "reactivated": key in reactivated_set,
            })
        for key in chosen:
            row = rows[key]
            tag = _ARCHIVED_TAGS.get(key[0], "[过往旧梗]") if row["status"] == "archived" else _TAGS[key[0]]
            content = row["content"]
            title = row["title"]
            label = f"{title} · " if title and not content.startswith(title) else ""
            lines.append(f"{tag} {label}{content}")
        injection = "\n".join([CHAT_MEMORY_RECALL_MARKER, *lines]) if lines else ""
        return {"query": query, "mode": mode, "hits": hits, "injection": injection}

    async def _search(self, session_id: str, query: str) -> str:
        return (await self._search_pipeline(session_id, query, allow_reactivate=True))["injection"]

    async def preview(self, session_id: str, query: str) -> dict[str, Any]:
        return await self._search_pipeline(session_id, query, allow_reactivate=False)

    @staticmethod
    def _matches_person(item: dict[str, Any], person_query: str) -> bool:
        needle = person_query.strip().casefold()
        if not needle:
            return True
        for field in ("person_id", "person_name", "title", "content"):
            value = str(item.get(field) or "")
            if value and needle in value.casefold():
                return True
        raw_participants = item.get("participants_json")
        if raw_participants:
            try:
                participants = json.loads(raw_participants)
            except (TypeError, ValueError):
                participants = {}
            if isinstance(participants, dict):
                for uid, name in participants.items():
                    if needle in str(uid).casefold() or needle in str(name).casefold():
                        return True
        return False

    @staticmethod
    def _matches_time(item: dict[str, Any], start_iso: str | None, end_iso: str | None) -> bool:
        if not start_iso and not end_iso:
            return True
        if item.get("target_type") == "compartment":
            item_start = str(item.get("start_ts") or "")
            item_end = str(item.get("end_ts") or "")
            if start_iso and item_end and item_end < start_iso:
                return False
            if end_iso and item_start and item_start > end_iso:
                return False
            return True
        ts = str(item.get("last_seen_at") or item.get("updated_at") or "")
        if not ts:
            return False
        if start_iso and ts < start_iso:
            return False
        if end_iso and ts > end_iso:
            return False
        return True

    async def search_tool(
        self,
        session_id: str,
        *,
        query: str = "",
        target_type: str = "all",
        person_name: str = "",
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        clean_query = query.strip()
        clean_person = person_name.strip()
        clean_type = target_type.strip().lower() or "all"
        safe_limit = max(1, min(int(limit), 20))

        if not clean_query:
            if clean_type == "person_memory":
                hits = await asyncio.to_thread(
                    self.store.find_person_memories,
                    session_id,
                    person_name=clean_person,
                    include_archived=True,
                    start_iso=start_iso,
                    end_iso=end_iso,
                    limit=safe_limit,
                )
            elif clean_type == "group_lore":
                fetch_limit = max(safe_limit * 4, 40) if clean_person else safe_limit
                rows = await asyncio.to_thread(
                    self.store.list_group_lore,
                    session_id,
                    include_archived=True,
                    start_iso=start_iso,
                    end_iso=end_iso,
                    limit=fetch_limit,
                )
                hits = [row for row in rows if self._matches_person(row, clean_person)][:safe_limit]
            elif clean_type == "compartment":
                fetch_limit = max(safe_limit * 5, 40) if clean_person else safe_limit
                rows = await asyncio.to_thread(
                    self.store.list_compartments,
                    session_id,
                    start_iso=start_iso,
                    end_iso=end_iso,
                    limit=fetch_limit,
                )
                hits = [row for row in rows if self._matches_person(row, clean_person)][:safe_limit]
            else:
                person_rows, lore_rows, comp_rows = await asyncio.gather(
                    asyncio.to_thread(
                        self.store.find_person_memories,
                        session_id,
                        person_name=clean_person,
                        include_archived=True,
                        start_iso=start_iso,
                        end_iso=end_iso,
                        limit=safe_limit,
                    ),
                    asyncio.to_thread(
                        self.store.list_group_lore,
                        session_id,
                        include_archived=True,
                        start_iso=start_iso,
                        end_iso=end_iso,
                        limit=max(safe_limit * 4, 40) if clean_person else safe_limit,
                    ),
                    asyncio.to_thread(
                        self.store.list_compartments,
                        session_id,
                        start_iso=start_iso,
                        end_iso=end_iso,
                        limit=max(safe_limit * 5, 40) if clean_person else safe_limit,
                    ),
                )
                lore_hits = [row for row in lore_rows if self._matches_person(row, clean_person)][:safe_limit]
                comp_hits = [row for row in comp_rows if self._matches_person(row, clean_person)][:safe_limit]
                # 轮询交错合并，确保 target_type="all" 下人物记忆、群共梗与历史片段都有机会返回。
                buckets = [person_rows, comp_hits, lore_hits]
                hits = []
                idx = 0
                while len(hits) < safe_limit and any(idx < len(bucket) for bucket in buckets):
                    for bucket in buckets:
                        if idx < len(bucket):
                            hits.append(bucket[idx])
                            if len(hits) == safe_limit:
                                break
                    idx += 1
            return {"query": "", "mode": "browse", "hits": hits}

        candidate_limit = max(self.cfg.rerank.candidate_limit, safe_limit * 4, 24)
        embedded, fts = await asyncio.gather(
            self._embed_query(session_id, clean_query),
            asyncio.to_thread(self.store.search_fts, session_id, clean_query, candidate_limit),
        )
        vector: dict[MemoryKey, float] | None = None
        if embedded is not None:
            model_id, query_vec = embedded
            vector = await asyncio.to_thread(self.store.search_vector, session_id, model_id, query_vec, candidate_limit)
        keys = reciprocal_rank_fusion(list(vector or ()), fts)[:candidate_limit]
        details = await asyncio.to_thread(self.store.memory_details, session_id, keys)
        filtered_keys = [
            key
            for key in keys
            if key in details
            and (clean_type == "all" or key[0] == clean_type)
            and self._matches_person(details[key], clean_person)
            and self._matches_time(details[key], start_iso, end_iso)
        ]

        supplemented_keys: list[MemoryKey] = []
        if clean_person and clean_type in ("all", "person_memory") and len(filtered_keys) < safe_limit:
            person_rows = await asyncio.to_thread(
                self.store.find_person_memories,
                session_id,
                person_name=clean_person,
                include_archived=True,
                start_iso=start_iso,
                end_iso=end_iso,
                limit=candidate_limit,
            )
            seen = set(filtered_keys)
            for row in person_rows:
                key: MemoryKey = ("person_memory", int(row["id"]))
                if key not in seen:
                    details[key] = row
                    filtered_keys.append(key)
                    supplemented_keys.append(key)
                    seen.add(key)

        if supplemented_keys and embedded is not None and vector is not None:
            model_id, query_vec = embedded
            extra_scores = await asyncio.to_thread(
                self.store.score_vector_keys, session_id, model_id, query_vec, supplemented_keys
            )
            vector = {**vector, **extra_scores}

        if not filtered_keys:
            mode = "vector" if vector else "fts"
            return {"query": clean_query, "mode": mode, "hits": []}

        documents = [f"{details[key]['title']} {details[key]['content']}" for key in filtered_keys]
        scores = await self.reranker.rerank(clean_query, documents) if self.cfg.rerank.enabled else None
        fts_rank = {key: index for index, key in enumerate(fts, 1)}
        score_by_key: dict[MemoryKey, float] = {}

        if scores is not None:
            score_by_key = dict(zip(filtered_keys, scores, strict=True))
            ranked = sorted(filtered_keys, key=score_by_key.__getitem__, reverse=True)
            floor = min(self.cfg.rerank.threshold, 0.2)
            selected = [key for key in ranked if score_by_key[key] >= floor or key in fts_rank]
            mode = "rerank"
        elif vector:
            ranked = sorted(
                filtered_keys,
                key=lambda key: (vector.get(key, -1.0), -fts_rank.get(key, 10_000)),
                reverse=True,
            )
            floor = min(self.cfg.fallback_vector_threshold, 0.3)
            selected = [key for key in ranked if vector.get(key, -1.0) >= floor or key in fts_rank]
            mode = "vector"
        else:
            selected = [key for key in filtered_keys if key in fts_rank]
            mode = "fts"

        hits: list[dict[str, Any]] = []
        for key in selected[:safe_limit]:
            hit = dict(details[key])
            hit["vector_score"] = vector.get(key) if vector else None
            hit["fts_rank"] = fts_rank.get(key)
            hit["rerank_score"] = score_by_key.get(key) if scores is not None else None
            hits.append(hit)
        return {"query": clean_query, "mode": mode, "hits": hits}
