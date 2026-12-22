from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, List, Tuple
import asyncio
import json
import re
import time

from src.common.data_models.message_component_data_model import AtComponent
from src.common.logger import get_logger
from src.config.official_configs import ChatMemoryConfig
from src.services.bot_account_service import is_bot_self
from src.services.embedding_service import EmbeddingServiceClient

from .historian import message_media_refs, message_timestamp, split_media_text
from .prompts import clean_text
from .reranker import DashScopeReranker
from .store import (
    ChatMemoryStore,
    MemoryKey,
    RowData,
    build_canonical_lore_document,
    memory_age_days,
    normalize_lore_key,
    normalize_vector,
)
from .visual import MediaRef, search_visual_lore

logger = get_logger("chat_memory")
CHAT_MEMORY_RECALL_MARKER = "【关联记忆与梗点-内部参考】"
_LORE_REFERENCE_MARKER = (
    "【群梗与黑话词义参考（仅供听懂群友用词、热梗或认出梗图，顺其自然接话，勿主动堆砌黑话或强行科普梗义）】"
)
TRIVIAL_INPUT_RE = re.compile(
    r"(?:(?>哈+|嘿+|呵+|嘻+|嗯+|啊+|哦+|喔+|233+|lol|lmao|"
    r"早安|晚安|午安|早上好|晚上好|大家好|你好|在吗|在么|收到|确实|真的假的|"
    r"好的|好吧|行吧|可以|我懂了|知道了|没问题|谢谢|不客气|okay|ok|"
    r"今天天气(?:不错|很好|真好|好热|好冷|怎么样)?)[呀啊哦呢嘛吧啦吗]*+)++",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"[@＠][^\s，。！？、；：,.!?;:：@\[\]]+")
_VISIBLE_CHARS_RE = re.compile(r"[\W_]+")
_TAGS = {"person_memory": "[熟人梗/细节]", "compartment": "[历史片段]"}
_COMPARTMENT_GRACE_DAYS = 30.0
_COMPARTMENT_DECAY_PER_DAY = 0.001
_COMPARTMENT_MAX_PENALTY = 0.06
_ARCHIVED_VECTOR_MARGIN = 0.08
_EXACT_LORE_LIMIT = 2
_GENERIC_VISUAL_RE = re.compile(r"(?:梗图|动漫|搞笑|表情|图片|人物|动物|文字|截图|配字)+")


def _compartment_age_penalty(ref_ts: str | None, now: datetime) -> float:
    age_days = memory_age_days(ref_ts, now)
    if age_days <= _COMPARTMENT_GRACE_DAYS:
        return 0.0
    return min(_COMPARTMENT_MAX_PENALTY, (age_days - _COMPARTMENT_GRACE_DAYS) * _COMPARTMENT_DECAY_PER_DAY)


def _query_text(message: Any) -> Tuple[str, List[str]]:
    text, descriptions = split_media_text(clean_text(message.processed_plain_text))
    for component in getattr(getattr(message, "raw_message", None), "components", ()):
        if isinstance(component, AtComponent):
            label = component.target_user_cardname or component.target_user_nickname or component.target_user_id
            text = text.replace(f"@{label}", " ")
    return " ".join(_MENTION_RE.sub(" ", text).split()), descriptions


def _is_trivial(text: str) -> bool:
    meaningful = _VISIBLE_CHARS_RE.sub("", text)
    return len(meaningful) < 4 or TRIVIAL_INPUT_RE.fullmatch(meaningful) is not None


def _message_parts(
    messages: Sequence[Any], *, include_media: bool = False
) -> List[Tuple[float, str, Tuple[str, ...], Tuple[MediaRef, ...]]]:
    results = []
    for message in messages:
        uid = str(message.message_info.user_info.user_id)
        if is_bot_self(message.platform, uid):
            continue
        text, descriptions = _query_text(message)
        media_refs = message_media_refs(message) if include_media else ()
        if text or descriptions or media_refs:
            results.append((message_timestamp(message.timestamp), text, tuple(descriptions), media_refs))
    return sorted(dict.fromkeys(results), key=lambda item: item[0], reverse=True)


@dataclass(frozen=True, slots=True)
class _FocusQuery:
    query: str
    texts: Tuple[str, ...]
    descriptions: Tuple[str, ...]
    media_refs: Tuple[MediaRef, ...] = ()

    @property
    def visual_only(self) -> bool:
        return bool(self.descriptions or self.media_refs) and not self.texts


def _build_focus_query(
    anchor_message: Any | None, source_messages: Sequence[Any], recent_messages: Sequence[Any]
) -> _FocusQuery:
    messages = [anchor_message, *source_messages] if anchor_message is not None else source_messages
    focus = _message_parts(messages, include_media=True)
    texts = tuple(dict.fromkeys(text for _, text, _, _ in focus if _VISIBLE_CHARS_RE.sub("", text)))
    descriptions = tuple(dict.fromkeys(description for _, _, items, _ in focus for description in items))
    media_refs = tuple(dict.fromkeys(ref for _, _, _, refs in focus for ref in refs))
    query = " ".join(dict.fromkeys((*texts, *descriptions)))
    meaningful = _VISIBLE_CHARS_RE.sub("", query)
    if texts and len(meaningful) < 12 and TRIVIAL_INPUT_RE.fullmatch(meaningful) is None:
        oldest_focus = focus[-1][0]
        preceding = [text for ts, text, _, _ in _message_parts(recent_messages) if ts < oldest_focus and text]
        query = " ".join(list(dict.fromkeys([query, *preceding]))[:3])
    return _FocusQuery(query[:480], texts, descriptions, media_refs)


def build_focus_query(
    anchor_message: Any | None, source_messages: Sequence[Any], recent_messages: Sequence[Any]
) -> str:
    focus = _build_focus_query(anchor_message, source_messages, recent_messages)
    return "" if _is_trivial(focus.query) else focus.query


def reciprocal_rank_fusion(*rankings: Sequence[MemoryKey]) -> list[MemoryKey]:
    scores: dict[MemoryKey, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def _rerank_document(key: MemoryKey, row: RowData) -> str:
    if key[0] == "group_lore":
        return build_canonical_lore_document(row)
    return f"{row['title']} {row['content']}"


def _has_specific_visual_cues(row: RowData, descriptions: Sequence[str]) -> bool:
    cues = {normalize_lore_key(cue) for cue in json.loads(row["visual_cues_json"])}
    hits = {
        cue
        for cue in cues
        if len(specific_cue := _GENERIC_VISUAL_RE.sub("", cue)) >= 2
        and any(specific_cue in text for text in descriptions)
    }
    return len(hits) >= 2


def _recall_injection(chosen: Sequence[MemoryKey], rows: dict[MemoryKey, RowData]) -> str:
    lines, lore_lines = [], []
    for key in chosen:
        row = rows[key]
        title, content = row["title"], row["content"]
        if key[0] == "group_lore":
            aliases = json.loads(row["aliases_json"])[:4]
            alias_label = f"（亦称：{' / '.join(aliases)}）" if aliases else ""
            origin_label = f" [{row['origin']}]" if row["origin"] else ""
            archived_tag = "[过往群梗] " if row["status"] == "archived" else ""
            separator = " · " if archived_tag else "："
            lore_lines.append(f"- {archived_tag}{title}{origin_label}{alias_label}{separator}{content}")
        else:
            tag = "[过往旧梗]" if row["status"] == "archived" else _TAGS[key[0]]
            label = f"{title} · " if title and not content.startswith(title) else ""
            lines.append(f"{tag} {label}{content}")
    if lore_lines:
        lines.extend([_LORE_REFERENCE_MARKER, *lore_lines])
    return "\n".join([CHAT_MEMORY_RECALL_MARKER, *lines]) if lines else ""


@dataclass(slots=True)
class _RecallRanking:
    mode: str
    ranked: List[MemoryKey]
    selected: List[MemoryKey]
    rerank_scores: dict[MemoryKey, float]
    effective_scores: dict[MemoryKey, float]


class Retriever:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg
        self.reranker = DashScopeReranker(cfg.rerank)
        self._cache: OrderedDict[tuple[str, _FocusQuery], tuple[float, str]] = OrderedDict()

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
        focus = await asyncio.to_thread(_build_focus_query, anchor_message, source_messages, recent_messages)
        if not focus.query and not focus.media_refs:
            return ""
        key = (session_id, focus)
        entry = self._cache.get(key)
        if entry is not None and entry[0] > time.monotonic():
            self._cache.move_to_end(key)
            return entry[1]
        result = (
            await self._search_pipeline(
                session_id, focus, allow_reactivate=True, use_hybrid=not _is_trivial(focus.query)
            )
        )["injection"]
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

    def _exact_lore_keys(self, session_id: str, focus_texts: Sequence[str]) -> List[MemoryKey]:
        keys: dict[MemoryKey, None] = {}
        for text in focus_texts:
            for row in self.store.find_exact_lore_matches(session_id, text, _EXACT_LORE_LIMIT):
                keys[("group_lore", row["id"])] = None
                if len(keys) == _EXACT_LORE_LIMIT:
                    return list(keys)
        return list(keys)

    async def _rank_recall(
        self,
        query: str,
        keys: List[MemoryKey],
        rows: dict[MemoryKey, RowData],
        vector: dict[MemoryKey, float],
        fts: Sequence[MemoryKey],
        now: datetime,
    ) -> _RecallRanking:
        documents = [_rerank_document(key, rows[key]) for key in keys]
        scores = await self.reranker.rerank(query, documents) if self.cfg.rerank.enabled else None
        rerank = dict(zip(keys, scores, strict=True)) if scores is not None else {}
        if rerank:
            mode = "rerank"
            raw_scores = rerank
            active_floor = self.cfg.rerank.threshold
            archived_floor = max(active_floor, self.cfg.rerank.archived_threshold)
        elif vector:
            mode = "vector"
            raw_scores = vector
            active_floor = self.cfg.fallback_vector_threshold
            archived_floor = min(1.0, active_floor + _ARCHIVED_VECTOR_MARGIN)
        else:
            return _RecallRanking("fts", keys, [key for key in fts if key in rows], {}, {})

        effective = {}
        for key, score in raw_scores.items():
            if key in rows:
                penalty = _compartment_age_penalty(rows[key]["ref_ts"], now) if key[0] == "compartment" else 0.0
                effective[key] = score - penalty
        ranked = sorted(effective, key=effective.__getitem__, reverse=True)
        selected = [
            key
            for key in ranked
            if effective[key] >= (archived_floor if rows[key]["status"] == "archived" else active_floor)
        ]
        return _RecallRanking(
            mode, [*ranked, *(key for key in keys if key not in effective)], selected, rerank, effective
        )

    def _choose_visual_recall(
        self,
        descriptions: Sequence[str],
        rows: dict[MemoryKey, RowData],
        ranking: _RecallRanking,
        vector: dict[MemoryKey, float],
        visual_keys: Sequence[MemoryKey],
    ) -> List[MemoryKey]:
        non_lore = [key for key in ranking.selected if key[0] != "group_lore"]
        if visual_keys:
            return [*visual_keys, *non_lore]
        normalized = [normalize_lore_key(desc) for desc in descriptions]
        visual_lore = next(
            (
                key
                for key in ranking.ranked
                if key[0] == "group_lore"
                and (
                    _has_specific_visual_cues(rows[key], normalized)
                    or (
                        vector.get(key, -1.0) >= self.cfg.visual_vector_threshold
                        and ranking.rerank_scores.get(key, -1.0) >= self.cfg.visual_rerank_threshold
                    )
                )
            ),
            None,
        )
        return [key for key in ranking.ranked if key == visual_lore or key in non_lore]

    async def _reactivate(
        self,
        session_id: str,
        chosen: Sequence[MemoryKey],
        rows: dict[MemoryKey, RowData],
        rerank: dict[MemoryKey, float],
        now: datetime,
    ) -> set[MemoryKey]:
        floor = max(self.cfg.rerank.threshold, self.cfg.rerank.archived_threshold, self.cfg.rerank.reactivate_threshold)
        candidates = [
            key
            for key in chosen
            if key[0] in ("person_memory", "group_lore")
            and rows[key]["status"] == "archived"
            and rerank.get(key, -1.0) >= floor
        ]
        if not candidates:
            return set()
        reactivated = await asyncio.to_thread(
            self.store.reactivate_memories,
            session_id,
            candidates,
            self.cfg.max_core_per_person,
            self.cfg.max_banter_per_person,
            self.cfg.max_group_lore,
            now=now,
        )
        if reactivated:
            self.invalidate(session_id)
        return set(reactivated)

    async def _search_pipeline(
        self,
        session_id: str,
        focus: _FocusQuery,
        *,
        allow_reactivate: bool = False,
        use_hybrid: bool = True,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        query = focus.query
        limit = self.cfg.rerank.candidate_limit
        image_scores = await search_visual_lore(self.store, self.cfg, session_id, focus.media_refs)
        visual = {
            ("group_lore", lore_id): score
            for lore_id, score in sorted(image_scores.items(), key=lambda item: item[1], reverse=True)
        }
        exact = await asyncio.to_thread(self._exact_lore_keys, session_id, focus.texts) if focus.texts else []
        vector, fts = {}, []
        if use_hybrid:
            vector_result, fts = await asyncio.gather(
                self._embedding_search(session_id, query, limit),
                asyncio.to_thread(self.store.search_fts, session_id, query, limit),
            )
            vector = vector_result or {}
        fused = reciprocal_rank_fusion(list(vector), fts)
        keys = list(dict.fromkeys([*exact, *visual, *fused]))[:limit]
        memory_rows = await asyncio.to_thread(self.store.memories, session_id, keys) if keys else {}
        rows = {key: dict(row) for key, row in memory_rows.items()}
        keys = [key for key in keys if key in rows]
        if not keys:
            mode = "vector" if vector else "fts"
            return {"query": query, "mode": mode, "hits": [], "injection": ""}

        ref_now = now or datetime.now(timezone.utc)
        text_keys = [key for key in keys if key in exact or key in fused]
        if use_hybrid and text_keys:
            ranking = await self._rank_recall(query, text_keys, rows, vector, fts, ref_now)
        else:
            ranking = _RecallRanking("fts", text_keys, [], {}, {})
        visual_keys = [key for key in visual if key in rows]
        if focus.visual_only:
            selected = self._choose_visual_recall(focus.descriptions, rows, ranking, vector, visual_keys)
        else:
            active_exact = [key for key in exact if key in rows and rows[key]["status"] == "active"]
            selected = list(dict.fromkeys([*active_exact, *visual_keys, *ranking.selected]))
        chosen = selected[: self.cfg.max_recall_items]
        reactivated_set: set[MemoryKey] = set()
        if allow_reactivate and ranking.mode == "rerank":
            reactivated_set = await self._reactivate(session_id, chosen, rows, ranking.rerank_scores, ref_now)
        hits = self._recall_hits(keys, rows, ranking, vector, fts, set(chosen), reactivated_set, visual)
        return {"query": query, "mode": ranking.mode, "hits": hits, "injection": _recall_injection(chosen, rows)}

    @staticmethod
    def _recall_hits(
        keys: Sequence[MemoryKey],
        rows: dict[MemoryKey, RowData],
        ranking: _RecallRanking,
        vector: dict[MemoryKey, float],
        fts: Sequence[MemoryKey],
        selected: set[MemoryKey],
        reactivated: set[MemoryKey],
        image_scores: dict[MemoryKey, float],
    ) -> List[RowData]:
        hits = []
        fts_rank = {key: index for index, key in enumerate(fts, 1)}
        for key in keys:
            row = rows[key]
            hits.append(
                {
                    "target_type": key[0],
                    "id": key[1],
                    "title": row["title"],
                    "content": row["content"],
                    "status": row["status"],
                    "vector_score": vector.get(key),
                    "image_score": image_scores.get(key),
                    "fts_rank": fts_rank.get(key),
                    "rerank_score": ranking.rerank_scores.get(key),
                    "effective_score": ranking.effective_scores.get(key),
                    "selected": key in selected,
                    "reactivated": key in reactivated,
                }
            )
        return hits

    async def preview(self, session_id: str, query: str, media_refs: Sequence[MediaRef] = ()) -> dict[str, Any]:
        plain_text, descriptions = split_media_text(clean_text(query))
        texts = (plain_text,) if _VISIBLE_CHARS_RE.sub("", plain_text) else ()
        focus_query = " ".join((*texts, *descriptions)) if descriptions else query
        focus = _FocusQuery(focus_query, texts, tuple(descriptions), tuple(media_refs))
        return await self._search_pipeline(session_id, focus, use_hybrid=bool(focus_query or not media_refs))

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

        documents = [_rerank_document(key, details[key]) for key in filtered_keys]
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
