from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any
import asyncio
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
from .store import ChatMemoryStore, MemoryKey, normalize_vector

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

    async def _embedding_search(self, session_id: str, query: str, limit: int) -> dict[MemoryKey, float] | None:
        try:
            client = EmbeddingServiceClient(task_name=self.cfg.embedding_task_name, request_type="chat_memory_recall")
            result = await client.embed_text(query, session_id=session_id)
            normalize_vector(result.embedding)
        except Exception as exc:
            logger.warning(f"聊天记忆召回向量不可用: {type(exc).__name__}")
            return None
        return await asyncio.to_thread(
            self.store.search_vector, session_id, result.model_identifier, result.embedding, limit
        )

    async def _search(self, session_id: str, query: str) -> str:
        limit = self.cfg.rerank.candidate_limit
        vector, fts = await asyncio.gather(
            self._embedding_search(session_id, query, limit),
            asyncio.to_thread(self.store.search_fts, session_id, query, limit),
        )
        keys = reciprocal_rank_fusion(list(vector or ()), fts)[:limit]
        rows = await asyncio.to_thread(self.store.memories, session_id, keys)
        keys = [key for key in keys if key in rows]
        if not keys:
            return ""
        documents = [f"{rows[key]['title']} {rows[key]['content']}" for key in keys]
        scores = await self.reranker.rerank(query, documents) if self.cfg.rerank.enabled else None
        if scores is not None:
            ranked = sorted(zip(keys, scores, strict=True), key=lambda pair: pair[1], reverse=True)
            selected = [key for key, score in ranked if score >= self.cfg.rerank.threshold]
        elif vector:
            selected = [key for key in vector if key in rows and vector[key] >= self.cfg.fallback_vector_threshold]
        else:
            selected = [key for key in fts if key in rows]
        lines = []
        for key in selected[: self.cfg.max_recall_items]:
            row = rows[key]
            tag = "[过往旧梗]" if row["status"] == "archived" else _TAGS[key[0]]
            content = row["content"]
            title = row["title"]
            label = f"{title} · " if title and not content.startswith(title) else ""
            lines.append(f"{tag} {label}{content}")
        return "\n".join([CHAT_MEMORY_RECALL_MARKER, *lines]) if lines else ""
