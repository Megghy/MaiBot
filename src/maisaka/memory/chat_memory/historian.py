from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import batched
from typing import Any
import asyncio
import json
import re
import sqlite3
import time

from src.common.logger import get_logger
from src.config.official_configs import ChatMemoryConfig
from src.services.bot_account_service import is_bot_self
from src.services.embedding_service import EmbeddingServiceClient

from .prompts import HISTORIAN_SYSTEM_PROMPT, clean_text, importance, request_json, response_items
from .store import ChatMemoryStore, MemoryKey, RowData, normalize_vector

logger = get_logger("chat_memory")
MEDIA_PLACEHOLDER_RE = re.compile(r"\[(?:图片|表情包?|动画表情|回复了|引用|视频|语音|文件)[^\]\r\n]*(?:\]|$)")


def message_timestamp(value: datetime | float) -> float:
    return value.timestamp() if isinstance(value, datetime) else float(value)


def timestamp_text(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class MemoryMessage:
    session_id: str
    timestamp: float
    platform: str
    person_id: str
    person_name: str
    text: str

    @classmethod
    def from_message(cls, message: Any) -> MemoryMessage | None:
        text = clean_text(message.processed_plain_text)
        if not MEDIA_PLACEHOLDER_RE.sub("", text).strip():
            return None
        info = message.message_info.user_info
        display_name = (
            clean_text(getattr(info, "user_cardname", ""))
            or clean_text(getattr(info, "user_nickname", ""))
            or str(info.user_id)
        )
        return cls(
            message.session_id,
            message_timestamp(message.timestamp),
            message.platform,
            str(info.user_id),
            display_name,
            text,
        )


class WindowBuffer:
    def __init__(self) -> None:
        self.messages: list[MemoryMessage] = []
        self.last_arrival = 0.0

    def push(self, message: MemoryMessage, cfg: ChatMemoryConfig) -> list[list[MemoryMessage]]:
        windows = []
        if len(self.messages) >= cfg.window_min_messages:
            if message.timestamp - self.messages[-1].timestamp >= cfg.window_idle_minutes * 60:
                windows.append(self.take())
        self.messages.append(message)
        self.last_arrival = time.monotonic()
        if len(self.messages) >= cfg.window_max_messages:
            windows.append(self.take())
        return windows

    def take(self) -> list[MemoryMessage]:
        messages, self.messages = self.messages, []
        return messages


def segment_windows(messages: Iterable[MemoryMessage], cfg: ChatMemoryConfig) -> list[list[MemoryMessage]]:
    buffer = WindowBuffer()
    windows = []
    for message in messages:
        windows.extend(buffer.push(message, cfg))
    if buffer.messages:
        windows.append(buffer.take())
    return windows


@dataclass(slots=True)
class HistorySummary:
    compartment: RowData
    people: list[RowData]
    lore: list[RowData]
    end_timestamp: float


def _person_candidates(result: dict[str, Any], names: dict[str, str]) -> list[RowData]:
    candidates = []
    for item in response_items(result, "person_candidates"):
        uid = item.get("uid")
        if not isinstance(uid, (str, int)) or str(uid) not in names:
            continue
        name = names[str(uid)]
        kind = clean_text(item.get("kind")).lower()
        content = clean_text(item.get("content"))
        if kind not in ("core", "banter") or not content or not name:
            continue
        tone = item.get("tone_tag")
        if content.startswith(name) and len(content) > len(name) and content[len(name)] in " ：:·,，":
            stripped = content[len(name) :].lstrip(" ：:·,，")
            if stripped:
                content = stripped
        candidates.append(
            dict(
                person_id=str(uid),
                person_name=name,
                kind=kind,
                content=content[:56],
                tone_tag=tone if tone in ("fact", "self_deprecation", "joke") else "fact",
            )
        )
    return candidates


def _lore_candidates(result: dict[str, Any]) -> list[RowData]:
    return [
        dict(title=title, content=content, importance=importance(item.get("importance")))
        for item in response_items(result, "lore_candidates")
        if (title := clean_text(item.get("title"))) and (content := clean_text(item.get("content")))
    ]


class Historian:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg

    async def summarize(self, session_id: str, window: Sequence[MemoryMessage]) -> HistorySummary:
        messages = sorted(window, key=lambda message: message.timestamp)
        names, transcript = await asyncio.to_thread(self._build_transcript, messages)
        result = await request_json(
            self.cfg.historian_task_name, "chat_memory_historian", session_id, HISTORIAN_SYSTEM_PROMPT, transcript
        )
        compartment = result.get("compartment")
        if not isinstance(compartment, dict):
            raise ValueError("Historian 响应缺少情景摘要")
        summary = {key: clean_text(compartment.get(key)) for key in ("title", "p1", "p2", "p4")}
        if not all(summary.values()):
            raise ValueError("Historian 情景摘要字段不完整")
        start, end = messages[0].timestamp, messages[-1].timestamp
        summary.update(
            start_ts=timestamp_text(start),
            end_ts=timestamp_text(end),
            participants_json=json.dumps(names, ensure_ascii=False),
            importance=importance(compartment.get("importance"), 50),
            msg_count=len(messages),
        )
        return HistorySummary(summary, _person_candidates(result, names), _lore_candidates(result), end)

    @staticmethod
    def _build_transcript(messages: Sequence[MemoryMessage]) -> tuple[dict[str, str], list[RowData]]:
        accounts = {(message.platform, message.person_id) for message in messages}
        bots = {account for account in accounts if is_bot_self(*account)}
        names, transcript = {}, []
        for message in messages:
            bot = (message.platform, message.person_id) in bots
            uid = "[BOT]" if bot else message.person_id
            if not bot:
                names[uid] = message.person_name
            transcript.append(
                dict(
                    uid=uid,
                    nickname="[BOT]" if bot else message.person_name,
                    text=message.text,
                    time=timestamp_text(message.timestamp),
                )
            )
        return names, transcript

    def commit(self, session_id: str, summary: HistorySummary) -> tuple[MemoryKey, str]:
        return self.commit_batch(session_id, [summary])[0]

    def commit_batch(self, session_id: str, summaries: Sequence[HistorySummary]) -> list[tuple[MemoryKey, str]]:
        with self.store.transaction() as db:
            return [self._commit(db, session_id, summary) for summary in summaries]

    def _commit(self, db: sqlite3.Connection, session_id: str, summary: HistorySummary) -> tuple[MemoryKey, str]:
        now = time.time()
        compartment = summary.compartment
        seq = db.execute(
            """
                INSERT INTO session_meta(session_id, last_seq, last_ingested_ts) VALUES (?, 1, ?)
                ON CONFLICT(session_id) DO UPDATE SET last_seq = last_seq + 1,
                    last_ingested_ts = max(last_ingested_ts, excluded.last_ingested_ts)
                RETURNING last_seq
        """,
            (session_id, summary.end_timestamp),
        ).fetchone()[0]
        row_id = self.store.insert(
            db, "compartments", dict(session_id=session_id, seq=seq, created_at=now, **compartment)
        )
        for table, records in (("person_candidates", summary.people), ("lore_candidates", summary.lore)):
            for record in records:
                self.store.insert(
                    db,
                    table,
                    dict(
                        session_id=session_id,
                        source_compartment_id=row_id,
                        observed_at=compartment["end_ts"],
                        created_at=now,
                        **record,
                    ),
                )
        key = ("compartment", row_id)
        text = f"{compartment['title']} {compartment['p1']}"
        self.store.reindex_text(db, key, session_id, text)
        return key, text

    async def process_window(self, session_id: str, window: Sequence[MemoryMessage]) -> None:
        summary = await self.summarize(session_id, window)
        indexed = await asyncio.to_thread(self.commit, session_id, summary)
        await index_embeddings(self.store, self.cfg, session_id, [indexed])


async def index_embeddings(
    store: ChatMemoryStore, cfg: ChatMemoryConfig, session_id: str, items: Sequence[tuple[MemoryKey, str]]
) -> None:
    if not items:
        return
    try:
        client = EmbeddingServiceClient(task_name=cfg.embedding_task_name, request_type="chat_memory_index")
    except Exception as exc:
        logger.warning(f"聊天记忆嵌入任务不可用: {type(exc).__name__}")
        return
    for batch in batched(items, 4):
        results = await asyncio.gather(
            *(client.embed_text(text, session_id=session_id) for _, text in batch), return_exceptions=True
        )
        for (key, _), result in zip(batch, results, strict=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                logger.warning(f"聊天记忆向量化失败 ({key[0]}/{key[1]}): {type(result).__name__}")
                continue
            try:
                normalize_vector(result.embedding)
            except ValueError:
                logger.warning(f"聊天记忆收到无效向量 ({key[0]}/{key[1]})")
                continue
            await asyncio.to_thread(store.upsert_embedding, *key, session_id, result.model_identifier, result.embedding)
