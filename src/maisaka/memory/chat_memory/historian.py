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

from src.common.data_models.message_component_data_model import EmojiComponent, ImageComponent
from src.common.logger import get_logger
from src.config.official_configs import ChatMemoryConfig
from src.services.bot_account_service import is_bot_self
from src.services.embedding_service import EmbeddingServiceClient

from .lexicon import normalize_lore_key, resolve_lore_rows
from .prompts import HISTORIAN_SYSTEM_PROMPT, clean_text, importance, request_json, response_items
from .store import ChatMemoryStore, MemoryKey, RowData, normalize_vector
from .visual import ensure_visual_embedding

logger = get_logger("chat_memory")
IMAGE_DESCRIPTION_RE = re.compile(r"\[(?:图片|表情包)\s*[：:]\s*((?:\[[^\[\]\r\n]*\]|[^\[\]\r\n])*?)\]")
MEDIA_PLACEHOLDER_RE = re.compile(
    r"\[图片(?:\s*[：:]\s*)?\]|\[(?:表情包?|动画表情|回复了|引用|视频|语音|文件)[^\]\r\n]*(?:\]|$)"
)
HISTORIAN_OVERLAP_LIMIT = 3
_LORE_CONTEXT_LIMIT = 5
_LORE_WRITE_LIMIT = 2
_LORE_MIN_CONFIDENCE = 0.8


def split_media_text(text: str) -> tuple[str, list[str]]:
    descriptions = [description for match in IMAGE_DESCRIPTION_RE.finditer(text) if (description := match[1].strip())]
    plain_text = MEDIA_PLACEHOLDER_RE.sub(" ", IMAGE_DESCRIPTION_RE.sub(" ", text))
    return " ".join(plain_text.split()), descriptions


def message_media_refs(message: Any) -> tuple[tuple[str, str], ...]:
    return tuple(
        (component.format_name, component.binary_hash)
        for component in getattr(getattr(message, "raw_message", None), "components", ())
        if isinstance(component, (ImageComponent, EmojiComponent)) and component.binary_hash
    )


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
    media_refs: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_message(cls, message: Any) -> MemoryMessage | None:
        text = clean_text(message.processed_plain_text)
        plain_text, descriptions = split_media_text(text)
        media_refs = message_media_refs(message)
        if not plain_text and not descriptions and not media_refs:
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
            media_refs,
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
    lore_updates: list[RowData]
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


def _lore_labels(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(label for item in value if (label := clean_text(item))))


def _lore_payload(item: RowData) -> RowData:
    kind = item.get("kind")
    confidence = item.get("confidence")
    return dict(
        title=clean_text(item.get("title")),
        content=clean_text(item.get("content"))[:180],
        origin=clean_text(item.get("origin"))[:48],
        keywords=_lore_labels(item.get("keywords"))[:12],
        media_refs=[ref for ref in item.get("media_refs", []) if isinstance(ref, str)][:3]
        if isinstance(item.get("media_refs"), list) else [],
        importance=importance(item.get("importance")),
        kind=kind if kind in ("slang", "meme", "gag") else "gag",
        aliases=_lore_labels(item.get("aliases"))[:12],
        visual_cues=_lore_labels(item.get("visual_cues"))[:8],
        usage_example=clean_text(item.get("usage_example"))[:120],
        confidence=confidence if type(confidence) in (int, float) and 0 <= confidence <= 1 else 0.5,
    )


def _mentions_lore(entry: RowData, texts: Sequence[str]) -> bool:
    return any(
        term in text for label in (entry["title"], *entry["aliases"])
        if (term := normalize_lore_key(label)) for text in texts
    )


def _lore_decisions(
    result: RowData, current_texts: list[str], overlap_texts: list[str], existing: Sequence[RowData]
) -> tuple[list[RowData], list[RowData]]:
    texts = [*overlap_texts, *current_texts]
    existing_by_id = {entry["id"]: entry for entry in existing}
    candidates = [
        payload for item in response_items(result, "lore_candidates")
        if current_texts and (payload := _lore_payload(item))["title"] and payload["content"]
    ]
    updates = []
    for item in response_items(result, "lore_updates"):
        action = item.get("action")
        target_id = item.get("target_id")
        target = existing_by_id.get(target_id) if type(target_id) is int else None
        if action == "touch":
            if target is not None and _mentions_lore(target, texts):
                updates.append(dict(action=action, target_id=target_id, title=target["title"]))
            continue
        payload = _lore_payload(item)
        if not normalize_lore_key(payload["title"]) or not payload["content"]:
            continue
        informed = action == "revise" and target is not None and _mentions_lore(target, texts)
        named = action == "create" and _mentions_lore(dict(title=payload["title"], aliases=[]), texts)
        if not (informed or named):
            continue
        if payload["kind"] == "gag" or payload["confidence"] < _LORE_MIN_CONFIDENCE:
            candidates.append(payload)
            continue
        updates.append(dict(action=action, target_id=target_id if informed else None, **payload))
    return updates, candidates


class Historian:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg

    async def summarize(
        self, session_id: str, window: Sequence[MemoryMessage], *, overlap_context: Sequence[MemoryMessage] = ()
    ) -> HistorySummary:
        messages = sorted(window, key=lambda message: message.timestamp)
        refs: dict[str, tuple[str, str, str]] = {}
        names, data = await asyncio.to_thread(self._history_context, session_id, messages, overlap_context, refs)
        result = await request_json(
            self.cfg.historian_task_name, "chat_memory_historian", session_id, HISTORIAN_SYSTEM_PROMPT, data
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
        human_texts = [
            normalize_lore_key(text)
            for line in data["messages"] if line["uid"] != "[BOT]"
            for text in (line["text"], *line["visual_descriptions"])
            if text
        ]
        overlap_texts = [
            normalize_lore_key(text)
            for line in data["overlap_context"] if line["uid"] != "[BOT]"
            for text in (line["text"], *line["visual_descriptions"])
            if text
        ]
        updates, candidates = _lore_decisions(result, human_texts, overlap_texts, data["existing_lore"])
        for item in (*updates, *candidates):
            item["media_refs"] = [refs[key] for key in item.get("media_refs", ()) if key in refs][:3]
        return HistorySummary(summary, _person_candidates(result, names), candidates, updates, end)

    def _history_context(
        self, session_id: str, messages: Sequence[MemoryMessage], overlap_context: Sequence[MemoryMessage],
        refs: dict[str, tuple[str, str, str]],
    ) -> tuple[dict[str, str], RowData]:
        names, transcript = self._build_transcript(messages, refs)
        _, previous = self._build_transcript(overlap_context[-HISTORIAN_OVERLAP_LIMIT:], refs)
        text = " ".join(
            fragment for line in transcript if line["uid"] != "[BOT]"
            for fragment in (line["text"], *line["visual_descriptions"])
        )
        existing = [
            dict(id=row["id"], title=row["title"], content=row["content"], kind=row["kind"], status=row["status"],
                 origin=row["origin"], keywords=json.loads(row["keywords_json"]),
                 aliases=json.loads(row["aliases_json"]), visual_cues=json.loads(row["visual_cues_json"]))
            for row in self.store.match_lore_for_text(session_id, text, limit=_LORE_CONTEXT_LIMIT)
        ]
        return names, dict(messages=transcript, overlap_context=previous, existing_lore=existing)

    @staticmethod
    def _build_transcript(
        messages: Sequence[MemoryMessage], refs: dict[str, tuple[str, str, str]]
    ) -> tuple[dict[str, str], list[RowData]]:
        accounts = {(message.platform, message.person_id) for message in messages}
        bots = {account for account in accounts if is_bot_self(*account)}
        names, transcript = {}, []
        for message in messages:
            bot = (message.platform, message.person_id) in bots
            uid = "[BOT]" if bot else message.person_id
            if not bot:
                names[uid] = message.person_name
            text, visual_descriptions = split_media_text(message.text)
            media_ids = []
            for index, (media_type, image_hash) in enumerate(message.media_refs):
                ref = f"img_{len(refs) + 1}"
                caption = visual_descriptions[index] if index < len(visual_descriptions) else ""
                refs[ref] = (media_type, image_hash, caption)
                media_ids.append(ref)
            transcript.append(
                dict(
                    uid=uid,
                    nickname="[BOT]" if bot else message.person_name,
                    text=text,
                    visual_descriptions=visual_descriptions,
                    media_refs=media_ids,
                    time=timestamp_text(message.timestamp),
                )
            )
        return names, transcript

    def commit(self, session_id: str, summary: HistorySummary) -> list[tuple[MemoryKey, str]]:
        return self.commit_batch(session_id, [summary])

    def commit_batch(self, session_id: str, summaries: Sequence[HistorySummary]) -> list[tuple[MemoryKey, str]]:
        indexed: dict[MemoryKey, str] = {}
        with self.store.transaction() as db:
            for summary in summaries:
                indexed.update(self._commit(db, session_id, summary))
        return list(indexed.items())

    def _commit(self, db: sqlite3.Connection, session_id: str, summary: HistorySummary) -> list[tuple[MemoryKey, str]]:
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
        for record in summary.people:
            self.store.insert(
                db,
                "person_candidates",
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
        return [(key, text), *self._commit_lore(db, session_id, summary, row_id)]

    def _commit_lore(
        self, db: sqlite3.Connection, session_id: str, summary: HistorySummary, row_id: int
    ) -> list[tuple[MemoryKey, str]]:
        source = dict(observed_at=summary.compartment["end_ts"], source_compartment_id=row_id)
        indexed: list[tuple[MemoryKey, str]] = []
        seen: set[MemoryKey] = set()
        priority = {"revise": 0, "create": 1, "touch": 2}
        for item in sorted(summary.lore_updates, key=lambda update: priority[update["action"]]):
            action = item["action"]
            payload = {field: value for field, value in item.items() if field != "action"}
            matches = resolve_lore_rows(db, session_id, payload)
            identity = ("id", matches[0]["id"]) if len(matches) == 1 else ("title", normalize_lore_key(payload["title"]))
            if identity in seen:
                continue
            seen.add(identity)
            if len(indexed) >= _LORE_WRITE_LIMIT and action != "touch":
                if all(row["status"] != "forgotten" for row in matches):
                    self.store.insert_lore_candidate(db, session_id, payload, **source)
                continue
            status, key, document = self.store.upsert_group_lore_lexicon(db, session_id, action, payload, **source)
            if status in ("created", "revised") and key is not None and document is not None:
                indexed.append((key, document))
                seen.add(("id", key[1]))
        for payload in summary.lore:
            self.store.insert_lore_candidate(db, session_id, payload, **source)
        return indexed

    async def process_window(self, session_id: str, window: Sequence[MemoryMessage]) -> None:
        summary = await self.summarize(session_id, window)
        indexed = await asyncio.to_thread(self.commit, session_id, summary)
        await index_embeddings(self.store, self.cfg, session_id, indexed)
        await index_visual_assets(self.store, self.cfg, session_id, [key[1] for key, _ in indexed if key[0] == "group_lore"])


async def index_visual_assets(
    store: ChatMemoryStore, cfg: ChatMemoryConfig, session_id: str, lore_ids: Sequence[int]
) -> None:
    if not lore_ids or not cfg.image_embedding_task_name:
        return
    assets = await asyncio.to_thread(store.visual_assets, lore_ids)
    for media_type, image_hash in {(a["media_type"], a["image_hash"]) for group in assets.values() for a in group}:
        await ensure_visual_embedding(store, cfg, session_id, media_type, image_hash)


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
