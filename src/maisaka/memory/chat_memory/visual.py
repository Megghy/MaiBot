from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from itertools import islice
from pathlib import Path
from sqlmodel import select

import asyncio
import time

from PIL import Image
import numpy as np

from src.common.database.database import get_db_session
from src.common.database.database_model import Images, ImageType
from src.common.logger import get_logger
from src.common.utils.image_path import StoredImagePathError, resolve_stored_image_path
from src.config.config import config_manager
from src.config.official_configs import ChatMemoryConfig
from src.services.embedding_service import EmbeddingServiceClient

from .store import ChatMemoryStore, normalize_vector

logger = get_logger("chat_memory")
VISUAL_PREPROCESS_VERSION = "chat_memory_v1"
_ARCHIVED_IMAGE_MARGIN = 0.06
_MAX_QUERY_IMAGES = 2
_MAX_SIMILAR_LORE = 2
_TASK_MODEL_KEYS: dict[tuple[int, str], str] = {}

MediaRef = tuple[str, str]
VisualEmbedding = tuple[str, np.ndarray]


def preprocess_visual_bytes(image_bytes: bytes) -> tuple[bytes, str]:
    """编码静态图片或 GIF 首帧为有界尺寸的 JPEG。"""
    with Image.open(BytesIO(image_bytes)) as image:
        image.seek(0)
        frame = image.convert("RGB")
        frame.thumbnail((768, 768), Image.Resampling.LANCZOS)
        with BytesIO() as output:
            frame.save(output, format="JPEG", quality=85)
            return output.getvalue(), "image/jpeg"


def load_stored_media_bytes(media_type: str, image_hash: str) -> bytes | None:
    if path := resolve_media_path(media_type, image_hash):
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
    return None


def resolve_media_path(media_type: str, image_hash: str) -> Path | None:
    if media_type not in ("image", "emoji") or not image_hash:
        return None
    with get_db_session() as db:
        paths = db.exec(
            select(Images.full_path).filter_by(
                image_hash=image_hash, image_type=ImageType(media_type), no_file_flag=False
            )
        ).all()
    for stored_path in paths:
        try:
            path = resolve_stored_image_path(stored_path)
        except StoredImagePathError:
            continue
        if path.is_file():
            return path
    return None


def build_visual_model_key(model_identifier: str, protocol_hash: str) -> str:
    protocol_key = protocol_hash[:12] if protocol_hash else "default"
    return f"{model_identifier}|{protocol_key}|{VISUAL_PREPROCESS_VERSION}"


def _read_embedding(store: ChatMemoryStore, image_hash: str, model_key: str) -> np.ndarray | None:
    rows = store.rows(
        "SELECT embedding FROM visual_embeddings WHERE image_hash = ? AND model_key = ? LIMIT 1",
        (image_hash, model_key),
    )
    return np.frombuffer(rows[0]["embedding"], dtype=np.float32) if rows else None


def _write_embedding(
    store: ChatMemoryStore, media_type: str, image_hash: str, model_key: str, vector: np.ndarray
) -> None:
    with store.transaction() as db:
        db.execute(
            "INSERT INTO visual_embeddings (image_hash, media_type, model_key, embedding, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(image_hash, model_key) DO UPDATE SET "
            "media_type = excluded.media_type, embedding = excluded.embedding, updated_at = excluded.updated_at",
            (image_hash, media_type, model_key, vector.tobytes(), time.time()),
        )


async def embed_and_cache_image(
    store: ChatMemoryStore,
    cfg: ChatMemoryConfig,
    session_id: str,
    media_type: str,
    image_hash: str,
    image_bytes: bytes | None = None,
) -> VisualEmbedding | None:
    task_name = cfg.image_embedding_task_name.strip()
    if not task_name:
        return None
    cache_key = (getattr(config_manager, "reload_revision", 0), task_name)
    model_key = _TASK_MODEL_KEYS.get(cache_key)
    if model_key:
        cached = await asyncio.to_thread(_read_embedding, store, image_hash, model_key)
        if cached is not None:
            return model_key, cached

    if image_bytes is None:
        image_bytes = await asyncio.to_thread(load_stored_media_bytes, media_type, image_hash)
    if image_bytes is None:
        return None
    try:
        prepared, mime_type = await asyncio.to_thread(preprocess_visual_bytes, image_bytes)
        client = EmbeddingServiceClient(task_name=task_name, request_type="chat_memory_visual")
        result = await client.embed_image(
            prepared,
            mime_type=mime_type,
            preprocess_version=VISUAL_PREPROCESS_VERSION,
            session_id=session_id,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"聊天记忆视觉向量不可用: {type(exc).__name__}")
        return None
    protocol_hash = getattr(result, "protocol_hash", None)
    if protocol_hash is None:
        protocol_hash = result.request_protocol_hash
    model_key = build_visual_model_key(result.model_identifier, protocol_hash)
    vector = normalize_vector(result.embedding)
    await asyncio.to_thread(_write_embedding, store, media_type, image_hash, model_key, vector)
    _TASK_MODEL_KEYS[cache_key] = model_key
    return model_key, vector


async def ensure_visual_embedding(
    store: ChatMemoryStore,
    cfg: ChatMemoryConfig,
    session_id: str,
    media_type: str,
    image_hash: str,
    image_bytes: bytes | None = None,
) -> VisualEmbedding | None:
    """为 Historian 提供同一视觉嵌入缓存入口。"""
    return await embed_and_cache_image(store, cfg, session_id, media_type, image_hash, image_bytes)


def _score_stored_lore(
    store: ChatMemoryStore, session_id: str, threshold: float, model_key: str, query: np.ndarray
) -> dict[int, float]:
    rows = store.rows(
        "SELECT a.lore_id, l.status, e.embedding FROM lore_visual_assets AS a "
        "JOIN group_lore AS l ON l.id = a.lore_id AND l.session_id = a.session_id "
        "JOIN visual_embeddings AS e ON e.image_hash = a.image_hash AND e.media_type = a.media_type "
        "WHERE a.session_id = ? AND l.status IN ('active', 'archived') AND e.model_key = ? "
        "AND length(e.embedding) = ? ORDER BY a.id",
        (session_id, model_key, query.nbytes),
    )
    scores: dict[int, float] = {}
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        score = min(1.0, float(query @ vector))
        floor = threshold + (_ARCHIVED_IMAGE_MARGIN if row["status"] == "archived" else 0.0)
        if score >= floor:
            lore_id = row["lore_id"]
            scores[lore_id] = max(score, scores.get(lore_id, -1.0))
    return scores


def _exact_lore_ids(
    store: ChatMemoryStore, session_id: str, media_refs: Sequence[MediaRef]
) -> tuple[dict[int, float], set[str]]:
    scores: dict[int, float] = {}
    matched_hashes: set[str] = set()
    for image_hash in dict.fromkeys(image_hash for _, image_hash in media_refs):
        hits = store.find_lore_by_image_hash(session_id, image_hash)
        if hits:
            matched_hashes.add(image_hash)
            for lore in hits:
                scores[lore["id"]] = 1.0
    return scores, matched_hashes


async def search_visual_lore(
    store: ChatMemoryStore, cfg: ChatMemoryConfig, session_id: str, media_refs: Sequence[MediaRef]
) -> dict[int, float]:
    if not media_refs or not await asyncio.to_thread(store.has_visual_assets, session_id):
        return {}
    scores, matched_hashes = await asyncio.to_thread(_exact_lore_ids, store, session_id, media_refs)
    pending = [ref for ref in dict.fromkeys(media_refs) if ref[1] not in matched_hashes]
    for media_type, image_hash in islice(pending, _MAX_QUERY_IMAGES):
        embedded = await embed_and_cache_image(store, cfg, session_id, media_type, image_hash)
        if embedded is None:
            continue
        matches = await asyncio.to_thread(_score_stored_lore, store, session_id, cfg.visual_image_threshold, *embedded)
        for lore_id, score in matches.items():
            scores[lore_id] = max(score, scores.get(lore_id, -1.0))
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:_MAX_SIMILAR_LORE])
