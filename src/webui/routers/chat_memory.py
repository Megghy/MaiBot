from __future__ import annotations

from typing import Annotated, Any, List, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import select
import asyncio

from src.chat.message_receive.chat_manager import chat_manager
from src.common.database.database import get_db_session
from src.common.database.database_model import ChatSession
from src.config.config import global_config
from src.maisaka.memory.chat_memory.admin import (
    CandidateConflictError,
    ChatMemoryAdmin,
    LoreConflictError,
    LoreTitleError,
    MissingRowError,
)
from src.maisaka.memory.chat_memory.historian import index_embeddings
from src.maisaka.memory.chat_memory.service import ChatMemoryDisabledError, chat_memory_service
from src.maisaka.memory.chat_memory.store import resolve_db_path
from src.maisaka.memory.chat_memory.visual import resolve_media_path
from src.webui.dependencies import require_auth
from src.webui.session_display import build_session_display_name_cache

router = APIRouter(prefix="/chat-memory", tags=["chat-memory"], dependencies=[Depends(require_auth)])

LoreKind = Literal["slang", "meme", "gag"]
LoreTerm = Annotated[str, Field(min_length=1, max_length=32)]
LoreTags = Annotated[List[LoreTerm], Field(max_length=12)]
VisualCues = Annotated[List[LoreTerm], Field(max_length=8)]


class PersonCreate(BaseModel):
    session_id: str = Field(..., min_length=1)
    person_id: str = Field(..., min_length=1)
    person_name: str = Field(..., min_length=1)
    category: Literal["CORE", "BANTER"]
    content: str = Field(..., min_length=1, max_length=60)
    importance: int = Field(60, ge=0, le=100)


class PersonPatch(BaseModel):
    person_name: str | None = Field(None, min_length=1)
    category: Literal["CORE", "BANTER"] | None = None
    content: str | None = Field(None, min_length=1, max_length=60)
    importance: int | None = Field(None, ge=0, le=100)


class LoreCreate(BaseModel):
    session_id: str = Field(..., min_length=1)
    kind: LoreKind = "gag"
    title: str = Field(..., min_length=1, max_length=48)
    content: str = Field(..., min_length=1, max_length=180)
    origin: str = Field("", max_length=48)
    aliases: LoreTags = Field(default_factory=list)
    keywords: LoreTags = Field(default_factory=list)
    visual_cues: VisualCues = Field(default_factory=list)
    usage_example: str = Field("", max_length=120)
    importance: int = Field(60, ge=0, le=100)


class LorePatch(BaseModel):
    kind: LoreKind | None = None
    title: str | None = Field(None, min_length=1, max_length=48)
    content: str | None = Field(None, min_length=1, max_length=180)
    origin: str | None = Field(None, max_length=48)
    aliases: LoreTags | None = None
    keywords: LoreTags | None = None
    visual_cues: VisualCues | None = None
    usage_example: str | None = Field(None, max_length=120)
    importance: int | None = Field(None, ge=0, le=100)


class CompartmentPatch(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=32)
    p1: str | None = Field(None, min_length=1, max_length=400)
    p2: str | None = Field(None, min_length=1, max_length=200)
    p4: str | None = Field(None, min_length=1, max_length=40)
    importance: int | None = Field(None, ge=0, le=100)


class RecallPreviewRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1, max_length=240)


def _runtime():
    try:
        return chat_memory_service.require_runtime()
    except ChatMemoryDisabledError as exc:
        raise HTTPException(status_code=409, detail="群聊记忆引擎未启用") from exc


def _admin_for(runtime: Any) -> ChatMemoryAdmin:
    cfg = runtime.cfg
    return ChatMemoryAdmin(
        runtime.store,
        caps=(cfg.max_core_per_person, cfg.max_banter_per_person, cfg.max_group_lore),
    )


def _admin() -> ChatMemoryAdmin:
    return _admin_for(_runtime())


def _missing() -> HTTPException:
    return HTTPException(status_code=404, detail="记录不存在")


async def _write(target_type: str, row_id: int | None, values: dict[str, Any]) -> dict[str, Any]:
    runtime = _runtime()
    try:
        admin = _admin_for(runtime)
        if row_id is None:
            result = await asyncio.to_thread(admin.create, target_type, values)
        else:
            result = await asyncio.to_thread(admin.update, target_type, row_id, values)
    except MissingRowError as exc:
        raise _missing() from exc
    except LoreConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LoreTitleError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    runtime.retriever.invalidate(result.session_id)
    await index_embeddings(runtime.store, runtime.cfg, result.session_id, result.items)
    return result.row


@router.get("/status")
def status() -> dict[str, Any]:
    cfg = global_config.chat_memory
    runtime = chat_memory_service._runtime
    return {
        "enabled": runtime is not None,
        "db_path": str(runtime.store.path if runtime is not None else resolve_db_path(cfg.db_path)).replace("\\", "/"),
        "stats": runtime.store.get_stats() if runtime is not None else {},
        "config": {
            "max_core_per_person": cfg.max_core_per_person,
            "max_banter_per_person": cfg.max_banter_per_person,
            "max_group_lore": cfg.max_group_lore,
            "window_max_messages": cfg.window_max_messages,
            "dreamer_min_pending_candidates": cfg.dreamer_min_pending_candidates,
            "dreamer_interval_hours": cfg.dreamer_interval_hours,
        },
    }


@router.get("/sessions")
def sessions() -> dict[str, Any]:
    runtime = _runtime()
    admin = ChatMemoryAdmin(runtime.store)
    runtime_ids = list(runtime.buffers)
    items = admin.sessions(runtime_ids)
    ids = [item["session_id"] for item in items]
    with get_db_session() as session:
        names = build_session_display_name_cache(ids, session, include_message_fallback=False)
        sessions_by_id = {row.session_id: row for row in session.exec(select(ChatSession).where(ChatSession.session_id.in_(ids))).all()}
    for item in items:
        sid = item["session_id"]
        chat = sessions_by_id.get(sid)
        item["chat_name"] = names[sid] if chat else chat_manager.get_session_name(sid) or sid
        item["platform"] = chat.platform if chat else None
        item["account_id"] = chat.account_id if chat else None
        item["target_id"] = chat.group_id or chat.user_id if chat else None
        item["is_group"] = bool(chat.group_id) if chat else True
        item["stats"] = runtime.store.get_stats(sid)
        item["runtime"] = runtime.snapshot(sid)
    return {"items": items}


@router.get("/compartments")
def compartments(session_id: str, search: str = "", page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100)):
    items, total = _admin().compartments(session_id, search, page, page_size)
    return {"items": items, "total": total}


@router.get("/people")
def people(session_id: str):
    return {"items": _admin().people(session_id)}


@router.get("/person-memories")
def person_memories(session_id: str, person_id: str | None = None, category: Literal["CORE", "BANTER"] | None = None, status: Literal["active", "archived"] | None = None, search: str = "", page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200)):
    items, total = _admin().person_memories(session_id, person_id, category, status, search, page, page_size)
    return {"items": items, "total": total}


@router.get("/lore")
def lore(
    session_id: str,
    status: Literal["active", "archived"] | None = None,
    search: str = "",
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    kind: LoreKind | None = None,
):
    items, total = _admin().lore(session_id, status, search, page, page_size, kind=kind)
    return {"items": items, "total": total}


@router.get("/candidates")
def candidates(session_id: str, kind: Literal["person", "lore"] | None = None, status: Literal["pending", "promoted", "dropped"] = "pending", page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200)):
    items, total = _admin().candidates(session_id, kind, status, page, page_size)
    return {"items": items, "total": total}


@router.post("/person-memories")
async def create_person_memory(body: PersonCreate):
    return await _write("person_memory", None, body.model_dump())


@router.patch("/person-memories/{row_id}")
async def update_person_memory(row_id: int, body: PersonPatch):
    return await _write("person_memory", row_id, body.model_dump(exclude_unset=True, exclude_none=True))


@router.post("/person-memories/{row_id}/archive")
async def archive_person_memory(row_id: int):
    return await _set_status("person_memory", row_id, "archived")


@router.post("/person-memories/{row_id}/restore")
async def restore_person_memory(row_id: int):
    return await _set_status("person_memory", row_id, "active")


@router.delete("/person-memories/{row_id}")
async def delete_person_memory(row_id: int):
    return await _delete("person_memory", row_id)


@router.post("/lore")
async def create_lore(body: LoreCreate):
    return await _write("group_lore", None, body.model_dump())


@router.patch("/lore/{row_id}")
async def update_lore(row_id: int, body: LorePatch):
    return await _write("group_lore", row_id, body.model_dump(exclude_unset=True, exclude_none=True))


@router.post("/lore/{row_id}/archive")
async def archive_lore(row_id: int):
    return await _set_status("group_lore", row_id, "archived")


@router.post("/lore/{row_id}/restore")
async def restore_lore(row_id: int):
    return await _set_status("group_lore", row_id, "active")


@router.delete("/lore/{row_id}")
async def delete_lore(row_id: int):
    return await _delete("group_lore", row_id)


@router.delete("/lore/{row_id}/visual-assets/{asset_id}")
def delete_visual_asset(row_id: int, asset_id: int):
    runtime = _runtime()
    session_id = runtime.store.delete_visual_asset(row_id, asset_id)
    if session_id is None:
        raise _missing()
    runtime.retriever.invalidate(session_id)
    return {"deleted": 1}


@router.post("/lore/{row_id}/enrich")
async def enrich_lore(row_id: int):
    _runtime()
    try:
        return await chat_memory_service.enrich_lore(row_id)
    except MissingRowError as exc:
        raise _missing() from exc


@router.get("/media/{media_type}/{image_hash}")
def media(media_type: Literal["image", "emoji"], image_hash: Annotated[str, Path(pattern=r"^[a-fA-F0-9]+$")]):
    _runtime()
    path = resolve_media_path(media_type, image_hash)
    if path is None:
        raise _missing()
    return FileResponse(path)


@router.patch("/compartments/{row_id}")
async def update_compartment(row_id: int, body: CompartmentPatch):
    runtime = _runtime()
    try:
        result = await asyncio.to_thread(ChatMemoryAdmin(runtime.store).edit_compartment, row_id, body.model_dump(exclude_unset=True, exclude_none=True))
    except MissingRowError as exc:
        raise _missing() from exc
    runtime.retriever.invalidate(result.session_id)
    await index_embeddings(runtime.store, runtime.cfg, result.session_id, result.items)
    return result.row


@router.delete("/compartments/{row_id}")
async def delete_compartment(row_id: int):
    return await _delete("compartment", row_id)


@router.post("/candidates/{kind}/{row_id}/drop")
async def drop_candidate(kind: Literal["person", "lore"], row_id: int):
    try:
        result = await asyncio.to_thread(_admin().drop_candidate, kind, row_id)
    except MissingRowError as exc:
        raise _missing() from exc
    except CandidateConflictError as exc:
        raise HTTPException(status_code=409, detail="候选状态已变更") from exc
    _runtime().retriever.invalidate(result.session_id)
    return result.row


@router.post("/sessions/{session_id}/dream")
async def dream(session_id: str):
    _runtime()
    return {"result": await chat_memory_service.run_dream_now(session_id)}


@router.post("/sessions/{session_id}/flush")
async def flush(session_id: str):
    _runtime()
    return {"flushed_messages": await chat_memory_service.flush_session(session_id)}


@router.delete("/sessions/{session_id}")
async def reset(session_id: str):
    _runtime()
    await chat_memory_service.reset_session(session_id)
    return {"reset": True}


@router.post("/recall-preview")
async def recall_preview(body: RecallPreviewRequest):
    _runtime()
    return await chat_memory_service.recall_preview(body.session_id, body.query)


async def _set_status(target_type: str, row_id: int, status: str):
    runtime = _runtime()
    try:
        result = await asyncio.to_thread(_admin_for(runtime).set_status, target_type, row_id, status)
    except MissingRowError as exc:
        raise _missing() from exc
    runtime.retriever.invalidate(result.session_id)
    if status == "active":
        await index_embeddings(runtime.store, runtime.cfg, result.session_id, result.items)
    return result.row


async def _delete(target_type: str, row_id: int):
    runtime = _runtime()
    try:
        result = await asyncio.to_thread(ChatMemoryAdmin(runtime.store).delete, target_type, row_id)
    except MissingRowError as exc:
        raise _missing() from exc
    runtime.retriever.invalidate(result.session_id)
    return result.row
