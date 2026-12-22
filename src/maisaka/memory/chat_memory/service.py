from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any
import asyncio
import time

from src.common.data_models.message_component_data_model import AtComponent, ReplyComponent
from src.common.logger import get_logger
from src.config.config import config_manager, global_config
from src.config.official_configs import ChatMemoryConfig
from src.services.bot_account_service import is_bot_self

from .admin import ChatMemoryAdmin, MissingRowError, _row_dict
from .dreamer import Dreamer
from .enrichment import enrich_lore_row, enrich_pending
from .historian import (
    HISTORIAN_OVERLAP_LIMIT, Historian, MemoryMessage, WindowBuffer, index_embeddings, index_visual_assets,
    message_timestamp,
)
from .prompts import clean_text
from .retriever import Retriever
from .store import ChatMemoryStore, resolve_db_path

logger = get_logger("chat_memory")
CHAT_MEMORY_BASELINE_MARKER = "【熟人基线与近期脉络-内部参考】"


def _referenced_people(message: Any) -> Iterator[tuple[str, str]]:
    info = message.message_info.user_info
    sender_name = clean_text(getattr(info, "user_cardname", "")) or clean_text(getattr(info, "user_nickname", ""))
    yield str(info.user_id), sender_name
    for component in getattr(getattr(message, "raw_message", None), "components", ()):
        if isinstance(component, AtComponent):
            at_name = clean_text(getattr(component, "target_user_cardname", "")) or clean_text(
                getattr(component, "target_user_nickname", "")
            )
            yield component.target_user_id, at_name
        elif isinstance(component, ReplyComponent) and component.target_message_sender_id:
            reply_name = clean_text(getattr(component, "target_message_sender_cardname", "")) or clean_text(
                getattr(component, "target_message_sender_nickname", "")
            )
            yield component.target_message_sender_id, reply_name


def _active_speakers(anchor: Any, sources: Sequence[Any], limit: int) -> list[tuple[str, str]]:
    ordered = [anchor, *sorted(sources, key=lambda message: message_timestamp(message.timestamp), reverse=True)]
    speakers: dict[str, str] = {}
    for message in ordered:
        for uid, live_name in _referenced_people(message):
            if not uid or is_bot_self(message.platform, uid):
                continue
            if uid in speakers:
                if not speakers[uid] and live_name:
                    speakers[uid] = live_name
                continue
            if len(speakers) < limit:
                speakers[uid] = live_name
    return list(speakers.items())


def _baseline(
    store: ChatMemoryStore, cfg: ChatMemoryConfig, session_id: str, anchor: Any, sources: Sequence[Any]
) -> list[str]:
    lines = []
    for uid, live_name in _active_speakers(anchor, sources, cfg.max_baseline_profiles):
        rows = store.rows(
            "SELECT person_name, content FROM person_memories "
            "WHERE session_id = ? AND person_id = ? AND category = 'CORE' AND status = 'active' "
            "ORDER BY importance DESC, seen_count DESC, updated_at DESC, id DESC LIMIT ?",
            (session_id, uid, cfg.max_core_per_person),
        )
        if rows:
            display_name = live_name or rows[0]["person_name"]
            lines.append(f"{display_name} · " + "；".join(row["content"] for row in rows))
    recent = store.rows(
        "SELECT end_ts, title, p2, p4 FROM compartments WHERE session_id = ? ORDER BY end_ts DESC, seq DESC LIMIT ?",
        (session_id, cfg.baseline_recent_compartments),
    )
    for rank, row in enumerate(recent):
        label = datetime.fromisoformat(row["end_ts"]).astimezone().strftime("%m-%d %H:%M")
        lines.append(f"[{label}] {row['title']} · {row['p2' if rank < 2 else 'p4']}")
    return ["\n".join([CHAT_MEMORY_BASELINE_MARKER, *lines])] if lines else []


class _Runtime:
    def __init__(self, store: ChatMemoryStore, cfg: ChatMemoryConfig) -> None:
        self.store = store
        self.cfg = cfg
        self.retriever = Retriever(store, cfg)
        self.buffers: dict[str, WindowBuffer] = {}
        self.windows: dict[str, deque[list[MemoryMessage]]] = defaultdict(deque)
        self.last_historian_tail: dict[str, list[MemoryMessage]] = {}
        self.historian_tasks: dict[str, asyncio.Task[None]] = {}
        self.dream_tasks: dict[str, asyncio.Task[dict[str, int]]] = {}
        self.background: dict[asyncio.Task[None], str] = {}
        self.wake = asyncio.Event()
        self.idle = asyncio.Event()
        self.idle.set()
        self.active_reads = 0
        self.stopping = False
        self.retry_after: dict[str, float] = {}
        self.dream_failures: dict[str, int] = {}
        self.window_failures: dict[str, int] = {}
        self.window_retry_after: dict[str, float] = {}
        self._known_names: dict[tuple[str, str], str] = {}
        self.scheduler = asyncio.create_task(self._schedule())

    @contextmanager
    def reading(self) -> Iterator[None]:
        self.active_reads += 1
        self.idle.clear()
        try:
            yield
        finally:
            self.active_reads -= 1
            if not self.active_reads:
                self.idle.set()

    def reconfigure(self, cfg: ChatMemoryConfig) -> None:
        self.cfg = cfg
        self.retriever = Retriever(self.store, cfg)
        self.wake.set()

    def enqueue(self, message: MemoryMessage) -> None:
        sid = message.session_id
        buffer = self.buffers.setdefault(sid, WindowBuffer())
        self.submit(sid, buffer.push(message, self.cfg))
        if not buffer.messages:
            del self.buffers[sid]

    def snapshot(self, session_id: str) -> dict[str, int | bool]:
        return {
            "buffered_messages": len(self.buffers[session_id].messages) if session_id in self.buffers else 0,
            "queued_windows": len(self.windows[session_id]) if session_id in self.windows else 0,
            "summarizing": session_id in self.historian_tasks,
            "dreaming": session_id in self.dream_tasks,
            "window_failures": self.window_failures.get(session_id, 0),
        }

    def flush(self, session_id: str) -> int:
        buffer = self.buffers.pop(session_id, None)
        if buffer is None or not buffer.messages:
            return 0
        messages = buffer.take()
        self.submit(session_id, [messages])
        return len(messages)

    async def reset(self, session_id: str) -> None:
        workers = [task for task, sid in self.background.items() if sid == session_id]
        workers.extend(tasks[session_id] for tasks in (self.historian_tasks, self.dream_tasks) if session_id in tasks)
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        self.historian_tasks.pop(session_id, None)
        self.dream_tasks.pop(session_id, None)
        self.buffers.pop(session_id, None)
        self.windows.pop(session_id, None)
        self.last_historian_tail.pop(session_id, None)
        self.window_failures.pop(session_id, None)
        self.window_retry_after.pop(session_id, None)
        self.retry_after.pop(session_id, None)
        self.dream_failures.pop(session_id, None)
        for key in [k for k in self._known_names if k[0] == session_id]:
            del self._known_names[key]
        self.retriever.invalidate(session_id)

    def _schedule_lore(self, session_id: str, lore_ids: list[int] | None = None) -> None:
        if self.stopping or lore_ids == []:
            return
        task = asyncio.create_task(self._process_lore(session_id, lore_ids))
        self.background[task] = session_id
        task.add_done_callback(lambda done: self.background.pop(done, None))

    async def _process_lore(self, session_id: str, lore_ids: list[int] | None) -> None:
        try:
            if lore_ids and self.cfg.image_embedding_task_name:
                await index_visual_assets(self.store, self.cfg, session_id, lore_ids)
            if self.cfg.web_enrichment_enabled:
                await enrich_pending(self.store, self.cfg, session_id, lore_ids)
            self.retriever.invalidate(session_id)
        except Exception as exc:
            logger.warning(f"群梗后台处理失败 ({session_id}): {type(exc).__name__}")

    def submit(self, session_id: str, windows: Sequence[list[MemoryMessage]]) -> None:
        if windows:
            self.windows[session_id].extend(windows)
            self._start_window_worker(session_id)

    def _start_window_worker(self, session_id: str) -> None:
        if session_id in self.historian_tasks:
            return
        if time.monotonic() < self.window_retry_after.get(session_id, 0):
            return
        self.historian_tasks[session_id] = asyncio.create_task(self._process_windows(session_id))

    async def _process_windows(self, session_id: str) -> None:
        queue = self.windows[session_id]
        try:
            while queue:
                historian = Historian(self.store, self.cfg)
                window = queue[0]
                try:
                    summary = await historian.summarize(
                        session_id, window, overlap_context=self.last_historian_tail.get(session_id, ())
                    )
                    items = await asyncio.to_thread(historian.commit, session_id, summary)
                except Exception as exc:
                    failures = self.window_failures.get(session_id, 0) + 1
                    detail = f": {msg}" if (msg := " ".join(str(exc).split())[:160]) else ""
                    if failures >= 3:
                        logger.warning(f"聊天记忆窗口连续失败 3 次已丢弃 ({session_id}): {type(exc).__name__}{detail}")
                        queue.popleft()
                        self.window_failures.pop(session_id, None)
                        self.window_retry_after.pop(session_id, None)
                        continue
                    delay = min(120, 30 * (2 ** min(failures - 1, 2)))
                    self.window_failures[session_id] = failures
                    self.window_retry_after[session_id] = time.monotonic() + delay
                    logger.warning(
                        f"聊天记忆窗口整理失败 ({session_id}, 第 {failures} 次, {delay}s 后重试): "
                        f"{type(exc).__name__}{detail}"
                    )
                    return
                queue.popleft()
                self.last_historian_tail[session_id] = [
                    *self.last_historian_tail.get(session_id, ()), *window
                ][-HISTORIAN_OVERLAP_LIMIT:]
                self.window_failures.pop(session_id, None)
                self.window_retry_after.pop(session_id, None)
                await index_embeddings(self.store, self.cfg, session_id, items)
                self._schedule_lore(session_id, [key[1] for key, _ in items if key[0] == "group_lore"])
                self.retriever.invalidate(session_id)
                self.wake.set()
        finally:
            self.historian_tasks.pop(session_id, None)
            if not queue:
                self.windows.pop(session_id, None)

    def _flush_idle(self, now: float) -> None:
        for sid, buffer in list(self.buffers.items()):
            if len(buffer.messages) >= self.cfg.window_min_messages and (
                now - buffer.last_arrival >= self.cfg.window_idle_minutes * 60
            ):
                self.submit(sid, [buffer.take()])
                del self.buffers[sid]

    async def _schedule(self) -> None:
        while not self.stopping:
            self.wake.clear()
            self._flush_idle(time.monotonic())
            for sid in list(self.windows):
                self._start_window_worker(sid)
            pending = await asyncio.to_thread(self.store.pending_sessions)
            now = time.time()
            for row in pending:
                sid = row["session_id"]
                if time.monotonic() < self.retry_after.get(sid, 0):
                    continue
                if row["pending_count"] >= self.cfg.dreamer_min_pending_candidates or (
                    now - row["last_dream_at"] >= self.cfg.dreamer_interval_hours * 3600
                ):
                    self._start_dream(sid)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=30)
            except TimeoutError:
                continue

    def _start_dream(self, session_id: str) -> asyncio.Task[dict[str, int]]:
        if session_id not in self.dream_tasks:
            self.dream_tasks[session_id] = asyncio.create_task(self._dream(session_id))
        return self.dream_tasks[session_id]

    async def _dream(self, session_id: str) -> dict[str, int]:
        try:
            result = await Dreamer(self.store, self.cfg).run(session_id)
        except Exception as exc:
            failures = self.dream_failures.get(session_id, 0) + 1
            self.dream_failures[session_id] = failures
            delay = min(300, 30 * (2 ** min(failures - 1, 4)))
            detail = f": {msg}" if (msg := " ".join(str(exc).split())[:160]) else ""
            logger.warning(
                f"聊天记忆合并失败 ({session_id}, 第 {failures} 次, {delay}s 后重试): {type(exc).__name__}{detail}"
            )
            self.retry_after[session_id] = time.monotonic() + delay
            return {"failed": 1}
        else:
            self.dream_failures.pop(session_id, None)
            self.retry_after.pop(session_id, None)
            self.retriever.invalidate(session_id)
            self._schedule_lore(session_id)
            return result
        finally:
            self.dream_tasks.pop(session_id)

    async def close(self) -> None:
        self.stopping = True
        self.scheduler.cancel()
        try:
            await asyncio.gather(self.scheduler, return_exceptions=True)
            for sid, buffer in list(self.buffers.items()):
                if len(buffer.messages) >= self.cfg.window_min_messages:
                    self.windows[sid].append(buffer.take())
                    self._start_window_worker(sid)
            self.buffers.clear()
            workers = [*self.historian_tasks.values(), *self.dream_tasks.values()]
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
        finally:
            workers = [*self.historian_tasks.values(), *self.dream_tasks.values(), *self.background]
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            await self.idle.wait()
            await asyncio.to_thread(self.store.close)


class ChatMemoryService:
    def __init__(self) -> None:
        self._lifecycle = asyncio.Lock()
        self._runtime: _Runtime | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._registered = False

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        async with self._lifecycle:
            cfg = global_config.chat_memory
            path = resolve_db_path(cfg.db_path) if cfg.enabled else None
            previous = self._runtime
            if previous is not None and previous.store.path == path:
                previous.reconfigure(cfg)
                return
            replacement = _Runtime(await asyncio.to_thread(ChatMemoryStore, path), cfg) if path is not None else None
            self._runtime = replacement
            if previous is not None:
                await previous.close()

    async def shutdown(self) -> None:
        async with self._lifecycle:
            runtime, self._runtime = self._runtime, None
            if runtime is not None:
                await runtime.close()

    def register_config_reload_callback(self) -> None:
        if not self._registered:
            config_manager.register_reload_callback(self._reload, sections=("chat_memory",))
            self._registered = True

    async def _reload(self) -> None:
        owner = self._loop
        if owner is None or owner is asyncio.get_running_loop():
            await self.start()
        elif owner.is_running():
            future = asyncio.run_coroutine_threadsafe(self.start(), owner)
            await asyncio.wrap_future(future)

    async def enqueue_message(self, message: Any) -> None:
        runtime = self._runtime
        if runtime is None:
            return
        # Host messages carry group_info. The narrow ingestion adapter only needs sender metadata.
        info = message.message_info
        if hasattr(info, "group_info") and info.group_info is None:
            return
        if (entry := MemoryMessage.from_message(message)) is not None:
            user_info = info.user_info
            observed_name = clean_text(getattr(user_info, "user_cardname", "")) or clean_text(
                getattr(user_info, "user_nickname", "")
            )
            name_key = (entry.session_id, entry.person_id)
            if (
                observed_name
                and observed_name != entry.person_id
                and not is_bot_self(entry.platform, entry.person_id)
                and runtime._known_names.get(name_key) != observed_name
            ):
                with runtime.reading():
                    updated = await asyncio.to_thread(
                        runtime.store.sync_person_name, entry.session_id, entry.person_id, observed_name
                    )
                runtime._known_names[name_key] = observed_name
                if updated:
                    runtime.retriever.invalidate(entry.session_id)
            runtime.enqueue(entry)

    async def build_baseline_injection(
        self, *, session_id: str, anchor_message: Any, source_messages: Sequence[Any] | None = None
    ) -> list[str]:
        runtime = self._runtime
        if runtime is None:
            return []
        with runtime.reading():
            return await asyncio.to_thread(
                _baseline, runtime.store, runtime.cfg, session_id, anchor_message, source_messages or ()
            )

    async def build_recall_injection(
        self,
        *,
        session_id: str,
        anchor_message: Any | None = None,
        source_messages: Sequence[Any] | None = None,
        recent_messages: Sequence[Any] | None = None,
    ) -> str:
        runtime = self._runtime
        if runtime is None:
            return ""
        with runtime.reading():
            return await runtime.retriever.recall(
                session_id, anchor_message, source_messages or (), recent_messages or ()
            )

    async def run_dream_now(self, session_id: str) -> dict[str, Any]:
        runtime = self._runtime
        if runtime is None:
            return {}
        return await asyncio.shield(runtime._start_dream(session_id))

    def get_stats(self, session_id: str = "") -> dict[str, Any]:
        runtime = self._runtime
        return runtime.store.get_stats(session_id) if runtime is not None else {}

    def require_runtime(self) -> _Runtime:
        runtime = self._runtime
        if runtime is None:
            raise ChatMemoryDisabledError
        return runtime

    def runtime_snapshot(self, session_id: str) -> dict[str, int | bool]:
        return self.require_runtime().snapshot(session_id)

    async def flush_session(self, session_id: str) -> int:
        return self.require_runtime().flush(session_id)

    async def reset_session(self, session_id: str) -> None:
        runtime = self.require_runtime()
        await runtime.reset(session_id)
        await asyncio.to_thread(runtime.store.reset, session_id)

    async def recall_preview(self, session_id: str, query: str) -> dict[str, Any]:
        runtime = self.require_runtime()
        with runtime.reading():
            return await runtime.retriever.preview(session_id, query)

    async def search_memories(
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
        runtime = self._runtime
        if runtime is None:
            return {"query": query, "mode": "disabled", "hits": []}
        with runtime.reading():
            return await runtime.retriever.search_tool(
                session_id,
                query=query,
                target_type=target_type,
                person_name=person_name,
                start_iso=start_iso,
                end_iso=end_iso,
                limit=limit,
            )

    async def query_person_profile(
        self,
        session_id: str,
        *,
        person_id: str = "",
        person_name: str = "",
        limit: int = 12,
    ) -> dict[str, Any]:
        runtime = self._runtime
        if runtime is None:
            return {"found": False, "people": []}
        safe_limit = max(1, min(int(limit), 30))
        with runtime.reading():
            rows = await asyncio.to_thread(
                runtime.store.find_person_memories,
                session_id,
                person_id=person_id,
                person_name=person_name,
                include_archived=True,
                limit=safe_limit,
            )
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            pid = str(row["person_id"])
            entry = grouped.setdefault(
                pid,
                {
                    "person_id": pid,
                    "person_name": str(row["person_name"]),
                    "core": [],
                    "banter": [],
                    "archived": [],
                    "core_items": [],
                    "banter_items": [],
                    "archived_items": [],
                },
            )
            content = str(row["content"])
            item_ref = {"id": int(row["id"]), "content": content}
            if row["status"] == "archived":
                entry["archived"].append(content)
                entry["archived_items"].append(item_ref)
            elif row["category"] == "CORE":
                entry["core"].append(content)
                entry["core_items"].append(item_ref)
            else:
                entry["banter"].append(content)
                entry["banter_items"].append(item_ref)
        people = list(grouped.values())
        return {"found": bool(people), "people": people}

    async def enrich_lore(self, row_id: int) -> dict[str, Any]:
        runtime = self.require_runtime()
        with runtime.reading():
            rows = await asyncio.to_thread(
                runtime.store.rows, "SELECT * FROM group_lore WHERE id = ? AND status != 'forgotten'", (row_id,)
            )
            if not rows:
                raise MissingRowError(row_id)
            row = dict(rows[0])
            result = await enrich_lore_row(runtime.store, runtime.cfg, row["session_id"], row, force=True)
            runtime.retriever.invalidate(row["session_id"])
            assets = await asyncio.to_thread(runtime.store.visual_assets, [row_id])
            result["row"] = {**_row_dict(result["row"]), "visual_assets": assets.get(row_id, [])}
            return result

    async def correct_memory(
        self,
        session_id: str,
        *,
        target_type: str,
        memory_id: int,
        new_content: str,
        new_title: str = "",
    ) -> dict[str, Any]:
        runtime = self.require_runtime()
        with runtime.reading():
            mutation = await asyncio.to_thread(
                ChatMemoryAdmin(runtime.store).correct_in_session,
                session_id,
                target_type,
                int(memory_id),
                content=new_content,
                title=new_title,
            )
            if mutation.items:
                await index_embeddings(runtime.store, runtime.cfg, session_id, mutation.items)
            runtime.retriever.invalidate(session_id)
            return mutation.row

    async def forget_memory(
        self,
        session_id: str,
        *,
        target_type: str,
        memory_id: int,
    ) -> dict[str, Any]:
        runtime = self.require_runtime()
        with runtime.reading():
            mutation = await asyncio.to_thread(
                ChatMemoryAdmin(runtime.store).forget_in_session,
                session_id,
                target_type,
                int(memory_id),
            )
            runtime.retriever.invalidate(session_id)
            return mutation.row


class ChatMemoryDisabledError(RuntimeError):
    pass


chat_memory_service = ChatMemoryService()
