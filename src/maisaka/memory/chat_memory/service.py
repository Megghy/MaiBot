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

from .dreamer import Dreamer
from .historian import Historian, MemoryMessage, WindowBuffer, index_embeddings, message_timestamp
from .retriever import Retriever
from .store import ChatMemoryStore, resolve_db_path

logger = get_logger("chat_memory")
CHAT_MEMORY_BASELINE_MARKER = "【熟人基线与近期脉络-内部参考】"


def _referenced_people(message: Any) -> Iterator[str]:
    yield str(message.message_info.user_info.user_id)
    for component in getattr(getattr(message, "raw_message", None), "components", ()):
        if isinstance(component, AtComponent):
            yield component.target_user_id
        elif isinstance(component, ReplyComponent) and component.target_message_sender_id:
            yield component.target_message_sender_id


def _active_speakers(anchor: Any, sources: Sequence[Any], limit: int) -> list[str]:
    ordered = [anchor, *sorted(sources, key=lambda message: message_timestamp(message.timestamp), reverse=True)]
    speakers: dict[str, None] = {}
    for message in ordered:
        for uid in _referenced_people(message):
            if uid and uid not in speakers and not is_bot_self(message.platform, uid):
                speakers[uid] = None
                if len(speakers) == limit:
                    return list(speakers)
    return list(speakers)


def _baseline(
    store: ChatMemoryStore, cfg: ChatMemoryConfig, session_id: str, anchor: Any, sources: Sequence[Any]
) -> list[str]:
    lines = []
    for uid in _active_speakers(anchor, sources, cfg.max_baseline_profiles):
        rows = store.rows(
            "SELECT person_name, content FROM person_memories "
            "WHERE session_id = ? AND person_id = ? AND category = 'CORE' AND status = 'active' "
            "ORDER BY importance DESC, seen_count DESC, updated_at DESC, id DESC LIMIT ?",
            (session_id, uid, cfg.max_core_per_person),
        )
        if rows:
            lines.append(f"{rows[0]['person_name']} · " + "；".join(row["content"] for row in rows))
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
        self.historian_tasks: dict[str, asyncio.Task[None]] = {}
        self.dream_tasks: dict[str, asyncio.Task[dict[str, int]]] = {}
        self.wake = asyncio.Event()
        self.idle = asyncio.Event()
        self.idle.set()
        self.active_reads = 0
        self.stopping = False
        self.retry_after: dict[str, float] = {}
        self.window_failures: dict[str, int] = {}
        self.window_retry_after: dict[str, float] = {}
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
                try:
                    summary = await historian.summarize(session_id, queue[0])
                except Exception as exc:
                    failures = self.window_failures.get(session_id, 0) + 1
                    if failures >= 3:
                        logger.warning(f"聊天记忆窗口连续失败 3 次已丢弃 ({session_id}): {type(exc).__name__}")
                        queue.popleft()
                        self.window_failures.pop(session_id, None)
                        self.window_retry_after.pop(session_id, None)
                        continue
                    self.window_failures[session_id] = failures
                    self.window_retry_after[session_id] = time.monotonic() + 30
                    logger.warning(f"聊天记忆窗口整理失败 ({session_id}, 第 {failures} 次): {type(exc).__name__}")
                    return
                item = await asyncio.to_thread(historian.commit, session_id, summary)
                queue.popleft()
                self.window_failures.pop(session_id, None)
                self.window_retry_after.pop(session_id, None)
                await index_embeddings(self.store, self.cfg, session_id, [item])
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
            logger.warning(f"聊天记忆合并失败 ({session_id}): {type(exc).__name__}")
            self.retry_after[session_id] = time.monotonic() + 30
            return {"failed": 1}
        else:
            self.retry_after.pop(session_id, None)
            self.retriever.invalidate(session_id)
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
            workers = [*self.historian_tasks.values(), *self.dream_tasks.values()]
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


chat_memory_service = ChatMemoryService()
