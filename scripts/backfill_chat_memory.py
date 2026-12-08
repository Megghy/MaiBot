from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import asyncio
import json
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.database.database_model import Messages  # noqa: E402
from src.common.paths import get_instance_root  # noqa: E402
from src.config.config import config_manager  # noqa: E402
from src.config.official_configs import ChatMemoryConfig  # noqa: E402
from src.maisaka.memory.chat_memory.dreamer import Dreamer  # noqa: E402
from src.maisaka.memory.chat_memory.historian import (  # noqa: E402
    Historian,
    HistorySummary,
    MemoryMessage,
    MEDIA_PLACEHOLDER_RE,
    index_embeddings,
    segment_windows,
)
from src.maisaka.memory.chat_memory.prompts import clean_text  # noqa: E402
from src.maisaka.memory.chat_memory.store import ChatMemoryStore, resolve_db_path  # noqa: E402


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def read_sessions(path: Path, cutoff: datetime, session_id: str | None) -> list[str]:
    table = Messages.__tablename__
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        if session_id:
            rows = db.execute(
                f"SELECT DISTINCT session_id FROM {table} WHERE session_id = ? AND timestamp >= ?",
                (session_id, cutoff.isoformat(sep=" ")),
            )
        else:
            rows = db.execute(
                f"""
                SELECT session_id FROM {table}
                WHERE timestamp >= ? AND group_id IS NOT NULL AND group_id != ''
                GROUP BY session_id HAVING count(*) >= 30 ORDER BY session_id
            """,
                (cutoff.isoformat(sep=" "),),
            )
        return [row[0] for row in rows]


def _is_covered(timestamp: float, ranges: list[tuple[float, float]]) -> bool:
    return any(start <= timestamp <= end for start, end in ranges)


def read_batch(
    path: Path,
    session_id: str,
    start: datetime,
    end: datetime,
    covered_ranges: list[tuple[float, float]],
) -> list[MemoryMessage]:
    table = Messages.__tablename__
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute(
            f"""
            SELECT timestamp, platform, user_id, user_cardname, user_nickname, processed_plain_text
            FROM {table} WHERE session_id = ? AND timestamp >= ? AND timestamp < ?
            ORDER BY timestamp, id
        """,
            (session_id, start.isoformat(sep=" "), end.isoformat(sep=" ")),
        )
        result = []
        for stamp, platform, uid, cardname, nickname, raw in rows:
            timestamp = datetime.fromisoformat(stamp).timestamp()
            text = clean_text(raw)
            display_name = clean_text(cardname) or clean_text(nickname) or str(uid)
            if not _is_covered(timestamp, covered_ranges) and MEDIA_PLACEHOLDER_RE.sub("", text).strip():
                result.append(MemoryMessage(session_id, timestamp, platform, str(uid), display_name, text))
        return result


def date_batches(start: datetime, end: datetime, days: int) -> Iterator[tuple[datetime, datetime]]:
    while start < end:
        boundary = min(end, start + timedelta(days=days))
        yield start, boundary
        start = boundary


async def run_batch(
    historian: Historian,
    dreamer: Dreamer,
    session_id: str,
    windows: list[list[MemoryMessage]],
    semaphore: asyncio.Semaphore,
    concurrency: int,
) -> dict[str, int]:
    async def summarize(window: list[MemoryMessage]) -> HistorySummary:
        async with semaphore:
            return await historian.summarize(session_id, window)

    summaries = []
    for offset in range(0, len(windows), concurrency):
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(summarize(window)) for window in windows[offset : offset + concurrency]]
        summaries.extend(task.result() for task in tasks)
    items = await asyncio.to_thread(historian.commit_batch, session_id, summaries)
    await index_embeddings(historian.store, historian.cfg, session_id, items)
    return await dreamer.run(session_id)


async def backfill(
    args: argparse.Namespace,
    cfg: ChatMemoryConfig,
    source: Path,
    target: Path,
    store: ChatMemoryStore | None,
) -> None:
    end = datetime.now()
    start = end - timedelta(days=args.days)
    sessions = await asyncio.to_thread(read_sessions, source, start, args.session_id)
    semaphore = asyncio.Semaphore(args.concurrency)
    historian, dreamer = (Historian(store, cfg), Dreamer(store, cfg)) if store else (None, None)
    total_messages = total_windows = 0
    print(f"回填范围 {start:%F %T} 至 {end:%F %T}，{len(sessions)} 个会话，目标 {target}")
    for session_id in sessions:
        covered_ranges = await asyncio.to_thread(store.compartment_ranges, session_id) if store else []
        batches = list(date_batches(start, end, args.batch_days))
        carryover: list[MemoryMessage] = []
        for idx, (left, right) in enumerate(batches):
            messages = await asyncio.to_thread(read_batch, source, session_id, left, right, covered_ranges)
            combined = [*carryover, *messages]
            carryover = []
            if not combined:
                continue
            windows = segment_windows(combined, cfg)
            is_last = idx == len(batches) - 1
            if not is_last and windows and len(windows[-1]) < cfg.window_min_messages:
                carryover = windows.pop()
            if not windows:
                continue
            total_messages += sum(len(w) for w in windows)
            total_windows += len(windows)
            print(
                f"{session_id} {left:%F %T} 至 {right:%F %T}，{sum(len(w) for w in windows)} 条消息 / {len(windows)} 个窗口",
                flush=True,
            )
            if historian and dreamer:
                result = await run_batch(historian, dreamer, session_id, windows, semaphore, args.concurrency)
                print("  Dreamer " + json.dumps(result, ensure_ascii=False))
        if carryover:
            windows = [carryover]
            total_messages += len(carryover)
            total_windows += 1
            if historian and dreamer:
                result = await run_batch(historian, dreamer, session_id, windows, semaphore, args.concurrency)
                print("  Dreamer " + json.dumps(result, ensure_ascii=False))
        if store and dreamer:
            await dreamer.run(session_id)
            missing = await asyncio.to_thread(store.missing_embedding_items, session_id)
            if missing:
                await index_embeddings(store, cfg, session_id, missing)
    print(f"合计 {total_messages} 条消息 / {total_windows} 个窗口")
    if store:
        stats = await asyncio.to_thread(store.get_stats, args.session_id or "")
        print("数据库统计 " + json.dumps(stats, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="从历史群聊回填 ChatMagicContext")
    parser.add_argument("--days", type=positive_int, default=14)
    parser.add_argument("--session-id")
    parser.add_argument("--batch-days", type=positive_int, default=4)
    parser.add_argument("--concurrency", type=positive_int, default=4)
    parser.add_argument("--reset", action="store_true", help="清空目标记忆库；指定会话时只清空该会话")
    parser.add_argument("--dry-run", action="store_true", help="只统计历史消息与窗口")
    parser.add_argument("--db-path")
    args = parser.parse_args()
    if config_manager.global_config is None:
        config_manager.initialize()
    cfg = config_manager.get_global_config().chat_memory
    source = (get_instance_root() / "data" / "MaiBot.db").resolve()
    target = resolve_db_path(args.db_path if args.db_path is not None else cfg.db_path)
    if source == target or (target.exists() and source.exists() and target.samefile(source)):
        parser.error("目标记忆库不能是 MaiBot.db")
    if not source.is_file():
        parser.error(f"找不到历史消息库 {source}")
    if args.dry_run:
        asyncio.run(backfill(args, cfg, source, target, None))
        return
    with closing(ChatMemoryStore(target)) as store:
        if args.reset:
            store.reset(args.session_id or "")
        asyncio.run(backfill(args, cfg, source, target, store))


if __name__ == "__main__":
    main()
