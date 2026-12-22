from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import AsyncMock
import json

import pytest

from src.config.official_configs import ChatMemoryConfig
from src.maisaka.memory.chat_memory import retriever
from src.maisaka.memory.chat_memory.store import ChatMemoryStore, MemoryKey, build_canonical_lore_document

SESSION = "group-a"
TIMESTAMP = 1_700_000_000.0


@pytest.fixture
def recall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[retriever.Retriever]:
    store = ChatMemoryStore(tmp_path / "chat_memory.db")
    engine = retriever.Retriever(store, ChatMemoryConfig())
    monkeypatch.setattr(retriever, "is_bot_self", lambda platform, person_id: person_id == "bot")
    monkeypatch.setattr(engine, "_embedding_search", AsyncMock(return_value={}))
    monkeypatch.setattr(engine.reranker, "rerank", AsyncMock(return_value=None))
    yield engine
    store.close()


def _message(text: str, *, timestamp: float = TIMESTAMP) -> SimpleNamespace:
    return SimpleNamespace(
        platform="qq",
        message_info=SimpleNamespace(user_info=SimpleNamespace(user_id="member")),
        processed_plain_text=text,
        timestamp=timestamp,
    )


def _add_lore(
    store: ChatMemoryStore,
    title: str,
    content: str,
    *,
    aliases: Sequence[str] = (),
    visual_cues: Sequence[str] = (),
    usage_example: str = "",
    status: str = "active",
    session_id: str = SESSION,
    index: bool = True,
) -> Tuple[MemoryKey, str]:
    row = dict(
        session_id=session_id,
        title=title,
        content=content,
        aliases_json=json.dumps(aliases, ensure_ascii=False),
        visual_cues_json=json.dumps(visual_cues, ensure_ascii=False),
        usage_example=usage_example,
        kind="meme",
        status=status,
        last_seen_at="2026-12-22",
        updated_at="2026-12-22",
    )
    document = build_canonical_lore_document(row)
    with store.transaction() as db:
        key = ("group_lore", store.insert(db, "group_lore", row))
        if index:
            store.reindex_text(db, key, session_id, document)
    return key, document


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["异鼠", "ａ．Ｂ"])
async def test_bare_short_term_recalled_without_hybrid_models(recall: retriever.Retriever, text: str) -> None:
    _add_lore(recall.store, "异鼠", "游戏圈的土拨鼠梗图", aliases=("AB",), index=False)
    _add_lore(recall.store, "绝版异鼠", "归档释义", aliases=(text,), status="archived", index=False)
    _add_lore(recall.store, "遗忘异鼠", "遗忘释义", aliases=(text,), status="forgotten", index=False)
    _add_lore(recall.store, "别群异鼠", "其他群释义", aliases=(text,), session_id="group-b", index=False)

    result = await recall.recall(SESSION, _message(text), (), ())

    assert "异鼠（亦称：AB）：游戏圈的土拨鼠梗图" in result
    assert "勿主动堆砌黑话" in result
    assert "归档释义" not in result
    assert "遗忘释义" not in result
    assert "其他群释义" not in result
    recall._embedding_search.assert_not_awaited()
    recall.reranker.rerank.assert_not_awaited()


@pytest.mark.asyncio
async def test_exact_match_survives_rerank_and_receives_canonical_document(recall: retriever.Retriever) -> None:
    recall.cfg.max_recall_items = 1
    exact, canonical_document = _add_lore(
        recall.store,
        "异鼠",
        "游戏圈的土拨鼠梗图",
        aliases=("鼠鼠",),
        visual_cues=("露齿", "站立"),
        usage_example="又是鼠鼠",
        index=False,
    )
    distractor, _ = _add_lore(recall.store, "表情包合集", "群友整理的文件")
    recall._embedding_search.return_value = {distractor: 0.95}

    async def score(query: str, documents: list[str]) -> list[float]:
        assert query == "大家又发鼠鼠"
        assert canonical_document in documents
        return [0.1 if doc == canonical_document else 0.98 for doc in documents]

    recall.reranker.rerank.side_effect = score

    preview = await recall.preview(SESSION, "大家又发鼠鼠")

    assert [hit["id"] for hit in preview["hits"] if hit["selected"]] == [exact[1]]
    assert "表情包合集" not in preview["injection"]


@pytest.mark.asyncio
async def test_visual_generic_cues_and_ocr_alias_cannot_bypass_gate(recall: retriever.Retriever) -> None:
    focus = "一张动漫人物表情梗图 配字写着异鼠"
    _add_lore(recall.store, "异鼠", "游戏圈的土拨鼠梗图", visual_cues=("动漫人物", "表情", "梗图"))

    assert "异鼠" in await recall.recall(SESSION, _message(focus), (), ())
    assert await recall.recall(SESSION, _message(f"[图片：{focus}]"), (), ()) == ""
    recall._embedding_search.assert_awaited_with(SESSION, focus, recall.cfg.rerank.candidate_limit)
    assert recall._embedding_search.await_count == 2


@pytest.mark.asyncio
async def test_visual_specific_cues_recall_only_one_lore(recall: retriever.Retriever) -> None:
    for title in ("异鼠", "老鼠笑话"):
        _add_lore(recall.store, title, "游戏里的小动物梗", visual_cues=("露齿", "站立"))
    recall.reranker.rerank.side_effect = lambda _query, docs: [0.2] * len(docs)

    result = await recall.recall(SESSION, _message("[图片：一只站立露齿的大笑旱獭]"), (), ())

    assert sum(title in result for title in ("异鼠", "老鼠笑话")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("vector_score", "rerank_score", "expected"),
    [(0.65, 0.78, True), (0.64, 0.95, False), (0.95, 0.77, False), (0.95, None, False)],
)
async def test_visual_semantic_recall_requires_both_scores(
    recall: retriever.Retriever, vector_score: float, rerank_score: float | None, expected: bool
) -> None:
    key, _ = _add_lore(recall.store, "异鼠", "得吃哈哈币的梗图", visual_cues=("咧嘴",))
    recall._embedding_search.return_value = {key: vector_score}
    recall.reranker.rerank.return_value = [rerank_score] if rerank_score is not None else None

    result = await recall.recall(SESSION, _message("[图片：一只露牙的旱獭]"), (), ())

    assert bool(result) is expected
