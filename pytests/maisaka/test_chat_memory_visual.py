from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import json

import numpy as np
import pytest
from PIL import Image

from src.common.data_models.message_component_data_model import EmojiComponent, ImageComponent
from src.config.official_configs import ChatMemoryConfig
from src.maisaka.memory.chat_memory import historian, retriever, visual
from src.maisaka.memory.chat_memory.store import ChatMemoryStore

SESSION = "visual-session"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ChatMemoryStore]:
    instance = ChatMemoryStore(tmp_path / "chat-memory.db")
    yield instance
    instance.close()


def _lore(store: ChatMemoryStore, title: str, *, status: str = "active", origin: str = "") -> int:
    values = {
        "session_id": SESSION,
        "title": title,
        "content": f"{title} 的群内解释",
        "kind": "meme",
        "status": status,
        "last_seen_at": "2026-12-22",
        "updated_at": "2026-12-22",
        "aliases_json": json.dumps(["别名一", "别名二", "别名三", "别名四", "别名五"], ensure_ascii=False),
        "visual_cues_json": json.dumps([]),
        "origin": origin,
        "keywords_json": json.dumps(["隐藏关键词"]),
        "enrichment_status": "",
        "enriched_at": "",
    }
    with store.transaction() as db:
        return store.insert(db, "group_lore", values)


def _image_bytes(fmt: str = "PNG", size: tuple[int, int] = (900, 400)) -> bytes:
    image = Image.new("RGBA", size, (30, 120, 220, 120))
    output = BytesIO()
    image.save(output, format=fmt)
    return output.getvalue()


def _message(text: str, *components: object) -> SimpleNamespace:
    return SimpleNamespace(
        platform="qq",
        message_info=SimpleNamespace(user_info=SimpleNamespace(user_id="member")),
        processed_plain_text=text,
        timestamp=1_700_000_000.0,
        raw_message=SimpleNamespace(components=components),
    )


@pytest.mark.parametrize("fmt", ["PNG", "GIF"])
def test_preprocess_visual_bytes_uses_first_rgb_frame_and_768px_bound(fmt: str) -> None:
    image_bytes, mime_type = visual.preprocess_visual_bytes(_image_bytes(fmt, (1200, 400)))

    with Image.open(BytesIO(image_bytes)) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert image.size == (768, 256)
    assert mime_type == "image/jpeg"


def test_split_media_text_keeps_emoji_descriptions_and_drops_empty_placeholders() -> None:
    plain_text, descriptions = historian.split_media_text("看图 [表情包：戴帽子的猫] [动画表情] [图片]")

    assert plain_text == "看图"
    assert descriptions == ["戴帽子的猫"]


def test_visual_asset_attach_cap_merge_and_delete(store: ChatMemoryStore) -> None:
    target = _lore(store, "目标梗")
    sources = [_lore(store, f"来源梗{i}") for i in range(2)]
    for index in range(2):
        store.attach_visual_asset(SESSION, target, "image", f"target-{index}")
    for index in range(3):
        store.attach_visual_asset(SESSION, sources[0], "emoji", f"source-{index}")
    store.attach_visual_asset(SESSION, sources[1], "image", "overflow")

    with store.transaction() as db:
        store.merge_visual_assets_in_tx(db, target, sources)

    assets = store.visual_assets([target])[target]
    assert len(assets) == 3
    assert "source-0" in {row["image_hash"] for row in assets}
    assert store.attach_visual_asset(SESSION, target, "image", "overflow") is None
    assert store.find_lore_by_image_hash(SESSION, "target-0")[0]["id"] == target
    assert store.delete_visual_asset(target, assets[0]["id"]) == SESSION
    assert "target-0" not in {row["image_hash"] for row in store.visual_assets([target])[target]}


@pytest.mark.asyncio
async def test_search_without_assets_makes_no_embedding_call(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    embed = AsyncMock()
    monkeypatch.setattr(visual, "embed_and_cache_image", embed)

    assert await visual.search_visual_lore(store, ChatMemoryConfig(), SESSION, (("image", "query"),)) == {}
    embed.assert_not_awaited()
    store.attach_visual_asset(SESSION, _lore(store, "已绑定梗"), "image", "stored-image")
    assert await visual.search_visual_lore(store, ChatMemoryConfig(), SESSION, ()) == {}
    embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_exact_hash_returns_one_without_embedding(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    lore_id = _lore(store, "精确梗")
    store.attach_visual_asset(SESSION, lore_id, "emoji", "same-hash")
    embed = AsyncMock()
    monkeypatch.setattr(visual, "embed_and_cache_image", embed)

    assert await visual.search_visual_lore(store, ChatMemoryConfig(), SESSION, (("emoji", "same-hash"),)) == {
        lore_id: 1.0
    }
    embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_uses_only_cached_asset_vectors_and_limits_to_two(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    lore_ids = [_lore(store, f"相似梗{i}") for i in range(3)]
    query = np.array([1.0, 0.0], dtype=np.float32)
    for index, lore_id in enumerate(lore_ids):
        image_hash = f"asset-{index}"
        store.attach_visual_asset(SESSION, lore_id, "image", image_hash)
        vector = np.array([1.0, 0.0], dtype=np.float32)
        with store.transaction() as db:
            db.execute(
                "INSERT INTO visual_embeddings VALUES (?, ?, ?, ?, ?)",
                (image_hash, "image", "model|protocol|chat_memory_v1", vector.tobytes(), 1.0),
            )
    embed = AsyncMock(return_value=("model|protocol|chat_memory_v1", query))
    monkeypatch.setattr(visual, "embed_and_cache_image", embed)

    cfg = ChatMemoryConfig(visual_image_threshold=0.72)
    scores = await visual.search_visual_lore(
        store, cfg, SESSION, (("image", "query-a"), ("emoji", "query-b"), ("image", "query-c"))
    )

    assert scores == {lore_ids[0]: 1.0, lore_ids[1]: 1.0}
    assert embed.await_args_list == [
        call(store, cfg, SESSION, "image", "query-a"),
        call(store, cfg, SESSION, "emoji", "query-b"),
    ]


@pytest.mark.asyncio
async def test_search_applies_archived_margin(store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    active_id = _lore(store, "active")
    archived_id = _lore(store, "archived", status="archived")
    for lore_id, image_hash in ((active_id, "active-hash"), (archived_id, "archived-hash")):
        store.attach_visual_asset(SESSION, lore_id, "image", image_hash)
        with store.transaction() as db:
            db.execute(
                "INSERT INTO visual_embeddings VALUES (?, ?, ?, ?, ?)",
                (image_hash, "image", "model|p|chat_memory_v1", np.array([1.0, 0.0], dtype=np.float32).tobytes(), 1.0),
            )
    monkeypatch.setattr(
        visual,
        "embed_and_cache_image",
        AsyncMock(return_value=("model|p|chat_memory_v1", np.array([0.75, np.sqrt(1 - 0.75**2)], dtype=np.float32))),
    )

    scores = await visual.search_visual_lore(
        store, ChatMemoryConfig(visual_image_threshold=0.72), SESSION, (("image", "query"),)
    )

    assert active_id in scores
    assert archived_id not in scores


@pytest.mark.asyncio
async def test_embedding_uses_configured_task_and_protocol_model_key(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ChatMemoryConfig(image_embedding_task_name="custom_image_task")
    client = SimpleNamespace(
        embed_image=AsyncMock(
            return_value=SimpleNamespace(
                embedding=[3.0, 4.0], model_identifier="vision-model", request_protocol_hash="abcdef123456789"
            )
        )
    )

    constructor = Mock(return_value=client)
    monkeypatch.setattr(visual, "EmbeddingServiceClient", constructor)
    monkeypatch.setattr(visual, "_TASK_MODEL_KEYS", {})

    result = await visual.embed_and_cache_image(store, cfg, SESSION, "image", "image-hash", _image_bytes())
    cached = await visual.ensure_visual_embedding(store, cfg, SESSION, "image", "image-hash")

    assert result is not None and result[0] == "vision-model|abcdef123456|chat_memory_v1"
    assert np.allclose(result[1], [0.6, 0.8])
    assert cached is not None and cached[0] == result[0]
    assert np.array_equal(cached[1], result[1])
    assert constructor.call_args.kwargs["task_name"] == "custom_image_task"
    assert client.embed_image.await_count == 1
    assert client.embed_image.await_args.kwargs == {
        "mime_type": "image/jpeg",
        "preprocess_version": "chat_memory_v1",
        "session_id": SESSION,
    }
    assert visual.build_visual_model_key("m", "") == "m|default|chat_memory_v1"


@pytest.mark.asyncio
async def test_retriever_visual_hit_bypasses_cue_gate_and_media_refs_key_the_cache(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    lore_id = _lore(store, "图像梗", origin="出处")
    score = 0.91
    search = AsyncMock(side_effect=[{lore_id: score}, {}, {lore_id: score}])
    monkeypatch.setattr(retriever, "search_visual_lore", search)
    monkeypatch.setattr(retriever, "is_bot_self", lambda _platform, person_id: person_id == "bot")
    engine = retriever.Retriever(store, ChatMemoryConfig())
    monkeypatch.setattr(engine, "_embedding_search", AsyncMock(return_value={}))
    monkeypatch.setattr(engine.reranker, "rerank", AsyncMock(return_value=None))
    message = _message("[图片]", ImageComponent(binary_hash="one"))
    first = await engine.recall(SESSION, message, (), ())
    cached = await engine.recall(SESSION, message, (), ())
    second = await engine.recall(SESSION, _message("[图片]", EmojiComponent(binary_hash="two")), (), ())
    preview = await engine.preview(SESSION, "", (("image", "one"),))

    assert preview["hits"][0]["image_score"] == score
    assert preview["hits"][0]["selected"] is True
    assert "- 图像梗 [出处]（亦称：别名一 / 别名二 / 别名三 / 别名四）：图像梗 的群内解释" in first
    assert "[过往群梗]" not in first
    assert "隐藏关键词" not in first
    assert cached == first
    assert not second
    assert search.await_count == 3
    assert search.await_args_list[0].args[3] == (("image", "one"),)
    assert search.await_args_list[1].args[3] == (("emoji", "two"),)


@pytest.mark.asyncio
async def test_archived_lore_uses_past_tag_and_embedding_failure_degrades(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    archived_id = _lore(store, "老梗", status="archived", origin="旧出处")
    with store.transaction() as db:
        archived_row = dict(db.execute("SELECT * FROM group_lore WHERE id = ?", (archived_id,)).fetchone())
    injection = retriever._recall_injection([("group_lore", archived_id)], {("group_lore", archived_id): archived_row})
    assert "- [过往群梗] 老梗 [旧出处]（亦称：别名一 / 别名二 / 别名三 / 别名四） · 老梗 的群内解释" in injection

    monkeypatch.setattr(visual, "_TASK_MODEL_KEYS", {})
    failing_client = SimpleNamespace(embed_image=AsyncMock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(visual, "EmbeddingServiceClient", Mock(return_value=failing_client))
    assert await visual.embed_and_cache_image(store, ChatMemoryConfig(), SESSION, "image", "bad-hash", _image_bytes()) is None

    ok_client = SimpleNamespace(
        embed_image=AsyncMock(
            return_value=SimpleNamespace(
                embedding=[1.0, 0.0], model_identifier="vision-a", request_protocol_hash="aaa111222333"
            )
        )
    )
    ok_client_b = SimpleNamespace(
        embed_image=AsyncMock(
            return_value=SimpleNamespace(
                embedding=[0.0, 1.0], model_identifier="vision-b", request_protocol_hash="bbb111222333"
            )
        )
    )
    monkeypatch.setattr(visual.config_manager, "reload_revision", 1, raising=False)
    monkeypatch.setattr(visual, "EmbeddingServiceClient", Mock(return_value=ok_client))
    first_embed = await visual.embed_and_cache_image(store, ChatMemoryConfig(), SESSION, "image", "reload-hash", _image_bytes())
    assert first_embed is not None and first_embed[0].startswith("vision-a|")

    monkeypatch.setattr(visual.config_manager, "reload_revision", 2, raising=False)
    monkeypatch.setattr(visual, "EmbeddingServiceClient", Mock(return_value=ok_client_b))
    second_embed = await visual.embed_and_cache_image(store, ChatMemoryConfig(), SESSION, "image", "reload-hash", _image_bytes())
    assert second_embed is not None and second_embed[0].startswith("vision-b|")


@pytest.mark.asyncio
async def test_search_mixed_exact_and_semantic_media_refs(
    store: ChatMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    exact_id = _lore(store, "精确梗")
    similar_id = _lore(store, "相似梗")
    store.attach_visual_asset(SESSION, exact_id, "image", "exact-hash")
    store.attach_visual_asset(SESSION, similar_id, "image", "similar-asset")
    vec = np.array([1.0, 0.0], dtype=np.float32)
    with store.transaction() as db:
        db.execute(
            "INSERT INTO visual_embeddings VALUES (?, ?, ?, ?, ?)",
            ("similar-asset", "image", "model|p|chat_memory_v1", vec.tobytes(), 1.0),
        )
    embed = AsyncMock(return_value=("model|p|chat_memory_v1", vec))
    monkeypatch.setattr(visual, "embed_and_cache_image", embed)

    scores = await visual.search_visual_lore(
        store, ChatMemoryConfig(visual_image_threshold=0.72), SESSION, (("image", "exact-hash"), ("image", "other-hash"))
    )
    assert scores == {exact_id: 1.0, similar_id: 1.0}
    embed.assert_awaited_once_with(store, ChatMemoryConfig(visual_image_threshold=0.72), SESSION, "image", "other-hash")
