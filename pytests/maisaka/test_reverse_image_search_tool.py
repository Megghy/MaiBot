from contextlib import nullcontext
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image
import pytest

from src.common.data_models.message_component_data_model import ImageComponent, MessageSequence
from src.config.config import global_config
from src.config.official_configs import ChatMemoryConfig
from src.core.tooling import ToolInvocation
from src.maisaka.builtin_tool import manage_memory
from src.maisaka.builtin_tool.context import BuiltinToolRuntimeContext
from src.maisaka.builtin_tool import reverse_image_search as reverse_tool
from src.maisaka.context.messages import ContentContextMessage
from src.maisaka.memory.chat_memory.store import ChatMemoryStore
from src.web_search.config import ImageSearchRuntimeConfig, ImageSearchServiceConfig
from src.web_search.image_search import ReverseImageResult


def _image() -> ImageComponent:
    data = BytesIO()
    Image.new("RGB", (6, 6), "red").save(data, format="PNG")
    return ImageComponent(binary_hash="", binary_data=data.getvalue())


def _runtime(image: ImageComponent) -> SimpleNamespace:
    return SimpleNamespace(
        session_id="group-session",
        chat_stream=SimpleNamespace(is_group_session=True),
        log_prefix="[test]",
        _chat_history=[ContentContextMessage(
            raw_message=MessageSequence([image]), visible_text="[图片]", timestamp=datetime.now(), message_id="message-1",
        )],
    )


def _result() -> ReverseImageResult:
    return ReverseImageResult(
        adapter="serpapi_lens",
        matches=[{"title": "Meme", "url": "https://example.com/meme", "source": "example.com", "thumbnail": ""}],
        entities=[{"description": "character"}], best_guess=["cartoon meme"], fallback_used=False,
        raw_summary="Success",
    )


@pytest.fixture
def tool_environment(tmp_path, monkeypatch):
    store = ChatMemoryStore(tmp_path / "memory.sqlite3")
    cfg = ChatMemoryConfig(enabled=True)
    memory = SimpleNamespace(store=store, cfg=cfg, reading=nullcontext, retriever=SimpleNamespace(invalidate=lambda _sid: None))
    monkeypatch.setattr(reverse_tool.chat_memory_service, "require_runtime", lambda: memory)
    monkeypatch.setattr(manage_memory.chat_memory_service, "require_runtime", lambda: memory)
    monkeypatch.setattr(global_config.chat_memory, "enabled", True)
    settings = ImageSearchServiceConfig(adapter="serpapi_lens", api_key="test")
    monkeypatch.setattr(
        reverse_tool, "image_search_settings",
        lambda: ImageSearchRuntimeConfig(enabled=True, service=settings, daily_limit=1),
    )
    image = _image()
    runtime = _runtime(image)
    context = BuiltinToolRuntimeContext(None, runtime)
    yield store, memory, context, image
    store.close()


@pytest.mark.asyncio
async def test_local_visual_memory_precedes_cached_and_external_search(tool_environment, monkeypatch):
    store, _, context, image = tool_environment
    with store.transaction() as db:
        row_id = store.insert(db, "group_lore", {
            "session_id": "group-session", "title": "已知梗图", "content": "本群约定解释",
            "canonical_key": "已知梗图", "last_seen_at": "2026-01-01", "updated_at": "2026-01-01",
        })
    store.attach_visual_asset("group-session", row_id, "image", image.binary_hash)
    search = AsyncMock(side_effect=AssertionError("local match must not call external search"))
    monkeypatch.setattr(reverse_tool.ReverseImageSearchService, "search", search)
    result = await reverse_tool.handle_tool(context, ToolInvocation("reverse_image_search", {"msg_id": "message-1"}))
    assert result.success
    assert result.structured_content["source"] == "local_memory"
    assert result.structured_content["hits"][0]["title"] == "已知梗图"
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_cached_result_uses_normalized_reverse_image_fields(tool_environment, monkeypatch):
    store, _, context, image = tool_environment
    reverse_tool._save_result(store, image.binary_hash, _result())
    search = AsyncMock(side_effect=AssertionError("cache hit must not call external search"))
    monkeypatch.setattr(reverse_tool.ReverseImageSearchService, "search", search)
    result = await reverse_tool.handle_tool(context, ToolInvocation("reverse_image_search", {"msg_id": "message-1"}))
    assert result.success
    assert result.structured_content["entities"] == _result().entities
    assert result.structured_content["best_guess"] == ["cartoon meme"]
    assert result.structured_content["matches"] == _result().matches
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_private_caption_blocks_external_search(tool_environment, monkeypatch):
    _, _, context, _ = tool_environment
    monkeypatch.setattr(reverse_tool, "get_visual_description", lambda _image: "动漫截图，包含微信聊天记录和订单号")
    search = AsyncMock(side_effect=AssertionError("private caption must not be uploaded"))
    monkeypatch.setattr(reverse_tool.ReverseImageSearchService, "search", search)
    result = await reverse_tool.handle_tool(context, ToolInvocation("reverse_image_search", {"msg_id": "message-1"}))
    assert not result.success
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_daily_limit_is_reserved_before_external_search(tool_environment, monkeypatch):
    store, _, context, image = tool_environment
    monkeypatch.setattr(reverse_tool, "get_visual_description", lambda _image: "卡通梗图")
    assert reverse_tool._reserve_search(store, "group-session", "serpapi_lens", "previous-hash", 1)
    search = AsyncMock(side_effect=AssertionError("exhausted session must not call external search"))
    monkeypatch.setattr(reverse_tool.ReverseImageSearchService, "search", search)
    result = await reverse_tool.handle_tool(context, ToolInvocation("reverse_image_search", {"msg_id": "message-1"}))
    assert not result.success
    assert "次数已用完" in result.error_message
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_remember_meme_upserts_lore_and_attaches_visual_asset(tool_environment, monkeypatch):
    store, _, context, image = tool_environment
    embed = AsyncMock(return_value=None)
    from src.maisaka.memory.chat_memory import visual

    monkeypatch.setattr(visual, "ensure_visual_embedding", embed)
    invocation = ToolInvocation("manage_memory", {
        "action": "remember_meme", "title": "记住的梗图", "new_content": "这张图在本群的含义",
        "origin": "原视频", "aliases": ["梗图别名"], "keywords": ["测试"],
        "visual_cues": ["红色角色"], "usage_example": "又是这个梗",
        "source_msg_id": "message-1", "image_index": 0, "media_type": "auto",
    })
    result = await manage_memory.handle_tool(context, invocation)
    assert result.success
    assert result.structured_content["target_type"] == "group_lore"
    lore = store.rows("SELECT * FROM group_lore WHERE session_id = ?", ("group-session",))[0]
    assert lore["title"] == "记住的梗图"
    assert store.find_lore_by_image_hash("group-session", image.binary_hash)[0]["id"] == lore["id"]
    embed.assert_awaited_once()


@pytest.mark.parametrize(
    ("caption", "blocked"),
    [
        ("这是一张抖音图文截图，画面为樱花校园背景的漫画和咧嘴大笑的土拨鼠", False),
        ("这是一张B站评论区截图，用户留言玩梗", False),
        ("这是一张微信消息列表的局部截图，显示服务号京东支付", True),
        ("这是一张手机截图，展示了京东快递的物流详情页面，单号 JD0274828324541", True),
        ("这是一张俯拍的日常室内用餐照片，画面主体是一个白色小锅", True),
        ("", True),
    ],
)
def test_private_caption_filtering(caption: str, blocked: bool) -> None:
    assert reverse_tool.is_private_image_caption(caption) is blocked


def test_get_visual_description_returns_emoji_without_vlm_processed(monkeypatch) -> None:
    from contextlib import contextmanager
    from src.common.data_models.message_component_data_model import EmojiComponent
    from src.maisaka.context import image_attachment

    fake_record = SimpleNamespace(vlm_processed=False, description="橘猫生气表情,鼠鼠生气了")

    @contextmanager
    def fake_session(auto_commit=False):
        yield SimpleNamespace(exec=lambda _stmt: SimpleNamespace(first=lambda: fake_record))

    monkeypatch.setattr(image_attachment, "get_db_session", fake_session)
    assert image_attachment.get_visual_description(EmojiComponent(binary_hash="abc")) == "橘猫生气表情,鼠鼠生气了"
    assert image_attachment.get_visual_description(ImageComponent(binary_hash="abc")) == ""


@pytest.mark.asyncio
async def test_remember_meme_supports_text_only_and_merges_existing_metadata(tool_environment, monkeypatch):
    store, _, context, _ = tool_environment
    embed = AsyncMock(return_value=None)
    from src.maisaka.memory.chat_memory import visual
    import json

    monkeypatch.setattr(visual, "ensure_visual_embedding", embed)
    created = await manage_memory.handle_tool(
        context,
        ToolInvocation("manage_memory", {
            "action": "remember_meme",
            "title": "纯文字热梗",
            "new_content": "初始释义",
            "origin": "三角洲行动",
            "aliases": ["别名A"],
            "keywords": ["关键词A"],
            "usage_example": "来一把",
        }),
    )
    assert created.success
    assert created.structured_content["asset_id"] is None
    assert created.structured_content["image_hash"] == ""
    embed.assert_not_awaited()

    updated = await manage_memory.handle_tool(
        context,
        ToolInvocation("manage_memory", {
            "action": "remember_meme",
            "title": "纯文字热梗",
            "new_content": "更新后的完整释义",
            "aliases": ["别名B"],
            "keywords": ["关键词B"],
        }),
    )
    assert updated.success
    row = store.rows("SELECT * FROM group_lore WHERE session_id = ?", ("group-session",))[0]
    assert row["content"] == "更新后的完整释义"
    assert row["origin"] == "三角洲行动"
    assert row["usage_example"] == "来一把"
    assert json.loads(row["aliases_json"]) == ["别名A", "别名B"]
    assert json.loads(row["keywords_json"]) == ["关键词A", "关键词B"]
    embed.assert_not_awaited()
