"""从运行上下文解析图片，供内置回复和插件能力共用。"""

from typing import Any, Iterator, TYPE_CHECKING, TypeVar

from sqlmodel import select
import asyncio

from src.common.data_models.message_component_data_model import EmojiComponent, ImageComponent
from src.common.database.database import get_db_session
from src.common.database.database_model import Images, ImageType
from src.common.utils.image_path import resolve_stored_image_path

from .message_id_alias import build_alias_map, to_display_message_id
from .messages import ContentContextMessage

if TYPE_CHECKING:
    from src.maisaka.runtime import MaisakaHeartFlowChatting

VisualComponent = ImageComponent | EmojiComponent
_Visual = TypeVar("_Visual", ImageComponent, EmojiComponent)


def get_visual_reference_properties() -> dict[str, Any]:
    return {
        "msg_id": {"type": "string", "description": "图片所在的上下文消息编号。"},
        "media_index": {"type": "integer", "minimum": 0, "description": "上下文给出的工具媒体索引。"},
        "index": {"type": "integer", "minimum": 0, "description": "消息内媒体序号，从 0 开始。"},
        "media_type": {"type": "string", "enum": ["auto", "image", "emoji"], "default": "auto"},
    }


def _context_messages(runtime: "MaisakaHeartFlowChatting") -> Iterator[ContentContextMessage]:
    return (message for message in reversed(runtime._chat_history) if isinstance(message, ContentContextMessage))


def _find_context_media(
    runtime: "MaisakaHeartFlowChatting",
    source_id: str,
    image_index: int,
    component_type: type[_Visual],
) -> _Visual:

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("图片附件需要提供 msg_id 或 media_index。")
    if type(image_index) is not int or image_index < 0:
        raise ValueError("图片序号必须是非负整数。")
    source_id = source_id.strip()
    # SDK 调用同样接受模型可见的短编号；工具媒体索引仍使用原始值。
    alias_map = build_alias_map(message.message_id for message in _context_messages(runtime))
    source_id = alias_map.get(source_id, source_id)
    reference = (f"media_index={source_id}" if source_id.startswith("tool_result:")
                 else f"msg_id={to_display_message_id(source_id)}")

    # 真实 IM、插件插入和工具返回的图文统一通过内容类型读取。
    context_message = next((message for message in _context_messages(runtime) if message.message_id == source_id), None)
    if context_message is None:
        if source_id.startswith("tool_result:"):
            raise ValueError(f"没有找到工具媒体：{reference}。请使用上下文实际提供的图片索引；文本或 SVG 源码不是图片附件。")
        raise ValueError(f"没有找到消息：{reference}")

    # 保留原始图片序号；不能过滤加载失败的图片，否则会发送另一张图。
    images = [component for component in context_message.raw_message.components if isinstance(component, component_type)]
    if image_index >= len(images):
        raise ValueError(f"图片序号超出范围：index={image_index}，该消息共有 {len(images)} 张图片。")
    return images[image_index]


def resolve_context_media(
    runtime: "MaisakaHeartFlowChatting",
    source_id: str,
    media_index: int = 0,
    media_type: str = "auto",
) -> VisualComponent:
    if media_type not in ("auto", "image", "emoji"):
        raise ValueError("media_type 必须为 auto、image 或 emoji。")
    component_types: tuple[type[ImageComponent] | type[EmojiComponent], ...]
    if media_type == "auto":
        component_types = (ImageComponent, EmojiComponent)
    elif media_type == "image":
        component_types = (ImageComponent,)
    else:
        component_types = (EmojiComponent,)
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("图片附件需要提供 msg_id 或 media_index。")
    if type(media_index) is not int or media_index < 0:
        raise ValueError("媒体序号必须是非负整数。")
    source_id = source_id.strip()
    alias_map = build_alias_map(message.message_id for message in _context_messages(runtime))
    source_id = alias_map.get(source_id, source_id)
    reference = (f"media_index={source_id}" if source_id.startswith("tool_result:")
                 else f"msg_id={to_display_message_id(source_id)}")
    context_message = next((message for message in _context_messages(runtime) if message.message_id == source_id), None)
    if context_message is None:
        raise ValueError(f"没有找到消息：{reference}")
    media = [component for component in context_message.raw_message.components if isinstance(component, component_types)]
    if media_index >= len(media):
        raise ValueError(f"媒体序号超出范围：index={media_index}，该消息共有 {len(media)} 张媒体。")
    return media[media_index]


def resolve_context_media_reference(
    runtime: "MaisakaHeartFlowChatting", arguments: dict[str, Any]
) -> VisualComponent:
    msg_id, media_index = arguments.get("msg_id"), arguments.get("media_index")
    if msg_id is not None and media_index is not None:
        raise ValueError("请只提供 msg_id 或 media_index 中的一个。")
    if msg_id is None and media_index is None:
        raise ValueError("请提供 msg_id 或 media_index。")
    return resolve_context_media(
        runtime,
        str(msg_id if msg_id is not None else media_index),
        arguments.get("index", arguments.get("image_index", 0)),
        arguments.get("media_type", "auto"),
    )


def resolve_context_visual(
    runtime: "MaisakaHeartFlowChatting", arguments: dict[str, Any]
) -> VisualComponent:
    """在当前上下文定位图片或表情包，允许凭哈希做本地查找。"""
    media_type = arguments.get("media_type", "image")
    if media_type not in ("image", "emoji"):
        raise ValueError("media_type 必须为 image 或 emoji。")
    component_type = ImageComponent if media_type == "image" else EmojiComponent
    msg_id, media_index = arguments.get("msg_id"), arguments.get("media_index")
    image_hash = arguments.get("image_hash")
    if image_hash is not None and (not isinstance(image_hash, str) or not image_hash.strip()):
        raise ValueError("image_hash 必须为非空字符串。")
    if msg_id is not None and media_index is not None:
        raise ValueError("请只提供 msg_id 或 media_index 中的一个。")
    if msg_id is not None or media_index is not None:
        source_id = msg_id if msg_id is not None else media_index
        image = _find_context_media(runtime, source_id, arguments.get("index", 0), component_type)
        if image_hash is not None and image.binary_hash != image_hash:
            raise ValueError("指定的图片与 image_hash 不匹配。")
        return image
    if image_hash is None:
        raise ValueError("请提供当前上下文中的 msg_id、media_index 或 image_hash。")
    if "index" in arguments:
        raise ValueError("使用 index 时需要提供 msg_id 或 media_index。")
    for message in _context_messages(runtime):
        for image in message.raw_message.components:
            if isinstance(image, component_type) and image.binary_hash == image_hash:
                return image
    raise ValueError("当前上下文中没有与 image_hash 匹配的图片。")


def read_visual_bytes(component: VisualComponent) -> bytes:
    if component.binary_data:
        return component.binary_data
    with get_db_session(auto_commit=False) as session:
        statement = select(Images).filter_by(
            image_hash=component.binary_hash, image_type=ImageType(component.format_name)
        ).limit(1)
        record = session.exec(statement).first()
        if record is None or record.no_file_flag:
            raise ValueError(f"目标图片数据不可读取：image_hash={component.binary_hash}")
        path = resolve_stored_image_path(record.full_path)
    return path.read_bytes()


def get_visual_description(component: VisualComponent) -> str:
    """只读已经生成的视觉描述，避免把通用占位或聊天正文当作识别结果。"""
    with get_db_session(auto_commit=False) as session:
        statement = select(Images).filter_by(
            image_hash=component.binary_hash, image_type=ImageType(component.format_name)
        ).limit(1)
        record = session.exec(statement).first()
        if record is None:
            return ""
        if component.format_name != "emoji" and not record.vlm_processed:
            return ""
        return record.description.strip()


async def load_visual_bytes(component: VisualComponent) -> bytes:
    if component.binary_data:
        return component.binary_data
    return await asyncio.to_thread(read_visual_bytes, component)


async def resolve_context_image(
    runtime: "MaisakaHeartFlowChatting", source_id: str, image_index: int = 0,
) -> ImageComponent:
    """按当前上下文消息编号或工具媒体索引读取图片，保留原始图片序号。"""
    image = _find_context_media(runtime, source_id, image_index, ImageComponent)
    if not image.binary_data:
        await image.load_image_binary()
    if not image.binary_data:
        source_id = source_id.strip()
        reference = (f"media_index={source_id}" if source_id.startswith("tool_result:")
                     else f"msg_id={to_display_message_id(source_id)}")
        raise ValueError(f"目标图片数据不可读取：{reference}，index={image_index}")
    return ImageComponent(binary_hash=image.binary_hash, content=image.content, binary_data=image.binary_data)
