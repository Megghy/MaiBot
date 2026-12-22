"""manage_memory 内置工具：修正或遗忘当前群聊的 ChatMagicContext 记忆。"""

from __future__ import annotations

from typing import Any, Dict, Optional
import asyncio

from src.common.logger import get_logger
from src.config.config import global_config
from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.memory.chat_memory.admin import ChatMemoryAdmin, MissingRowError
from src.maisaka.memory.chat_memory.historian import index_embeddings
from src.maisaka.memory.chat_memory.lexicon import LORE_TAG_FIELDS, clean_lore_tags, normalize_lore_key
from src.maisaka.memory.chat_memory.service import ChatMemoryDisabledError, chat_memory_service
import json

from .context import BuiltinToolRuntimeContext

logger = get_logger("maisaka_builtin_manage_memory")

_ALLOWED_ACTIONS = {"correct", "forget", "remember_meme"}
_ALLOWED_TARGET_TYPES = {"person_memory", "group_lore", "compartment"}


def get_tool_spec(*, enabled: bool = True) -> ToolSpec:
    """获取 manage_memory 工具声明。"""

    return ToolSpec(
        name="manage_memory",
        description=(
            "修正或遗忘当前群聊的错误/过时长期记忆（支持 person_memory、group_lore、compartment）。"
            "必须先用 query_memory 或 query_person_profile 查到精确的 target_type 与 memory_id 再调用。"
            "调用前务必结合上下文与语气区分「认真纠错/要求遗忘」与「开玩笑起哄」："
            "明显玩梗、自嘲起哄、夸张耍宝（如笑着说“快把黑历史删了/格式化内存”）时不要调用本工具，直接 reply 顺势接梗；"
            "认真指出记错事实或认真要求忘掉某事时，先查编号再调用本工具；"
            "若实在难以区分是否开玩笑，涉及隐私或对方明确要求忘掉时可配合处理或先顺口确认。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "correct 修正记忆；forget 遗忘记忆；remember_meme 保存热梗/群梗词条（纯文字或附带图片/表情包均可）。",
                    "enum": ["correct", "forget", "remember_meme"],
                },
                "target_type": {
                    "type": "string",
                    "description": "correct/forget 的目标类型。remember_meme 固定为 group_lore。",
                    "enum": ["person_memory", "group_lore", "compartment"],
                },
                "memory_id": {
                    "type": "integer",
                    "description": "目标记忆 ID（从 query_memory 或 query_person_profile 返回的 target_type#id 中获取）。",
                    "minimum": 1,
                },
                "new_content": {
                    "type": "string",
                    "description": "action=correct 时必填：修正后的完整记忆内容。",
                },
                "new_title": {
                    "type": "string",
                    "description": "action=correct 时可选：修正后的标题（仅对 group_lore / compartment 生效）。",
                },
                "title": {"type": "string", "description": "remember_meme 时热梗/群梗的名称。"},
                "origin": {"type": "string", "description": "热梗出处（如游戏、作品、平台）。"},
                "aliases": {"type": "array", "items": {"type": "string"}},
                "keywords": {"type": "array", "items": {"type": "string"}},
                "visual_cues": {"type": "array", "items": {"type": "string"}},
                "usage_example": {"type": "string"},
                "source_msg_id": {"type": "string", "description": "可选：附带代表图片或表情包时的上下文消息编号；纯文字热梗可留空。"},
                "image_index": {"type": "integer", "minimum": 0, "default": 0},
                "media_type": {"type": "string", "enum": ["auto", "image", "emoji"], "default": "auto"},
                "source": {"type": "string", "enum": ["planner", "reverse_image_search"], "default": "planner"},
                "reason": {
                    "type": "string",
                    "description": "可选：简短记录本次纠错或遗忘原因。",
                },
            },
            "required": ["action"],
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
        enabled=enabled,
    )


def _parse_memory_id(raw_value: Any) -> Optional[int]:
    if isinstance(raw_value, bool) or raw_value is None:
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value > 0 else None
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text.isascii() and text.isdigit():
            parsed = int(text)
            return parsed if parsed > 0 else None
    return None


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 manage_memory 内置工具。"""

    del context
    if not bool(getattr(getattr(global_config, "chat_memory", None), "enabled", False)):
        return tool_ctx.build_failure_result(invocation.tool_name, "当前未启用 chat_memory，无法执行记忆纠错/遗忘。")

    session_id = str(tool_ctx.runtime.session_id or "").strip()
    if not session_id:
        return tool_ctx.build_failure_result(invocation.tool_name, "缺少当前会话标识，无法管理记忆。")

    action = str(invocation.arguments.get("action") or "").strip().lower()
    if action not in _ALLOWED_ACTIONS:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"不支持的操作类型：{action}。可选值：correct / forget / remember_meme。",
        )

    if action == "remember_meme":
        return await _remember_meme(tool_ctx, invocation.arguments, session_id)

    target_type = str(invocation.arguments.get("target_type") or "").strip().lower()
    if target_type not in _ALLOWED_TARGET_TYPES:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"不支持的目标记忆类型：{target_type}。可选值：person_memory / group_lore / compartment。",
        )

    memory_id = _parse_memory_id(invocation.arguments.get("memory_id"))
    if memory_id is None:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "manage_memory 需要提供正整数 memory_id（请先用 query_memory 或 query_person_profile 查出编号）。",
        )

    reason = str(invocation.arguments.get("reason") or "").strip()
    if action == "correct":
        new_content = str(invocation.arguments.get("new_content") or "").strip()
        new_title = str(invocation.arguments.get("new_title") or "").strip()
        if not new_content:
            return tool_ctx.build_failure_result(
                invocation.tool_name,
                "action=correct 时必须提供非空的 new_content。",
            )
        logger.info(
            f"{tool_ctx.runtime.log_prefix} 触发记忆纠错: "
            f"{target_type}#{memory_id} reason={reason!r}"
        )
        try:
            updated = await chat_memory_service.correct_memory(
                session_id,
                target_type=target_type,
                memory_id=memory_id,
                new_content=new_content,
                new_title=new_title,
            )
        except MissingRowError:
            return tool_ctx.build_failure_result(
                invocation.tool_name,
                f"当前会话中未找到可修正的记忆 {target_type}#{memory_id}（可能不存在、已遗忘或不属于当前会话）。",
            )
        except (ChatMemoryDisabledError, ValueError) as exc:
            return tool_ctx.build_failure_result(invocation.tool_name, f"记忆修正失败：{exc}")
        except Exception as exc:
            logger.exception(f"{tool_ctx.runtime.log_prefix} 记忆修正执行异常: {exc}")
            return tool_ctx.build_failure_result(invocation.tool_name, f"记忆修正失败：{exc}")

        shown_content = str(updated.get("content") or updated.get("p1") or new_content)
        shown_title = str(updated.get("title") or updated.get("person_name") or "").strip()
        label = f"{shown_title} · " if shown_title and not shown_content.startswith(shown_title) else ""
        structured: Dict[str, Any] = {
            "backend": "chat_memory",
            "action": "correct",
            "target_type": target_type,
            "memory_id": memory_id,
            "reason": reason,
            "row": updated,
        }
        return tool_ctx.build_success_result(
            invocation.tool_name,
            f"已修正记忆 {target_type}#{memory_id}：{label}{shown_content}",
            structured_content=structured,
        )

    logger.info(
        f"{tool_ctx.runtime.log_prefix} 触发记忆遗忘: "
        f"{target_type}#{memory_id} reason={reason!r}"
    )
    try:
        forgotten = await chat_memory_service.forget_memory(
            session_id,
            target_type=target_type,
            memory_id=memory_id,
        )
    except MissingRowError:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"当前会话中未找到可遗忘的记忆 {target_type}#{memory_id}（可能不存在、已遗忘或不属于当前会话）。",
        )
    except (ChatMemoryDisabledError, ValueError) as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, f"记忆遗忘失败：{exc}")
    except Exception as exc:
        logger.exception(f"{tool_ctx.runtime.log_prefix} 记忆遗忘执行异常: {exc}")
        return tool_ctx.build_failure_result(invocation.tool_name, f"记忆遗忘失败：{exc}")

    mode_note = "已删除该历史片段" if target_type == "compartment" else "已软遗忘并移出召回与检索索引"
    structured = {
        "backend": "chat_memory",
        "action": "forget",
        "target_type": target_type,
        "memory_id": memory_id,
        "reason": reason,
        "row": forgotten,
    }
    return tool_ctx.build_success_result(
        invocation.tool_name,
        f"已遗忘记忆 {target_type}#{memory_id}（{mode_note}）。",
        structured_content=structured,
    )


async def _remember_meme(tool_ctx: BuiltinToolRuntimeContext, arguments: Dict[str, Any], session_id: str) -> ToolExecutionResult:
    title = str(arguments.get("title") or "").strip()
    content = str(arguments.get("new_content") or "").strip()
    source_msg_id = str(arguments.get("source_msg_id") or "").strip()
    if not title or not content:
        return tool_ctx.build_failure_result(
            "manage_memory", "remember_meme 需要提供 title 和 new_content。"
        )
    if arguments.get("target_type", "group_lore") != "group_lore":
        return tool_ctx.build_failure_result("manage_memory", "remember_meme 的 target_type 固定为 group_lore。")

    visual = None
    image_bytes: bytes | None = None
    try:
        if source_msg_id:
            from src.maisaka.context.image_attachment import load_visual_bytes, resolve_context_media

            visual = resolve_context_media(
                tool_ctx.runtime, source_msg_id, arguments.get("image_index", 0), arguments.get("media_type", "auto")
            )
            image_bytes = await load_visual_bytes(visual)
        memory = chat_memory_service.require_runtime()
    except (ChatMemoryDisabledError, OSError, ValueError) as exc:
        return tool_ctx.build_failure_result("manage_memory", f"保存群梗记忆失败：{exc}")

    source = str(arguments.get("source") or "planner").strip()
    if source not in {"planner", "reverse_image_search"}:
        return tool_ctx.build_failure_result("manage_memory", "remember_meme 的 source 必须为 planner 或 reverse_image_search。")
    store = memory.store
    with memory.reading():
        rows = await asyncio.to_thread(
            store.rows,
            "SELECT * FROM group_lore WHERE session_id = ? AND canonical_key = ? AND status != 'forgotten'",
            (session_id, normalize_lore_key(title)),
        )
        admin = ChatMemoryAdmin(store, (memory.cfg.max_core_per_person, memory.cfg.max_banter_per_person, memory.cfg.max_group_lore))
        existing_row = dict(rows[0]) if rows else None
        origin = str(arguments.get("origin") or "").strip()
        usage_example = str(arguments.get("usage_example") or "").strip()
        values: Dict[str, Any] = {
            "session_id": session_id,
            "title": title,
            "content": content,
            "kind": "meme",
            "origin": origin or (existing_row["origin"] if existing_row else ""),
            "usage_example": usage_example or (existing_row["usage_example"] if existing_row else ""),
        }
        for field, limit in LORE_TAG_FIELDS.items():
            incoming = arguments.get(field) or []
            if not isinstance(incoming, list):
                incoming = []
            old_tags = json.loads(existing_row[f"{field}_json"]) if existing_row else []
            values[field] = clean_lore_tags([*old_tags, *(str(item) for item in incoming)], limit=limit)
        try:
            mutation = await asyncio.to_thread(
                admin.update, "group_lore", int(existing_row["id"]), {key: value for key, value in values.items() if key != "session_id"}
            ) if existing_row else await asyncio.to_thread(admin.create, "group_lore", values)
            asset_id: int | None = None
            image_hash = ""
            media_type = ""
            if visual is not None:
                image_hash = visual.binary_hash
                media_type = visual.format_name
                asset_id = await asyncio.to_thread(
                    store.attach_visual_asset, session_id, mutation.row["id"], media_type,
                    image_hash, str(visual.content or ""), source,
                )
            await index_embeddings(store, memory.cfg, session_id, mutation.items)
            if visual is not None:
                from src.maisaka.memory.chat_memory.visual import ensure_visual_embedding

                await ensure_visual_embedding(
                    store, memory.cfg, session_id, media_type, image_hash, image_bytes
                )
            memory.retriever.invalidate(session_id)
        except (ValueError, MissingRowError) as exc:
            return tool_ctx.build_failure_result("manage_memory", f"保存群梗记忆失败：{exc}")
    return tool_ctx.build_success_result(
        "manage_memory", f"已保存群梗 group_lore#{mutation.row['id']}：{title}。",
        {"backend": "chat_memory", "action": "remember_meme", "target_type": "group_lore",
         "row": mutation.row, "image_hash": image_hash, "media_type": media_type, "asset_id": asset_id},
    )
