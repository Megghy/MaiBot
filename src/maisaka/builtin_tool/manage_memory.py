"""manage_memory 内置工具：修正或遗忘当前群聊的 ChatMagicContext 记忆。"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.common.logger import get_logger
from src.config.config import global_config
from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.memory.chat_memory.admin import MissingRowError
from src.maisaka.memory.chat_memory.service import ChatMemoryDisabledError, chat_memory_service

from .context import BuiltinToolRuntimeContext

logger = get_logger("maisaka_builtin_manage_memory")

_ALLOWED_ACTIONS = {"correct", "forget"}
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
                    "description": "操作类型：correct 修正内容；forget 遗忘该条记忆（移出召回与检索，群梗词条停止自动唤醒）。",
                    "enum": ["correct", "forget"],
                },
                "target_type": {
                    "type": "string",
                    "description": "目标记忆类型：person_memory 熟人记忆；group_lore 群梗、黑话和梗图；compartment 历史聊天片段。",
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
                "reason": {
                    "type": "string",
                    "description": "可选：简短记录本次纠错或遗忘原因。",
                },
            },
            "required": ["action", "target_type", "memory_id"],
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
            f"不支持的操作类型：{action}。可选值：correct / forget。",
        )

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
