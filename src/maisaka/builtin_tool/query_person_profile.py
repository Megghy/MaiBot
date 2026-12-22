"""query_person_profile 内置工具。"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.memory.chat_memory.service import chat_memory_service

from .context import BuiltinToolRuntimeContext

DEFAULT_PROFILE_LIMIT = 8


def get_tool_spec(*, enabled: bool = True) -> ToolSpec:
    """获取 query_person_profile 工具声明。"""

    return ToolSpec(
        name="query_person_profile",
        description=(
            "查询当前群友的熟人记忆档案（核心背景 CORE、常玩梗/细节 BANTER 与历史归档记忆）。"
            "提到某位群友、需要了解对方背景或玩梗素材时使用。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "person_id": {
                    "type": "string",
                    "description": "群友用户 ID（如 QQ 号）；明确知道时填。",
                },
                "person_name": {
                    "type": "string",
                    "description": "名称/昵称/关键词；通常填这个。",
                },
                "limit": {
                    "type": "integer",
                    "description": "返回记忆条数上限。",
                    "default": DEFAULT_PROFILE_LIMIT,
                },
            },
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
        enabled=enabled,
    )


def _normalize_limit(raw_limit: Any) -> int:
    try:
        limit = int(raw_limit or DEFAULT_PROFILE_LIMIT)
    except (TypeError, ValueError):
        limit = DEFAULT_PROFILE_LIMIT
    return max(1, min(limit, 20))


async def _handle_chat_memory_profile(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    *,
    person_id: str,
    person_name: str,
    limit: int,
) -> ToolExecutionResult:
    session_id = str(tool_ctx.runtime.session_id or "").strip()
    if not session_id:
        return tool_ctx.build_failure_result(invocation.tool_name, "缺少当前会话标识，无法查询人物档案。")

    try:
        payload = await chat_memory_service.query_person_profile(
            session_id,
            person_id=person_id,
            person_name=person_name,
            limit=max(limit, 12) if invocation.arguments.get("limit") is None else limit,
        )
    except Exception as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, f"人物档案查询失败：{exc}")

    people: list[dict[str, Any]] = list(payload.get("people") or [])
    if not people:
        target_label = person_name or person_id
        return tool_ctx.build_success_result(
            invocation.tool_name,
            f"当前群聊记忆库中暂无关于「{target_label}」的人物档案记录。",
            structured_content={
                "backend": "chat_memory",
                "success": True,
                "found": False,
                "person_id": person_id,
                "person_name": person_name,
                "people": [],
            },
        )

    def _fmt_items(items_with_ids: list[dict[str, Any]] | None, fallback_texts: list[str]) -> list[str]:
        if items_with_ids:
            return [f"- [person_memory#{entry['id']}] {entry['content']}" for entry in items_with_ids]
        return [f"- {item}" for item in fallback_texts]

    blocks: list[str] = []
    for person in people:
        lines = [f"人物档案：{person['person_name']} (ID: {person['person_id']})"]
        if person["core"]:
            lines.append("【核心背景 CORE】")
            lines.extend(_fmt_items(person.get("core_items"), person["core"]))
        if person["banter"]:
            lines.append("【熟人梗/细节 BANTER】")
            lines.extend(_fmt_items(person.get("banter_items"), person["banter"]))
        if person["archived"]:
            lines.append("【历史归档记忆】")
            lines.extend(_fmt_items(person.get("archived_items"), person["archived"]))
        blocks.append("\n".join(lines))

    summary = "\n\n".join(blocks)
    first = people[0]
    return tool_ctx.build_success_result(
        invocation.tool_name,
        summary,
        structured_content={
            "backend": "chat_memory",
            "success": True,
            "found": True,
            "summary": summary,
            "person_id": first["person_id"],
            "person_name": first["person_name"],
            "people": people,
            "limit": limit,
        },
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 query_person_profile 内置工具。"""

    del context
    person_id = str(invocation.arguments.get("person_id") or "").strip()
    person_name = str(invocation.arguments.get("person_name") or "").strip()
    if not person_id and not person_name:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "query_person_profile 需要提供 person_id 或 person_name 中的一个。",
        )

    limit = _normalize_limit(invocation.arguments.get("limit"))
    return await _handle_chat_memory_profile(
        tool_ctx,
        invocation,
        person_id=person_id,
        person_name=person_name,
        limit=limit,
    )
