"""query_memory 内置工具。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import json

from src.common.logger import get_logger
from src.core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from src.maisaka.memory.chat_memory.service import chat_memory_service

from .context import BuiltinToolRuntimeContext

logger = get_logger("maisaka_builtin_query_memory")

_ALLOWED_QUERY_MODES = {"search", "time", "hybrid", "episode", "aggregate"}
_ALLOWED_CHAT_MEMORY_TYPES = {"all", "person_memory", "group_lore", "compartment"}
_CHAT_MEMORY_TIME_FORMATS = (
    ("%Y/%m/%d %H:%M:%S", False),
    ("%Y-%m-%d %H:%M:%S", False),
    ("%Y/%m/%d %H:%M", False),
    ("%Y-%m-%d %H:%M", False),
    ("%Y/%m/%d", True),
    ("%Y-%m-%d", True),
)
REPLYER_MEMORY_REFERENCE_MARKER = "【长期记忆检索结果-内部参考】"


def get_tool_spec(*, enabled: bool = True) -> ToolSpec:
    """获取 query_memory 工具声明。"""

    properties: Dict[str, Any] = {
        "query": {
            "type": "string",
            "description": "检索关键词或语义问题；按时间段、人物或分类浏览时可留空。",
        },
        "limit": {
            "type": "integer",
            "description": "返回条数（默认 6，最多 20）。",
        },
        "mode": {
            "type": "string",
            "description": (
                "检索路由：search 综合检索熟人记忆/群共梗/历史片段；episode 仅检索历史聊天片段；"
                "time 按时间范围浏览历史片段；hybrid 同时按语义和时间范围检索；aggregate 同 search。"
            ),
            "enum": sorted(_ALLOWED_QUERY_MODES),
            "default": "search",
        },
        "person_name": {
            "type": "string",
            "description": "群友昵称、群名片或 ID；用于定向过滤。",
        },
        "time_start": {
            "type": "string",
            "description": "起始时间，接受 YYYY/MM/DD 或 YYYY/MM/DD HH:mm。",
        },
        "time_end": {
            "type": "string",
            "description": "结束时间，接受 YYYY/MM/DD 或 YYYY/MM/DD HH:mm。",
        },
    }
    properties["target_type"] = {
        "type": "string",
        "description": "记忆类型过滤：all 全部；person_memory 熟人记忆；group_lore 群梗、黑话和梗图；compartment 历史聊天片段。",
        "enum": ["all", "person_memory", "group_lore", "compartment"],
        "default": "all",
    }

    return ToolSpec(
        name="query_memory",
        description=(
            "检索当前群聊的长期记忆（含熟人记忆、群共梗、过往历史聊天片段摘要）。"
            "涉及回忆过往聊天、群梗出处、某人以前发生过的事或按时间回溯时使用。"
        ),
        parameters_schema={
            "type": "object",
            "properties": properties,
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
        enabled=enabled,
    )


def _parse_local_time_to_utc_iso(raw_value: Any, *, end_of_day: bool = False) -> Optional[str]:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    for fmt, date_only in _CHAT_MEMORY_TIME_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if date_only and end_of_day:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
    raise ValueError(f"时间格式无效：{text}，请使用 YYYY/MM/DD 或 YYYY/MM/DD HH:mm。")


def _format_lore_title(title: str, origin: str, aliases: List[str]) -> str:
    if origin:
        title = f"{title} [{origin}]"
    return f"{title}（亦称：{' / '.join(aliases)}）" if aliases else title


def _format_chat_memory_hit(hit: Dict[str, Any], aliases: List[str]) -> tuple[str, str]:
    target_type = str(hit.get("target_type") or "")
    hit_id = hit.get("id")
    ref_suffix = f" | {target_type}#{hit_id}" if target_type and hit_id is not None else ""
    title = str(hit.get("title") or "").strip()
    content = str(hit.get("content") or "").strip()
    status = str(hit.get("status") or "active")

    if target_type == "compartment":
        time_label = ""
        end_ts = str(hit.get("end_ts") or "")
        if end_ts:
            try:
                time_label = datetime.fromisoformat(end_ts).astimezone().strftime("%m-%d %H:%M")
            except ValueError:
                time_label = ""
        tag = f"[历史片段 {time_label}{ref_suffix}]" if time_label else f"[历史片段{ref_suffix}]"
        label = f"{title} · " if title and not content.startswith(title) else ""
        return "历史片段", f"{tag} {label}{content}"

    if target_type == "group_lore":
        origin = hit.get("origin", "")
        if origin or aliases:
            label = f"{_format_lore_title(title, origin, aliases[:4])} · "
        else:
            label = f"{title} · " if title and not content.startswith(title) else ""
        return "群共梗", f"[群共梗{ref_suffix}] {label}{content}"

    category = str(hit.get("category") or "").upper()
    if status == "archived":
        tag = f"[熟人归档记忆{ref_suffix}]"
        hit_type = "熟人归档记忆"
    elif category == "CORE":
        tag = f"[熟人记忆/核心{ref_suffix}]"
        hit_type = "熟人核心记忆"
    else:
        tag = f"[熟人记忆/梗{ref_suffix}]"
        hit_type = "熟人梗/细节"
    label = f"{title} · " if title and not content.startswith(title) else ""
    return hit_type, f"{tag} {label}{content}"


async def _handle_chat_memory_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
) -> ToolExecutionResult:
    runtime = tool_ctx.runtime
    session_id = str(runtime.session_id or "").strip()
    if not session_id:
        return tool_ctx.build_failure_result(invocation.tool_name, "缺少当前会话标识，无法检索聊天记忆。")

    clean_query = str(invocation.arguments.get("query") or "").strip()
    mode = str(invocation.arguments.get("mode") or "search").strip().lower() or "search"
    if mode not in _ALLOWED_QUERY_MODES:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"不支持的检索模式：{mode}。可选值：search/time/hybrid/episode/aggregate。",
        )

    raw_target_type = str(invocation.arguments.get("target_type") or "all").strip().lower() or "all"
    if raw_target_type not in _ALLOWED_CHAT_MEMORY_TYPES:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"不支持的记忆类型：{raw_target_type}。可选值：all/person_memory/group_lore/compartment。",
        )
    effective_target_type = "compartment" if raw_target_type == "all" and mode in ("episode", "time") else raw_target_type

    default_limit = 6
    try:
        limit = int(invocation.arguments.get("limit", default_limit) or default_limit)
    except (TypeError, ValueError):
        limit = default_limit
    limit = max(1, min(limit, 20))

    person_name = str(invocation.arguments.get("person_name") or "").strip()
    try:
        start_iso = _parse_local_time_to_utc_iso(invocation.arguments.get("time_start"), end_of_day=False)
        end_iso = _parse_local_time_to_utc_iso(invocation.arguments.get("time_end"), end_of_day=True)
    except ValueError as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, str(exc))

    if not clean_query and not person_name and start_iso is None and end_iso is None and effective_target_type == "all":
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "query_memory 至少需要提供 query、person_name、time_start/time_end 或 target_type 中的一个。",
        )

    logger.info(
        f"{runtime.log_prefix} 触发 ChatMemory 检索工具: "
        f"mode={mode} type={effective_target_type} query={clean_query!r} person_name={person_name!r}"
    )
    try:
        payload, fallback_applied = await _search_with_person_retry(
            session_id,
            query=clean_query,
            target_type=effective_target_type,
            person_name=person_name,
            start_iso=start_iso,
            end_iso=end_iso,
            limit=limit,
        )
    except Exception as exc:
        logger.exception(f"{runtime.log_prefix} ChatMemory 检索执行异常: {exc}")
        return tool_ctx.build_failure_result(invocation.tool_name, f"长期记忆检索失败：{exc}")

    structured_content = {
        "backend": "chat_memory",
        "query": clean_query,
        "mode": mode,
        "effective_mode": str(payload.get("mode") or mode),
        "target_type": effective_target_type,
        "person_name": person_name,
        "time_start": start_iso,
        "time_end": end_iso,
        "limit": limit,
        "fallback_applied": fallback_applied,
    }
    return _build_chat_memory_result(tool_ctx, invocation.tool_name, payload.get("hits") or [], structured_content)


async def _search_with_person_retry(session_id: str, **filters: Any) -> Tuple[Dict[str, Any], bool]:
    payload = await chat_memory_service.search_memories(session_id, **filters)
    if not payload.get("hits") and filters["person_name"] and filters["query"]:
        retry = await chat_memory_service.search_memories(session_id, **(filters | {"person_name": ""}))
        if retry.get("hits"):
            return {**retry, "mode": retry.get("mode") or payload.get("mode")}, True
    return payload, False


def _build_chat_memory_result(
    tool_ctx: BuiltinToolRuntimeContext,
    tool_name: str,
    hits: List[Dict[str, Any]],
    structured_content: Dict[str, Any],
) -> ToolExecutionResult:

    formatted_lines: list[str] = []
    structured_hits: list[dict[str, Any]] = []
    for index, hit in enumerate(hits, start=1):
        is_lore = hit.get("target_type") == "group_lore"
        aliases = json.loads(hit["aliases_json"]) if is_lore else []
        hit_type, line = _format_chat_memory_hit(hit, aliases)
        formatted_lines.append(f"{index}. {line}")
        structured_hit = {
            "id": hit.get("id"),
            "target_type": hit.get("target_type"),
            "type": hit_type,
            "title": str(hit.get("title") or ""),
            "content": str(hit.get("content") or ""),
            "status": str(hit.get("status") or "active"),
            "category": hit.get("category"),
            "start_ts": hit.get("start_ts"),
            "end_ts": hit.get("end_ts"),
            "rerank_score": hit.get("rerank_score"),
            "vector_score": hit.get("vector_score"),
        }
        if is_lore:
            structured_hit.update(
                kind=hit["kind"], aliases=aliases, origin=hit.get("origin", ""),
                keywords=json.loads(hit.get("keywords_json", "[]")),
            )
        structured_hits.append(structured_hit)

    structured_content["hits"] = structured_hits

    if not formatted_lines:
        content = "未找到匹配的长期记忆。"
    else:
        content = "\n".join(formatted_lines)
        if structured_content["fallback_applied"]:
            person_name = structured_content["person_name"]
            content = f"提示：按人物「{person_name}」定向检索未命中，已自动降级为全会话语义检索。\n{content}"

    metadata: Dict[str, Any] = {}
    replyer_memory_reference = _build_replyer_memory_reference(structured_content)
    if replyer_memory_reference:
        metadata["replyer_memory_reference"] = replyer_memory_reference

    return tool_ctx.build_success_result(
        tool_name,
        content,
        structured_content=structured_content,
        metadata=metadata,
    )


def _build_replyer_memory_reference(structured_content: Dict[str, Any]) -> str:
    """构造自动透传给 replyer 的长期记忆参考。"""

    raw_hits = structured_content.get("hits")
    if not isinstance(raw_hits, list):
        return ""

    lines = [REPLYER_MEMORY_REFERENCE_MARKER]
    query = str(structured_content.get("query") or "").strip()
    mode = str(structured_content.get("mode") or "").strip()
    effective_mode = str(structured_content.get("effective_mode") or "").strip()
    if query:
        lines.append(f"查询：{query}")
    if mode:
        mode_text = mode
        if effective_mode and effective_mode != mode:
            mode_text = f"{mode} -> {effective_mode}"
        lines.append(f"模式：{mode_text}")

    hit_lines: list[str] = []
    for index, raw_hit in enumerate(raw_hits, start=1):
        if not isinstance(raw_hit, dict):
            continue
        content = str(raw_hit.get("content") or "").strip()
        if not content:
            continue
        hit_type = str(raw_hit.get("type") or "").strip()
        title = str(raw_hit.get("title") or "").strip()
        if raw_hit.get("target_type") == "group_lore":
            title = _format_lore_title(title, raw_hit["origin"], raw_hit["aliases"][:4])
        label_parts = [part for part in (title, hit_type) if part]
        label = f"（{' / '.join(label_parts)}）" if label_parts else ""
        normalized_content = " ".join(content.split())
        hit_lines.append(f"{index}. {label}{normalized_content}")

    if not hit_lines:
        return ""

    lines.append(f"命中：{len(hit_lines)} 条")
    lines.extend(hit_lines)
    return "\n".join(lines)


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 query_memory 内置工具。"""

    del context
    return await _handle_chat_memory_tool(tool_ctx, invocation)
