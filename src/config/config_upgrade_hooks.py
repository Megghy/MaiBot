from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from .official_configs import ChatConfig


ConfigUpgradeHookCallable = Callable[[dict[str, Any]], list[str]]


@dataclass(frozen=True)
class ConfigUpgradeHook:
    """配置升级钩子，在跨过指定版本时执行一次。"""

    target_version: str
    config_names: tuple[str, ...]
    migrate: ConfigUpgradeHookCallable


@dataclass
class ConfigUpgradeHookResult:
    data: dict[str, Any]
    migrated: bool
    reason: str = ""


def _parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _version_in_upgrade_range(old_ver: str, target_ver: str, new_ver: str) -> bool:
    old_parts = _parse_version(old_ver)
    target_parts = _parse_version(target_ver)
    new_parts = _parse_version(new_ver)
    return old_parts < target_parts <= new_parts


def set_nested_config_value(data: dict[str, Any], path: tuple[str, ...], value: Any, force: bool = True) -> bool:
    """设置嵌套配置值，返回是否实际发生变化。"""

    if not path:
        return False

    current: dict[str, Any] = data
    for key in path[:-1]:
        next_value = current.get(key)
        if not isinstance(next_value, dict):
            next_value = {}
            current[key] = next_value
        current = next_value

    leaf_key = path[-1]
    if not force and leaf_key in current:
        return False
    if current.get(leaf_key) == value:
        return False

    current[leaf_key] = value
    return True


def _reset_group_chat_prompt_to_default(data: dict[str, Any]) -> list[str]:
    default_group_chat_prompt = ChatConfig().reply_style.group_chat_prompt
    changed = set_nested_config_value(data, ("chat", "reply_style", "group_chat_prompt"), default_group_chat_prompt)
    return ["chat.reply_style.group_chat_prompt"] if changed else []


def _as_dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _move_chat_config_key(chat: dict[str, Any], section_name: str, key: str) -> bool:
    if key not in chat:
        return False

    section = _as_dict(chat.get(section_name))
    if section is None:
        section = {}
        chat[section_name] = section

    if key not in section:
        section[key] = chat[key]
    chat.pop(key, None)
    return True


def _split_chat_config_sections(data: dict[str, Any]) -> list[str]:
    """
    8.14.19: 将 chat 中的回复时机/频率与回复方式拆到独立子配置段。
    """

    chat = _as_dict(data.get("chat"))
    if chat is None:
        return []

    moved_paths: list[str] = []
    timing_keys = (
        "talk_value",
        "mentioned_bot_reply",
        "inevitable_at_reply",
        "max_consecutive_wait_count",
        "no_action_backoff_base_seconds",
        "no_action_backoff_cap_seconds",
        "no_action_backoff_start_count",
        "no_action_backoff_bypass_pending_count",
        "enable_talk_value_rules",
        "talk_value_rules",
    )
    style_keys = (
        "enable_reply_quote",
        "group_chat_prompt",
        "private_chat_prompts",
        "chat_prompts",
    )

    for key in timing_keys:
        if _move_chat_config_key(chat, "reply_timing", key):
            moved_paths.append(f"chat.reply_timing.{key}")
    for key in style_keys:
        if _move_chat_config_key(chat, "reply_style", key):
            moved_paths.append(f"chat.reply_style.{key}")

    return moved_paths


def _copy_personality_to_behavior_style(data: dict[str, Any]) -> list[str]:
    """8.14.29: 首次拆分 Planner 行为风格时，沿用用户原有的人格配置。"""

    personality = _as_dict(data.get("personality"))
    if personality is None or "behavior_style" in personality:
        return []

    original_personality = personality.get("personality")
    if not isinstance(original_personality, str):
        return []

    personality["behavior_style"] = original_personality
    return ["personality.behavior_style"]


def _move_planner_message_steering_to_reply_timing(data: dict[str, Any]) -> list[str]:
    """8.15.37: 快速反应模式从实验性功能移到聊天回复时机，沿用原开关值。"""

    experimental = _as_dict(data.get("experimental"))
    if experimental is None or "planner_message_steering" not in experimental:
        return []

    enabled = experimental.pop("planner_message_steering")
    set_nested_config_value(data, ("chat", "reply_timing", "planner_message_steering"), enabled)
    return ["chat.reply_timing.planner_message_steering"]


def _migrate_webui_http_bindings(data: Dict[str, Any]) -> List[str]:
    """8.15.62: 一次性迁移旧 WebUI 监听配置，已存在的 HTTP 字段优先。"""
    webui = data.get("webui")
    if not isinstance(webui, dict) or not any(key in webui for key in ("host", "port")):
        return []

    http = data.setdefault("http", {})
    if not isinstance(http, dict):
        raise ValueError("http 配置必须为 TOML 配置节")

    reasons: List[str] = []
    for key in ("host", "port"):
        if key not in webui:
            continue
        value = webui.pop(key)
        # 按字段补齐，显式的新值（包括默认值或非法值）均保留，由配置校验处理。
        if key not in http:
            if key == "host" and isinstance(value, str):
                value = [value]
            http[key] = value
        reasons.append(f"webui.{key}->http.{key}")
    return reasons


BOT_CONFIG_UPGRADE_HOOKS: tuple[ConfigUpgradeHook, ...] = (
    ConfigUpgradeHook(
        target_version="8.10.11",
        config_names=("bot_config.toml",),
        migrate=_reset_group_chat_prompt_to_default,
    ),
    ConfigUpgradeHook(
        target_version="8.14.19",
        config_names=("bot_config.toml",),
        migrate=_split_chat_config_sections,
    ),
    ConfigUpgradeHook(
        target_version="8.14.29",
        config_names=("bot_config.toml",),
        migrate=_copy_personality_to_behavior_style,
    ),
    ConfigUpgradeHook(
        target_version="8.15.37",
        config_names=("bot_config.toml",),
        migrate=_move_planner_message_steering_to_reply_timing,
    ),
    ConfigUpgradeHook(
        target_version="8.15.62",
        config_names=("bot_config.toml",),
        migrate=_migrate_webui_http_bindings,
    ),
)


def _label_legacy_model_types(data: Dict[str, Any]) -> List[str]:
    """仅升级时沿用旧模型测试的名称与任务规则，为缺少类型的模型打标签。"""
    tasks = data.get("model_task_config", {})
    text_models = set(tasks.get("embedding", {}).get("model_list", []))
    image_models = set(tasks.get("image_embedding", {}).get("model_list", []))
    reasons: List[str] = []
    for index, model in enumerate(data["models"]):
        # 已显式选择的类型不被旧推断规则覆盖，包括非法值，交由配置校验报错。
        if "model_type" in model:
            continue
        name = model["name"]
        identifiers = (name.lower(), model["model_identifier"].lower())
        is_embedding = name in text_models or name in image_models or any("embed" in value for value in identifiers)
        if is_embedding:
            is_image = name in image_models or any("vision" in value or "vl-embedding" in value for value in identifiers)
            model["model_type"] = "image_embedding" if is_image else "embedding"
        else:
            model["model_type"] = "llm"
        reasons.append(f"models[{index}].model_type")
    return reasons


MODEL_CONFIG_UPGRADE_HOOKS: tuple[ConfigUpgradeHook, ...] = (
    ConfigUpgradeHook(
        target_version="1.17.17",
        config_names=("model_config.toml",),
        migrate=_label_legacy_model_types,
    ),
)


def apply_config_upgrade_hooks(
    data: dict[str, Any],
    config_name: str,
    old_ver: str,
    new_ver: str,
) -> ConfigUpgradeHookResult:
    migrated_reasons: list[str] = []
    hooks = BOT_CONFIG_UPGRADE_HOOKS + MODEL_CONFIG_UPGRADE_HOOKS

    for hook in hooks:
        if config_name not in hook.config_names:
            continue
        if not _version_in_upgrade_range(old_ver, hook.target_version, new_ver):
            continue

        hook_reasons = hook.migrate(data)
        for reason in hook_reasons:
            migrated_reasons.append(f"{hook.target_version}:{reason}")

    reason = ",".join(migrated_reasons)
    return ConfigUpgradeHookResult(data=data, migrated=bool(migrated_reasons), reason=reason)
