from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, ParamSpec, TypeVar

import asyncio

from fastapi import APIRouter, Cookie, HTTPException
import tomlkit

from src.common.logger import get_logger
from src.common.runtime_loop import run_on_main_loop

from .schemas import UninstallPluginRequest
from .support import (
    MAX_PLUGIN_CHANGELOG_CHARS,
    PLUGIN_CHANGELOG_FILENAMES,
    get_plugin_candidate_paths,
    get_plugin_config_path,
    iter_plugin_directories,
    load_manifest_json,
    remove_tree,
    require_plugin_token,
    resolve_installed_plugin_path,
    resolve_plugin_file_path,
    validate_plugin_id,
)

logger = get_logger("webui.plugin_routes")

router = APIRouter()

_PluginOperationParams = ParamSpec("_PluginOperationParams")
_PluginOperationResult = TypeVar("_PluginOperationResult")
_PLUGIN_OPERATION_MUTEX = Lock()
_ACTIVE_PLUGIN_OPERATIONS: Dict[str, object] = {}
_PLUGIN_OPERATION_LABELS = {
    "uninstall": "卸载",
}


def _get_plugin_operation_keys(plugin_id: str) -> set[str]:
    """生成插件操作资源键，使清单 ID、目录名和新旧目录格式指向同一把锁。"""
    keys = {f"id:{plugin_id.casefold()}"}
    target_path, old_format_path = get_plugin_candidate_paths(plugin_id)
    keys.add(f"path:{str(target_path.resolve()).casefold()}")
    keys.add(f"path:{str(old_format_path.resolve()).casefold()}")
    installed_path = resolve_installed_plugin_path(plugin_id)
    if installed_path is not None:
        keys.add(f"path:{str(installed_path.resolve()).casefold()}")
        manifest_path = resolve_plugin_file_path(installed_path, "_manifest.json")
        manifest = load_manifest_json(manifest_path)
        if manifest is not None:
            manifest_id = _read_manifest_plugin_id(manifest)
            if manifest_id:
                keys.add(f"id:{manifest_id.casefold()}")
    return keys


@contextmanager
def _reserve_plugin_operation(plugin_id: str, operation: str) -> Iterator[None]:
    keys = _get_plugin_operation_keys(plugin_id)
    token = object()
    with _PLUGIN_OPERATION_MUTEX:
        for key in keys:
            existing = _ACTIVE_PLUGIN_OPERATIONS.get(key)
            if existing is not None:
                op_name = _PLUGIN_OPERATION_LABELS.get(str(existing), "变更")
                raise HTTPException(status_code=409, detail=f"插件 {plugin_id} 正在执行{op_name}操作，请稍后再试")
        for key in keys:
            _ACTIVE_PLUGIN_OPERATIONS[key] = operation
    try:
        yield
    finally:
        with _PLUGIN_OPERATION_MUTEX:
            for key in keys:
                if _ACTIVE_PLUGIN_OPERATIONS.get(key) == operation:
                    _ACTIVE_PLUGIN_OPERATIONS.pop(key, None)
        del token


def _exclusive_plugin_operation(
    operation: str,
) -> Callable[
    [Callable[_PluginOperationParams, Awaitable[_PluginOperationResult]]],
    Callable[_PluginOperationParams, Awaitable[_PluginOperationResult]],
]:
    """为插件变更接口增加统一的按插件互斥保护。"""

    def decorator(
        func: Callable[_PluginOperationParams, Awaitable[_PluginOperationResult]],
    ) -> Callable[_PluginOperationParams, Awaitable[_PluginOperationResult]]:
        @wraps(func)
        async def wrapper(
            *args: _PluginOperationParams.args,
            **kwargs: _PluginOperationParams.kwargs,
        ) -> _PluginOperationResult:
            request = kwargs.get("request")
            if request is None and args:
                request = args[0]
            if not isinstance(request, UninstallPluginRequest):
                raise RuntimeError("插件操作接口缺少有效请求参数")

            plugin_id = validate_plugin_id(request.plugin_id)
            with _reserve_plugin_operation(plugin_id, operation):
                return await func(*args, **kwargs)

        return wrapper

    return decorator


def _read_manifest_plugin_id(manifest: Dict[str, Any]) -> str:
    return str(manifest.get("id") or "").strip()


def _require_manifest_plugin_id(manifest: Dict[str, Any]) -> str:
    plugin_id = _read_manifest_plugin_id(manifest)
    if not plugin_id:
        raise HTTPException(status_code=400, detail="无效的插件：_manifest.json 缺少 id")
    return plugin_id


def _coerce_enabled_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "off", "disabled"}
    return bool(value)


def _read_plugin_enabled(plugin_id: str, plugin_path: Path) -> bool:
    try:
        config_path = get_plugin_config_path(plugin_id, plugin_path)
        if not config_path.exists():
            return True
        with open(config_path, "r", encoding="utf-8") as file_obj:
            config = tomlkit.load(file_obj).unwrap()
    except Exception as exc:
        raise ValueError(f"读取插件 {plugin_id} 启用配置失败：{exc}") from exc

    plugin_config = config.get("plugin") if isinstance(config, dict) else None
    if not isinstance(plugin_config, dict):
        return True
    return _coerce_enabled_value(plugin_config.get("enabled", True))


def _read_required_manifest(plugin_path: Path) -> Dict[str, Any]:
    manifest_path = resolve_plugin_file_path(plugin_path, "_manifest.json")
    manifest = load_manifest_json(manifest_path)
    if manifest is None:
        raise HTTPException(status_code=400, detail="插件缺少有效的 _manifest.json")
    return manifest


def _read_local_changelog(plugin_path: Path, manifest: Dict[str, Any]) -> Optional[str]:
    candidates: List[str] = []
    declared = manifest.get("changelog")
    if isinstance(declared, str) and declared.strip():
        candidates.append(declared.strip())
    candidates.extend(PLUGIN_CHANGELOG_FILENAMES)
    for rel_name in candidates:
        try:
            doc_path = resolve_plugin_file_path(plugin_path, rel_name)
        except HTTPException:
            continue
        if doc_path.is_file():
            try:
                content = doc_path.read_text(encoding="utf-8", errors="ignore").strip()
                if content:
                    return content[:MAX_PLUGIN_CHANGELOG_CHARS]
            except OSError:
                continue
    return None


def _write_plugin_disabled_for_uninstall(plugin_path: Path) -> None:
    config_path = resolve_plugin_file_path(plugin_path, "config.toml")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file_obj:
            config_doc = tomlkit.load(file_obj)
    else:
        config_doc = tomlkit.document()

    plugin_section = config_doc.get("plugin")
    if not isinstance(plugin_section, dict):
        plugin_section = tomlkit.table()
        config_doc["plugin"] = plugin_section
    plugin_section["enabled"] = False

    with open(config_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(tomlkit.dumps(config_doc))


async def _release_plugin_runtime_before_delete(plugin_id: str, plugin_path: Path) -> bool:
    try:
        _write_plugin_disabled_for_uninstall(plugin_path)

        from src.plugin_runtime.integration import get_plugin_runtime_manager

        return await run_on_main_loop(
            get_plugin_runtime_manager().reload_plugins_globally([plugin_id], reason="uninstall")
        )
    except Exception as exc:
        logger.warning(f"插件 {plugin_id} 删除前运行时卸载失败，将继续尝试删除文件: {exc}")
        return False


@router.post("/uninstall")
@_exclusive_plugin_operation("uninstall")
async def uninstall_plugin(
    request: UninstallPluginRequest, maibot_session: Optional[str] = Cookie(None)
) -> Dict[str, Any]:
    require_plugin_token(maibot_session)
    logger.info(f"收到卸载插件请求: {request.plugin_id}")
    plugin_id = request.plugin_id

    try:
        plugin_id = validate_plugin_id(request.plugin_id)
        plugin_path = resolve_installed_plugin_path(plugin_id)
        if plugin_path is None:
            raise HTTPException(status_code=404, detail="插件未安装")

        manifest = _read_required_manifest(plugin_path)
        plugin_name = str(manifest.get("name", plugin_id))
        runtime_plugin_id = _require_manifest_plugin_id(manifest)
        await _release_plugin_runtime_before_delete(runtime_plugin_id, plugin_path)
        remove_tree(plugin_path)
        logger.info(f"成功卸载插件: {plugin_id} ({plugin_name})")
        return {"success": True, "message": "插件卸载成功", "plugin_id": plugin_id, "plugin_name": plugin_name}
    except HTTPException:
        raise
    except PermissionError as e:
        logger.error(f"卸载插件失败（权限错误）: {e}")
        raise HTTPException(status_code=500, detail="权限不足，无法删除插件文件") from e
    except Exception as e:
        logger.error(f"卸载插件失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"服务器错误: {str(e)}") from e


@router.get("/installed")
async def get_installed_plugins(maibot_session: Optional[str] = Cookie(None)) -> Dict[str, Any]:
    require_plugin_token(maibot_session)
    from src.plugin_runtime.integration import get_plugin_runtime_manager

    snapshot = await run_on_main_loop(get_plugin_runtime_manager().get_plugin_state_snapshot())
    return await asyncio.to_thread(_collect_installed_plugins, snapshot)


@router.get("/usage")
async def get_plugin_usage(maibot_session: Optional[str] = Cookie(None)) -> Dict[str, Dict[str, float]]:
    """只读取主循环内的累计时长，供列表刷新提醒；不扫描插件目录。"""
    require_plugin_token(maibot_session)
    from src.plugin_runtime.integration import get_plugin_runtime_manager

    async def read_usage() -> Dict[str, float]:
        return get_plugin_runtime_manager().get_plugin_usage_seconds()

    return {"usage_seconds": await run_on_main_loop(read_usage())}


def _collect_installed_plugins(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """在线程池读取磁盘元数据；运行状态只使用管理器提供的同一份快照。"""
    logger.info("收到获取已安装插件列表请求")

    try:
        installed_plugins: List[Dict[str, Any]] = []
        runtime_statuses = snapshot["statuses"]
        runtime_failure_reasons = snapshot["failure_reasons"]
        usage_seconds = snapshot["usage_seconds"]
        circuit_statuses = snapshot["circuit_statuses"]
        for plugin_path in iter_plugin_directories():
            folder_name = plugin_path.name
            if folder_name.startswith(".") or folder_name.startswith("__"):
                continue

            manifest_path = resolve_plugin_file_path(plugin_path, "_manifest.json")
            if not manifest_path.exists():
                logger.warning(f"插件文件夹 {folder_name} 缺少 _manifest.json，跳过")
                continue

            try:
                manifest = load_manifest_json(manifest_path)
                if manifest is None:
                    logger.warning(f"插件文件夹 {folder_name} 的 _manifest.json 不安全或无效，跳过")
                    continue
                if "name" not in manifest or "version" not in manifest:
                    logger.warning(f"插件文件夹 {folder_name} 的 _manifest.json 格式无效，跳过")
                    continue
                plugin_id = _read_manifest_plugin_id(manifest)
                if not plugin_id:
                    logger.warning(f"插件文件夹 {folder_name} 的 _manifest.json 缺少 id，跳过")
                    continue
                config_error = ""
                try:
                    enabled = _read_plugin_enabled(plugin_id, plugin_path)
                except ValueError as exc:
                    enabled = None
                    config_error = str(exc)
                load_status = runtime_statuses.get(plugin_id, "not_loaded" if snapshot["running"] else "stopped")
                circuit_status = circuit_statuses.get(plugin_id)
                load_error = runtime_failure_reasons.get(plugin_id, "")
                if config_error:
                    load_status = "failed"
                    load_error = config_error
                effective_load_status = (
                    "disabled" if enabled is False and load_status not in {"success", "loading", "stopping"}
                    else load_status
                )
                changelog = _read_local_changelog(plugin_path, manifest)
                installed_plugins.append(
                    {
                        "id": plugin_id,
                        "manifest": manifest,
                        "path": str(plugin_path.absolute()),
                        "enabled": enabled,
                        "disabled": enabled is False,
                        "loaded": effective_load_status == "success",
                        "load_status": effective_load_status,
                        "usage_seconds": usage_seconds.get(plugin_id, 0.0),
                        "load_error": load_error if effective_load_status == "failed" else "",
                        "circuit_status": circuit_status,
                        "changelog": changelog,
                        "release": None,
                    }
                )
            except Exception as e:
                logger.error(f"读取插件 {folder_name} 信息时出错: {e}")

        seen_ids: Dict[str, str] = {}
        unique_plugins: List[Dict[str, Any]] = []
        duplicates: List[Dict[str, Any]] = []
        for plugin in installed_plugins:
            plugin_id = str(plugin["id"])
            plugin_path = str(plugin["path"])
            if plugin_id not in seen_ids:
                seen_ids[plugin_id] = plugin_path
                unique_plugins.append(plugin)
            else:
                duplicates.append(plugin)
                logger.warning(f"重复插件 {plugin_id}: 保留 {seen_ids[plugin_id]}, 跳过 {plugin_path}")

        if duplicates:
            logger.warning(f"共检测到 {len(duplicates)} 个重复插件已去重")

        logger.info(f"找到 {len(unique_plugins)} 个已安装插件")
        return {"success": True, "plugins": unique_plugins, "total": len(unique_plugins)}
    except Exception as e:
        logger.error(f"获取已安装插件列表失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"服务器错误: {str(e)}") from e
