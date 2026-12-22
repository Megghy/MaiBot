from pathlib import Path
from typing import Any

import tomlkit

from src.config import config as config_module
from src.config.config import Config, ConfigManager, ModelConfig, load_config_from_file




def test_load_removes_retired_learning_config_sections(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """升级时移除旧模式、重置精选限制并落盘，同时保留备份。"""

    config_path = tmp_path / "bot_config.toml"
    config_module.generate_new_config_file(Config, config_path, "8.15.68")
    with config_path.open("r", encoding="utf-8") as config_file:
        config_document = tomlkit.load(config_file)
    config_document["expression"] = {"expression_groups": []}
    config_document["jargon"] = {"jargon_groups": []}
    config_document["a_memorix"] = {"plugin": {"enabled": True}}
    with config_path.open("w", encoding="utf-8") as config_file:
        tomlkit.dump(config_document, config_file)
    monkeypatch.setattr(config_module, "should_apply_legacy_migration", lambda _file_name: False)
    loaded_config, updated = load_config_from_file(Config, config_path, "8.15.69")

    assert updated is True
    assert not hasattr(loaded_config, "expression")
    assert not hasattr(loaded_config, "jargon")
    assert not hasattr(loaded_config, "a_memorix")
    with config_path.open("r", encoding="utf-8") as config_file:
        repaired_document = tomlkit.load(config_file)
    assert repaired_document["inner"]["version"] == "8.15.69"
    assert "expression" not in repaired_document
    assert "jargon" not in repaired_document
    assert "a_memorix" not in repaired_document
    backup_paths = list((tmp_path / "old").glob("bot_config_*.toml"))
    assert len(backup_paths) == 1
    with backup_paths[0].open("r", encoding="utf-8") as backup_file:
        backup_document = tomlkit.load(backup_file)
    assert backup_document["expression"] == {"expression_groups": []}


def test_initialize_upgrades_bot_and_model_config_without_exit(monkeypatch):
    manager = ConfigManager()
    loaded_config_classes: list[type[Any]] = []
    warnings: list[Any] = []

    def fake_load_config_from_file(config_class, config_path, new_ver, override_repr=False):
        loaded_config_classes.append(config_class)
        return object(), True

    monkeypatch.setattr(config_module, "load_config_from_file", fake_load_config_from_file)
    monkeypatch.setattr(manager, "_sync_retro_reply_prompt", lambda config, models: None)
    monkeypatch.setattr(ConfigManager, "_warn_if_vlm_not_configured", lambda self, model_config: warnings.append(model_config))

    manager.initialize()

    assert loaded_config_classes == [Config, ModelConfig]
    assert warnings == [manager.model_config]
