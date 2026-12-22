
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.config import Config
from src.config.config_base import ConfigBase, Field
from src.config.official_configs import ChatConfig, ChatMemoryConfig, MessageReceiveConfig
from src.webui.dependencies import require_auth
from src.webui.config_schema import ConfigSchemaGenerator
from src.webui.routers.config import compat_router


def _get_reply_timing_schema(config_schema):
    return config_schema["nested"]["reply_timing"]


def _get_talk_value_field(config_schema):
    reply_timing_schema = _get_reply_timing_schema(config_schema)
    return next(f for f in reply_timing_schema["fields"] if f["name"] == "talk_value")


def test_field_docs_in_schema():
    """Test that field descriptions are correctly extracted from field_docs (docstrings)."""
    schema = ConfigSchemaGenerator.generate_schema(ChatConfig)
    talk_value = _get_talk_value_field(schema)

    # Verify description field exists
    assert "description" in talk_value
    # Verify description contains expected Chinese text from the docstring
    assert "频率" in talk_value["description"]


def test_json_schema_extra_merged():
    """Test that json_schema_extra fields are correctly merged into output."""
    schema = ConfigSchemaGenerator.generate_schema(ChatConfig)
    talk_value = _get_talk_value_field(schema)

    # Verify UI metadata fields from json_schema_extra exist
    assert talk_value.get("x-widget") == "slider"
    assert "x-icon" not in talk_value
    assert talk_value.get("step") == 0.001


def test_pydantic_constraints_mapped():
    """Test that Pydantic constraints (ge/le) are correctly mapped to minValue/maxValue."""
    schema = ConfigSchemaGenerator.generate_schema(ChatConfig)
    talk_value = _get_talk_value_field(schema)

    # Verify constraints are mapped to frontend naming convention
    assert "minValue" in talk_value
    assert "maxValue" in talk_value
    assert talk_value["minValue"] == 0  # From ge=0
    assert talk_value["maxValue"] == 1  # From le=1


def test_nested_model_schema():
    """Test that nested models (ConfigBase fields) are correctly handled."""
    schema = ConfigSchemaGenerator.generate_schema(Config)

    # Verify nested structure exists
    assert "nested" in schema
    assert "chat" in schema["nested"]

    # Verify nested chat schema is complete
    chat_schema = schema["nested"]["chat"]
    assert chat_schema["className"] == "ChatConfig"
    assert "fields" in chat_schema

    # Verify nested schema fields include description and metadata
    talk_value = _get_talk_value_field(chat_schema)
    assert "description" in talk_value
    assert talk_value.get("x-widget") == "slider"
    assert talk_value.get("minValue") == 0


def test_chat_memory_schema_exposes_visual_recall_thresholds():
    schema = ConfigSchemaGenerator.generate_schema(ChatMemoryConfig)
    fields = {field["name"]: field for field in schema["fields"]}

    assert fields["visual_vector_threshold"]["default"] == 0.72
    assert fields["visual_rerank_threshold"]["default"] == 0.78








def test_field_without_extra_metadata():
    """Test that fields without json_schema_extra still generate valid schema."""
    class PlainExampleConfig(ConfigBase):
        plain_field: str = Field(default="visible")
        """普通字段"""

    schema = ConfigSchemaGenerator.generate_schema(PlainExampleConfig)
    plain_field = next(f for f in schema["fields"] if f["name"] == "plain_field")

    # Verify basic fields are generated
    assert "name" in plain_field
    assert plain_field["name"] == "plain_field"
    assert "type" in plain_field
    assert plain_field["type"] == "string"
    assert "label" in plain_field
    assert "required" in plain_field

    # Verify no x-widget from json_schema_extra (since field has none)
    # These fields should only be present if explicitly defined in json_schema_extra
    assert not plain_field.get("x-widget")


def test_all_top_level_sections_have_ui_metadata():
    """所有顶层配置节都必须声明 uiParent 或独立 Tab 的标签与图标。"""
    schema = ConfigSchemaGenerator.generate_schema(Config)

    for section_name, section_schema in schema["nested"].items():
        has_parent = bool(section_schema.get("uiParent"))
        has_host_meta = bool(section_schema.get("uiLabel"))
        assert has_parent or has_host_meta, f"{section_name} 缺少 UI 元数据"


def test_tab_advanced_visibility_comes_from_config_metadata():
    """配置页 Tab 是否默认收起应由配置类元信息决定。"""
    schema = ConfigSchemaGenerator.generate_schema(Config)

    assert schema["nested"]["bot"].get("uiAdvanced") is False
    assert schema["nested"]["experimental"].get("uiAdvanced") is True
    assert schema["nested"]["message_receive"].get("uiAdvanced") is True




def test_set_field_is_mapped_as_array():
    """set[str] 应映射为前端可识别的 array。"""
    schema = ConfigSchemaGenerator.generate_schema(MessageReceiveConfig)
    ban_words = next(field for field in schema["fields"] if field["name"] == "ban_words")

    assert ban_words["type"] == "array"
    assert ban_words["items"]["type"] == "string"


def test_advanced_fields_are_marked_in_webui_schema():
    """advanced=True 的字段应保留标记，供前端高级设置开关控制。"""

    class AdvancedExampleConfig(ConfigBase):
        normal_field: str = Field(default="visible")
        """普通字段"""

        advanced_field: str = Field(default="hidden", json_schema_extra={"advanced": True})
        """高级字段"""

    schema = ConfigSchemaGenerator.generate_schema(AdvancedExampleConfig)
    field_by_name = {field["name"]: field for field in schema["fields"]}

    assert "normal_field" in field_by_name
    assert "advanced_field" in field_by_name
    assert field_by_name["advanced_field"]["advanced"] is True


def test_compat_config_schema_route_returns_schema():
    app = FastAPI()
    app.include_router(compat_router)
    app.dependency_overrides[require_auth] = lambda: "test-token"

    response = TestClient(app).get("/api/config/schema")

    assert response.status_code == 200
    assert "nested" in response.json()["schema"]
