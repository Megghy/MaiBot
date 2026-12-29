"""插件联网授权、结构化返回与统一服务错误传播。"""

from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import json

import httpx
import pytest

from src.plugin_runtime.capabilities import web
from src.plugin_runtime.host.authorization import AuthorizationManager
from src.plugin_runtime.host.capability_service import CapabilityService
from src.plugin_runtime.protocol.envelope import Envelope, MessageType
from src.web_search.config import WebRuntimeConfig
from src.web_search.service import WebSearchService


@pytest.fixture
def bridge(monkeypatch):
    config = WebRuntimeConfig(
        enabled=True,
        search="shared",
        fetch="shared",
        preview_chars=500,
        services={"shared": {"adapter": "tavily", "api_key": "test-secret"}},
    )
    state = {"handler": None, "calls": []}

    async def transport_handler(request: httpx.Request) -> httpx.Response:
        state["calls"].append(request)
        handler = state["handler"]
        if handler is None:
            return httpx.Response(500, json={"error": "unconfigured"})
        result = handler(request)
        if asyncio.iscoroutine(result):
            return await result
        return result

    monkeypatch.setattr(web, "get_config", lambda: config)
    monkeypatch.setattr(web, "get_service", lambda: WebSearchService(transport=httpx.MockTransport(transport_handler)))
    authorization = AuthorizationManager()
    authorization.register_plugin("test", ["web.search", "web.fetch"])
    capabilities = CapabilityService(authorization)
    capabilities.register_capability("web.search", web.call)
    capabilities.register_capability("web.fetch", web.call)
    return config, state, authorization, capabilities


def request(capability, args):
    return Envelope(
        request_id=1,
        message_type=MessageType.REQUEST,
        plugin_id="test",
        method="cap.call",
        payload={"capability": capability, "args": args},
    )


@pytest.mark.asyncio
async def test_authorized_search_returns_full_results(bridge):
    _, state, _, capabilities = bridge
    state["handler"] = lambda req: httpx.Response(
        200,
        json={
            "results": [
                {
                    "title": "Title",
                    "url": "https://example.com",
                    "content": "Snippet",
                    "published_date": "2026-10-26",
                }
            ]
        },
    )
    response = await capabilities.handle_capability_request(request("web.search", {"query": " query ", "max_results": 2}))
    assert response.error is None
    payload = response.payload["result"]["result"]
    assert payload["service"] == "shared"
    assert payload["retrieved_at"].endswith("+00:00")
    assert payload["query"] == "query"
    assert payload["content_kind"] == "search_results"
    assert payload["results"][0]["published_at"] == "2026-10-26"
    sent_body = json.loads(state["calls"][0].content)
    assert sent_body["query"] == "query"
    assert sent_body["max_results"] == 2


@pytest.mark.asyncio
async def test_authorized_fetch_returns_page_text(bridge):
    _, state, _, capabilities = bridge
    long_text = "正文" * 3000
    state["handler"] = lambda req: httpx.Response(
        200,
        json={"results": [{"url": "https://example.com", "title": "Title", "raw_content": long_text}]},
    )
    response = await capabilities.handle_capability_request(request("web.fetch", {"url": "https://example.com"}))
    assert response.error is None
    payload = response.payload["result"]["result"]
    assert payload["content_kind"] == "page_text"
    assert payload["content"] == long_text


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", ["web.search", "web.fetch"])
async def test_undeclared_capabilities_are_denied_before_network(bridge, capability):
    _, state, authorization, capabilities = bridge
    authorization.register_plugin("test", [])
    response = await capabilities.handle_capability_request(request(capability, {}))
    assert response.error["code"] == "E_CAPABILITY_DENIED"
    assert not state["calls"]


@pytest.mark.asyncio
async def test_disabled_service_is_not_used(bridge):
    config, state, _, capabilities = bridge
    config.enabled = False
    response = await capabilities.handle_capability_request(request("web.search", {"query": "query"}))
    assert "未启用" in response.error["message"]
    assert not state["calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capability,args",
    [
        ("web.search", {"query": " "}),
        ("web.search", {"query": "query", "max_results": True}),
        ("web.search", {"query": "query", "max_results": 21}),
        ("web.search", {"query": "query", "api_key": "override"}),
        ("web.fetch", {"url": "file:///local"}),
        ("web.fetch", {"url": "https://example.com", "service": "override"}),
    ],
)
async def test_invalid_arguments_fail_before_network(bridge, capability, args):
    _, state, _, capabilities = bridge
    response = await capabilities.handle_capability_request(request(capability, args))
    assert response.error["code"] == "E_CAPABILITY_FAILED"
    assert not state["calls"]


@pytest.mark.asyncio
async def test_timeout_cancels_upstream_call(bridge):
    config, state, _, capabilities = bridge
    config.services["shared"].timeout = 0.01
    cancelled = asyncio.Event()

    async def slow(req):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    state["handler"] = slow
    response = await capabilities.handle_capability_request(request("web.search", {"query": "query"}))
    assert "超过" in response.error["message"]
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_oversized_result_is_rejected_without_silent_truncation(bridge):
    _, state, _, capabilities = bridge
    state["handler"] = lambda req: httpx.Response(
        200,
        json={"results": [{"url": "https://example.com", "title": "Title", "raw_content": "x" * 500001}]},
    )
    response = await capabilities.handle_capability_request(request("web.fetch", {"url": "https://example.com"}))
    assert "传输限制" in response.error["message"]


def test_runtime_registers_both_web_capabilities():
    from src.plugin_runtime.capabilities.registry import register_capability_impls

    capabilities = CapabilityService(AuthorizationManager())
    register_capability_impls(MagicMock(), SimpleNamespace(capability_service=capabilities))
    assert {"web.search", "web.fetch"} <= set(capabilities.list_capabilities())
