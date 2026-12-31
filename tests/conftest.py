"""Shared fixtures for microservice tests."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from freellm_router_service.app import app
from freellm_router_service.clients import NIMClient, OpenRouterClient
from freellm_router_service.config import ServiceConfig


class _ScriptedTransport(httpx.MockTransport):
    """Replays scripted responses per (model, attempt)."""

    def __init__(self, script: dict[str, list]) -> None:
        super().__init__(self._handle)
        self.script: dict[str, list] = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []

    def _handle(self, request: Any) -> httpx.Response:
        import json

        payload: dict[str, Any] = json.loads(request.content)
        model: str = payload["model"]
        self.calls.append(model)
        queue: list = self.script.get(model, [])
        if not queue:
            return httpx.Response(500, json={"error": "unscripted"})
        item: Any = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": __import__("json").dumps(body)}}]},
    )


def _dead(model: str, n: int = 10) -> list:
    return [httpx.Response(503, text="overloaded")] * n


@pytest.fixture
def config() -> ServiceConfig:
    return ServiceConfig(
        nim_api_key="nim-key",
        openrouter_api_key="or-key",
        nim_model="nvidia/test-fast",
        openrouter_model="vendor/model:free",
    )


@pytest.fixture
def service_app() -> Any:
    return app


def _router_with_transport(
    nim_script: dict[str, list],
    or_script: dict[str, list] | None = None,
    config: ServiceConfig | None = None,
) -> tuple[Any, _ScriptedTransport, _ScriptedTransport | None]:
    nim_t: _ScriptedTransport = _ScriptedTransport(nim_script)
    or_t: _ScriptedTransport | None = (
        _ScriptedTransport(or_script) if or_script is not None else None
    )
    primary: NIMClient = NIMClient(
        api_key="nim-key",
        transport=nim_t,
        fallback_models=[],
    )
    fallback: OpenRouterClient | None = (
        OpenRouterClient(api_key="or-key", transport=or_t, fallback_models=[])
        if or_t is not None
        else None
    )
    from freellm_router import FreeLlmRouter, ModelHealth

    router: FreeLlmRouter = FreeLlmRouter(
        primary,
        fallback,
        fallback_model="vendor/model:free" if fallback else None,
        health=ModelHealth(),
    )
    return router, nim_t, or_t
