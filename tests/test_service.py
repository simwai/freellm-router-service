"""freellm-router-service test suite.

Uses httpx.MockTransport to simulate provider responses -- no real API keys
needed, no network calls. Every test is deterministic and fast.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx
import pytest
from freellm_router import FreeLlmRouter, ModelHealth
from freellm_router.client import LLMUnavailable

from freellm_router_service.app import (
    app,
    build_router,
    _resolve_models,
    _chat_with_fallback,
    _chat_json_with_fallback,
)
from freellm_router_service.clients import (
    NIMClient,
    OpenRouterClient,
    ProbeResult,
    probe_provider,
    PROBE_MESSAGES,
)
from freellm_router_service.config import ServiceConfig
from freellm_router_service.model_registry import ModelRegistry, ModelEntry, probe_registry
from freellm_router_service.models import ModelEntry as ModelEntrySchema


# ---------------------------------------------------------------------------
# Mock transport: replays scripted HTTP responses per model slug
# ---------------------------------------------------------------------------

class _MockTransport(httpx.MockTransport):
    """Replays scripted JSON responses per model slug."""

    def __init__(self, scripts: dict[str, list]):
        super().__init__(self._handle)
        self.scripts: dict[str, list] = {k: list(v) for k, v in scripts.items()}
        self.calls: dict[str, list[str]] = {k: [] for k in self.scripts}

    def _handle(self, request: Any) -> httpx.Response:
        payload: dict[str, Any] = json.loads(request.content)
        model: str = payload["model"]
        self.calls.setdefault(model, []).append(
            payload.get("messages", [{}])[0].get("content", "")
        )
        queue = self.scripts.get(model, [])
        if not queue:
            return httpx.Response(404, json={"error": f"model {model} not found"})
        item: Any = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok_response(content: dict | str) -> httpx.Response:
    """Return a successful OpenAI-compatible chat response."""
    content_str = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content_str},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        },
    )


def _dead_response() -> httpx.Response:
    """Return a 404 (model not found / not entitled)."""
    return httpx.Response(404, json={"error": "model not found"})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def nim_script_ok() -> dict[str, list]:
    """NIM returns OK for its primary model."""
    return {
        "nvidia/nemotron-3.5-lightning-30b-a3b": [_ok_response({"ok": True})],
        "vendor/model:free": [_ok_response({"ok": True})],
    }


@pytest.fixture
def nim_script_dead() -> dict[str, list]:
    """NIM returns 404 for its model."""
    return {
        "nvidia/nemotron-3.5-lightning-30b-a3b": [_dead_response()],
    }


@pytest.fixture
def or_script_ok() -> dict[str, list]:
    """OpenRouter returns OK for its model."""
    return {
        "vendor/model:free": [_ok_response({"ok": True})],
    }


@pytest.fixture
def or_script_dead() -> dict[str, list]:
    """OpenRouter returns 404."""
    return {
        "vendor/model:free": [_dead_response()],
    }


@pytest.fixture
def nim_client(nim_script_ok: dict[str, list]) -> NIMClient:
    """NIM client with mocked transport returning OK."""
    return NIMClient(
        api_key="test-nim-key",
        transport=_MockTransport(nim_script_ok),
    )


@pytest.fixture
def nim_client_dead(nim_script_dead: dict[str, list]) -> NIMClient:
    """NIM client with mocked transport returning dead responses."""
    return NIMClient(
        api_key="test-nim-key",
        transport=_MockTransport(nim_script_dead),
    )


@pytest.fixture
def or_client(or_script_ok: dict[str, list]) -> OpenRouterClient:
    """OpenRouter client with mocked transport returning OK."""
    return OpenRouterClient(
        api_key="test-or-key",
        transport=_MockTransport(or_script_ok),
    )


@pytest.fixture
def or_client_dead(or_script_dead: dict[str, list]) -> OpenRouterClient:
    """OpenRouter client with mocked transport returning dead responses."""
    return OpenRouterClient(
        api_key="test-or-key",
        transport=_MockTransport(or_script_dead),
    )


# ---------------------------------------------------------------------------
# ModelRegistry tests
# ---------------------------------------------------------------------------


class TestModelRegistry:
    """Tests for ModelRegistry: registration, selection, scoring, auto-disable."""

    def test_seed_defaults_registers_models(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.seed_defaults()
        assert "nvidia/nemotron-3.5-lightning-30b-a3b" in registry.models
        assert "nvidia/nemotron-3.5-bolt-e4b" in registry.models
        assert registry.models["nvidia/nemotron-3.5-lightning-30b-a3b"].power_score == 0.85
        assert registry.models["nvidia/nemotron-3.5-bolt-e4b"].power_score == 0.75

    def test_best_model_returns_highest_score(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("slow-fast", "nim", power_score=0.9, enabled=True)
        registry.models["slow-fast"].latency_avg = 5.0  # score = 0.9/5 = 0.18
        registry.register("fast-ok", "nim", power_score=0.5, enabled=True)
        registry.models["fast-ok"].latency_avg = 0.5  # score = 0.5/0.5 = 1.0
        assert registry.best_model() == "fast-ok"

    def test_best_model_returns_none_when_empty(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        assert registry.best_model() is None

    def test_enabled_models_excludes_disabled(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("good", "nim", power_score=0.9, enabled=True)
        registry.register("bad", "nim", power_score=0.9, enabled=False)
        enabled = registry.enabled_models()
        assert len(enabled) == 1
        assert enabled[0].slug == "good"

    def test_record_probe_success_updates_power(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.5, enabled=True)
        registry.record_probe("m1", 0.5, True)
        entry = registry.models["m1"]
        assert entry.success_count == 1
        assert entry.probe_count == 1
        assert entry.latency_avg == 0.5
        assert entry.power_score == min(1.0, 0.5 + 0.02)  # 0.52

    def test_record_probe_failure_reduces_power(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.5, enabled=True)
        registry.record_probe("m1", 0.5, False)
        entry = registry.models["m1"]
        assert entry.success_count == 0
        assert entry.power_score == max(0.1, 0.5 - 0.05)  # 0.45

    def test_auto_disable_after_3_failures(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.5, enabled=True)
        for _ in range(3):
            registry.record_probe("m1", 1.0, False)
        assert registry.models["m1"].enabled is False
        assert registry.models["m1"].consecutive_failures == 3

    def test_success_after_failures_reenables(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.5, enabled=True)
        # Fail twice
        registry.record_probe("m1", 1.0, False)
        registry.record_probe("m1", 1.0, False)
        assert registry.models["m1"].enabled is True  # not yet 3 failures
        # Fail third time -> disable
        registry.record_probe("m1", 1.0, False)
        assert registry.models["m1"].enabled is False
        # Success -> re-enable
        registry.record_probe("m1", 1.0, True)
        assert registry.models["m1"].enabled is True
        assert registry.models["m1"].consecutive_failures == 0


# ---------------------------------------------------------------------------
# _resolve_models tests
# ---------------------------------------------------------------------------


class TestResolveModels:
    """Tests for _resolve_models: model="free" vs specific slug."""

    def test_resolve_models_returns_list_for_specific_slug(self) -> None:
        result = _resolve_models("nvidia/nemotron-3.5-lightning-30b-a3b")
        assert result == ["nvidia/nemotron-3.5-lightning-30b-a3b"]

    def test_resolve_models_free_returns_sorted_by_score(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("slow", "nim", power_score=0.9, enabled=True)
        registry.models["slow"].latency_avg = 5.0  # score = 0.9/5 = 0.18
        registry.register("fast", "nim", power_score=0.5, enabled=True)
        registry.models["fast"].latency_avg = 0.5  # score = 0.5/0.5 = 1.0
        import sys
        app_module = sys.modules['freellm_router_service.app']
        original = app_module._registry
        try:
            app_module._registry = registry
            result = _resolve_models("free")
            assert result == ["fast", "slow"]  # best first
        finally:
            app_module._registry = original

    def test_resolve_models_free_raises_when_empty(self) -> None:
        import sys
        app_module = sys.modules['freellm_router_service.app']
        original = app_module._registry
        app_module._registry = ModelRegistry.__new__(ModelRegistry)
        app_module._registry.models = {}
        app_module._registry.provider_failures = {}
        try:
            with pytest.raises(HTTPException) as exc:
                _resolve_models("free")
            assert exc.value.status_code == 503
        finally:
            app_module._registry = original


# ---------------------------------------------------------------------------
# _chat_with_fallback tests
# ---------------------------------------------------------------------------


class TestChatWithFallback:
    """Tests for _chat_with_fallback: tries models in order until one succeeds."""

    @pytest.mark.asyncio
    async def test_returns_first_success(self, nim_client: NIMClient, nim_client_dead: NIMClient) -> None:
        router = FreeLlmRouter(
            primary=nim_client,  # OK
            fallback=nim_client_dead,  # Dead
            fallback_model="vendor/model:free",
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "vendor/model:free"]
        body, _ = await _chat_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 1500
        )
        assert body is not None
        assert body["choices"][0]["message"]["content"] == '{"ok": true}'

    @pytest.mark.asyncio
    async def test_falls_back_to_second_model(self, nim_client_dead: NIMClient, nim_client: NIMClient) -> None:
        router = FreeLlmRouter(
            primary=nim_client_dead,  # Dead first
            fallback=nim_client,  # OK second
            fallback_model="vendor/model:free",
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "vendor/model:free"]
        body, _ = await _chat_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 1500
        )
        assert body is not None
        assert body["choices"][0]["message"]["content"] == '{"ok": true}'

    @pytest.mark.asyncio
    async def test_returns_none_when_all_fail(
        self, nim_client_dead: NIMClient, or_client_dead: OpenRouterClient
    ) -> None:
        router = FreeLlmRouter(
            primary=nim_client_dead,
            fallback=or_client_dead,
            fallback_model="vendor/model:free",
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "vendor/model:free"]
        body, _ = await _chat_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 1500
        )
        assert body is None

    @pytest.mark.asyncio
    async def test_single_model_list(self, nim_client: NIMClient) -> None:
        router = FreeLlmRouter(
            primary=nim_client,
            fallback=None,
            fallback_model=None,
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
        body, _ = await _chat_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 1500
        )
        assert body is not None
        assert body["choices"][0]["message"]["content"] == '{"ok": true}'


# ---------------------------------------------------------------------------
# _chat_json_with_fallback tests
# ---------------------------------------------------------------------------


class TestChatJsonWithFallback:
    """Tests for _chat_json_with_fallback: tries models in order until JSON parses."""

    @pytest.mark.asyncio
    async def test_returns_first_valid_json(self, nim_client: NIMClient) -> None:
        router = FreeLlmRouter(
            primary=nim_client,
            fallback=None,
            fallback_model=None,
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
        body = await _chat_json_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 12000
        )
        assert body == {"ok": True}

    @pytest.mark.asyncio
    async def test_falls_back_on_json_failure(
        self,
        nim_client_dead: NIMClient,
        or_client: OpenRouterClient,
    ) -> None:
        router = FreeLlmRouter(
            primary=nim_client_dead,
            fallback=or_client,
            fallback_model="vendor/model:free",
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "vendor/model:free"]
        body = await _chat_json_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 12000
        )
        assert body == {"ok": True}

    @pytest.mark.asyncio
    async def test_returns_none_when_all_json_fail(
        self, nim_client_dead: NIMClient, or_client_dead: OpenRouterClient
    ) -> None:
        router = FreeLlmRouter(
            primary=nim_client_dead,
            fallback=or_client_dead,
            fallback_model="vendor/model:free",
            health=ModelHealth(),
        )
        models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "vendor/model:free"]
        body = await _chat_json_with_fallback(
            router, models, [{"role": "user", "content": "hi"}], 0.2, 12000
        )
        assert body is None


# ---------------------------------------------------------------------------
# probe_provider tests
# ---------------------------------------------------------------------------


class TestProbeProvider:
    """Tests for probe_provider: healthy, failed, disabled."""

    @pytest.mark.asyncio
    async def test_healthy_probe(self, nim_client: NIMClient) -> None:
        from freellm_router_service.clients import probe_provider
        result = await probe_provider(nim_client, "nvidia/nemotron-3.5-lightning-30b-a3b")
        assert result.provider == "NIM"
        assert result.status == "healthy"
        assert result.latency is not None
        assert result.latency >= 0

    @pytest.mark.asyncio
    async def test_dead_probe(self, nim_client_dead: NIMClient) -> None:
        from freellm_router_service.clients import probe_provider
        result = await probe_provider(nim_client_dead, "nvidia/nemotron-3.5-lightning-30b-a3b")
        assert result.provider == "NIM"
        assert result.status == "failed"
        assert result.error_message is not None

    @pytest.mark.asyncio
    async def test_disabled_client(self) -> None:
        from freellm_router_service.clients import probe_provider
        client = NIMClient(api_key="dummy")
        client.api_key = None
        result = await probe_provider(client, "nvidia/nemotron-3.5-lightning-30b-a3b")
        assert result.provider == "NIM"
        assert result.status == "disabled"


# ---------------------------------------------------------------------------
# probe_registry tests
# ---------------------------------------------------------------------------


class TestProbeRegistry:
    """Tests for probe_registry: updates registry stats."""

    @pytest.mark.asyncio
    async def test_probe_registry_updates_stats(self) -> None:
        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.5, enabled=True)
        router = FreeLlmRouter(
            primary=NIMClient(
                api_key="test",
                transport=_MockTransport({"m1": [_ok_response({"ok": True})]}),
            ),
            fallback=None,
            fallback_model=None,
            health=ModelHealth(),
        )
        await probe_registry(registry, router)
        entry = registry.models["m1"]
        assert entry.probe_count == 1
        assert entry.success_count == 1
        assert entry.enabled is True


# ---------------------------------------------------------------------------
# Health endpoint test
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    @pytest.mark.asyncio
    async def test_health_returns_model_scores(self) -> None:
        import sys
        app_module = sys.modules['freellm_router_service.app']

        registry = ModelRegistry.__new__(ModelRegistry)
        registry.models = {}
        registry.provider_failures = {}
        registry.register("m1", "nim", power_score=0.8, enabled=True)
        registry.models["m1"].latency_avg = 0.5  # score = 1.6

        original_router = app_module._router
        original_registry = app_module._registry
        app_module._router = FreeLlmRouter(
            primary=NIMClient(api_key="test"),
            fallback=None,
            fallback_model=None,
            health=ModelHealth(),
        )
        app_module._registry = registry
        try:
            from freellm_router_service.app import health

            resp = await health()
            assert resp.service == "ok"
            assert resp.router_enabled is True
            assert resp.models is not None
            assert len(resp.models) == 1
            assert resp.models[0].slug == "m1"
            assert resp.models[0].power_score == 0.8
            assert resp.models[0].latency_avg == 0.5
            assert resp.models[0].score == 1.6
        finally:
            app_module._router = original_router
            app_module._registry = original_registry


# ---------------------------------------------------------------------------
# LLMUnavailable import check
# ---------------------------------------------------------------------------


    @pytest.mark.asyncio
    async def test_llm_unavailable_importable(self) -> None:
        from freellm_router.client import LLMUnavailable
        assert LLMUnavailable is not None


# ---------------------------------------------------------------------------
# ServiceConfig tests
# ---------------------------------------------------------------------------


class TestServiceConfig:
    """Tests for ServiceConfig environment variable parsing."""

    def test_from_env_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NIM_API_KEY", "test-key")
        monkeypatch.setenv("SERVICE_PORT", "9999")
        config = ServiceConfig.from_env()
        assert config.nim_api_key == "test-key"
        assert config.port == 9999
        assert config.host == "0.0.0.0"
        assert config.workers == 1

    def test_nim_fallback_models_parsing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NIM_API_KEY", "test-key")
        monkeypatch.setenv("NIM_FALLBACK_MODELS", "model-a,model-b,model-c")
        config = ServiceConfig.from_env()
        assert config.nim_fallback_models == ["model-a", "model-b", "model-c"]
