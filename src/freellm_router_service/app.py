"""FastAPI application wiring FreeLlmRouter to HTTP endpoints.

Routes ``model="free"`` to the best available free model based on measured
power (answer quality) and latency, with background probes keeping the stats
fresh. Any other model slug is passed straight through.

When ``model="free"`` is requested with image content, only vision-capable
models are considered. Models are tried in score order until one succeeds.
Only if ALL models fail does the request return 503.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from freellm_router import FreeLlmRouter, ModelHealth
from freellm_router.client import LLMUnavailable

from .clients import NIMClient, OpenRouterClient, PROBE_MESSAGES, ProbeResult, probe_provider
from .config import ServiceConfig
from .models import (
    ChatJsonRequest,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MaintenanceResponse,
    ModelsResponse,
    ModelEntry,
    ProbeResponse,
)
from .openai_models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ModelObject,
    ModelsListResponse,
)
from .model_registry import ModelRegistry, probe_registry, _pick_client

_router: FreeLlmRouter | None = None
_registry: ModelRegistry | None = None
_probe_task: asyncio.Task | None = None
_probe_results: list[dict] | None = None


def build_router(config: ServiceConfig) -> FreeLlmRouter:
    """Construct a FreeLlmRouter from service configuration."""
    primary: NIMClient = NIMClient(
        api_key=config.nim_api_key,
        base_url=config.nim_base,
        fallback_models=config.nim_fallback_models,
    )
    fallback: OpenRouterClient | None = None
    fallback_model: str | None = None
    if config.openrouter_api_key and config.openrouter_model:
        fallback = OpenRouterClient(
            api_key=config.openrouter_api_key,
            base_url=config.openrouter_base,
            fallback_models=config.openrouter_fallback_models,
        )
        fallback_model = config.openrouter_model

    health: ModelHealth = ModelHealth()
    return FreeLlmRouter(
        primary=primary,
        fallback=fallback,
        fallback_model=fallback_model,
        health=health,
        health_path=config.health_path,
        registry_path=config.registry_path,
        auto_select=config.auto_select,
        probe_ttl_hours=config.probe_ttl_hours,
        probe_total_cap_seconds=config.probe_total_cap_seconds,
        probe_parallel=config.probe_parallel,
        probe_limit=config.probe_limit,
        probe_quality=config.probe_quality,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Application lifespan: initialize router + registry on startup."""
    global _router, _registry, _probe_task, _probe_results
    config: ServiceConfig = ServiceConfig.from_env()
    _router = build_router(config)
    _registry = ModelRegistry(config)
    _registry.seed_defaults()
    # Start background probe loop
    _probe_task = asyncio.create_task(_probe_loop())
    # Run initial probe so /health has data immediately
    _probe_results = await _run_probes()
    try:
        yield
    finally:
        if _probe_task is not None:
            _probe_task.cancel()
        if _router is not None:
            await _router.close()


async def _probe_loop() -> None:
    """Background probe loop: refresh model stats every hour."""
    while True:
        await asyncio.sleep(3600)
        if _registry is not None and _router is not None:
            try:
                await probe_registry(_registry, _router)
            except Exception:
                # probe failure is endpoint weather, never crash the loop
                pass


async def _run_probes() -> list[dict]:
    """Probe all configured provider legs and record results in health sidecar."""
    router = _get_router()
    results: list[dict] = []
    if _registry is not None:
        for entry in _registry.enabled_models():
            client = _pick_client(router, entry.provider)
            if client is None or not client.enabled:
                continue
            started = time.monotonic()
            try:
                body = await client.chat_json(
                    entry.slug, PROBE_MESSAGES, max_tokens=50
                )
                latency = time.monotonic() - started
                ok = body is not None
                _registry.record_probe(entry.slug, latency, ok)
                if ok:
                    _registry.record_provider_success(entry.provider)
                results.append({
                    "provider": entry.provider,
                    "slug": entry.slug,
                    "status": "healthy" if ok else "degraded",
                    "latency": latency,
                    "error_message": None if ok else "empty response",
                })
            except LLMUnavailable as e:
                latency = time.monotonic() - started
                _registry.record_probe(entry.slug, latency, False)
                results.append({
                    "provider": entry.provider,
                    "slug": entry.slug,
                    "status": "failed",
                    "latency": latency,
                    "error_message": str(e)[:200],
                })
            except Exception:
                latency = time.monotonic() - started
                _registry.record_probe(entry.slug, latency, False)
                results.append({
                    "provider": entry.provider,
                    "slug": entry.slug,
                    "status": "failed",
                    "latency": latency,
                    "error_message": "probe error",
                })
    return results


def _resolve_models(model: str, has_images: bool = False) -> list[str]:
    """Resolve ``model`` to an ordered list of candidate slugs.

    ``"free"`` returns all enabled models sorted by score (best first).
    Any other slug is passed through as a single-item list.

    If ``has_images`` is true, only vision-capable models are returned.
    """
    if model != "free":
        return [model]
    if _registry is None:
        raise HTTPException(status_code=503, detail="model registry not initialized")
    models = _registry.enabled_models()
    if has_images:
        models = [m for m in models if m.supports_vision]
    if not models:
        raise HTTPException(status_code=503, detail="no free models available")
    return [m.slug for m in models]


def _get_router() -> FreeLlmRouter:
    if _router is None:
        raise HTTPException(status_code=503, detail="router not initialized")
    return _router


app: FastAPI = FastAPI(
    title="freellm-router-service",
    version="0.1.0",
    description="HTTP microservice for provider-agnostic LLM fallback routing.",
    lifespan=lifespan,
)

# Some clients (e.g. OpenCode desktop) send a massive system prompt with every
# request (full persona routing instructions + tool definitions). NIM can't
# handle that -- it returns unparsable JSON or times out, exhausting all models.
# Truncate system message content so the request fits within NIM's context.
MAX_SYSTEM_PROMPT_CHARS = 8192


def _truncate_system_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Truncate oversized system message content to fit provider context windows.

    Handles both plain-string content and OpenAI multimodal content (a list of
    ContentItem dicts with optional ``text`` fields).  Only text content is
    truncated; image_url items are left untouched.
    """
    result: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") != "system":
            result.append(m)
            continue
        content = m.get("content")
        new_content = _truncate_content(content)
        if new_content is not content:
            m = dict(m)
            m["content"] = new_content
        result.append(m)
    return result


def _truncate_content(content: Any) -> Any:
    """Truncate a single content value (string or list of ContentItem dicts/models).

    Handles plain strings, lists of dicts, and lists of Pydantic model objects.
    Only text content is truncated; image_url items are left untouched.
    """
    if isinstance(content, str):
        if len(content) > MAX_SYSTEM_PROMPT_CHARS:
            return (
                content[:MAX_SYSTEM_PROMPT_CHARS]
                + f"\n... [truncated {len(content) - MAX_SYSTEM_PROMPT_CHARS} chars] ..."
            )
        return content
    if isinstance(content, list):
        truncated_any = False
        new_items: list[Any] = []
        for item in content:
            # Accept both plain dicts and Pydantic model objects (ContentItem).
            text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type == "text" and isinstance(text, str) and len(text) > MAX_SYSTEM_PROMPT_CHARS:
                if isinstance(item, dict):
                    item = dict(item)
                    item["text"] = (
                        text[:MAX_SYSTEM_PROMPT_CHARS]
                        + f"\n... [truncated {len(text) - MAX_SYSTEM_PROMPT_CHARS} chars] ..."
                    )
                else:
                    item.text = (
                        text[:MAX_SYSTEM_PROMPT_CHARS]
                        + f"\n... [truncated {len(text) - MAX_SYSTEM_PROMPT_CHARS} chars] ..."
                    )
                truncated_any = True
            new_items.append(item)
        if truncated_any:
            return new_items
    return content


async def _chat_json_with_fallback(
    router: FreeLlmRouter,
    models: list[str],
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any] | None:
    """Try each model in order until one succeeds. Returns body or None."""
    messages = _truncate_system_messages(messages)
    last_error: str | None = None
    for slug in models:
        try:
            body = await router.chat_json(
                model=slug,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if body is not None:
                return body
        except LLMUnavailable as e:
            last_error = str(e)[:200]
            continue
    return None


async def _chat_with_fallback(
    router: FreeLlmRouter,
    models: list[str],
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Try each model in order until one succeeds. Returns (body, slug) or (None, None)."""
    messages = _truncate_system_messages(messages)
    last_error: str | None = None
    for slug in models:
        try:
            body = await router.chat(
                model=slug,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            if body is not None:
                return body, slug
        except Exception as e:
            last_error = str(e)[:200]
            continue
    return None, None


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Route a chat completion. Returns the provider body, or null on exhaustion."""
    router: FreeLlmRouter = _get_router()
    models = _resolve_models(payload.model)
    try:
        body, _ = await _chat_with_fallback(
            router,
            models,
            payload.messages,
            payload.temperature,
            payload.max_tokens,
            payload.response_format,
        )
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(e)) from None
    if body is None:
        raise HTTPException(status_code=503, detail="all providers exhausted")
    return ChatResponse(body=body)


@app.post("/chat_json", response_model=ChatResponse)
async def chat_json(payload: ChatJsonRequest) -> ChatResponse:
    """Route and parse JSON. Returns the parsed object, or 503 on exhaustion."""
    router: FreeLlmRouter = _get_router()
    models = _resolve_models(payload.model)
    try:
        body: dict[str, Any] | None = await _chat_json_with_fallback(
            router,
            models,
            payload.messages,
            payload.temperature,
            payload.max_tokens,
        )
    except LLMUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(e)) from None
    if body is None:
        raise HTTPException(status_code=503, detail="all providers exhausted")
    return ChatResponse(body=body)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Service + provider health status, including probe results if available."""
    router: FreeLlmRouter = _get_router()
    primary: Any = router.primary
    fallback: Any = router.fallback
    model_entries: list[ModelEntry] | None = None
    if _registry is not None:
        model_entries = [
            ModelEntry(
                slug=e.slug,
                provider=e.provider,
                power_score=e.power_score,
                latency_avg=e.latency_avg,
                score=e.score,
                enabled=e.enabled,
                probe_count=e.probe_count,
                success_count=e.success_count,
                consecutive_failures=e.consecutive_failures,
                last_probed=e.last_probed,
                supports_vision=e.supports_vision,
            )
            for e in _registry.models.values()
        ]
    return HealthResponse(
        service="ok",
        router_enabled=router.enabled,
        primary={
            "label": primary.provider_label,
            "enabled": primary.enabled,
        },
        fallback=(
            {
                "label": fallback.provider_label,
                "enabled": bool(fallback and fallback.enabled),
            }
            if fallback is not None
            else None
        ),
        fallback_model=router.fallback_model,
        probes=_probe_results,
        models=model_entries,
    )


@app.get("/models", response_model=ModelsResponse)
async def models() -> ModelsResponse:
    """List configured model slugs."""
    router: FreeLlmRouter = _get_router()
    fallback: Any = router.fallback
    return ModelsResponse(
        fallback_model=router.fallback_model,
        fallback_enabled=bool(fallback and fallback.enabled),
    )


@app.post("/maintenance", response_model=MaintenanceResponse)
async def maintenance() -> MaintenanceResponse:
    """Trigger a registry refresh + probe sweep (bounded, runs once per process)."""
    router: FreeLlmRouter = _get_router()
    router._ensure_maintenance_task()
    if router._maintenance_task is not None:
        await router._maintenance_task
    return MaintenanceResponse(status="maintenance complete")


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def openai_chat_completions(payload: ChatCompletionRequest) -> ChatCompletionResponse:
    """OpenAI-compatible chat completions endpoint.

    Routes through FreeLlmRouter using the requested model slug.
    ``model="free"`` auto-selects the best available free model and tries
    models in score order until one succeeds.
    """
    router: FreeLlmRouter = _get_router()
    models = _resolve_models(payload.model)
    messages: list[dict[str, str]] = [
        {"role": m.role, "content": m.content} for m in payload.messages
    ]
    try:
        body: dict[str, Any] | None = None
        used_slug: str | None = None
        body, used_slug = await _chat_with_fallback(
            router,
            models,
            messages,
            payload.temperature or 0.2,
            payload.max_tokens or 12000,
        )
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(e)) from None

    if body is None:
        raise HTTPException(
            status_code=503,
            detail="all providers exhausted",
        )

    # NIM/OpenRouter return OpenAI-compatible bodies; extract assistant content
    choices = body.get("choices", []) if isinstance(body, dict) else []
    content = ""
    if choices:
        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = str(msg.get("content", ""))

    return ChatCompletionResponse(
        model=used_slug or models[0],
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage={
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    )


@app.get("/v1/models", response_model=ModelsListResponse)
async def openai_models() -> ModelsListResponse:
    """OpenAI-compatible models list endpoint.

    Returns all registered models (including ``free`` which auto-selects).
    """
    router: FreeLlmRouter = _get_router()
    fallback: Any = router.fallback
    registry_models = list(_registry.models.keys()) if _registry else []
    models: list[ModelObject] = [
        ModelObject(id="free", owned_by="freellm-router-service"),
        ModelObject(id=router.primary.provider_label.lower(), owned_by="freellm-router-service"),
    ]
    if fallback is not None and fallback.enabled:
        models.append(
            ModelObject(id=fallback.provider_label.lower(), owned_by="freellm-router-service")
        )
    if router.fallback_model:
        models.append(ModelObject(id=router.fallback_model, owned_by="freellm-router-service"))
    for slug in registry_models:
        models.append(ModelObject(id=slug, owned_by="freellm-router-service"))
    return ModelsListResponse(data=models)


__all__ = ["app", "build_router"]