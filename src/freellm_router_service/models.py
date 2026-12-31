"""Pydantic v2 models for API request/response boundaries."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ChatRequest(BaseModel):
    """Incoming chat completion request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.2
    max_tokens: int = 1500
    response_format: dict[str, Any] | None = None


class ChatJsonRequest(BaseModel):
    """Incoming JSON chat completion request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.2
    max_tokens: int = 12000


class ChatResponse(BaseModel):
    """Outgoing chat completion response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    body: dict[str, Any] | None


class ProviderHealth(BaseModel):
    """Health status for a single provider."""

    model_config = ConfigDict(str_strip_whitespace=True)

    label: str
    enabled: bool


class ProbeResult(BaseModel):
    """Result of probing one provider leg."""

    model_config = ConfigDict(str_strip_whitespace=True)

    provider: str
    status: str  # "healthy" | "degraded" | "failed" | "disabled"
    latency: float | None = None
    error_message: str | None = None


class HealthResponse(BaseModel):
    """Service health response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    service: str
    router_enabled: bool
    primary: ProviderHealth
    fallback: ProviderHealth | None
    fallback_model: str | None
    probes: list[ProbeResult] | None = None
    models: list[ModelEntry] | None = None


class ProbeResponse(BaseModel):
    """Probe response: per-provider health results."""

    model_config = ConfigDict(str_strip_whitespace=True)

    probes: list[ProbeResult]


class ModelsResponse(BaseModel):
    """Configured model slugs response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    fallback_model: str | None
    fallback_enabled: bool


class ModelEntry(BaseModel):
    """One model with measured power/latency stats."""

    model_config = ConfigDict(str_strip_whitespace=True)

    slug: str
    provider: str
    power_score: float
    latency_avg: float
    score: float
    enabled: bool
    probe_count: int
    success_count: int
    consecutive_failures: int
    last_probed: float | None = None


class MaintenanceResponse(BaseModel):
    """Maintenance trigger response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: str


__all__ = [
    "ChatRequest",
    "ChatJsonRequest",
    "ChatResponse",
    "ProviderHealth",
    "ProbeResult",
    "ProbeResponse",
    "HealthResponse",
    "ModelsResponse",
    "ModelEntry",
    "MaintenanceResponse",
]
