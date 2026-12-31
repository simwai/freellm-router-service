"""Service configuration from environment variables and optional YAML file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - yaml optional for env-only config
    yaml = None


@dataclass(slots=True)
class ServiceConfig:
    """All configuration for the freellm-router-service."""

    # Provider API keys
    nim_api_key: str | None = None
    openrouter_api_key: str | None = None

    # Model slugs
    nim_model: str | None = None
    nim_fallback_models: list[str] = None  # type: ignore[assignment]

    openrouter_model: str | None = None
    openrouter_fallback_models: list[str] = None  # type: ignore[assignment]

    # Router behavior
    auto_select: bool = True
    probe_ttl_hours: float = 24.0
    probe_total_cap_seconds: float = 300.0
    probe_parallel: int = 4
    probe_limit: int = 25
    probe_quality: bool = True

    # Health sidecar
    health_path: str = "model_health.json"
    registry_path: str | None = "openrouter_registry.json"

    # Server
    host: str = "0.0.0.0"
    port: int = 10110
    workers: int = 1

    # OpenRouter discovery
    openrouter_base: str = "https://openrouter.ai/api/v1"
    nim_base: str = "https://integrate.api.nvidia.com/v1"

    def __post_init__(self) -> None:
        if self.nim_fallback_models is None:
            object.__setattr__(self, "nim_fallback_models", [])
        if self.openrouter_fallback_models is None:
            object.__setattr__(self, "openrouter_fallback_models", [])

    @classmethod
    def from_env(cls) -> ServiceConfig:
        """Build config from environment variables."""

        def _env_list(name: str) -> list[str]:
            raw = os.environ.get(name, "")
            return [s.strip() for s in raw.split(",") if s.strip()] if raw else []

        return cls(
            nim_api_key=os.environ.get("NIM_API_KEY"),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
            nim_model=os.environ.get("NIM_MODEL"),
            nim_fallback_models=_env_list("NIM_FALLBACK_MODELS"),
            openrouter_model=os.environ.get("OPENROUTER_MODEL"),
            openrouter_fallback_models=_env_list("OPENROUTER_FALLBACK_MODELS"),
            auto_select=os.environ.get("ROUTER_AUTO_SELECT", "true").lower() == "true",
            probe_ttl_hours=float(os.environ.get("PROBE_TTL_HOURS", "24.0")),
            probe_total_cap_seconds=float(
                os.environ.get("PROBE_TOTAL_CAP_SECONDS", "300.0")
            ),
            probe_parallel=int(os.environ.get("PROBE_PARALLEL", "4")),
            probe_limit=int(os.environ.get("PROBE_LIMIT", "25")),
            probe_quality=os.environ.get("PROBE_QUALITY", "true").lower() == "true",
            health_path=os.environ.get("HEALTH_PATH", "model_health.json"),
            registry_path=os.environ.get("ROUTER_REGISTRY_PATH") or None,
            host=os.environ.get("SERVICE_HOST", "0.0.0.0"),
            port=int(os.environ.get("SERVICE_PORT", "10110")),
            workers=int(os.environ.get("SERVICE_WORKERS", "1")),
            openrouter_base=os.environ.get(
                "OPENROUTER_BASE", "https://openrouter.ai/api/v1"
            ),
            nim_base=os.environ.get("NIM_BASE", "https://integrate.api.nvidia.com/v1"),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ServiceConfig:
        """Build config from a YAML file, overlaid with environment variables."""
        p = Path(path)
        data: dict[str, Any] = {}
        if p.exists() and yaml is not None:
            with p.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}

        env = cls.from_env()
        # Environment always wins over file
        return cls(
            nim_api_key=data.get("nim_api_key", env.nim_api_key),
            openrouter_api_key=data.get("openrouter_api_key", env.openrouter_api_key),
            nim_model=data.get("nim_model", env.nim_model),
            nim_fallback_models=data.get("nim_fallback_models", env.nim_fallback_models),
            openrouter_model=data.get("openrouter_model", env.openrouter_model),
            openrouter_fallback_models=data.get(
                "openrouter_fallback_models", env.openrouter_fallback_models
            ),
            auto_select=data.get("auto_select", env.auto_select),
            probe_ttl_hours=float(data.get("probe_ttl_hours", env.probe_ttl_hours)),
            probe_total_cap_seconds=float(
                data.get("probe_total_cap_seconds", env.probe_total_cap_seconds)
            ),
            probe_parallel=int(data.get("probe_parallel", env.probe_parallel)),
            probe_limit=int(data.get("probe_limit", env.probe_limit)),
            probe_quality=data.get("probe_quality", env.probe_quality),
            health_path=data.get("health_path", env.health_path),
            registry_path=data.get("registry_path", env.registry_path),
            host=data.get("host", env.host),
            port=int(data.get("port", env.port)),
            workers=int(data.get("workers", env.workers)),
            openrouter_base=data.get("openrouter_base", env.openrouter_base),
            nim_base=data.get("nim_base", env.nim_base),
        )


__all__ = ["ServiceConfig"]
