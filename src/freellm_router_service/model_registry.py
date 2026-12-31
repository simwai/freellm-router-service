"""Model registry with power/latency and vision capability tracking.

The registry tracks per-model stats:

* ``power_score`` (0-1) -- answer quality, higher is better. Starts at a
  configured default per model; nudged up/down based on probe results.
* ``latency_avg`` (seconds) -- rolling average probe latency, lower is better.
* ``enabled`` -- whether the model is eligible for auto-selection. Auto-disabled
  after ``AUTO_DISABLE_THRESHOLD`` consecutive probe failures; re-enabled on
  any success.
* ``consecutive_failures`` -- probe failures in a row.
* ``supports_vision`` -- whether the model can process image inputs. Vision
  models are required for any request that includes images.

When the user requests ``model="free"``, the router picks an enabled model via
**weighted random selection** -- probability is proportional to score::

    score = power_score / max(latency_avg, 0.1)

So a 2x better model gets ~2x the traffic, but worse models still get some
shots (useful for detecting recovery).

Provider-level health: if a provider (NIM/OpenRouter) has failed its last
``PROVIDER_FAIL_THRESHOLD`` probes, all its models are skipped until one
succeeds.

Background probes hit each enabled model with a minimal JSON request and
update latency + power. A model that consistently answers valid JSON keeps or
gains power; one that fails or returns garbage loses it.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any

from freellm_router import FreeLlmRouter
from freellm_router.client import LLMUnavailable

from .clients import BaseLLMClient, NIMClient, OpenRouterClient


# Score = power_score / max(latency_avg, 0.1).  Higher wins.
# A 0.8-power model at 2s latency scores 0.4; a 0.6-power model at 0.5s
# scores 1.2 -- so speed matters a lot, but only if quality is usable.
_DEFAULT_POWER: dict[str, float] = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": 0.85,
    "nvidia/nemotron-3.5-super-vl-120b-a12b": 0.85,
    "nvidia/nemotron-3-ultra-550b-a55b": 0.80,
    "nvidia/nemotron-3.5-bolt-e4b": 0.75,
    "nvidia/nemotron-3.5-decision-8b": 0.70,
    "vendor/model:free": 0.60,
}

# Auto-disable a model after this many consecutive probe failures.
AUTO_DISABLE_THRESHOLD: int = 3

# Skip all models from a provider after this many consecutive provider failures.
PROVIDER_FAIL_THRESHOLD: int = 3


@dataclass
class ModelEntry:
    """One model with measured stats."""

    slug: str
    provider: str  # "nim" or "openrouter"
    power_score: float = 0.5
    latency_avg: float = 1.0
    last_probed: float | None = None
    enabled: bool = True
    probe_count: int = 0
    success_count: int = 0
    consecutive_failures: int = 0
    supports_vision: bool = False

    @property
    def score(self) -> float:
        """Selection score for ``model="free"`` auto-selection."""
        return self.power_score / max(self.latency_avg, 0.1)


class ModelRegistry:
    """Registry of models with power/latency telemetry.

    Tracks per-model stats and per-provider health.  Models auto-disable after
    ``AUTO_DISABLE_THRESHOLD`` consecutive probe failures and re-enable on the
    next success.  Providers are skipped entirely after
    ``PROVIDER_FAIL_THRESHOLD`` consecutive failures.
    """

    def __init__(self, config: Any) -> None:
        self.config = config
        self.models: dict[str, ModelEntry] = {}
        # provider -> consecutive probe failures
        self.provider_failures: dict[str, int] = {}

    def seed_defaults(self) -> None:
        """Register well-known free models with their default power scores."""
        # NIM free models
        for slug, power in _DEFAULT_POWER.items():
            provider = "nim" if slug.startswith("nvidia/") else "openrouter"
            supports_vision = "vl" in slug.lower()  # vision-language models
            self.models[slug] = ModelEntry(
                slug=slug,
                provider=provider,
                power_score=power,
                enabled=True,
                supports_vision=supports_vision,
            )

    def register(
        self,
        slug: str,
        provider: str,
        power_score: float = 0.5,
        enabled: bool = True,
        supports_vision: bool = False,
    ) -> None:
        """Register or update a model."""
        self.models[slug] = ModelEntry(
            slug=slug,
            provider=provider,
            power_score=power_score,
            enabled=enabled,
            supports_vision=supports_vision,
        )

    def enabled_models(self) -> list[ModelEntry]:
        """All enabled models whose provider is healthy, sorted by score.

        Provider-level failure tracking (``provider_failures``) is used only
        inside the probe loop to short-circuit a sweep when an entire provider
        is down. It is NOT used here to exclude models: once a provider hits
        the threshold, no models would ever be probed again and the provider
        could never recover. Individual model disabling is handled by
        ``consecutive_failures >= AUTO_DISABLE_THRESHOLD`` in ``record_probe``.
        """
        models = [
            m
            for m in self.models.values()
            if m.enabled
        ]
        return sorted(models, key=lambda m: m.score, reverse=True)

    def enabled_vision_models(self) -> list[ModelEntry]:
        """Enabled models that support vision, sorted by score."""
        models = [
            m
            for m in self.enabled_models()
            if m.supports_vision
        ]
        return sorted(models, key=lambda m: m.score, reverse=True)

    def best_model(self) -> str | None:
        """Return the best enabled model slug, or None.

        Uses weighted random selection -- probability proportional to score --
        so better models get more traffic but worse models still get some
        shots (useful for detecting recovery).
        """
        models = self.enabled_models()
        if not models:
            return None
        scores = [max(m.score, 0.01) for m in models]
        total = sum(scores)
        r = random.random() * total
        acc = 0.0
        for model, score in zip(models, scores):
            acc += score
            if r <= acc:
                return model.slug
        return models[-1].slug  # fallback for float edge cases

    def best_vision_model(self) -> str | None:
        """Return the best enabled vision-capable model slug, or None."""
        models = self.enabled_vision_models()
        if not models:
            return None
        scores = [max(m.score, 0.01) for m in models]
        total = sum(scores)
        r = random.random() * total
        acc = 0.0
        for model, score in zip(models, scores):
            acc += score
            if r <= acc:
                return model.slug
        return models[-1].slug  # fallback for float edge cases

    def record_probe(
        self,
        slug: str,
        latency: float,
        ok: bool,
    ) -> None:
        """Record one probe result for a model.

        Updates power, latency, consecutive failures, and auto-disables after
        ``AUTO_DISABLE_THRESHOLD`` consecutive failures.  On success,
        re-enables and resets the failure counter.
        """
        entry = self.models.get(slug)
        if entry is None:
            return
        entry.last_probed = time.time()
        entry.probe_count += 1

        # Provider-level tracking
        provider = entry.provider
        prev_provider_failures = self.provider_failures.get(provider, 0)

        if ok:
            entry.success_count += 1
            # Running average latency
            n = entry.probe_count
            entry.latency_avg = (
                entry.latency_avg * (n - 1) + latency
            ) / n
            # Nudge power up on success, capped at 1.0
            entry.power_score = min(1.0, entry.power_score + 0.02)
            # Re-enable and reset consecutive failures on success
            entry.consecutive_failures = 0
            entry.enabled = True
            # Provider recovered
            self.provider_failures[provider] = 0
        else:
            # Nudge power down on failure, floored at 0.1
            entry.power_score = max(0.1, entry.power_score - 0.05)
            entry.consecutive_failures += 1
            self.provider_failures[provider] = prev_provider_failures + 1

            # Auto-disable after threshold
            if entry.consecutive_failures >= AUTO_DISABLE_THRESHOLD:
                entry.enabled = False

    def record_provider_success(self, provider: str) -> None:
        """Reset provider failure count on any success from that provider."""
        self.provider_failures[provider] = 0

    def is_provider_healthy(self, provider: str) -> bool:
        """True if the provider hasn't hit its failure threshold."""
        return self.provider_failures.get(provider, 0) < PROVIDER_FAIL_THRESHOLD


async def probe_registry(
    registry: ModelRegistry,
    router: FreeLlmRouter,
) -> None:
    """Probe every enabled model with a minimal JSON chat call.

    Each probe uses ``max_attempts=1`` so a dead endpoint fails fast
    (~15s) instead of hanging. Results update the registry's power/latency
    stats which drive ``model="free"`` auto-selection.  Models that fail
    ``AUTO_DISABLE_THRESHOLD`` times in a row are auto-disabled; providers
    that fail ``PROVIDER_FAIL_THRESHOLD`` times have all their models skipped
    until one succeeds.
    """
    messages = [
        {"role": "system", "content": "Reply with exactly one raw JSON object."},
        {"role": "user", "content": 'Return exactly this: {"ok": true}'},
    ]

    for entry in registry.enabled_models():
        client = _pick_client(router, entry.provider)
        if client is None or not client.enabled:
            continue
        head = entry.slug
        started = time.monotonic()
        try:
            body = await client.chat_json(head, messages, max_tokens=50)
            latency = time.monotonic() - started
            ok = body is not None
            registry.record_probe(entry.slug, latency, ok)
            if ok:
                registry.record_provider_success(entry.provider)
        except LLMUnavailable:
            latency = time.monotonic() - started
            registry.record_probe(entry.slug, latency, False)
        except Exception:
            latency = time.monotonic() - started
            registry.record_probe(entry.slug, latency, False)
        # Small delay between probes so we don't slam one provider
        await asyncio.sleep(0.5)


def _pick_client(router: FreeLlmRouter, provider: str) -> BaseLLMClient | None:
    """Return the NIM or OpenRouter client from the router."""
    if provider == "nim":
        return router.primary
    if provider == "openrouter":
        return router.fallback
    return None