"""Provider clients implementing freellm_router.client.LLMClient.

Each client wraps one LLM provider (NIM, OpenRouter) with retry, fallback-chain,
and JSON-repair logic. FreeLlmRouter handles cross-provider fallback; each
client handles its own model-chain retries.

Zero dependency on the trading-hypothesis-agent package -- these are standalone
httpx-based implementations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from typing import Any

import httpx
from freellm_router.client import LLMClient, LLMUnavailable
from result import Err, Ok, Result

logger = logging.getLogger(__name__)

# Transient status codes worth retrying.
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

DEFAULT_MAX_ATTEMPTS: int = 5
DEFAULT_RETRY_BUDGET_SECONDS: float = 15.0
DEFAULT_CONNECT_TIMEOUT: float = 5.0
DEFAULT_READ_TIMEOUT: float = 10.0
DEFAULT_COOLDOWN_SECONDS: float = 300.0
DEFAULT_TOTAL_TIMEOUT_SECONDS: float = 30.0
DEFAULT_JSON_REPAIR_ROUNDS: int = 2

JSON_ONLY_CONTRACT: str = (
    "OUTPUT CONTRACT (absolute): reply with exactly one raw JSON object and "
    "nothing else. No markdown fences, no ```json blocks, no prose, no "
    "preamble, no trailing commentary, no keys outside the requested schema. "
    "If a value cannot be determined, emit the JSON object anyway with your "
    "best value for it. A reply that is not a single JSON object is discarded "
    "and triggers a repair round."
)

JSON_REPAIR_USER: str = (
    "Round {round_no}. Your previous reply failed to parse as JSON "
    "(error: {error}).\n"
    "Previous reply (truncated):\n{raw}\n\n"
    "Return ONLY the corrected JSON object: raw JSON, no markdown fences, "
    "no code blocks, no explanation, no apology, no text before or after. "
    "Preserve the original data and intent; fix only the syntax and "
    "structure so the reply parses as JSON."
)


class _AttemptError(Exception):
    """One failed attempt against one model, classified."""

    def __init__(
        self,
        model: str,
        detail: str,
        retryable: bool = True,
        status: int | None = None,
        retry_after: float | None = None,
    ):
        self.model = model
        self.detail = detail
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        super().__init__(f"{model}: {detail}")


def _dotenv_key(name: str = "NIM_API_KEY") -> str | None:
    """Resolve an API key from environment variables."""
    return os.environ.get(name)


async def _sleep(seconds: float) -> None:
    """Async sleep, injectable for testing."""
    await asyncio.sleep(seconds)


class BaseLLMClient(LLMClient):
    """Base httpx-based LLM client with retry, fallback chain, and JSON repair.

    Implements the freellm_router.client.LLMClient protocol. Each provider
    (NIM, OpenRouter) subclasses this and sets provider_label, base_url, and
    default_api_key_env.
    """

    provider_label: str = "LLM"
    base_url: str = ""
    default_api_key_env: str = ""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "",
        fallback_models: list[str] | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_budget_seconds: float = DEFAULT_RETRY_BUDGET_SECONDS,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        json_repair_rounds: int = DEFAULT_JSON_REPAIR_ROUNDS,
        transport: httpx.AsyncBaseTransport | None = None,
        sleeper: Any = _sleep,
        total_timeout_seconds: float = DEFAULT_TOTAL_TIMEOUT_SECONDS,
        reasoning_effort: str | None = None,
        pinned_models: list[str] | None = None,
        pool_select: bool = False,
        quality_ladder: bool = True,
        require_compliance: bool = True,
        require_quality: bool = False,
        latency_budget_seconds: float = 60.0,
        candidates: int = 3,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get(self.default_api_key_env)
            or _dotenv_key(self.default_api_key_env)
        )
        self.base_url = (base_url or self.base_url).rstrip("/")
        self.fallback_models: list[str] = [m for m in (fallback_models or []) if m]
        self.max_attempts: int = max(1, int(max_attempts))
        self.retry_budget_seconds: float = retry_budget_seconds
        self.connect_timeout: float = float(connect_timeout)
        self.read_timeout: float = float(read_timeout)
        self.cooldown_seconds: float = float(cooldown_seconds)
        self.json_repair_rounds: int = max(0, int(json_repair_rounds))
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleeper: Any = sleeper
        self.total_timeout_seconds: float = float(total_timeout_seconds)
        self._client: httpx.AsyncClient | None = None
        self._degraded: dict[str, float] = {}
        self.reasoning_effort: str | None = reasoning_effort
        self.pinned_models: list[str] = [m for m in (pinned_models or []) if m]
        self.pool_select: bool = bool(pool_select)
        self.quality_ladder: bool = bool(quality_ladder)
        self.require_compliance: bool = bool(require_compliance)
        self.require_quality: bool = bool(require_quality)
        self.latency_budget_seconds: float = float(latency_budget_seconds)
        self.candidates: int = max(0, int(candidates))
        self._registry_ids_cache: set[str] | None = None

    @property
    def enabled(self) -> bool:
        """True when this leg has an API key configured."""
        return bool(self.api_key)

    def is_degraded(self, model: str) -> bool:
        """True when the model is in cooldown after measured failure."""
        deadline = self._degraded.get(model)
        return deadline is not None and deadline > time.monotonic()

    def _degrade(self, model: str) -> None:
        """Mark a model as degraded for cooldown_seconds."""
        self._degraded[model] = time.monotonic() + self.cooldown_seconds

    def model_chain(self, model: str) -> list[str]:
        """The request's model followed by configured fallbacks (minus degraded)."""
        chain: list[str] = []
        for candidate in [model] + self.fallback_models:
            if candidate and candidate not in chain and not self.is_degraded(candidate):
                chain.append(candidate)
        return chain

    def head_model(self, model: str) -> str:
        """The slug this leg should be dialed on first."""
        if self.pinned_models:
            return self.pinned_models[0]
        return model

    def _extra_headers(self) -> dict[str, str]:
        """Headers merged into every request beside Authorization."""
        return {}

    def _backoff_seconds(self, attempt: int, retry_after: float | None) -> float:
        """Full-jitter exponential backoff, capped at 8s or retry-after."""
        if retry_after:
            return min(retry_after, 30.0)
        cap = min(2.0**attempt, 8.0)
        return random.uniform(0.0, cap)

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        """Parse Retry-After header value in seconds."""
        raw = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily create and cache the shared httpx client."""
        if self._client is None:
            headers = self._extra_headers()
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            timeout = httpx.Timeout(
                self.read_timeout,
                connect=self.connect_timeout,
                write=self.connect_timeout,
                pool=self.connect_timeout,
            )
            kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "headers": headers,
                "timeout": timeout,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    @staticmethod
    def _message_text(body: Any) -> str | None:
        """Extract assistant message text from a provider response body."""
        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return None
        content = message.get("content")
        if content is None:
            content = message.get("reasoning_content")
        if not isinstance(content, str) or not content.strip():
            return None
        return content

    @staticmethod
    def _parse_message(body: Any) -> dict[str, Any] | None:
        """Parse assistant message content as JSON, with light healing."""
        content = BaseLLMClient._message_text(body)
        if content is None:
            return None
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(content[start : end + 1])
            except json.JSONDecodeError:
                pass
        return None

    async def _repair_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        body: Any,
        max_tokens: int,
        deadline: float,
    ) -> Result[dict[str, Any], str]:
        """Bounded JSON-repair exchange (chat_json only).

        Returns Ok(parsed) on success, Err(reason) on failure.
        """
        raw = self._message_text(body)
        if raw is None:
            return Err("empty assistant message")
        convo: list[dict[str, str]] = list(messages)
        error: str = "not valid JSON"
        for round_no in range(1, self.json_repair_rounds + 1):
            if time.monotonic() >= deadline:
                return Err("retry budget exhausted mid-repair")
            convo = convo + [
                {"role": "assistant", "content": raw[:4000]},
                {
                    "role": "user",
                    "content": JSON_REPAIR_USER.format(
                        round_no=round_no, error=error, raw=raw[:4000]
                    ),
                },
            ]
            try:
                rbody = await self._post_json(model, convo, 0.0, max_tokens)
            except _AttemptError as e:
                return Err(f"repair call failed ({e.detail})")
            parsed = self._parse_message(rbody)
            if parsed is not None:
                return Ok(parsed)
            raw = self._message_text(rbody) or raw
            error = "still not valid JSON"
        return Err(f"{self.json_repair_rounds} repair round(s) exhausted")

    async def _post_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """POST a chat completion, returning the raw body dict."""
        client = await self._get_client()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            resp = await client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as e:
            raise _AttemptError(model, f"timeout: {type(e).__name__}") from e
        except httpx.TransportError as e:
            raise _AttemptError(model, f"transport: {type(e).__name__}") from e
        if resp.status_code != 200:
            retryable = resp.status_code in RETRYABLE_STATUS_CODES
            raise _AttemptError(
                model,
                f"HTTP {resp.status_code}: {resp.text[:120]}",
                retryable=retryable,
                status=resp.status_code,
                retry_after=self._retry_after(resp),
            )
        try:
            return resp.json()
        except json.JSONDecodeError as e:
            raise _AttemptError(model, f"unparsable JSON body: {e}") from e

    async def _run_chain(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        parse: bool,
    ) -> dict[str, Any] | None:
        """Retry/fallback loop shared by chat and chat_json.

        Returns the raw (or parsed) body on success. On chain exhaustion
        raises LLMUnavailable carrying the per-attempt log.
        """
        slept_seconds: float = 0.0
        attempts: list[str] = []
        outcomes: list[tuple[str, str, float]] = []
        chain: list[str] = self.model_chain(model)
        if not chain:
            chain = [model]
        deadline: float = time.monotonic() + self.retry_budget_seconds
        for chain_model in chain:
            for attempt in range(self.max_attempts):
                last: bool = attempt + 1 >= self.max_attempts

                def _exhausted(
                    retry_after: float | None = None,
                    _model: str = chain_model,
                    _attempt: int = attempt,
                    _last: bool = last,
                    _slept: float = slept_seconds,
                ) -> bool:
                    # Stop retrying when the wall-clock deadline passes -- a
                    # dead endpoint should not burn the whole call before the
                    # fallback gets a turn. The deadline also bounds JSON-repair
                    # rounds, so a wedged generation can't hold a slot forever.
                    if _last or time.monotonic() >= deadline:
                        return True
                    wait: float = self._backoff_seconds(_attempt, retry_after)
                    if _slept + wait > self.retry_budget_seconds:
                        attempts.append(f"{_model}: retry budget exhausted")
                        return True
                    return False

                started: float = time.monotonic()
                try:
                    body: dict[str, Any] = await asyncio.wait_for(
                        self._post_json(chain_model, messages, temperature, max_tokens),
                        timeout=self.total_timeout_seconds,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    latency = time.monotonic() - started
                    outcomes.append((chain_model, "timeout", latency))
                    attempts.append(
                        f"{chain_model}: timeout: exceeded "
                        f"{self.total_timeout_seconds:.0f}s total deadline"
                    )
                    if _exhausted():
                        break
                    wait = self._backoff_seconds(attempt, None)
                    await self._sleeper(wait)
                    slept_seconds += wait
                    continue
                except _AttemptError as e:
                    latency = time.monotonic() - started
                    if not e.retryable:
                        cls: str = "permanent"
                    elif e.detail.startswith("timeout"):
                        cls = "timeout"
                    elif e.detail.startswith("unparsable"):
                        cls = "unparsable"
                    else:
                        cls = "transient"
                    outcomes.append((chain_model, cls, latency))
                    attempts.append(str(e))
                    if not e.retryable or _exhausted(e.retry_after):
                        break
                    wait = self._backoff_seconds(attempt, e.retry_after)
                    await self._sleeper(wait)
                    slept_seconds += wait
                    continue
                latency = time.monotonic() - started
                if not parse:
                    return body
                parsed = self._parse_message(body)
                if parsed is None:
                    attempts.append(f"{chain_model}: unparsable JSON body")
                    repair_result: Result[dict[str, Any], str] = await self._repair_json(
                        chain_model, messages, body, max_tokens, deadline
                    )
                    match repair_result:
                        case Ok(value):
                            return value
                        case Err(detail):
                            attempts.append(f"{chain_model}: JSON repair failed ({detail})")
                            if _exhausted():
                                break
                            await self._sleeper(self._backoff_seconds(attempt, None))
                            continue
                return parsed
            self._degrade(chain_model)
        tail: str = "; ".join(attempts[-6:])
        raise LLMUnavailable(
            f"{self.provider_label} exhausted after {len(attempts)} attempts across "
            f"{len(chain)} model(s) [{', '.join(chain)}]: {tail}",
            outcomes=outcomes,
        )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """POST /chat/completions with retries and fallbacks.

        Returns the raw body, or None when the client is disabled or the
        chain is exhausted.
        """
        if not self.enabled:
            return None
        try:
            return await self._run_chain(model, messages, temperature, max_tokens, parse=False)
        except LLMUnavailable:
            return None

    async def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 12000,
    ) -> dict[str, Any] | None:
        """Chat and parse the assistant message as JSON.

        Retries transient failures, walks the fallback chain, degrades dead
        models, and raises LLMUnavailable once the chain is exhausted.
        Returns None only when the client is disabled.
        """
        if not self.enabled:
            return None
        return await self._run_chain(model, messages, temperature, max_tokens, parse=True)

    async def close(self) -> None:
        """Close the shared httpx client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class NIMClient(BaseLLMClient):
    """NVIDIA NIM (OpenAI-compatible) client."""

    provider_label = "NIM"
    base_url = "https://integrate.api.nvidia.com/v1"
    default_api_key_env = "NVIDIA_NIM_API_KEY"


class OpenRouterClient(BaseLLMClient):
    """OpenRouter fallback client (OpenAI-compatible)."""

    provider_label = "OpenRouter"
    base_url = "https://openrouter.ai/api/v1"
    default_api_key_env = "OPENROUTER_API_KEY"

    def _extra_headers(self) -> dict[str, str]:
        """OpenRouter asks apps to self-identify via X-Title."""
        return {"X-Title": "freellm-router-service"}


# Probe messages: ask for a trivial JSON object to test entitlement + basic
# capability without requiring complex reasoning.
PROBE_MESSAGES: list[dict[str, str]] = [
    {"role": "system", "content": "Reply with exactly one raw JSON object and nothing else."},
    {"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'},
]

PROBE_TIMEOUT_SECONDS: float = 10.0


class ProbeResult:
    """Result of probing one provider leg."""

    def __init__(
        self,
        provider: str,
        status: str,  # "healthy" | "degraded" | "failed" | "disabled"
        latency: float | None = None,
        error_message: str | None = None,
    ):
        self.provider = provider
        self.status = status
        self.latency = latency
        self.error_message = error_message


async def probe_provider(
    client: BaseLLMClient,
    model: str,
    health: Any | None = None,
) -> ProbeResult:
    """Probe one provider leg with a minimal chat call.

    Uses max_attempts=1 and PROBE_TIMEOUT_SECONDS so a dead endpoint fails
    fast (~15s) instead of hanging for minutes. Records the result into the
    shared ModelHealth sidecar if provided.
    """
    import time

    if not client.enabled:
        return ProbeResult(client.provider_label, "disabled")

    # Build a short-lived client with fast timeouts for the probe
    probe_client = type(client)(
        api_key=client.api_key,
        base_url=client.base_url,
        fallback_models=[],
        max_attempts=1,
        connect_timeout=5.0,
        read_timeout=PROBE_TIMEOUT_SECONDS,
        total_timeout_seconds=PROBE_TIMEOUT_SECONDS + 5.0,
        transport=client._transport,
    )

    started = time.monotonic()
    try:
        # Resolve the head model slug via head_model before dialing
        head = probe_client.head_model(model)
        body = await probe_client.chat_json(head, PROBE_MESSAGES, max_tokens=50)
        latency = time.monotonic() - started
        await probe_client.close()

        if body is not None:
            if health is not None:
                health.record(head, latency, "ok")
            return ProbeResult(client.provider_label, "healthy", latency=latency)
        else:
            if health is not None:
                health.record(head, latency, "unparsable")
            return ProbeResult(
                client.provider_label,
                "degraded",
                latency=latency,
                error_message="empty response",
            )
    except LLMUnavailable as e:
        latency = time.monotonic() - started
        await probe_client.close()
        if health is not None:
            # Map LLMUnavailable outcomes to health outcomes
            outcomes = getattr(e, "outcomes", None) or []
            cls = outcomes[0][1] if outcomes else "transient"
            health.record(head, latency, cls)
        return ProbeResult(
            client.provider_label,
            "failed",
            latency=latency,
            error_message=str(e)[:200],
        )
    except Exception as e:
        latency = time.monotonic() - started
        await probe_client.close()
        if health is not None:
            health.record(head, latency, "timeout")
        return ProbeResult(
            client.provider_label,
            "failed",
            latency=latency,
            error_message=str(e)[:200],
        )


__all__ = [
    "BaseLLMClient",
    "NIMClient",
    "OpenRouterClient",
    "ProbeResult",
    "probe_provider",
    "PROBE_MESSAGES",
    "PROBE_TIMEOUT_SECONDS",
]
