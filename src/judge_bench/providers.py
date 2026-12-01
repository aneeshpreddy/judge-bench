"""Async LLM provider wrappers with retry, caching, concurrency limits and cost tracking.

One entry point, `LLMClient.complete`, serves every provider. The provider is chosen
from the model name (`claude-*`, `gpt-*`/`o*`, `gemini-*`). Each call:

1. returns a cached completion if the identical request was made before;
2. otherwise waits for a slot under the concurrency limit, calls the provider, and
   retries rate limits, overloads, 5xx errors and connection failures with
   exponential backoff and full jitter (honouring `retry-after` when given);
3. prices the API-reported token counts with config/pricing.yaml (CONTRACT.md [A7])
   and writes the result to the cache.

Refusals, truncated output and empty replies raise `ProviderError` and are never
retried or silently replaced: a benchmark must know exactly which model wrote what.
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from judge_bench.schemas import NonNegFloat, NonNegInt, PricingTable, StrictModel

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "google"]

CACHE_FORMAT_VERSION = "1"
DEFAULT_MAX_OUTPUT_TOKENS = 16_000
API_KEY_ENV: dict[Provider, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}
_RETRYABLE_STATUS = {408, 409, 429}


def provider_for(model: str) -> Provider:
    """Which provider serves a model, from its name."""
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return "openai"
    if model.startswith("gemini-"):
        return "google"
    raise ValueError(f"cannot tell which provider serves model {model!r}")


def missing_api_keys(models: Iterable[str]) -> list[str]:
    """Environment variables that must be set before calling these models."""
    needed = {API_KEY_ENV[provider_for(m)] for m in models}
    return sorted(var for var in needed if not os.environ.get(var))


# ---------------------------------------------------------------------------
# Requests and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompletionRequest:
    """One text-generation call. Sampling parameters are deliberately absent: current
    Claude models reject them, and caching gives reproducibility instead."""

    model: str
    prompt: str
    system: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS

    def cache_key(self) -> str:
        payload = json.dumps(
            {"v": CACHE_FORMAT_VERSION, **asdict(self)}, sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RawCompletion:
    """What a backend returns: the text and the API-reported token counts."""

    text: str
    input_tokens: int
    output_tokens: int


class Completion(StrictModel):
    """A priced, timed completion. `cached` means no API call was made this time."""

    model: str
    text: str
    input_tokens: NonNegInt
    output_tokens: NonNegInt
    latency_ms: NonNegFloat
    cost_usd: NonNegFloat
    cached: bool = False


class ProviderError(RuntimeError):
    """The provider answered, but the answer is unusable (refusal, truncation, empty)."""


class Backend(Protocol):
    async def complete(self, request: CompletionRequest) -> RawCompletion: ...

    def is_retryable(self, exc: Exception) -> bool: ...


def _status_retryable(status: int | None) -> bool:
    return status is not None and (status in _RETRYABLE_STATUS or status >= 500)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Provider backends (SDKs imported lazily so unused providers need no setup)
# ---------------------------------------------------------------------------


class AnthropicBackend:
    def __init__(self, api_key: str) -> None:
        import anthropic

        self._anthropic = anthropic
        # Retries are handled by LLMClient so every provider behaves the same way.
        self._client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        from anthropic.types import TextBlock

        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system is not None:
            kwargs["system"] = request.system
        message = await self._client.messages.create(**kwargs)
        if message.stop_reason == "refusal":
            category = message.stop_details.category if message.stop_details else None
            raise ProviderError(f"{request.model} refused the request (category: {category})")
        if message.stop_reason == "max_tokens":
            raise ProviderError(f"{request.model} hit max_tokens; output is truncated")
        text = "".join(b.text for b in message.content if isinstance(b, TextBlock)).strip()
        if not text:
            raise ProviderError(f"{request.model} returned no text")
        return RawCompletion(text, message.usage.input_tokens, message.usage.output_tokens)

    def is_retryable(self, exc: Exception) -> bool:
        if isinstance(exc, self._anthropic.APIConnectionError):  # includes timeouts
            return True
        if isinstance(exc, self._anthropic.APIStatusError):
            return _status_retryable(exc.status_code)
        return False


class OpenAIBackend:
    def __init__(self, api_key: str) -> None:
        import openai

        self._openai = openai
        self._client = openai.AsyncOpenAI(api_key=api_key, max_retries=0)

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "input": request.prompt,
            "max_output_tokens": request.max_output_tokens,
        }
        if request.system is not None:
            kwargs["instructions"] = request.system
        response = await self._client.responses.create(**kwargs)
        if response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details else None
            raise ProviderError(f"{request.model} returned an incomplete response ({reason})")
        text = response.output_text.strip()
        if not text:
            raise ProviderError(f"{request.model} returned no text")
        usage = response.usage
        if usage is None:
            raise ProviderError(f"{request.model} response has no usage data")
        return RawCompletion(text, usage.input_tokens, usage.output_tokens)

    def is_retryable(self, exc: Exception) -> bool:
        if isinstance(exc, self._openai.APIConnectionError):  # includes timeouts
            return True
        if isinstance(exc, self._openai.APIStatusError):
            return _status_retryable(exc.status_code)
        return False


class GeminiBackend:
    def __init__(self, api_key: str) -> None:
        from google import genai
        from google.genai import errors, types

        self._errors = errors
        self._types = types
        self._client = genai.Client(api_key=api_key)

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=request.system,
            max_output_tokens=request.max_output_tokens,
        )
        response = await self._client.aio.models.generate_content(
            model=request.model, contents=request.prompt, config=config
        )
        candidate = response.candidates[0] if response.candidates else None
        if candidate is not None and candidate.finish_reason == types.FinishReason.MAX_TOKENS:
            raise ProviderError(f"{request.model} hit max_output_tokens; output is truncated")
        text = (response.text or "").strip()
        if not text:
            reason = candidate.finish_reason if candidate is not None else "no candidates"
            raise ProviderError(f"{request.model} returned no text ({reason})")
        usage = response.usage_metadata
        if usage is None:
            raise ProviderError(f"{request.model} response has no usage data")
        # Gemini bills thinking tokens as output tokens.
        output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        return RawCompletion(text, usage.prompt_token_count or 0, output_tokens)

    def is_retryable(self, exc: Exception) -> bool:
        if isinstance(exc, self._errors.APIError):
            return _status_retryable(exc.code)
        name = type(exc).__name__
        return "Timeout" in name or "Connect" in name


def _default_backend(provider: Provider) -> Backend:
    var = API_KEY_ENV[provider]
    api_key = os.environ.get(var)
    if not api_key:
        raise RuntimeError(f"{var} is not set; add it to .env (see .env.example)")
    if provider == "anthropic":
        return AnthropicBackend(api_key)
    if provider == "openai":
        return OpenAIBackend(api_key)
    return GeminiBackend(api_key)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class LLMClient:
    """Provider-agnostic completion client. Safe to share across asyncio tasks."""

    def __init__(
        self,
        pricing: PricingTable,
        *,
        cache_dir: Path | None = None,
        max_concurrency: int = 8,
        max_attempts: int = 5,
        base_delay_s: float = 1.0,
        max_delay_s: float = 60.0,
        backends: Mapping[Provider, Backend] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_concurrency < 1 or max_attempts < 1:
            raise ValueError("max_concurrency and max_attempts must be at least 1")
        self._pricing = pricing
        self._cache_dir = cache_dir
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        self._backends: dict[Provider, Backend] = dict(backends or {})
        self._sleep = sleep

    def _backend(self, provider: Provider) -> Backend:
        if provider not in self._backends:
            self._backends[provider] = _default_backend(provider)
        return self._backends[provider]

    # -- cache ---------------------------------------------------------------

    def _cache_path(self, request: CompletionRequest) -> Path | None:
        if self._cache_dir is None:
            return None
        key = request.cache_key()
        return self._cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, request: CompletionRequest) -> Completion | None:
        path = self._cache_path(request)
        if path is None or not path.exists():
            return None
        try:
            hit = Completion.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            logger.warning("ignoring unreadable cache entry %s", path)
            return None
        return hit.model_copy(update={"cached": True})

    def _cache_put(self, request: CompletionRequest, completion: Completion) -> None:
        path = self._cache_path(request)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(completion.model_dump_json(), encoding="utf-8")
        tmp.replace(path)

    # -- calls ---------------------------------------------------------------

    def _backoff_s(self, attempt: int, exc: Exception) -> float:
        delay = random.uniform(0.0, min(self._max_delay_s, self._base_delay_s * 2**attempt))
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None:
            delay = max(delay, min(retry_after, self._max_delay_s))
        return delay

    async def complete(self, request: CompletionRequest, *, refresh: bool = False) -> Completion:
        """Return a completion for `request`, from the cache or the provider.

        `refresh=True` skips the cache lookup to get a fresh sample (the new result
        still replaces the cache entry).
        """
        cached = None if refresh else self._cache_get(request)
        if cached is not None:
            return cached
        self._pricing.require([request.model])  # fail before spending money [A7]
        backend = self._backend(provider_for(request.model))

        async with self._semaphore:
            for attempt in range(self._max_attempts):
                started = time.perf_counter()
                try:
                    raw = await backend.complete(request)
                except Exception as exc:
                    last_attempt = attempt == self._max_attempts - 1
                    if isinstance(exc, ProviderError) or last_attempt:
                        raise
                    if not backend.is_retryable(exc):
                        raise
                    delay = self._backoff_s(attempt, exc)
                    logger.warning(
                        "%s: %s (attempt %d/%d); retrying in %.1fs",
                        request.model,
                        type(exc).__name__,
                        attempt + 1,
                        self._max_attempts,
                        delay,
                    )
                    await self._sleep(delay)
                    continue
                latency_ms = (time.perf_counter() - started) * 1000
                break

        completion = Completion(
            model=request.model,
            text=raw.text,
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            latency_ms=latency_ms,
            cost_usd=self._pricing.cost_usd(request.model, raw.input_tokens, raw.output_tokens),
        )
        self._cache_put(request, completion)
        return completion
