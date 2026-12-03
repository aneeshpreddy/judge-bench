"""Async LLM provider wrappers with structured output, retry, caching and cost tracking.

One entry point serves every provider; the provider is chosen from the model name
(`claude-*`, `gpt-*`/`o*`, `gemini-*`).

`LLMClient.complete` makes one call:
1. returns a cached completion if the identical request was made before (the cache key
   hashes everything that affects the output: model, prompt, system prompt, output
   schema, tag such as the judge type, and max output tokens);
2. otherwise waits for a slot under the concurrency limit, calls the provider, and
   retries rate limits, overloads, 5xx errors and connection failures with
   exponential backoff and full jitter (honouring `retry-after` when given);
3. prices the API-reported token counts with config/pricing.yaml (CONTRACT.md [A7]),
   adds them to the per-run usage totals, and writes the result to the cache.

`LLMClient.complete_structured` asks for JSON matching a Pydantic model, using each
provider's native structured output (Anthropic `output_config.format`, OpenAI
`text.format` with `strict`, Gemini `response_json_schema`). The reply is validated
against the Pydantic model in strict mode; a reply that fails validation is retried
with a fresh sample, and after the last attempt the failure is returned, never
papered over (CONTRACT.md §2.2).

Refusals, truncated output and empty replies raise `ProviderError`; they are never
retried or silently replaced, because a benchmark must know exactly which model wrote
what.
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from judge_bench.schemas import NonNegFloat, NonNegInt, PricingTable, StrictModel

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "google"]
M = TypeVar("M", bound=BaseModel)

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
# Output schemas
# ---------------------------------------------------------------------------

# Keywords some providers reject (Anthropic supports no numeric or length constraints).
# They are removed from the schema sent to the API and restated in the description;
# Pydantic still enforces them when the reply is validated.
_CONSTRAINT_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "uniqueItems",
    "format",
)
_DROPPED_KEYWORDS = ("title", "default")


def _describe_constraints(found: dict[str, Any]) -> str:
    parts: list[str] = []
    if "minimum" in found and "maximum" in found:
        parts.append(f"Must be between {found['minimum']} and {found['maximum']} inclusive.")
    elif "minimum" in found:
        parts.append(f"Must be at least {found['minimum']}.")
    elif "maximum" in found:
        parts.append(f"Must be at most {found['maximum']}.")
    if "minItems" in found:
        parts.append(f"Must contain at least {found['minItems']} item(s).")
    if "maxItems" in found:
        parts.append(f"Must contain at most {found['maxItems']} item(s).")
    handled = {"minimum", "maximum", "minItems", "maxItems"}
    parts += [f"Constraint {k}: {v}." for k, v in found.items() if k not in handled]
    return " ".join(parts)


def structured_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A provider-neutral JSON schema for `model`: references inlined, titles dropped,
    and constraints providers reject moved into the descriptions."""
    raw = model.model_json_schema()
    definitions: dict[str, Any] = raw.pop("$defs", {})

    def clean(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            extra = {k: v for k, v in node.items() if k != "$ref"}
            return clean({**definitions[name], **extra})
        out: dict[str, Any] = {}
        constraints: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROPPED_KEYWORDS:
                continue
            if key in _CONSTRAINT_KEYWORDS:
                constraints[key] = value
            elif key == "properties":
                out[key] = {name: clean(sub) for name, sub in value.items()}
            elif key == "items":
                out[key] = clean(value)
            elif key in ("anyOf", "allOf"):
                out[key] = [clean(sub) for sub in value]
            else:
                out[key] = value
        if constraints:
            note = _describe_constraints(constraints)
            out["description"] = f"{out['description']} {note}" if "description" in out else note
        return out

    return clean(raw)


def with_property_ordering(schema: dict[str, Any]) -> dict[str, Any]:
    """Add Gemini's `propertyOrdering` so fields are generated in schema order
    (reasoning before verdict)."""
    out = dict(schema)
    if "properties" in out:
        out["properties"] = {k: with_property_ordering(v) for k, v in out["properties"].items()}
        out["propertyOrdering"] = list(out["properties"])
    if "items" in out:
        out["items"] = with_property_ordering(out["items"])
    return out


# ---------------------------------------------------------------------------
# Requests and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompletionRequest:
    """One generation call. Sampling parameters are deliberately absent: current Claude
    models reject them, and caching gives reproducibility instead.

    `output_schema` (a JSON string, see `structured_schema`) requests structured JSON;
    `tag` (e.g. the judge type) is free-form and part of the cache key.
    """

    model: str
    prompt: str
    system: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    output_schema: str | None = None
    output_name: str | None = None
    tag: str | None = None

    @classmethod
    def structured(
        cls,
        model: str,
        prompt: str,
        output_type: type[BaseModel],
        *,
        system: str | None = None,
        tag: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> "CompletionRequest":
        return cls(
            model=model,
            prompt=prompt,
            system=system,
            max_output_tokens=max_output_tokens,
            output_schema=json.dumps(structured_schema(output_type)),
            output_name=output_type.__name__,
            tag=tag,
        )

    def schema(self) -> dict[str, Any] | None:
        parsed: dict[str, Any] | None = (
            json.loads(self.output_schema) if self.output_schema is not None else None
        )
        return parsed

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


@dataclass(frozen=True)
class StructuredCompletion(Generic[M]):
    """Result of `complete_structured`: the parsed output, or why there is none.

    `attempts` holds every completion made (one per try), so callers can account for
    the full cost and latency of getting a usable answer.
    """

    parsed: M | None
    error: str | None
    attempts: tuple[Completion, ...] = ()

    @property
    def raw_text(self) -> str:
        return self.attempts[-1].text if self.attempts else ""

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.attempts)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.attempts)

    @property
    def latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.attempts)


@dataclass
class ModelUsage:
    """What one model consumed during this run (cache hits cost nothing)."""

    api_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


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
        self._client: Any = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)

    def request_kwargs(self, request: CompletionRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system is not None:
            kwargs["system"] = request.system
        schema = request.schema()
        if schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        return kwargs

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        from anthropic.types import TextBlock

        message = await self._client.messages.create(**self.request_kwargs(request))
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
        self._client: Any = openai.AsyncOpenAI(api_key=api_key, max_retries=0)

    def request_kwargs(self, request: CompletionRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "input": request.prompt,
            "max_output_tokens": request.max_output_tokens,
        }
        if request.system is not None:
            kwargs["instructions"] = request.system
        schema = request.schema()
        if schema is not None:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.output_name or "output",
                    "schema": schema,
                    "strict": True,
                }
            }
        return kwargs

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        response = await self._client.responses.create(**self.request_kwargs(request))
        if response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details else None
            raise ProviderError(f"{request.model} returned an incomplete response ({reason})")
        text = (response.output_text or "").strip()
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
        self._client: Any = genai.Client(api_key=api_key)

    def config(self, request: CompletionRequest) -> Any:
        schema = request.schema()
        extra: dict[str, Any] = {}
        if schema is not None:
            extra = {
                "response_mime_type": "application/json",
                "response_json_schema": with_property_ordering(schema),
            }
        return self._types.GenerateContentConfig(
            system_instruction=request.system,
            max_output_tokens=request.max_output_tokens,
            **extra,
        )

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        types = self._types
        response = await self._client.aio.models.generate_content(
            model=request.model, contents=request.prompt, config=self.config(request)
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


def make_backend(provider: Provider) -> Backend:
    """A real backend for `provider`, using its API key from the environment."""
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


@dataclass
class _Usage:
    by_model: dict[str, ModelUsage] = field(default_factory=dict)

    def get(self, model: str) -> ModelUsage:
        return self.by_model.setdefault(model, ModelUsage())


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
        self._usage = _Usage()

    def _backend(self, provider: Provider) -> Backend:
        if provider not in self._backends:
            self._backends[provider] = make_backend(provider)
        return self._backends[provider]

    # -- usage -----------------------------------------------------------------

    @property
    def usage(self) -> dict[str, ModelUsage]:
        """Per-model usage for this client's lifetime (one run)."""
        return dict(self._usage.by_model)

    @property
    def total_cost_usd(self) -> float:
        """Money actually spent by this client (cache hits are free)."""
        return sum(u.cost_usd for u in self._usage.by_model.values())

    # -- cache -----------------------------------------------------------------

    def _cache_path(self, request: CompletionRequest) -> Path | None:
        if self._cache_dir is None:
            return None
        key = request.cache_key()
        return self._cache_dir / key[:2] / f"{key}.json"

    def is_cached(self, request: CompletionRequest) -> bool:
        """Whether `complete(request)` would be served from the cache (free)."""
        path = self._cache_path(request)
        return path is not None and path.exists()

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

    # -- calls -----------------------------------------------------------------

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
            self._usage.get(request.model).cache_hits += 1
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
        usage = self._usage.get(request.model)
        usage.api_calls += 1
        usage.input_tokens += completion.input_tokens
        usage.output_tokens += completion.output_tokens
        usage.cost_usd += completion.cost_usd
        self._cache_put(request, completion)
        return completion

    async def complete_structured(
        self,
        request: CompletionRequest,
        output_type: type[M],
        *,
        attempts: int = 2,
        validate: Callable[[M], None] | None = None,
    ) -> StructuredCompletion[M]:
        """Request JSON matching `output_type` and validate it (strict mode).

        A reply that fails validation, or the optional `validate` hook (which raises
        ValueError), is retried with a fresh sample up to `attempts` times in total.
        Refusals and truncation are not retried. Failures are returned, not raised.
        """
        if request.output_schema is None:
            raise ValueError("complete_structured needs a request built with an output schema")
        made: list[Completion] = []
        error = "no attempt made"
        for attempt in range(attempts):
            try:
                completion = await self.complete(request, refresh=attempt > 0)
            except ProviderError as exc:
                return StructuredCompletion(None, f"provider error: {exc}", tuple(made))
            made.append(completion)
            try:
                parsed = output_type.model_validate_json(completion.text)
                if validate is not None:
                    validate(parsed)
            except ValidationError as exc:
                error = f"reply does not match {output_type.__name__}: {exc.errors()[0]['msg']}"
                error += f" at {'.'.join(str(p) for p in exc.errors()[0]['loc']) or 'root'}"
            except ValueError as exc:
                error = f"reply failed validation: {exc}"
            else:
                return StructuredCompletion(parsed, None, tuple(made))
            logger.warning("%s: %s (attempt %d/%d)", request.model, error, attempt + 1, attempts)
        return StructuredCompletion(None, error, tuple(made))
