"""Tests for judge_bench.providers using a fake backend (no network)."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from judge_bench.providers import (
    CompletionRequest,
    LLMClient,
    ProviderError,
    RawCompletion,
    missing_api_keys,
    provider_for,
)
from judge_bench.schemas import ModelPrice, PricingTable

PRICING = PricingTable(
    models={"claude-test": ModelPrice(input_usd_per_mtok=1.0, output_usd_per_mtok=10.0)}
)
REQUEST = CompletionRequest(model="claude-test", prompt="hello")


class Transient(Exception):
    def __init__(self, retry_after: str | None = None) -> None:
        super().__init__("transient")
        headers = {"retry-after": retry_after} if retry_after else {}
        self.response = SimpleNamespace(headers=headers)


class FakeBackend:
    def __init__(self, *outcomes: RawCompletion | Exception, retry_everything: bool = False):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.retry_everything = retry_everything

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def is_retryable(self, exc: Exception) -> bool:
        return self.retry_everything or isinstance(exc, Transient)


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def make_client(
    backend: FakeBackend, cache_dir: Path | None = None, **kwargs: object
) -> tuple[LLMClient, Sleeps]:
    sleeps = Sleeps()
    client = LLMClient(
        PRICING,
        cache_dir=cache_dir,
        backends={"anthropic": backend},
        sleep=sleeps,
        base_delay_s=0.01,
        **kwargs,  # type: ignore[arg-type]
    )
    return client, sleeps


OK = RawCompletion(text="hi there", input_tokens=1_000, output_tokens=2_000)


def test_provider_routing() -> None:
    assert provider_for("claude-opus-5-5") == "anthropic"
    assert provider_for("gpt-6.2-sol") == "openai"
    assert provider_for("o4-mini") == "openai"
    assert provider_for("gemini-3.8-flash") == "google"
    with pytest.raises(ValueError):
        provider_for("llama-4")


def test_missing_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert missing_api_keys(["claude-opus-5-5", "gpt-6.2-sol", "gemini-3.8-flash"]) == [
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
    ]


async def test_completion_is_priced_from_reported_tokens() -> None:
    client, _ = make_client(FakeBackend(OK))
    completion = await client.complete(REQUEST)
    assert completion.text == "hi there"
    assert completion.cost_usd == pytest.approx((1_000 * 1.0 + 2_000 * 10.0) / 1_000_000)
    assert completion.latency_ms >= 0
    assert not completion.cached


async def test_retries_transient_errors_then_succeeds() -> None:
    backend = FakeBackend(Transient(), Transient(), OK)
    client, sleeps = make_client(backend)
    assert (await client.complete(REQUEST)).text == "hi there"
    assert backend.calls == 3
    assert len(sleeps.delays) == 2


async def test_gives_up_after_max_attempts() -> None:
    backend = FakeBackend(Transient())
    client, _ = make_client(backend, max_attempts=3)
    with pytest.raises(Transient):
        await client.complete(REQUEST)
    assert backend.calls == 3


async def test_non_retryable_error_raises_immediately() -> None:
    backend = FakeBackend(ValueError("bad request"))
    client, _ = make_client(backend)
    with pytest.raises(ValueError):
        await client.complete(REQUEST)
    assert backend.calls == 1


async def test_provider_error_is_never_retried() -> None:
    backend = FakeBackend(ProviderError("refused"), retry_everything=True)
    client, _ = make_client(backend)
    with pytest.raises(ProviderError):
        await client.complete(REQUEST)
    assert backend.calls == 1


async def test_retry_after_header_is_honoured() -> None:
    client, sleeps = make_client(FakeBackend(Transient(retry_after="7"), OK))
    await client.complete(REQUEST)
    assert sleeps.delays[0] >= 7


async def test_cache_hit_skips_the_backend(tmp_path: Path) -> None:
    backend = FakeBackend(OK)
    client, _ = make_client(backend, cache_dir=tmp_path)
    first = await client.complete(REQUEST)
    second = await client.complete(REQUEST)
    assert backend.calls == 1
    assert second.cached and not first.cached
    assert second.text == first.text and second.cost_usd == first.cost_usd


async def test_refresh_bypasses_the_cache(tmp_path: Path) -> None:
    backend = FakeBackend(OK, RawCompletion("second sample", 1, 1))
    client, _ = make_client(backend, cache_dir=tmp_path)
    await client.complete(REQUEST)
    fresh = await client.complete(REQUEST, refresh=True)
    assert backend.calls == 2 and fresh.text == "second sample"
    assert (await client.complete(REQUEST)).text == "second sample"  # cache updated


async def test_unpriced_model_fails_before_any_call() -> None:
    backend = FakeBackend(OK)
    client, _ = make_client(backend)
    with pytest.raises(ValueError, match="pricing"):
        await client.complete(CompletionRequest(model="claude-unpriced", prompt="x"))
    assert backend.calls == 0


async def test_concurrency_is_capped() -> None:
    active = 0
    peak = 0

    class SlowBackend(FakeBackend):
        async def complete(self, request: CompletionRequest) -> RawCompletion:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return OK

    client, _ = make_client(SlowBackend(OK), max_concurrency=2)
    await asyncio.gather(
        *(client.complete(CompletionRequest("claude-test", f"p{i}")) for i in range(6))
    )
    assert peak == 2


def test_cache_key_depends_on_every_field() -> None:
    keys = {
        CompletionRequest("claude-test", "a").cache_key(),
        CompletionRequest("claude-test", "b").cache_key(),
        CompletionRequest("claude-test", "a", system="s").cache_key(),
        CompletionRequest("claude-test", "a", max_output_tokens=10).cache_key(),
        CompletionRequest("claude-other", "a").cache_key(),
    }
    assert len(keys) == 5
    assert (
        CompletionRequest("claude-test", "a").cache_key()
        == CompletionRequest("claude-test", "a").cache_key()
    )
