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


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------

import json  # noqa: E402

from judge_bench.providers import (  # noqa: E402
    AnthropicBackend,
    GeminiBackend,
    OpenAIBackend,
    structured_schema,
    with_property_ordering,
)
from judge_bench.schemas import DecomposedGrade, HolisticGrade, PairwiseVerdict  # noqa: E402

UNSUPPORTED = ("minimum", "maximum", "minItems", "minLength", "$ref", "$defs", "title")


def _walk(node: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found += _walk(value)
    elif isinstance(node, list):
        for value in node:
            found += _walk(value)
    return found


@pytest.mark.parametrize("model", [HolisticGrade, DecomposedGrade, PairwiseVerdict])
def test_structured_schema_is_accepted_by_every_provider(model: type) -> None:
    schema = structured_schema(model)
    for node in _walk(schema):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])  # type: ignore[arg-type]
    text = json.dumps(schema)
    for keyword in UNSUPPORTED:
        assert f'"{keyword}"' not in text


def test_structured_schema_moves_constraints_into_descriptions() -> None:
    score = structured_schema(HolisticGrade)["properties"]["score"]
    assert "between 1 and 5" in score["description"]
    criteria = structured_schema(DecomposedGrade)["properties"]["criteria"]
    assert "at least 1" in criteria["description"]
    assert criteria["items"]["properties"]["passed"]["type"] == "boolean"  # $ref inlined


def test_structured_schema_keeps_reasoning_first() -> None:
    assert list(structured_schema(HolisticGrade)["properties"]) == ["reasoning", "score"]
    assert list(structured_schema(PairwiseVerdict)["properties"]) == ["reasoning", "winner"]


def test_property_ordering_for_gemini() -> None:
    schema = with_property_ordering(structured_schema(DecomposedGrade))
    assert schema["propertyOrdering"] == ["criteria"]
    item = schema["properties"]["criteria"]["items"]
    assert item["propertyOrdering"] == ["criterion_id", "reasoning", "passed"]


STRUCTURED = CompletionRequest.structured(
    "claude-test", "grade this", HolisticGrade, system="be fair", tag="holistic"
)


def test_structured_request_is_part_of_the_cache_key() -> None:
    plain = CompletionRequest("claude-test", "grade this", system="be fair")
    other_tag = CompletionRequest.structured(
        "claude-test", "grade this", HolisticGrade, system="be fair", tag="pairwise"
    )
    assert len({plain.cache_key(), STRUCTURED.cache_key(), other_tag.cache_key()}) == 3


def test_anthropic_sends_output_config() -> None:
    kwargs = AnthropicBackend("test-key").request_kwargs(STRUCTURED)
    assert kwargs["output_config"] == {
        "format": {"type": "json_schema", "schema": structured_schema(HolisticGrade)}
    }
    assert kwargs["system"] == "be fair" and kwargs["max_tokens"] == STRUCTURED.max_output_tokens
    assert "output_config" not in AnthropicBackend("k").request_kwargs(REQUEST)


def test_openai_sends_strict_json_schema() -> None:
    kwargs = OpenAIBackend("test-key").request_kwargs(STRUCTURED)
    assert kwargs["text"] == {
        "format": {
            "type": "json_schema",
            "name": "HolisticGrade",
            "schema": structured_schema(HolisticGrade),
            "strict": True,
        }
    }
    assert kwargs["instructions"] == "be fair"


def test_gemini_sends_json_schema_with_ordering() -> None:
    config = GeminiBackend("test-key").config(STRUCTURED)
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["propertyOrdering"] == ["reasoning", "score"]
    assert config.system_instruction == "be fair"


async def test_anthropic_backend_parses_a_mocked_reply() -> None:
    from anthropic.types import TextBlock

    backend = AnthropicBackend("test-key")
    sent: dict[str, object] = {}

    async def create(**kwargs: object) -> SimpleNamespace:
        sent.update(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            content=[TextBlock(type="text", text='{"reasoning": "ok", "score": 4}')],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )

    backend._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    raw = await backend.complete(STRUCTURED)
    assert raw == RawCompletion('{"reasoning": "ok", "score": 4}', 11, 7)
    assert "output_config" in sent


async def test_anthropic_refusal_raises_provider_error() -> None:
    backend = AnthropicBackend("test-key")

    async def create(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            stop_reason="refusal",
            stop_details=SimpleNamespace(category="cyber"),
            content=[],
            usage=SimpleNamespace(input_tokens=1, output_tokens=0),
        )

    backend._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    with pytest.raises(ProviderError, match="refused"):
        await backend.complete(STRUCTURED)


async def test_openai_backend_parses_a_mocked_reply() -> None:
    backend = OpenAIBackend("test-key")

    async def create(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output_text='{"reasoning": "ok", "winner": "A"}',
            usage=SimpleNamespace(input_tokens=5, output_tokens=3),
        )

    backend._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert (await backend.complete(STRUCTURED)).input_tokens == 5


async def test_gemini_backend_counts_thinking_as_output() -> None:
    backend = GeminiBackend("test-key")

    async def generate_content(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason="STOP")],
            text='{"reasoning": "ok", "score": 2}',
            usage_metadata=SimpleNamespace(
                prompt_token_count=9, candidates_token_count=4, thoughts_token_count=6
            ),
        )

    backend._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    )
    raw = await backend.complete(STRUCTURED)
    assert (raw.input_tokens, raw.output_tokens) == (9, 10)


async def test_complete_structured_needs_a_schema() -> None:
    client, _ = make_client(FakeBackend(OK))
    with pytest.raises(ValueError, match="output schema"):
        await client.complete_structured(REQUEST, HolisticGrade)


async def test_usage_is_tracked_per_run(tmp_path: Path) -> None:
    client, _ = make_client(FakeBackend(OK), cache_dir=tmp_path)
    await client.complete(REQUEST)
    await client.complete(REQUEST)
    await client.complete(CompletionRequest("claude-test", "other"))
    usage = client.usage["claude-test"]
    assert (usage.api_calls, usage.cache_hits) == (2, 1)
    assert (usage.input_tokens, usage.output_tokens) == (2_000, 4_000)
    assert client.total_cost_usd == pytest.approx(2 * 0.021)
