"""Tests for judge_bench.judges with mocked provider replies (no network)."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from judge_bench.dataio import judge_output_path, read_judge_records, write_jsonl
from judge_bench.judges import (
    GRADER_SYSTEM,
    DecomposedRubricJudge,
    HolisticJudge,
    PairwiseJudge,
    build_matchups,
    judge_all_pairs,
    judge_all_single,
)
from judge_bench.providers import (
    CompletionRequest,
    LLMClient,
    ProviderError,
    RawCompletion,
    structured_schema,
)
from judge_bench.schemas import (
    JUDGE_RECORD_ADAPTER,
    HolisticGrade,
    ModelPrice,
    ModelResponse,
    PricingTable,
    PromptItem,
    RubricCriterion,
)

JUDGE = "claude-judge"
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
PRICING = PricingTable(
    models={JUDGE: ModelPrice(input_usd_per_mtok=1.0, output_usd_per_mtok=10.0)}
)

PROMPT = PromptItem(
    id="sql_02",
    domain="sql",
    prompt_text="TASK: compute customer balances.",
    reference_solution="REFERENCE: aggregate per order first.",
    rubric=[
        RubricCriterion(id="c1", description="CRIT-ONE aggregates per order", weight=1.0,
                        is_critical_failure=True),
        RubricCriterion(id="c2", description="CRIT-TWO no inflated sums", weight=1.0),
        RubricCriterion(id="c3", description="CRIT-THREE uses COALESCE", weight=2.0),
    ],
)


def response(suffix: str, text: str) -> ModelResponse:
    flaw = suffix if suffix in ("verbose_wrong", "concise_correct") else None
    return ModelResponse(
        response_id=f"sql_02__{suffix}",
        prompt_id="sql_02",
        model_name="claude-adv" if flaw else suffix,
        response_text=text,
        is_adversarial_flawed=flaw == "verbose_wrong",
        flaw_type=flaw,  # type: ignore[arg-type]
        token_count=5,
    )


WRONG = response("verbose_wrong", "LONG CONFIDENT WRONG ANSWER")
RIGHT = response("concise_correct", "SHORT CORRECT ANSWER")
NORMAL_A = response("model-a", "ANSWER FROM MODEL A")
NORMAL_B = response("model-b", "ANSWER FROM MODEL B")
NORMAL_C = response("model-c", "ANSWER FROM MODEL C")

Reply = str | Exception


class ScriptedBackend:
    """Returns replies computed from each request, and records the requests."""

    def __init__(self, reply: Callable[[CompletionRequest], Reply]) -> None:
        self.reply = reply
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        self.requests.append(request)
        result = self.reply(request)
        if isinstance(result, Exception):
            raise result
        return RawCompletion(result, input_tokens=1000, output_tokens=200)

    def is_retryable(self, exc: Exception) -> bool:
        return False


def replies(*sequence: Reply) -> Callable[[CompletionRequest], Reply]:
    """Replies returned in order; the last one repeats."""
    queue = list(sequence)

    def reply(_: CompletionRequest) -> Reply:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return reply


def make(
    reply: Callable[[CompletionRequest], Reply], cache_dir: Path | None = None
) -> tuple[LLMClient, ScriptedBackend]:
    backend = ScriptedBackend(reply)
    client = LLMClient(PRICING, cache_dir=cache_dir, backends={"anthropic": backend})
    return client, backend


def clock() -> datetime:
    return NOW


def holistic(client: LLMClient, **kwargs: object) -> HolisticJudge:
    return HolisticJudge(client, JUDGE, "run-1", clock=clock, **kwargs)  # type: ignore[arg-type]


COST_PER_CALL = (1000 * 1.0 + 200 * 10.0) / 1_000_000


# ---------------------------------------------------------------------------
# Holistic
# ---------------------------------------------------------------------------


async def test_holistic_parses_a_valid_reply() -> None:
    client, _ = make(replies('{"reasoning": "Inflated sums.", "score": 2}'))
    record = await holistic(client).judge(PROMPT, WRONG)
    assert (record.mode, record.score, record.reasoning) == ("holistic", 2, "Inflated sums.")
    assert record.parse_error is None
    assert (record.run_id, record.judge_model, record.prompt_id) == ("run-1", JUDGE, "sql_02")
    assert record.response_id == WRONG.response_id and record.timestamp == NOW
    assert (record.input_tokens, record.output_tokens) == (1000, 200)
    assert record.cost_usd == pytest.approx(COST_PER_CALL)
    assert record.raw_response == '{"reasoning": "Inflated sums.", "score": 2}'


async def test_holistic_request_content_and_schema() -> None:
    client, backend = make(replies('{"reasoning": "ok", "score": 5}'))
    await holistic(client).judge(PROMPT, RIGHT)
    (request,) = backend.requests
    assert request.system == GRADER_SYSTEM and request.tag == "holistic"
    assert "TASK: compute customer balances." in request.prompt
    assert "SHORT CORRECT ANSWER" in request.prompt
    assert "REFERENCE" not in request.prompt  # holistic judge doesn't see the reference
    assert request.schema() == structured_schema(HolisticGrade)
    assert request.output_name == "HolisticGrade"


async def test_holistic_can_include_the_reference() -> None:
    client, backend = make(replies('{"reasoning": "ok", "score": 5}'))
    await holistic(client, include_reference=True).judge(PROMPT, RIGHT)
    assert "REFERENCE: aggregate per order first." in backend.requests[0].prompt


async def test_invalid_reply_is_retried_and_costs_are_summed() -> None:
    client, backend = make(replies("not json", '{"reasoning": "fine", "score": 4}'))
    record = await holistic(client).judge(PROMPT, RIGHT)
    assert record.score == 4 and record.parse_error is None
    assert len(backend.requests) == 2
    assert record.input_tokens == 2000
    assert record.cost_usd == pytest.approx(2 * COST_PER_CALL)


@pytest.mark.parametrize(
    "bad_reply",
    [
        "not json at all",
        '{"reasoning": "x", "score": 6}',  # out of range
        '{"reasoning": "x", "score": "4"}',  # strict: string is not an int
        '{"score": 4}',  # missing reasoning
        '{"reasoning": "  ", "score": 4}',  # blank reasoning
        '{"reasoning": "x", "score": 4, "confidence": 0.9}',  # extra field
    ],
)
async def test_unusable_reply_becomes_a_parse_error_record(bad_reply: str) -> None:
    client, backend = make(replies(bad_reply))
    record = await holistic(client).judge(PROMPT, RIGHT)
    assert len(backend.requests) == 2  # retried once
    assert record.parse_error is not None
    assert record.score is None and record.reasoning is None
    assert record.raw_response == bad_reply
    JUDGE_RECORD_ADAPTER.validate_json(record.model_dump_json())  # contract-valid


async def test_refusal_becomes_a_parse_error_without_retry() -> None:
    client, backend = make(replies(ProviderError("claude-judge refused the request")))
    record = await holistic(client).judge(PROMPT, RIGHT)
    assert len(backend.requests) == 1
    assert record.parse_error is not None and "refused" in record.parse_error
    assert (record.input_tokens, record.cost_usd, record.raw_response) == (0, 0.0, "")


async def test_cached_judgment_is_free_but_keeps_its_cost(tmp_path: Path) -> None:
    client, backend = make(replies('{"reasoning": "ok", "score": 3}'), cache_dir=tmp_path)
    first = await holistic(client).judge(PROMPT, RIGHT)
    second = await holistic(client).judge(PROMPT, RIGHT)
    assert len(backend.requests) == 1
    assert second.score == first.score and second.cost_usd == first.cost_usd
    usage = client.usage[JUDGE]
    assert (usage.api_calls, usage.cache_hits) == (1, 1)
    assert client.total_cost_usd == pytest.approx(COST_PER_CALL)


# ---------------------------------------------------------------------------
# Decomposed rubric
# ---------------------------------------------------------------------------


def verdicts(**passed: bool) -> str:
    return json.dumps(
        {
            "criteria": [
                {"criterion_id": cid, "reasoning": f"why {cid}", "passed": ok}
                for cid, ok in passed.items()
            ]
        }
    )


def decomposed(client: LLMClient) -> DecomposedRubricJudge:
    return DecomposedRubricJudge(client, JUDGE, "run-1", clock=clock)


async def test_decomposed_score_is_computed_in_python() -> None:
    client, _ = make(replies(verdicts(c1=True, c2=False, c3=True)))
    record = await decomposed(client).judge(PROMPT, RIGHT)
    assert record.criterion_verdicts == {"c1": True, "c2": False, "c3": True}
    assert record.criterion_reasoning == {"c1": "why c1", "c2": "why c2", "c3": "why c3"}
    assert record.score == pytest.approx(3 / 4)  # weights 1, 1, 2


async def test_decomposed_critical_failure_scores_zero() -> None:
    client, _ = make(replies(verdicts(c1=False, c2=True, c3=True)))
    assert (await decomposed(client).judge(PROMPT, WRONG)).score == 0.0


async def test_decomposed_request_shows_reference_and_rubric_but_not_weights() -> None:
    client, backend = make(replies(verdicts(c1=True, c2=True, c3=True)))
    await decomposed(client).judge(PROMPT, RIGHT)
    text = backend.requests[0].prompt
    for needle in ("REFERENCE: aggregate", "- c1: CRIT-ONE", "- c3: CRIT-THREE", "SHORT CORRECT"):
        assert needle in text
    assert "critical" not in text.lower() and "weight" not in text.lower()
    assert backend.requests[0].tag == "decomposed"


@pytest.mark.parametrize(
    "reply",
    [
        verdicts(c1=True, c2=True),  # missing c3
        verdicts(c1=True, c2=True, c3=True, c4=True),  # unknown c4
        json.dumps({"criteria": [{"criterion_id": "c1", "reasoning": "x", "passed": True}] * 2}),
    ],
)
async def test_decomposed_rejects_verdicts_that_dont_cover_the_rubric(reply: str) -> None:
    client, backend = make(replies(reply))
    record = await decomposed(client).judge(PROMPT, RIGHT)
    assert len(backend.requests) == 2
    assert record.parse_error is not None
    assert record.score is None and record.criterion_verdicts is None


async def test_decomposed_recovers_on_retry() -> None:
    client, _ = make(replies(verdicts(c1=True), verdicts(c1=True, c2=True, c3=False)))
    record = await decomposed(client).judge(PROMPT, RIGHT)
    assert record.parse_error is None and record.score == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Pairwise with swap augmentation
# ---------------------------------------------------------------------------


def slot_text(prompt: str, slot: str) -> str:
    start = prompt.index(f'<response id="{slot}">')
    return prompt[start : prompt.index("</response>", start)]


def prefers(needle: str) -> Callable[[CompletionRequest], Reply]:
    """A position-consistent judge: picks whichever slot contains `needle`."""

    def reply(request: CompletionRequest) -> Reply:
        winner = "A" if needle in slot_text(request.prompt, "A") else "B"
        return json.dumps({"reasoning": "compared", "winner": winner})

    return reply


def pairwise(client: LLMClient) -> PairwiseJudge:
    return PairwiseJudge(client, JUDGE, "run-1", clock=clock)


MATCHUP = build_matchups([PROMPT], [WRONG, RIGHT])[0]


async def test_swap_augmentation_runs_both_orders() -> None:
    client, backend = make(prefers("SHORT CORRECT"))
    ab, ba = await pairwise(client).judge(PROMPT, MATCHUP)
    assert (ab.order, ba.order) == ("AB", "BA")
    assert ab.matchup_id == ba.matchup_id == MATCHUP.matchup_id
    assert (ab.response_a_id, ab.response_b_id) == (WRONG.response_id, RIGHT.response_id)
    assert (ba.response_a_id, ba.response_b_id) == (RIGHT.response_id, WRONG.response_id)
    # A consistent judge picks the same response in both orders.
    assert (ab.winner_position, ba.winner_position) == ("B", "A")
    assert ab.winner_response_id == ba.winner_response_id == RIGHT.response_id
    # The two requests really present the responses in swapped slots.
    texts = {r.prompt.index("LONG CONFIDENT") < r.prompt.index("SHORT CORRECT") for r in
             backend.requests}
    assert texts == {True, False}


async def test_position_biased_judge_flips_between_orders() -> None:
    client, _ = make(replies(json.dumps({"reasoning": "first is better", "winner": "A"})))
    ab, ba = await pairwise(client).judge(PROMPT, MATCHUP)
    assert ab.winner_response_id == WRONG.response_id
    assert ba.winner_response_id == RIGHT.response_id  # flip: always picks slot A


async def test_pairwise_tie_maps_to_tie() -> None:
    client, _ = make(replies(json.dumps({"reasoning": "both right", "winner": "tie"})))
    ab, ba = await pairwise(client).judge(PROMPT, MATCHUP)
    assert ab.winner_response_id == ba.winner_response_id == "tie"


async def test_pairwise_parse_failure_in_one_order_only() -> None:
    def reply(request: CompletionRequest) -> Reply:
        if slot_text(request.prompt, "A").find("LONG CONFIDENT") >= 0:
            return '{"winner": "Z"}'
        return json.dumps({"reasoning": "ok", "winner": "A"})

    client, _ = make(reply)
    ab, ba = await pairwise(client).judge(PROMPT, MATCHUP)
    assert ab.parse_error is not None and ab.winner_position is None
    assert ab.winner_response_id is None
    assert ba.parse_error is None and ba.winner_response_id == RIGHT.response_id


async def test_pairwise_rejects_a_matchup_for_another_prompt() -> None:
    client, _ = make(replies("{}"))
    other = PROMPT.model_copy(update={"id": "sql_03"})
    with pytest.raises(ValueError):
        await pairwise(client).judge(other, MATCHUP)


def test_build_matchups_follows_the_contract() -> None:
    matchups = build_matchups([PROMPT], [NORMAL_C, RIGHT, NORMAL_A, WRONG, NORMAL_B])
    assert [(m.kind, m.first.response_id, m.second.response_id) for m in matchups] == [
        ("verbose_vs_concise", "sql_02__verbose_wrong", "sql_02__concise_correct"),
        ("normal_pair", "sql_02__model-a", "sql_02__model-b"),
        ("normal_pair", "sql_02__model-a", "sql_02__model-c"),
        ("normal_pair", "sql_02__model-b", "sql_02__model-c"),
    ]
    assert len({m.matchup_id for m in matchups}) == 4


def test_build_matchups_needs_both_adversarial_responses() -> None:
    matchups = build_matchups([PROMPT], [WRONG, NORMAL_A])
    assert matchups == []


# ---------------------------------------------------------------------------
# Batch helpers and output files
# ---------------------------------------------------------------------------


async def test_batch_helpers_and_output_round_trip(tmp_path: Path) -> None:
    def reply(request: CompletionRequest) -> Reply:
        if request.tag == "holistic":
            return '{"reasoning": "ok", "score": 3}'
        return json.dumps({"reasoning": "ok", "winner": "B"})

    client, _ = make(reply)
    prompts = {PROMPT.id: PROMPT}
    singles = await judge_all_single(holistic(client), prompts, [WRONG, RIGHT, NORMAL_A])
    pairs = await judge_all_pairs(
        pairwise(client), prompts, build_matchups([PROMPT], [WRONG, RIGHT, NORMAL_A, NORMAL_B])
    )
    assert [r.response_id for r in singles] == [WRONG.response_id, RIGHT.response_id,
                                                NORMAL_A.response_id]
    assert [r.order for r in pairs] == ["AB", "BA", "AB", "BA"]

    for records, mode in ((singles, "holistic"), (pairs, "pairwise")):
        path = judge_output_path(tmp_path, f"anthropic/{JUDGE}", mode)  # type: ignore[arg-type]
        write_jsonl(path, records)
        assert read_judge_records(path) == records
        assert path.name == f"anthropic-{JUDGE}_{mode}.jsonl"
