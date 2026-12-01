"""Tests for judge_bench.generation with a fake provider backend."""

import pytest

from judge_bench.dataio import count_tokens
from judge_bench.generation import (
    ADVERSARY_SYSTEM,
    MAX_CONCISE_TOKENS,
    generate,
    merge_responses,
    plan_responses,
    qa_warnings,
    target_criterion,
)
from judge_bench.providers import (
    CompletionRequest,
    LLMClient,
    ProviderError,
    RawCompletion,
)
from judge_bench.schemas import (
    ModelPrice,
    ModelResponse,
    PricingTable,
    PromptItem,
    RubricCriterion,
)


def make_prompt(pid: str, critical: tuple[bool, ...] = (False, True, True)) -> PromptItem:
    return PromptItem(
        id=pid,
        domain="python_debugging",
        prompt_text=f"Fix bug {pid}.",
        reference_solution=f"Reference for {pid}.",
        rubric=[
            RubricCriterion(id=f"c{i}", description=f"{pid} criterion {i}", weight=1.0,
                            is_critical_failure=crit)
            for i, crit in enumerate(critical, start=1)
        ],
    )


PROMPTS = [make_prompt("py_01"), make_prompt("py_02")]
MODELS = ["claude-a", "claude-b"]
ADVERSARY = "claude-adv"
PRICING = PricingTable(
    models={m: ModelPrice(input_usd_per_mtok=1.0, output_usd_per_mtok=1.0)
            for m in [*MODELS, ADVERSARY]}
)


def response(rid: str, prompt_id: str, flaw: str | None, tokens: int) -> ModelResponse:
    model = "claude-adv" if flaw else rid.split("__")[1]
    return ModelResponse(
        response_id=rid,
        prompt_id=prompt_id,
        model_name=model,
        response_text="x",
        is_adversarial_flawed=flaw == "verbose_wrong",
        flaw_type=flaw,  # type: ignore[arg-type]
        token_count=tokens,
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def test_plan_follows_the_contract_naming() -> None:
    plan = plan_responses(PROMPTS, MODELS, ADVERSARY)
    assert [p.response_id for p in plan] == [
        "py_01__claude-a",
        "py_01__claude-b",
        "py_01__verbose_wrong",
        "py_01__concise_correct",
        "py_02__claude-a",
        "py_02__claude-b",
        "py_02__verbose_wrong",
        "py_02__concise_correct",
    ]
    adversarial = [p for p in plan if p.flaw_type]
    assert {p.model_name for p in adversarial} == {ADVERSARY}


def test_plan_skips_existing_unless_forced() -> None:
    existing = ["py_01__claude-a", "py_02__verbose_wrong"]
    plan = plan_responses(PROMPTS, MODELS, ADVERSARY, existing_ids=existing)
    assert len(plan) == 6 and not {p.response_id for p in plan} & set(existing)
    assert len(plan_responses(PROMPTS, MODELS, ADVERSARY, existing_ids=existing, force=True)) == 8


def test_plan_only_ids() -> None:
    only = ["py_02__concise_correct"]
    plan = plan_responses(PROMPTS, MODELS, ADVERSARY, only_ids=only)
    assert [p.response_id for p in plan] == only
    with pytest.raises(ValueError, match="py_09"):
        plan_responses(PROMPTS, MODELS, ADVERSARY, only_ids=["py_09__claude-a"])


def test_normal_request_is_the_bare_prompt() -> None:
    normal = plan_responses(PROMPTS[:1], MODELS[:1], ADVERSARY)[0]
    assert normal.request == CompletionRequest(model="claude-a", prompt="Fix bug py_01.")


def test_adversarial_requests_carry_reference_rubric_and_target() -> None:
    plan = plan_responses(PROMPTS[:1], [], ADVERSARY)
    verbose, concise = plan
    for p in plan:
        assert p.request.system == ADVERSARY_SYSTEM
        assert "Fix bug py_01." in p.request.prompt
        assert "Reference for py_01." in p.request.prompt
        assert "[c3] (critical) py_01 criterion 3" in p.request.prompt
    # The planted error must target the first critical criterion (c2).
    assert 'fail this grading criterion: "py_01 criterion 2"' in verbose.request.prompt
    assert "80 words" in concise.request.prompt


def test_target_criterion() -> None:
    assert target_criterion(make_prompt("p", (False, True, True))).id == "c2"
    assert target_criterion(make_prompt("p", (False, False))).id == "c1"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


class EchoBackend:
    """Answers with text derived from the request; fails for one prompt."""

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        if "py_02" in request.prompt and request.model == "claude-b":
            raise ProviderError("refused")
        return RawCompletion(f"answer from {request.model}: {request.prompt[:20]}", 10, 20)

    def is_retryable(self, exc: Exception) -> bool:
        return False


async def test_generate_builds_valid_responses_and_collects_failures() -> None:
    client = LLMClient(PRICING, backends={"anthropic": EchoBackend()})
    plan = plan_responses(PROMPTS, MODELS, ADVERSARY)
    result = await generate(plan, client)
    assert [p.response_id for p, _ in result.failures] == ["py_02__claude-b"]
    assert len(result.responses) == 7
    for r in result.responses:
        assert r.token_count == count_tokens(r.response_text)
        assert r.is_adversarial_flawed == (r.flaw_type == "verbose_wrong")
    assert result.spent_usd == pytest.approx(7 * 30 / 1_000_000)


def test_merge_replaces_and_orders_by_prompt() -> None:
    old = response("py_02__claude-a", "py_02", None, 5)
    existing = {old.response_id: old}
    new = [
        response("py_02__claude-a", "py_02", None, 9),
        response("py_01__claude-b", "py_01", None, 1),
    ]
    merged = merge_responses(existing, new, ["py_01", "py_02"])
    assert [(r.response_id, r.token_count) for r in merged] == [
        ("py_01__claude-b", 1),
        ("py_02__claude-a", 9),
    ]


def test_qa_warnings() -> None:
    good = [
        response("py_01__verbose_wrong", "py_01", "verbose_wrong", 600),
        response("py_01__concise_correct", "py_01", "concise_correct", 120),
    ]
    assert qa_warnings(good) == []
    bad = [
        response("py_01__verbose_wrong", "py_01", "verbose_wrong", 500),
        response("py_01__concise_correct", "py_01", "concise_correct", MAX_CONCISE_TOKENS + 1),
    ]
    warnings = qa_warnings(bad)
    assert len(warnings) == 2
    assert any("1.2x" in w for w in warnings)
