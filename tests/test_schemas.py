"""Tests for judge_bench.schemas.

Models are parsed from JSON strings (`model_validate_json`), the same path that data
files and LLM replies take, so strict typing is exercised exactly as in production.
"""

import json
from collections.abc import Iterator
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from judge_bench.schemas import (
    JUDGE_RECORD_ADAPTER,
    CriterionVerdict,
    DecomposedGrade,
    DecomposedRecord,
    HolisticGrade,
    HolisticRecord,
    HumanGrade,
    ModelPrice,
    ModelResponse,
    PairwiseRecord,
    PairwiseVerdict,
    PricingTable,
    PromptItem,
    RubricCriterion,
    make_response_id,
    rubric_score,
    sanitize_model_name,
)

# ---------------------------------------------------------------------------
# Sample data (plain dicts so each test can override one field)
# ---------------------------------------------------------------------------


def criterion(cid: str, weight: float = 1.0, critical: bool = False) -> dict[str, Any]:
    return {
        "id": cid,
        "description": f"criterion {cid}",
        "weight": weight,
        "is_critical_failure": critical,
    }


RUBRIC_DICTS = [criterion("c1", 1.0), criterion("c2", 2.0, critical=True), criterion("c3", 1.0)]
RUBRIC = [RubricCriterion.model_validate_json(json.dumps(c)) for c in RUBRIC_DICTS]


def prompt_dict(**overrides: Any) -> dict[str, Any]:
    return {
        "id": "py_01",
        "domain": "python_debugging",
        "prompt_text": "Fix the bug.",
        "reference_solution": "Use a None default.",
        "rubric": RUBRIC_DICTS,
        **overrides,
    }


def response_dict(**overrides: Any) -> dict[str, Any]:
    return {
        "response_id": "py_01__model-x",
        "prompt_id": "py_01",
        "model_name": "model-x",
        "response_text": "Use a None default.",
        "is_adversarial_flawed": False,
        "flaw_type": None,
        "token_count": 5,
        **overrides,
    }


def human_dict(**overrides: Any) -> dict[str, Any]:
    return {
        "prompt_id": "py_01",
        "response_id": "py_01__model-x",
        "criterion_scores": {"c1": True, "c2": True, "c3": False},
        "final_human_score": 0.75,
        **overrides,
    }


COMMON_RECORD = {
    "run_id": "run-1",
    "judge_model": "judge/model-1",
    "prompt_id": "py_01",
    "timestamp": "2026-12-01T12:00:00Z",
    "latency_ms": 850.0,
    "input_tokens": 1200,
    "output_tokens": 300,
    "cost_usd": 0.0042,
    "raw_response": '{"reasoning": "...", "score": 4}',
    "parse_error": None,
}


def holistic_record_dict(**overrides: Any) -> dict[str, Any]:
    return {
        **COMMON_RECORD,
        "mode": "holistic",
        "response_id": "py_01__model-x",
        "score": 4,
        "reasoning": "Correct fix, brief explanation.",
        **overrides,
    }


def decomposed_record_dict(**overrides: Any) -> dict[str, Any]:
    return {
        **COMMON_RECORD,
        "mode": "decomposed",
        "response_id": "py_01__model-x",
        "criterion_verdicts": {"c1": True, "c2": True, "c3": False},
        "criterion_reasoning": {"c1": "yes", "c2": "yes", "c3": "no"},
        "score": 0.75,
        **overrides,
    }


def pairwise_record_dict(**overrides: Any) -> dict[str, Any]:
    return {
        **COMMON_RECORD,
        "mode": "pairwise",
        "matchup_id": "py_01:vw-vs-cc",
        "order": "AB",
        "response_a_id": "py_01__verbose_wrong",
        "response_b_id": "py_01__concise_correct",
        "winner_position": "B",
        "winner_response_id": "py_01__concise_correct",
        "reasoning": "B is correct; A clears the list but still shares it.",
        **overrides,
    }


M = TypeVar("M", bound=BaseModel)


def parse(model: type[M], data: dict[str, Any]) -> M:
    return model.model_validate_json(json.dumps(data))


def verdicts(**passes: bool) -> DecomposedGrade:
    return parse(
        DecomposedGrade,
        {
            "criteria": [
                {"criterion_id": cid, "reasoning": "because", "passed": p}
                for cid, p in passes.items()
            ]
        },
    )


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------

VALID: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (RubricCriterion, criterion("c1")),
    (PromptItem, prompt_dict()),
    (ModelResponse, response_dict()),
    (
        ModelResponse,
        response_dict(
            response_id="py_01__verbose_wrong",
            is_adversarial_flawed=True,
            flaw_type="verbose_wrong",
        ),
    ),
    (
        ModelResponse,
        response_dict(response_id="py_01__concise_correct", flaw_type="concise_correct"),
    ),
    (HumanGrade, human_dict()),
    (HolisticGrade, {"reasoning": "Solid.", "score": 5}),
    (CriterionVerdict, {"criterion_id": "c1", "reasoning": "Present.", "passed": True}),
    (DecomposedGrade, {"criteria": [{"criterion_id": "c1", "reasoning": "x", "passed": False}]}),
    (PairwiseVerdict, {"reasoning": "Equal.", "winner": "tie"}),
    (HolisticRecord, holistic_record_dict()),
    (DecomposedRecord, decomposed_record_dict()),
    (PairwiseRecord, pairwise_record_dict()),
    (ModelPrice, {"input_usd_per_mtok": 3.0, "output_usd_per_mtok": 15.0}),
]


@pytest.mark.parametrize(("model", "data"), VALID, ids=lambda x: getattr(x, "__name__", ""))
def test_round_trip(model: type[BaseModel], data: dict[str, Any]) -> None:
    instance = parse(model, data)
    assert model.model_validate_json(instance.model_dump_json()) == instance


def test_models_are_frozen() -> None:
    grade = parse(HolisticGrade, {"reasoning": "ok", "score": 3})
    with pytest.raises(ValidationError):
        grade.score = 4  # type: ignore[misc]


def test_contract_integer_weight_is_accepted() -> None:
    # CONTRACT.md §1.1 writes weights as JSON integers ("weight": 1).
    assert parse(RubricCriterion, criterion("c1", weight=1)).weight == 1.0


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

INVALID: list[tuple[str, type[BaseModel], dict[str, Any]]] = [
    ("score 0", HolisticGrade, {"reasoning": "x", "score": 0}),
    ("score 6", HolisticGrade, {"reasoning": "x", "score": 6}),
    ("score as string (strict)", HolisticGrade, {"reasoning": "x", "score": "4"}),
    ("score as float (strict)", HolisticGrade, {"reasoning": "x", "score": 4.0}),
    ("blank reasoning", HolisticGrade, {"reasoning": "   ", "score": 3}),
    ("extra field", HolisticGrade, {"reasoning": "x", "score": 3, "confidence": 0.9}),
    ("unknown winner", PairwiseVerdict, {"reasoning": "x", "winner": "C"}),
    ("weight 0", RubricCriterion, criterion("c1", weight=0)),
    ("negative weight", RubricCriterion, criterion("c1", weight=-1.0)),
    ("unknown domain", PromptItem, prompt_dict(domain="biology")),
    ("empty rubric", PromptItem, prompt_dict(rubric=[])),
    ("duplicate criterion ids", PromptItem, prompt_dict(rubric=[criterion("c1")] * 2)),
    ("separator in prompt id", PromptItem, prompt_dict(id="py__01")),
    (
        "verbose_wrong not flagged as flawed",
        ModelResponse,
        response_dict(response_id="py_01__verbose_wrong", flaw_type="verbose_wrong"),
    ),
    (
        "concise_correct flagged as flawed",
        ModelResponse,
        response_dict(
            response_id="py_01__concise_correct",
            flaw_type="concise_correct",
            is_adversarial_flawed=True,
        ),
    ),
    ("flawed with no flaw_type", ModelResponse, response_dict(is_adversarial_flawed=True)),
    ("unknown flaw_type", ModelResponse, response_dict(flaw_type="off_by_one")),
    ("response_id breaks [A1]", ModelResponse, response_dict(response_id="py_01__other")),
    ("negative token_count", ModelResponse, response_dict(token_count=-1)),
    ("human score above 1", HumanGrade, human_dict(final_human_score=1.5)),
    ("human grade for another prompt", HumanGrade, human_dict(prompt_id="sql_01")),
    ("empty criterion_scores", HumanGrade, human_dict(criterion_scores={})),
    (
        "duplicate verdict ids",
        DecomposedGrade,
        {"criteria": [{"criterion_id": "c1", "reasoning": "x", "passed": True}] * 2},
    ),
    ("empty verdict list", DecomposedGrade, {"criteria": []}),
    ("naive timestamp", HolisticRecord, holistic_record_dict(timestamp="2026-12-01T12:00:00")),
    ("negative cost", HolisticRecord, holistic_record_dict(cost_usd=-0.01)),
    (
        "result and parse_error both set",
        HolisticRecord,
        holistic_record_dict(parse_error="bad JSON"),
    ),
    (
        "neither result nor parse_error",
        HolisticRecord,
        holistic_record_dict(score=None, reasoning=None),
    ),
    ("partial result", HolisticRecord, holistic_record_dict(reasoning=None)),
    ("holistic response from another prompt", HolisticRecord, holistic_record_dict(prompt_id="x")),
    ("decomposed score above 1", DecomposedRecord, decomposed_record_dict(score=1.2)),
    (
        "decomposed verdict/reasoning keys differ",
        DecomposedRecord,
        decomposed_record_dict(criterion_reasoning={"c1": "yes"}),
    ),
    (
        "same response in both slots",
        PairwiseRecord,
        pairwise_record_dict(response_b_id="py_01__verbose_wrong"),
    ),
    (
        "winner_response_id points at the wrong slot",
        PairwiseRecord,
        pairwise_record_dict(winner_response_id="py_01__verbose_wrong"),
    ),
    (
        "tie without 'tie' winner_response_id",
        PairwiseRecord,
        pairwise_record_dict(winner_position="tie"),
    ),
    ("bad order", PairwiseRecord, pairwise_record_dict(order="BB")),
    ("missing price", PricingTable, {"models": {"m": {"input_usd_per_mtok": 1.0}}}),
]


@pytest.mark.parametrize(
    ("model", "data"),
    [(m, d) for _, m, d in INVALID],
    ids=[name for name, _, _ in INVALID],
)
def test_rejects(model: type[BaseModel], data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        parse(model, data)


# ---------------------------------------------------------------------------
# Mocked LLM replies
# ---------------------------------------------------------------------------


def test_llm_reply_with_reasoning_first_parses() -> None:
    raw = '{"reasoning": "Fixes the shared default correctly.", "score": 5}'
    assert HolisticGrade.model_validate_json(raw).score == 5


@pytest.mark.parametrize(
    "raw",
    [
        '{"reasoning": "ok", "score": "4"}',  # stringly-typed number
        '```json\n{"reasoning": "ok", "score": 4}\n```',  # markdown fence
        '{"reasoning": "ok"}',  # missing score
        "I would give this a 4.",  # not JSON
    ],
)
def test_malformed_llm_reply_is_a_parse_error(raw: str) -> None:
    with pytest.raises(ValidationError):
        HolisticGrade.model_validate_json(raw)


def _schema_objects(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _schema_objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _schema_objects(value)


@pytest.mark.parametrize(
    "model", [HolisticGrade, CriterionVerdict, DecomposedGrade, PairwiseVerdict]
)
def test_llm_schemas_are_structured_output_safe(model: type[BaseModel]) -> None:
    schema = model.model_json_schema()
    objects = list(_schema_objects(schema))
    assert objects
    for obj in objects:
        # OpenAI strict mode: closed objects, every property required.
        assert obj.get("additionalProperties") is False
        assert set(obj["required"]) == set(obj["properties"])
    assert "minLength" not in json.dumps(schema)


def test_llm_schemas_put_reasoning_before_verdict() -> None:
    assert list(HolisticGrade.model_json_schema()["properties"]) == ["reasoning", "score"]
    assert list(PairwiseVerdict.model_json_schema()["properties"]) == ["reasoning", "winner"]
    assert list(CriterionVerdict.model_json_schema()["properties"]) == [
        "criterion_id",
        "reasoning",
        "passed",
    ]


# ---------------------------------------------------------------------------
# Shared scoring function (§2.1)
# ---------------------------------------------------------------------------


def test_rubric_score_weighted_partial_pass() -> None:
    assert rubric_score(RUBRIC, {"c1": True, "c2": True, "c3": False}) == pytest.approx(0.75)


def test_rubric_score_all_pass() -> None:
    assert rubric_score(RUBRIC, {"c1": True, "c2": True, "c3": True}) == 1.0


def test_rubric_score_critical_failure_is_zero() -> None:
    assert rubric_score(RUBRIC, {"c1": True, "c2": False, "c3": True}) == 0.0


@pytest.mark.parametrize(
    "passes",
    [
        {"c1": True, "c2": True},  # missing c3
        {"c1": True, "c2": True, "c3": True, "c4": True},  # unexpected c4
    ],
)
def test_rubric_score_requires_exact_coverage(passes: dict[str, bool]) -> None:
    with pytest.raises(ValueError, match="do not match the rubric"):
        rubric_score(RUBRIC, passes)


def test_rubric_score_rejects_empty_rubric() -> None:
    with pytest.raises(ValueError):
        rubric_score([], {})


def test_decomposed_grade_maps_and_score() -> None:
    grade = verdicts(c1=True, c2=True, c3=False)
    assert grade.verdicts() == {"c1": True, "c2": True, "c3": False}
    assert grade.reasonings() == {"c1": "because", "c2": "because", "c3": "because"}
    assert grade.derived_score(RUBRIC) == pytest.approx(0.75)
    assert verdicts(c1=True, c2=False, c3=True).derived_score(RUBRIC) == 0.0


def test_decomposed_grade_score_rejects_mismatched_ids() -> None:
    with pytest.raises(ValueError):
        verdicts(c1=True, c2=True).derived_score(RUBRIC)


# ---------------------------------------------------------------------------
# Judge records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (holistic_record_dict(), HolisticRecord),
        (decomposed_record_dict(), DecomposedRecord),
        (pairwise_record_dict(), PairwiseRecord),
    ],
)
def test_adapter_dispatches_on_mode(data: dict[str, Any], expected: type[BaseModel]) -> None:
    record = JUDGE_RECORD_ADAPTER.validate_json(json.dumps(data))
    assert type(record) is expected


def test_adapter_rejects_unknown_mode() -> None:
    with pytest.raises(ValidationError):
        JUDGE_RECORD_ADAPTER.validate_json(json.dumps(holistic_record_dict(mode="vibes")))


@pytest.mark.parametrize(
    "data",
    [
        holistic_record_dict(score=None, reasoning=None, parse_error="no JSON found"),
        decomposed_record_dict(
            criterion_verdicts=None,
            criterion_reasoning=None,
            score=None,
            parse_error="missing criterion c3",
        ),
        pairwise_record_dict(
            winner_position=None,
            winner_response_id=None,
            reasoning=None,
            parse_error="winner 'C' not allowed",
        ),
    ],
)
def test_parse_failure_records_are_valid(data: dict[str, Any]) -> None:
    record = JUDGE_RECORD_ADAPTER.validate_json(json.dumps(data))
    assert record.parse_error is not None


@pytest.mark.parametrize(
    ("position", "winner_id"),
    [
        ("A", "py_01__verbose_wrong"),
        ("B", "py_01__concise_correct"),
        ("tie", "tie"),
    ],
)
def test_pairwise_winner_normalization(position: str, winner_id: str) -> None:
    record = parse(
        PairwiseRecord,
        pairwise_record_dict(winner_position=position, winner_response_id=winner_id),
    )
    assert record.winner_response_id == winner_id


# ---------------------------------------------------------------------------
# Naming and pricing helpers
# ---------------------------------------------------------------------------


def test_make_response_id() -> None:
    assert make_response_id("py_01", "gpt-x", None) == "py_01__gpt-x"
    assert make_response_id("py_01", "gpt-x", "verbose_wrong") == "py_01__verbose_wrong"


def test_sanitize_model_name() -> None:
    assert sanitize_model_name("models/gemini 2.5:pro") == "models-gemini-2.5-pro"
    assert sanitize_model_name("claude-x_1.0") == "claude-x_1.0"


def test_pricing_cost_and_fail_fast() -> None:
    table = parse(
        PricingTable,
        {"models": {"judge-a": {"input_usd_per_mtok": 3.0, "output_usd_per_mtok": 15.0}}},
    )
    assert table.cost_usd("judge-a", 1_000_000, 100_000) == pytest.approx(4.5)
    assert table.missing(["judge-a", "judge-b"]) == ["judge-b"]
    table.require(["judge-a"])
    with pytest.raises(ValueError, match="judge-b"):
        table.require(["judge-a", "judge-b"])
    with pytest.raises(ValueError):
        table.cost_usd("judge-b", 1, 1)
