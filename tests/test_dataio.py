"""Tests for judge_bench.dataio: JSONL/YAML loading and cross-file checks."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from judge_bench.dataio import (
    DataFileError,
    count_tokens,
    judge_output_path,
    load_human_grades,
    load_pricing,
    load_prompts,
    load_responses,
    read_jsonl,
    read_judge_records,
    write_jsonl,
)
from judge_bench.schemas import (
    HolisticRecord,
    ModelResponse,
    PairwiseRecord,
    PromptItem,
)

DATA = Path(__file__).resolve().parent / "fixtures"  # small, hand-checked data set
CONFIG = Path(__file__).resolve().parent.parent / "config"


def write_lines(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------


def test_fixture_files_load_consistently(caplog: pytest.LogCaptureFixture) -> None:
    prompts = load_prompts(DATA / "prompts.jsonl")
    responses = load_responses(DATA / "responses.jsonl", prompts)
    with caplog.at_level(logging.WARNING):
        grades = load_human_grades(DATA / "human_grades.jsonl", prompts, responses)
    assert caplog.records == []  # stored final_human_score values are correct
    assert {p.domain for p in prompts.values()} <= {"python_debugging", "stem_math", "sql"}
    assert {r.flaw_type for r in responses.values()} == {"verbose_wrong", "concise_correct"}
    assert set(grades) == set(responses)


def test_fixture_token_counts_match_tokenizer() -> None:
    for response in read_jsonl(DATA / "responses.jsonl", ModelResponse):
        assert response.token_count == count_tokens(response.response_text)


def test_shipped_pricing_file_loads() -> None:
    load_pricing(CONFIG / "pricing.yaml")


# ---------------------------------------------------------------------------
# Generic JSONL
# ---------------------------------------------------------------------------


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    src = read_jsonl(DATA / "prompts.jsonl", PromptItem)
    path = tmp_path / "p.jsonl"
    path.write_text("\n" + src[0].model_dump_json() + "\n\n   \n", encoding="utf-8")
    assert read_jsonl(path, PromptItem) == [src[0]]


def test_read_jsonl_error_names_file_and_line(tmp_path: Path) -> None:
    good = read_jsonl(DATA / "prompts.jsonl", PromptItem)[0].model_dump_json()
    path = tmp_path / "p.jsonl"
    path.write_text(good + "\n" + '{"id": "broken"}\n', encoding="utf-8")
    with pytest.raises(DataFileError, match=rf"{path.name}:2:"):
        read_jsonl(path, PromptItem)


def test_read_jsonl_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(DataFileError, match=":1:"):
        read_jsonl(path, PromptItem)


def test_judge_records_round_trip(tmp_path: Path) -> None:
    common = {
        "run_id": "run-1",
        "judge_model": "judge-a",
        "prompt_id": "py_01",
        "timestamp": datetime(2026, 12, 1, tzinfo=UTC),
        "latency_ms": 10.0,
        "input_tokens": 1,
        "output_tokens": 1,
        "cost_usd": 0.0,
        "raw_response": "{}",
    }
    records = [
        HolisticRecord(response_id="py_01__x", score=3, reasoning="ok", **common),
        PairwiseRecord(
            matchup_id="m1",
            order="BA",
            response_a_id="py_01__x",
            response_b_id="py_01__y",
            parse_error="unparseable",
            **common,
        ),
    ]
    path = tmp_path / "out" / "records.jsonl"
    write_jsonl(path, records)
    assert read_judge_records(path) == records


def test_judge_output_path_sanitizes_model_name(tmp_path: Path) -> None:
    path = judge_output_path(tmp_path, "models/gemini:pro", "pairwise")
    assert path == tmp_path / "models-gemini-pro_pairwise.jsonl"


# ---------------------------------------------------------------------------
# Cross-file checks
# ---------------------------------------------------------------------------


@pytest.fixture
def prompts() -> dict[str, PromptItem]:
    return load_prompts(DATA / "prompts.jsonl")


@pytest.fixture
def responses(prompts: dict[str, PromptItem]) -> dict[str, ModelResponse]:
    return load_responses(DATA / "responses.jsonl", prompts)


def test_duplicate_prompt_ids_rejected(tmp_path: Path) -> None:
    line = (DATA / "prompts.jsonl").read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "p.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(DataFileError, match="duplicate prompt id"):
        load_prompts(path)


def test_response_with_unknown_prompt_rejected(
    tmp_path: Path, prompts: dict[str, PromptItem]
) -> None:
    row = {
        "response_id": "sql_99__m",
        "prompt_id": "sql_99",
        "model_name": "m",
        "response_text": "SELECT 1;",
        "is_adversarial_flawed": False,
        "flaw_type": None,
        "token_count": 3,
    }
    with pytest.raises(DataFileError, match="unknown prompt_id"):
        load_responses(write_lines(tmp_path / "r.jsonl", [row]), prompts)


def test_human_score_is_recomputed_with_warning(
    tmp_path: Path,
    prompts: dict[str, PromptItem],
    responses: dict[str, ModelResponse],
    caplog: pytest.LogCaptureFixture,
) -> None:
    row = {
        "prompt_id": "py_01",
        "response_id": "py_01__concise_correct",
        "criterion_scores": {"c1": True, "c2": True, "c3": False},
        "final_human_score": 0.5,  # rubric gives (1 + 2) / 4 = 0.75
    }
    with caplog.at_level(logging.WARNING):
        grades = load_human_grades(write_lines(tmp_path / "h.jsonl", [row]), prompts, responses)
    assert grades["py_01__concise_correct"].final_human_score == pytest.approx(0.75)
    assert "using 0.75" in caplog.text


def test_human_grade_must_cover_rubric_exactly(
    tmp_path: Path, prompts: dict[str, PromptItem], responses: dict[str, ModelResponse]
) -> None:
    row = {
        "prompt_id": "py_01",
        "response_id": "py_01__concise_correct",
        "criterion_scores": {"c1": True, "c2": True},
        "final_human_score": 0.75,
    }
    with pytest.raises(DataFileError, match="missing"):
        load_human_grades(write_lines(tmp_path / "h.jsonl", [row]), prompts, responses)


def test_human_grade_for_unknown_response_rejected(
    tmp_path: Path, prompts: dict[str, PromptItem], responses: dict[str, ModelResponse]
) -> None:
    row = {
        "prompt_id": "py_01",
        "response_id": "py_01__nobody",
        "criterion_scores": {"c1": True, "c2": True, "c3": True},
        "final_human_score": 1.0,
    }
    with pytest.raises(DataFileError, match="unknown response_id"):
        load_human_grades(write_lines(tmp_path / "h.jsonl", [row]), prompts, responses)


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


def test_load_pricing_accepts_yaml_integers(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "models:\n  judge-a:\n    input_usd_per_mtok: 3\n    output_usd_per_mtok: 15.5\n",
        encoding="utf-8",
    )
    table = load_pricing(path)
    assert table.cost_usd("judge-a", 2_000_000, 0) == pytest.approx(6.0)


def test_load_pricing_rejects_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text("models:\n  judge-a:\n    input_usd_per_mtok: cheap\n", encoding="utf-8")
    with pytest.raises(DataFileError, match="pricing.yaml"):
        load_pricing(path)
