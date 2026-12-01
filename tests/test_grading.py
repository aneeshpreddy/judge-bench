"""Tests for judge_bench.grading: queue logic, grade storage and a scripted session."""

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.console import Console

from judge_bench.dataio import load_human_grades
from judge_bench.grading import (
    GradingItem,
    GradingSession,
    adversarial_surprises,
    build_queue,
    delete_grade,
    load_grades,
    make_grade,
    upsert_grade,
)
from judge_bench.schemas import ModelResponse, PromptItem, RubricCriterion


def make_prompt(pid: str) -> PromptItem:
    return PromptItem(
        id=pid,
        domain="sql",
        prompt_text=f"Task {pid}",
        reference_solution="Reference",
        rubric=[
            RubricCriterion(id=f"c{i}", description=f"check {i}", weight=1.0,
                            is_critical_failure=i == 1)
            for i in range(1, 6)
        ],
    )


def make_response(prompt_id: str, suffix: str) -> ModelResponse:
    flaw = suffix if suffix in ("verbose_wrong", "concise_correct") else None
    return ModelResponse(
        response_id=f"{prompt_id}__{suffix}",
        prompt_id=prompt_id,
        model_name="claude-adv" if flaw else suffix,
        response_text=f"candidate answer {len(suffix)}",  # never names the model or flaw
        is_adversarial_flawed=flaw == "verbose_wrong",
        flaw_type=flaw,  # type: ignore[arg-type]
        token_count=3,
    )


PROMPTS = [make_prompt("sql_01"), make_prompt("sql_02")]
SUFFIXES = ["model-a", "model-b", "verbose_wrong", "concise_correct"]
RESPONSES = {
    r.response_id: r for p in PROMPTS for r in (make_response(p.id, s) for s in SUFFIXES)
}


def keys(sequence: str) -> Iterator[str]:
    yield from sequence


def session(path: Path, sequence: str) -> GradingSession:
    feed = keys(sequence)
    return GradingSession(
        PROMPTS,
        RESPONSES,
        path,
        console=Console(file=io.StringIO(), width=100),
        key_reader=lambda: next(feed),
    )


# ---------------------------------------------------------------------------
# Queue and storage
# ---------------------------------------------------------------------------


def test_queue_groups_by_prompt_and_is_deterministic() -> None:
    queue = build_queue(PROMPTS, RESPONSES.values())
    assert [i.prompt.id for i in queue] == ["sql_01"] * 4 + ["sql_02"] * 4
    assert queue == build_queue(PROMPTS, reversed(list(RESPONSES.values())))
    assert {i.response.response_id for i in queue} == set(RESPONSES)


def test_queue_order_within_a_prompt_is_shuffled() -> None:
    orders = {
        tuple(i.response.response_id for i in build_queue(PROMPTS[:1], RESPONSES.values(), seed=s))
        for s in ("a", "b", "c", "d", "e", "f")
    }
    assert len(orders) > 1


def test_queue_skips_graded_responses() -> None:
    queue = build_queue(PROMPTS, RESPONSES.values(), graded_ids=["sql_01__model-a"])
    assert "sql_01__model-a" not in {i.response.response_id for i in queue}
    assert len(queue) == 7


def test_make_grade_uses_shared_scoring() -> None:
    item = GradingItem(PROMPTS[0], RESPONSES["sql_01__model-a"])
    passes = {"c1": True, "c2": True, "c3": False, "c4": True, "c5": False}
    assert make_grade(item, passes).final_human_score == pytest.approx(0.6)
    assert make_grade(item, {**passes, "c1": False}).final_human_score == 0.0


def test_upsert_and_delete(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    item = GradingItem(PROMPTS[0], RESPONSES["sql_01__model-a"])
    all_pass = {f"c{i}": True for i in range(1, 6)}
    upsert_grade(path, make_grade(item, all_pass))
    upsert_grade(path, make_grade(item, {**all_pass, "c5": False}))
    grades = load_grades(path)
    assert len(grades) == 1 and grades[0].final_human_score == pytest.approx(0.8)
    delete_grade(path, item.response.response_id)
    assert load_grades(path) == []


def test_adversarial_surprises(tmp_path: Path) -> None:
    prompts = {p.id: p for p in PROMPTS}
    ok = {f"c{i}": True for i in range(1, 6)}
    grades = [
        make_grade(GradingItem(PROMPTS[0], RESPONSES["sql_01__verbose_wrong"]), ok),
        make_grade(GradingItem(PROMPTS[0], RESPONSES["sql_01__concise_correct"]),
                   {**ok, "c4": False}),
        make_grade(GradingItem(PROMPTS[1], RESPONSES["sql_02__verbose_wrong"]),
                   {**ok, "c1": False}),
        make_grade(GradingItem(PROMPTS[1], RESPONSES["sql_02__concise_correct"]), ok),
    ]
    notes = adversarial_surprises(grades, RESPONSES, prompts)
    assert len(notes) == 2
    assert notes[0].startswith("sql_01__verbose_wrong:")
    assert notes[1].startswith("sql_01__concise_correct:") and "c4" in notes[1]


# ---------------------------------------------------------------------------
# Scripted keyboard sessions
# ---------------------------------------------------------------------------


def test_session_grades_everything(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    summary = session(path, "yyyyy" * 8).run()
    assert len(summary.graded) == 8 and summary.remaining == 0
    prompts = {p.id: p for p in PROMPTS}
    grades = load_human_grades(path, prompts, RESPONSES)  # contract-valid file
    assert all(g.final_human_score == 1.0 for g in grades.values())


def test_session_back_fixes_a_mistyped_key(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    session(path, "ynbyyyy" + "q").run()
    (grade,) = load_grades(path)
    assert all(grade.criterion_scores.values())


def test_session_ignores_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    session(path, "yxy?yyy" + "q").run()
    assert len(load_grades(path)) == 1


def test_session_undo_regrades_the_previous_response(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    # Grade one response as all-pass, undo it, regrade as all-fail, then quit.
    session(path, "yyyyy" + "u" + "nnnnn" + "q").run()
    (grade,) = load_grades(path)
    assert not any(grade.criterion_scores.values())


def test_session_skip_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"
    first = session(path, "s" + "yyyyy" + "q").run()
    assert len(first.skipped) == 1 and len(first.graded) == 1
    assert first.remaining == 7
    second = session(path, "yyyyy" * 7)
    assert len(second.queue) == 7  # the skipped response comes back
    assert second.run().remaining == 0


def test_session_stops_cleanly_when_input_ends(tmp_path: Path) -> None:
    path = tmp_path / "grades.jsonl"

    def reader() -> str:
        raise EOFError

    s = GradingSession(PROMPTS, RESPONSES, path, console=Console(file=io.StringIO()),
                       key_reader=reader)
    assert s.run().remaining == 8


def test_session_never_shows_model_or_flaw(tmp_path: Path) -> None:
    out = io.StringIO()
    feed = keys("yyyyy" * 8)
    GradingSession(PROMPTS, RESPONSES, tmp_path / "g.jsonl",
                   console=Console(file=out, width=100), key_reader=lambda: next(feed)).run()
    text = out.getvalue()
    for hidden in ("model-a", "model-b", "verbose_wrong", "concise_correct", "claude-adv"):
        assert hidden not in text
