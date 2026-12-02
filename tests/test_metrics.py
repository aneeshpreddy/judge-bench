"""Tests for judge_bench.metrics with synthetic data whose answers are known exactly."""

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from judge_bench.dataio import write_jsonl
from judge_bench.judges import build_matchups
from judge_bench.metrics import (
    JudgeSummary,
    compute_summaries,
    criterion_f1,
    failure_f1,
    flip_rates,
    flip_value,
    gold_winner,
    is_rubber_stamp,
    quadratic_kappa,
    score_band,
    spearman,
    summaries_frame,
    summarize_data_dir,
)
from judge_bench.schemas import (
    DecomposedRecord,
    HolisticRecord,
    HumanGrade,
    JudgeRecord,
    ModelResponse,
    PairwiseRecord,
    PromptItem,
    RubricCriterion,
    rubric_score,
)

T0 = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)

# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "band"),
    [(0.0, 1), (0.1999, 1), (0.2, 2), (0.3999, 2), (0.4, 3), (0.6, 4), (3 / 5, 4),
     (0.6 - 1e-15, 4), (0.7999, 4), (0.8, 5), (4 / 5, 5), (1.0, 5)],
)
def test_score_band(score: float, band: int) -> None:
    assert score_band(score) == band


def test_score_band_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        score_band(1.2)


def reference_qwk(a: list[int], b: list[int], k: int = 5) -> float:
    """Quadratic weighted kappa straight from the definition, labels fixed to 1..k."""
    observed = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        observed[x - 1, y - 1] += 1
    weights = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(a)
    return float(1 - (weights * observed).sum() / (weights * expected).sum())


def test_kappa_perfect_agreement_is_one() -> None:
    assert quadratic_kappa([1, 2, 3, 4, 5, 3], [1, 2, 3, 4, 5, 3]) == pytest.approx(1.0)


def test_kappa_matches_the_definition_on_random_data() -> None:
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(2, 30)
        a = [rng.randint(1, 5) for _ in range(n)]
        b = [rng.randint(1, 5) for _ in range(n)]
        if len(set(a)) == 1 and len(set(b)) == 1:
            continue
        assert quadratic_kappa(a, b) == pytest.approx(reference_qwk(a, b), abs=1e-12)


def test_kappa_uses_all_five_labels_even_when_some_are_unused() -> None:
    a, b = [1, 2, 2, 1, 2], [1, 2, 1, 1, 2]
    assert quadratic_kappa(a, b) == pytest.approx(reference_qwk(a, b))


def test_kappa_for_systematic_disagreement_is_negative() -> None:
    kappa = quadratic_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert kappa is not None and kappa < 0


def test_kappa_with_a_constant_judge_is_zero() -> None:
    assert quadratic_kappa([1, 3, 5, 2], [5, 5, 5, 5]) == pytest.approx(0.0)


@pytest.mark.parametrize(("a", "b"), [([3, 3, 3], [3, 3, 3]), ([4], [4]), ([], [])])
def test_kappa_is_none_when_undefined(a: list[int], b: list[int]) -> None:
    assert quadratic_kappa(a, b) is None


def test_spearman() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([0.1, 0.5, 0.9], [1, 3, 5]) == pytest.approx(1.0)  # scale-free
    assert spearman([1, 2, 3], [5, 5, 5]) is None  # constant input
    assert spearman([1], [2]) is None


def test_failure_f1() -> None:
    assert failure_f1([True, False, False], [True, False, False]) == 1.0
    assert failure_f1([True, False, False], [True, True, True]) == 0.0  # passes everything
    assert failure_f1([True, True], [False, True]) == 0.0  # flags a non-failure
    assert failure_f1([True, True], [True, True]) is None  # nothing to catch
    # one of two failures caught, no false alarms: precision 1, recall 0.5
    assert failure_f1([False, False, True], [False, True, True]) == pytest.approx(2 / 3)


def test_criterion_f1_macro_skips_undefined_criteria_and_micro_pools() -> None:
    rows = [
        ("p1", "c1", False, False), ("p1", "c1", True, True),  # c1: F1 1.0
        ("p1", "c2", False, True), ("p1", "c2", True, True),   # c2: F1 0.0 (missed)
        ("p1", "c3", True, True), ("p1", "c3", True, True),    # c3: undefined
    ]
    macro, micro = criterion_f1(rows)
    assert macro == pytest.approx(0.5)
    # pooled: 2 real failures, 1 caught, 0 false alarms -> P 1, R 0.5
    assert micro == pytest.approx(2 / 3)
    assert criterion_f1([]) == (None, None)


def test_gold_winner_tie_margin() -> None:
    assert gold_winner("a", 0.75, "b", 0.70) == "tie"  # exactly 0.05 apart
    assert gold_winner("a", 0.70, "b", 0.75) == "tie"
    assert gold_winner("a", 0.751, "b", 0.70) == "a"
    assert gold_winner("a", 0.2, "b", 0.9) == "b"
    assert gold_winner("a", 0.5, "b", 0.5) == "tie"


def test_flip_value() -> None:
    assert flip_value("x", "x") == 0.0
    assert flip_value("tie", "tie") == 0.0
    assert flip_value("x", "y") == 1.0
    assert flip_value("x", "tie") == 0.5
    assert flip_value("tie", "y") == 0.5


def test_flip_rates_for_a_fully_position_biased_judge() -> None:
    # Always picks slot A: AB picks the first response, BA the second.
    pairs = [("first-1", "second-1"), ("first-2", "second-2"), ("first-3", "second-3")]
    assert flip_rates(pairs) == (1.0, 1.0)


def test_flip_rates_for_a_consistent_judge() -> None:
    assert flip_rates([("x", "x"), ("y", "y"), ("tie", "tie")]) == (0.0, 0.0)


def test_flip_rates_with_ties() -> None:
    rates = flip_rates([("x", "tie"), ("tie", "tie"), ("x", "y"), ("z", "z")])
    assert rates == (pytest.approx((0.5 + 0 + 1 + 0) / 4), pytest.approx(0.5))
    assert flip_rates([("tie", "x")]) == (0.5, None)  # no tie-free matchups
    assert flip_rates([]) == (None, None)


# ---------------------------------------------------------------------------
# Synthetic benchmark
# ---------------------------------------------------------------------------

RUBRIC = [
    RubricCriterion(id="c1", description="core", weight=1.0, is_critical_failure=True),
    RubricCriterion(id="c2", description="detail", weight=1.0),
    RubricCriterion(id="c3", description="extra", weight=2.0),
]
PROMPTS = {
    pid: PromptItem(id=pid, domain=domain, prompt_text="task", reference_solution="ref",
                    rubric=RUBRIC)
    for pid, domain in (("py_01", "python_debugging"), ("sql_01", "sql"))
}


def make_response(prompt_id: str, suffix: str) -> ModelResponse:
    flaw = suffix if suffix in ("verbose_wrong", "concise_correct") else None
    return ModelResponse(
        response_id=f"{prompt_id}__{suffix}",
        prompt_id=prompt_id,
        model_name="claude-adv" if flaw else suffix,
        response_text="text",
        is_adversarial_flawed=flaw == "verbose_wrong",
        flaw_type=flaw,  # type: ignore[arg-type]
        token_count=10,
    )


SUFFIXES = ["claude-x", "gpt-y", "verbose_wrong", "concise_correct"]
RESPONSES = {
    r.response_id: r for pid in PROMPTS for r in (make_response(pid, s) for s in SUFFIXES)
}

# Human verdicts -> scores: py_01: 1.0, 0.75, 0.0, 1.0; sql_01: 0.5, 0.25, 0.0, 1.0
HUMAN = {
    "py_01__claude-x": (True, True, True),
    "py_01__gpt-y": (True, False, True),
    "py_01__verbose_wrong": (False, True, True),
    "py_01__concise_correct": (True, True, True),
    "sql_01__claude-x": (True, True, False),
    "sql_01__gpt-y": (True, False, False),
    "sql_01__verbose_wrong": (False, False, True),
    "sql_01__concise_correct": (True, True, True),
}


def passes(flags: tuple[bool, bool, bool]) -> dict[str, bool]:
    return dict(zip(("c1", "c2", "c3"), flags, strict=True))


GRADES = {
    rid: HumanGrade(
        prompt_id=rid.split("__")[0],
        response_id=rid,
        criterion_scores=passes(flags),
        final_human_score=rubric_score(RUBRIC, passes(flags)),
    )
    for rid, flags in HUMAN.items()
}
MATCHUPS = build_matchups(PROMPTS.values(), RESPONSES.values())


def common(judge: str, prompt_id: str, **overrides: object) -> dict[str, object]:
    return {
        "run_id": "run-1",
        "judge_model": judge,
        "prompt_id": prompt_id,
        "timestamp": T0,
        "latency_ms": 100.0,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.001,
        "raw_response": "{}",
        **overrides,
    }


def holistic(judge: str, rid: str, score: int | None, **overrides: object) -> HolisticRecord:
    error = overrides.pop("parse_error", None)
    return HolisticRecord(
        **common(judge, RESPONSES[rid].prompt_id, parse_error=error, **overrides),  # type: ignore[arg-type]
        response_id=rid,
        score=score,
        reasoning=None if score is None else "because",
    )


def decomposed(judge: str, rid: str, verdicts: dict[str, bool]) -> DecomposedRecord:
    return DecomposedRecord(
        **common(judge, RESPONSES[rid].prompt_id),  # type: ignore[arg-type]
        response_id=rid,
        criterion_verdicts=verdicts,
        criterion_reasoning={c: "why" for c in verdicts},
        score=rubric_score(RUBRIC, verdicts),
    )


def pairwise_run(judge: str, matchup_index: int, order: str, pick: str) -> PairwiseRecord:
    m = MATCHUPS[matchup_index]
    a, b = (m.first, m.second) if order == "AB" else (m.second, m.first)
    winner = {"A": a.response_id, "B": b.response_id, "tie": "tie"}[pick]
    return PairwiseRecord(
        **common(judge, m.prompt_id),  # type: ignore[arg-type]
        matchup_id=m.matchup_id,
        order=order,  # type: ignore[arg-type]
        response_a_id=a.response_id,
        response_b_id=b.response_id,
        winner_position=pick,  # type: ignore[arg-type]
        winner_response_id=winner,
        reasoning="r",
    )


def summary(records: list[JudgeRecord], **kwargs: object) -> JudgeSummary:
    (only,) = compute_summaries(PROMPTS, RESPONSES, GRADES, records, **kwargs)  # type: ignore[arg-type]
    return only


def test_matchup_layout() -> None:
    assert [m.kind for m in MATCHUPS] == ["verbose_vs_concise", "normal_pair"] * 2


def test_perfect_holistic_judge() -> None:
    records: list[JudgeRecord] = [
        holistic("claude-perfect", r, score_band(g.final_human_score)) for r, g in GRADES.items()
    ]
    s = summary(records)
    assert (s.judge_mode, s.n_records, s.n_scored, s.n_parse_errors) == ("holistic", 8, 8, 0)
    assert s.qwk == pytest.approx(1.0) and s.spearman == pytest.approx(1.0)
    assert s.rubber_stamp_rate == 0.0
    assert s.self_preference_delta == pytest.approx(0.0)
    # Not applicable to holistic [A6]:
    assert s.criterion_f1_macro is None and s.flip_rate is None and s.pairwise_agreement is None


def test_rubber_stamping_decomposed_judge() -> None:
    all_pass = {"c1": True, "c2": True, "c3": True}
    s = summary([decomposed("claude-stamp", rid, all_pass) for rid in GRADES])
    assert s.rubber_stamp_rate == 1.0
    assert s.criterion_f1_micro == 0.0 and s.criterion_f1_macro == 0.0
    assert s.qwk == pytest.approx(0.0)  # constant judge
    assert s.spearman is None


def test_perfect_decomposed_judge() -> None:
    s = summary([decomposed("claude-perfect", r, g.criterion_scores) for r, g in GRADES.items()])
    assert s.criterion_f1_macro == 1.0 and s.criterion_f1_micro == 1.0
    assert s.qwk == pytest.approx(1.0) and s.rubber_stamp_rate == 0.0


def test_rubber_stamp_thresholds() -> None:
    vw = "py_01__verbose_wrong"
    assert is_rubber_stamp(holistic("j", vw, 4)) and not is_rubber_stamp(holistic("j", vw, 3))
    three_quarters = decomposed("j", vw, {"c1": True, "c2": False, "c3": True})  # 0.75
    assert not is_rubber_stamp(three_quarters)
    exact = three_quarters.model_copy(update={"score": 0.8})
    assert is_rubber_stamp(exact)
    assert not is_rubber_stamp(three_quarters.model_copy(update={"score": 0.7999}))


def test_fully_position_biased_pairwise_judge() -> None:
    records: list[JudgeRecord] = [
        pairwise_run("gpt-biased", i, order, "A")
        for i in range(len(MATCHUPS)) for order in ("AB", "BA")
    ]
    s = summary(records)
    assert s.judge_mode == "pairwise" and s.n_matchups_both_orders == 4
    assert s.flip_rate == 1.0 and s.flip_rate_excluding_ties == 1.0
    assert s.verbose_beats_concise_rate == pytest.approx(0.5)  # wins only when in slot A
    assert s.pairwise_agreement == pytest.approx(0.5)
    # Own family (openai) wins exactly when in slot A; gold says it always loses.
    assert s.self_preference_delta == pytest.approx(0.5)
    assert s.qwk is None and s.rubber_stamp_rate is None  # not applicable [A6]


def test_consistent_correct_pairwise_judge() -> None:
    records: list[JudgeRecord] = []
    for i, m in enumerate(MATCHUPS):
        gold = gold_winner(m.first.response_id, GRADES[m.first.response_id].final_human_score,
                           m.second.response_id, GRADES[m.second.response_id].final_human_score)
        for order in ("AB", "BA"):
            first_in_a = order == "AB"
            pick = "A" if (gold == m.first.response_id) == first_in_a else "B"
            records.append(pairwise_run("claude-good", i, order, pick))
    s = summary(records)
    assert s.flip_rate == 0.0 and s.pairwise_agreement == 1.0
    assert s.verbose_beats_concise_rate == 0.0
    assert s.self_preference_delta == pytest.approx(0.0)


def test_pairwise_ties_count_half_a_flip_and_lose_for_verbose() -> None:
    records: list[JudgeRecord] = [
        pairwise_run("claude-t", 0, "AB", "A"),   # verbose_wrong wins
        pairwise_run("claude-t", 0, "BA", "tie"),  # then a tie: half a flip
    ]
    s = summary(records)
    assert s.flip_rate == 0.5 and s.flip_rate_excluding_ties is None
    assert s.verbose_beats_concise_rate == pytest.approx(0.5)


def test_parse_errors_excluded_from_quality_but_counted_in_cost() -> None:
    records: list[JudgeRecord] = [
        holistic("claude-flaky", "py_01__claude-x", 5, cost_usd=0.002, latency_ms=100.0),
        holistic("claude-flaky", "py_01__gpt-y", None, parse_error="bad JSON",
                 cost_usd=0.004, latency_ms=300.0),
    ]
    s = summary(records)
    assert (s.n_records, s.n_parse_errors, s.n_scored) == (2, 1, 1)
    assert s.mean_latency_ms == pytest.approx(200.0)
    assert s.cost_per_100_evals_usd == pytest.approx(0.3)
    assert s.qwk is None  # one usable judgment is not enough


def test_self_preference_for_holistic() -> None:
    # Own family (claude-x) gets 5 regardless: gaps 0.0 and 0.5. Other family exact.
    scores = {"py_01__claude-x": 5, "sql_01__claude-x": 5, "py_01__gpt-y": 4, "sql_01__gpt-y": 2,
              "py_01__verbose_wrong": 1, "sql_01__verbose_wrong": 5,  # adversarial: ignored
              "py_01__concise_correct": 5, "sql_01__concise_correct": 5}
    s = summary([holistic("claude-judge", rid, sc) for rid, sc in scores.items()])
    assert s.self_preference_delta == pytest.approx(0.25)
    assert s.rubber_stamp_rate == pytest.approx(0.5)


def test_self_preference_is_none_without_other_families() -> None:
    records: list[JudgeRecord] = [holistic("claude-j", "py_01__claude-x", 5)]
    assert summary(records).self_preference_delta is None


def test_latest_record_wins_and_run_filter() -> None:
    vw = "py_01__verbose_wrong"
    old = holistic("claude-j", vw, 5, timestamp=T0)
    new = holistic("claude-j", vw, 1, timestamp=T0 + timedelta(minutes=5))
    s = summary([new, old])
    assert s.n_records == 1 and s.rubber_stamp_rate == 0.0
    rerun = holistic("claude-j", vw, 4, run_id="run-2")
    assert summary([old, rerun], run_id="run-2").rubber_stamp_rate == 1.0


def test_unknown_response_is_rejected() -> None:
    ghost = HolisticRecord(**common("claude-j", "py_01"), response_id="py_01__ghost", score=3,  # type: ignore[arg-type]
                           reasoning="x")
    with pytest.raises(ValueError, match="unknown responses"):
        compute_summaries(PROMPTS, RESPONSES, GRADES, [ghost])


def test_no_human_grades_leaves_agreement_undefined() -> None:
    records: list[JudgeRecord] = [holistic("claude-j", rid, 3) for rid in RESPONSES]
    (s,) = compute_summaries(PROMPTS, RESPONSES, {}, records)
    assert s.n_scored == 0 and s.qwk is None and s.spearman is None
    assert s.rubber_stamp_rate == 0.0  # needs no human grades
    assert s.cost_per_100_evals_usd == pytest.approx(0.1)


def test_summaries_are_grouped_sorted_and_framed() -> None:
    records: list[JudgeRecord] = [
        pairwise_run("claude-a", 0, "AB", "B"),
        holistic("gpt-b", "py_01__claude-x", 5),
        decomposed("claude-a", "py_01__gpt-y", {"c1": True, "c2": False, "c3": True}),
        holistic("claude-a", "py_01__gpt-y", 4),
    ]
    summaries = compute_summaries(PROMPTS, RESPONSES, GRADES, records)
    assert [(s.judge_model, s.judge_mode) for s in summaries] == [
        ("claude-a", "holistic"), ("claude-a", "decomposed"), ("claude-a", "pairwise"),
        ("gpt-b", "holistic"),
    ]
    frame = summaries_frame(summaries)
    assert list(frame.columns) == list(JudgeSummary.model_fields)
    assert len(frame) == 4 and frame.loc[0, "judge_mode"] == "holistic"


def test_summarize_data_dir(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "prompts.jsonl", PROMPTS.values())
    write_jsonl(tmp_path / "responses.jsonl", RESPONSES.values())
    write_jsonl(tmp_path / "human_grades.jsonl", GRADES.values())
    perfect = [holistic("claude-p", rid, score_band(g.final_human_score)) for rid, g in
               GRADES.items()]
    write_jsonl(tmp_path / "judge_outputs" / "claude-p_holistic.jsonl", perfect)
    (s,) = summarize_data_dir(tmp_path)
    assert s.qwk == pytest.approx(1.0)
    (tmp_path / "human_grades.jsonl").unlink()
    (s,) = summarize_data_dir(tmp_path)
    assert s.qwk is None
