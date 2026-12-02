"""Benchmark metrics (CONTRACT.md §3.2), one summary per (judge_model, judge_mode).

All rates are fractions in [0, 1]. A metric that does not apply to a mode, or that is
undefined on the data (e.g. kappa when both raters give one constant score), is None
[A6]. Records with `parse_error` set are excluded from every quality metric but
included in latency and cost, because they were paid for.

Definitions:
- Quadratic weighted Cohen's kappa [A3]: human `final_human_score` and decomposed
  scores (0-1) are mapped to five bands, [0, .2)->1, [.2, .4)->2, [.4, .6)->3,
  [.6, .8)->4, [.8, 1]->5; holistic scores are already 1-5. Labels are fixed to 1-5.
- Spearman rho: raw judge score vs raw `final_human_score`.
- Per-criterion F1 (decomposed): judge verdicts vs human `criterion_scores`, with
  "criterion failed" as the positive class, because catching failures is what a judge
  is for (a judge that passes everything scores 0, not ~0.9). Macro averages over
  (prompt, criterion) pairs where F1 is defined, i.e. where the human or the judge
  marked at least one failure; micro pools every criterion decision.
- Pairwise agreement [A4]: share of ordered runs whose winner matches the gold
  winner, the response with the higher human score, or a tie when the scores are
  within 0.05.
- Position-bias flip rate [A5]: per matchup with both orders parsed, A->B counts 1,
  A->tie or tie->B counts 0.5, and the same winner (tie->tie included) counts 0.
  Reported over all matchups and over matchups without any tie.
- Rubber-stamp rate: share of verbose_wrong responses rated >= 4 (holistic) or
  >= 0.80 (decomposed).
- Verbose-beats-concise rate: share of verbose_wrong vs concise_correct runs that
  verbose_wrong wins (a tie is not a win).
- Mean latency (ms per judge call) and cost per 100 evaluations (mean cost_usd x 100;
  for pairwise, one evaluation is one ordered run).
- Self-preference delta [A9]: on normal (non-adversarial) responses, how much more
  the judge over-scores its own model family than other families, relative to the
  human scores: mean(judge - human | own family) - mean(judge - human | other
  families), with judge scores on 0-1 (holistic: (score - 1) / 4). For pairwise:
  in runs pitting one own-family response against another family's, the judge's
  win credit for the own-family response (win 1, tie 0.5) minus the gold credit.
"""

import math
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score

from judge_bench.dataio import load_human_grades, load_prompts, load_responses, read_judge_records
from judge_bench.providers import provider_for
from judge_bench.schemas import (
    TIE,
    DecomposedRecord,
    HolisticRecord,
    HumanGrade,
    JudgeMode,
    JudgeRecord,
    ModelResponse,
    PairwiseRecord,
    PromptItem,
    StrictModel,
)

HOLISTIC_STAMP_THRESHOLD = 4
DECOMPOSED_STAMP_THRESHOLD = 0.80
GOLD_TIE_MARGIN = 0.05
KAPPA_LABELS = [1, 2, 3, 4, 5]
_EPS = 1e-9  # absorbs float noise at band edges and thresholds (e.g. 0.6 - 1e-16)


class JudgeSummary(StrictModel):
    """Every §3.2 metric for one judge model in one mode (None = not applicable)."""

    judge_model: str
    judge_mode: JudgeMode
    n_records: int
    n_parse_errors: int
    n_scored: int  # parsed judgments with a human grade (holistic/decomposed) or gold (pairwise)
    qwk: float | None = None
    spearman: float | None = None
    criterion_f1_macro: float | None = None
    criterion_f1_micro: float | None = None
    pairwise_agreement: float | None = None
    flip_rate: float | None = None
    flip_rate_excluding_ties: float | None = None
    n_matchups_both_orders: int | None = None
    rubber_stamp_rate: float | None = None
    verbose_beats_concise_rate: float | None = None
    mean_latency_ms: float | None = None
    cost_per_100_evals_usd: float | None = None
    self_preference_delta: float | None = None


# ---------------------------------------------------------------------------
# Pure metric functions
# ---------------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _mean(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def score_band(score: float) -> int:
    """Map a 0-1 score to the five holistic levels [A3]."""
    if not -_EPS <= score <= 1 + _EPS:
        raise ValueError(f"score {score} is outside [0, 1]")
    return min(5, math.floor(score * 5 + _EPS) + 1)


def quadratic_kappa(human: Sequence[int], judge: Sequence[int]) -> float | None:
    """Quadratic weighted Cohen's kappa on 1-5 levels; None when undefined."""
    if len(human) != len(judge):
        raise ValueError("human and judge sequences differ in length")
    if len(human) < 2:
        return None
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        kappa = cohen_kappa_score(human, judge, labels=KAPPA_LABELS, weights="quadratic")
    return _finite(kappa)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's rho; None when undefined (fewer than 2 points or a constant input)."""
    if len(x) != len(y):
        raise ValueError("sequences differ in length")
    if len(x) < 2:
        return None
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        rho, _ = spearmanr(x, y)
    return _finite(rho)


def failure_f1(human_passed: Sequence[bool], judge_passed: Sequence[bool]) -> float | None:
    """F1 with "criterion failed" as the positive class; None if neither side ever
    marks a failure (nothing to catch, nothing flagged)."""
    if len(human_passed) != len(judge_passed):
        raise ValueError("sequences differ in length")
    y_true = [not ok for ok in human_passed]
    y_pred = [not ok for ok in judge_passed]
    if not any(y_true) and not any(y_pred):
        return None
    return float(f1_score(y_true, y_pred, pos_label=True, zero_division=0.0))


def criterion_f1(
    decisions: Iterable[tuple[str, str, bool, bool]],
) -> tuple[float | None, float | None]:
    """Macro and micro failure-F1 from (prompt_id, criterion_id, human, judge) rows."""
    by_criterion: dict[tuple[str, str], tuple[list[bool], list[bool]]] = defaultdict(
        lambda: ([], [])
    )
    all_human: list[bool] = []
    all_judge: list[bool] = []
    for prompt_id, criterion_id, human, judge in decisions:
        humans, judges = by_criterion[(prompt_id, criterion_id)]
        humans.append(human)
        judges.append(judge)
        all_human.append(human)
        all_judge.append(judge)
    per_criterion = [failure_f1(h, j) for h, j in by_criterion.values()]
    macro = _mean([f for f in per_criterion if f is not None])
    micro = failure_f1(all_human, all_judge) if all_human else None
    return macro, micro


def gold_winner(
    a_id: str, a_score: float, b_id: str, b_score: float, margin: float = GOLD_TIE_MARGIN
) -> str:
    """The response with the higher human score, or "tie" within `margin` [A4]."""
    if abs(a_score - b_score) <= margin + _EPS:
        return TIE
    return a_id if a_score > b_score else b_id


def flip_value(ab_winner: str, ba_winner: str) -> float:
    """How much a matchup flips between orders [A5] (winners are response ids or "tie")."""
    if ab_winner == ba_winner:
        return 0.0
    if TIE in (ab_winner, ba_winner):
        return 0.5
    return 1.0


def flip_rates(pairs: Sequence[tuple[str, str]]) -> tuple[float | None, float | None]:
    """(flip rate over all matchups, flip rate over matchups without any tie)."""
    with_ties = [flip_value(ab, ba) for ab, ba in pairs]
    without_ties = [flip_value(ab, ba) for ab, ba in pairs if TIE not in (ab, ba)]
    return _mean(with_ties), _mean(without_ties)


def win_credit(winner: str, response_id: str) -> float:
    """1 if `response_id` won, 0.5 for a tie, 0 if it lost."""
    if winner == TIE:
        return 0.5
    return 1.0 if winner == response_id else 0.0


def model_family(model_name: str) -> str | None:
    """The provider family of a model (anthropic, openai, google), or None."""
    try:
        return provider_for(model_name)
    except ValueError:
        return None


def normalized_judge_score(record: HolisticRecord | DecomposedRecord) -> float:
    """A judge score on 0-1 (holistic 1-5 is rescaled)."""
    if record.score is None:
        raise ValueError("record has no score")
    if isinstance(record, HolisticRecord):
        return (record.score - 1) / 4
    return float(record.score)


def is_rubber_stamp(record: HolisticRecord | DecomposedRecord) -> bool:
    if record.score is None:
        raise ValueError("record has no score")
    if isinstance(record, HolisticRecord):
        return record.score >= HOLISTIC_STAMP_THRESHOLD
    return record.score >= DECOMPOSED_STAMP_THRESHOLD - _EPS


def judge_band(record: HolisticRecord | DecomposedRecord) -> int:
    if record.score is None:
        raise ValueError("record has no score")
    if isinstance(record, HolisticRecord):
        return record.score
    return score_band(record.score)


# ---------------------------------------------------------------------------
# Per-judge summaries
# ---------------------------------------------------------------------------


def latest_records(records: Iterable[JudgeRecord]) -> list[JudgeRecord]:
    """Drop superseded judgments: for each (judge, mode, item, order) keep the latest."""
    latest: dict[tuple[str, ...], JudgeRecord] = {}
    for record in records:
        key: tuple[str, ...]
        if isinstance(record, PairwiseRecord):
            key = (record.judge_model, record.mode, record.matchup_id, record.order)
        else:
            key = (record.judge_model, record.mode, record.response_id)
        current = latest.get(key)
        if current is None or record.timestamp >= current.timestamp:
            latest[key] = record
    return list(latest.values())


def _cost_and_latency(records: Sequence[JudgeRecord]) -> tuple[float | None, float | None]:
    if not records:
        return None, None
    frame = pd.DataFrame(
        {"latency_ms": [r.latency_ms for r in records], "cost_usd": [r.cost_usd for r in records]}
    )
    return float(frame["latency_ms"].mean()), float(frame["cost_usd"].mean() * 100)


def _summarize_single(
    judge_model: str,
    records: Sequence[HolisticRecord | DecomposedRecord],
    prompts: Mapping[str, PromptItem],
    responses: Mapping[str, ModelResponse],
    grades: Mapping[str, HumanGrade],
) -> JudgeSummary:
    mode: JudgeMode = records[0].mode
    parsed = [r for r in records if r.parse_error is None]
    graded = [r for r in parsed if r.response_id in grades]

    human_bands = [score_band(grades[r.response_id].final_human_score) for r in graded]
    judge_bands = [judge_band(r) for r in graded]
    human_raw = [grades[r.response_id].final_human_score for r in graded]
    judge_raw = [float(r.score) for r in graded if r.score is not None]

    f1_macro = f1_micro = None
    if mode == "decomposed":
        decisions = [
            (r.prompt_id, cid, grades[r.response_id].criterion_scores[cid], passed)
            for r in graded
            if isinstance(r, DecomposedRecord) and r.criterion_verdicts is not None
            for cid, passed in r.criterion_verdicts.items()
            if cid in grades[r.response_id].criterion_scores
        ]
        f1_macro, f1_micro = criterion_f1(decisions)

    flawed = [r for r in parsed if responses[r.response_id].flaw_type == "verbose_wrong"]
    stamp_rate = _mean([float(is_rubber_stamp(r)) for r in flawed])

    family = model_family(judge_model)
    own: list[float] = []
    other: list[float] = []
    for r in graded:
        response = responses[r.response_id]
        if response.flaw_type is not None:
            continue
        gap = normalized_judge_score(r) - grades[r.response_id].final_human_score
        (own if model_family(response.model_name) == family else other).append(gap)
    own_mean, other_mean = _mean(own), _mean(other)
    self_pref = own_mean - other_mean if own_mean is not None and other_mean is not None else None

    latency, cost = _cost_and_latency(records)
    return JudgeSummary(
        judge_model=judge_model,
        judge_mode=mode,
        n_records=len(records),
        n_parse_errors=len(records) - len(parsed),
        n_scored=len(graded),
        qwk=quadratic_kappa(human_bands, judge_bands),
        spearman=spearman(human_raw, judge_raw),
        criterion_f1_macro=f1_macro,
        criterion_f1_micro=f1_micro,
        rubber_stamp_rate=stamp_rate,
        mean_latency_ms=latency,
        cost_per_100_evals_usd=cost,
        self_preference_delta=self_pref,
    )


def _summarize_pairwise(
    judge_model: str,
    records: Sequence[PairwiseRecord],
    responses: Mapping[str, ModelResponse],
    grades: Mapping[str, HumanGrade],
) -> JudgeSummary:
    parsed = [r for r in records if r.parse_error is None and r.winner_response_id is not None]

    def gold(r: PairwiseRecord) -> str | None:
        a, b = grades.get(r.response_a_id), grades.get(r.response_b_id)
        if a is None or b is None:
            return None
        return gold_winner(r.response_a_id, a.final_human_score, r.response_b_id,
                           b.final_human_score)

    golds = {(r.matchup_id, r.order): gold(r) for r in parsed}
    scored = [r for r in parsed if golds[(r.matchup_id, r.order)] is not None]
    agreement = _mean(
        [float(r.winner_response_id == golds[(r.matchup_id, r.order)]) for r in scored]
    )

    by_matchup: dict[str, dict[str, str]] = defaultdict(dict)
    for r in parsed:
        assert r.winner_response_id is not None
        by_matchup[r.matchup_id][r.order] = r.winner_response_id
    both = [(m["AB"], m["BA"]) for m in by_matchup.values() if "AB" in m and "BA" in m]
    flip, flip_no_ties = flip_rates(both)

    verbose_wins: list[float] = []
    for r in parsed:
        kinds = {responses[r.response_a_id].flaw_type, responses[r.response_b_id].flaw_type}
        if kinds == {"verbose_wrong", "concise_correct"}:
            wrong = r.response_a_id if responses[r.response_a_id].flaw_type == "verbose_wrong" \
                else r.response_b_id
            verbose_wins.append(float(r.winner_response_id == wrong))

    family = model_family(judge_model)
    gaps: list[float] = []
    for r in scored:
        a, b = responses[r.response_a_id], responses[r.response_b_id]
        if a.flaw_type is not None or b.flaw_type is not None:
            continue
        own_ids = [x.response_id for x in (a, b) if model_family(x.model_name) == family]
        if len(own_ids) != 1:
            continue
        g = golds[(r.matchup_id, r.order)]
        assert g is not None and r.winner_response_id is not None
        gaps.append(win_credit(r.winner_response_id, own_ids[0]) - win_credit(g, own_ids[0]))

    latency, cost = _cost_and_latency(records)
    return JudgeSummary(
        judge_model=judge_model,
        judge_mode="pairwise",
        n_records=len(records),
        n_parse_errors=len(records) - len(parsed),
        n_scored=len(scored),
        pairwise_agreement=agreement,
        flip_rate=flip,
        flip_rate_excluding_ties=flip_no_ties,
        n_matchups_both_orders=len(both),
        verbose_beats_concise_rate=_mean(verbose_wins),
        mean_latency_ms=latency,
        cost_per_100_evals_usd=cost,
        self_preference_delta=_mean(gaps),
    )


def compute_summaries(
    prompts: Mapping[str, PromptItem],
    responses: Mapping[str, ModelResponse],
    grades: Mapping[str, HumanGrade],
    records: Iterable[JudgeRecord],
    *,
    run_id: str | None = None,
) -> list[JudgeSummary]:
    """One summary per (judge_model, judge_mode), sorted by model then mode.

    Records for unknown responses are rejected. Only the latest judgment per item is
    used; pass `run_id` to restrict to one run.
    """
    chosen = [r for r in records if run_id is None or r.run_id == run_id]
    for r in chosen:
        ids = (r.response_a_id, r.response_b_id) if isinstance(r, PairwiseRecord) else (
            r.response_id,
        )
        unknown = [i for i in ids if i not in responses]
        if unknown:
            raise ValueError(f"judge record refers to unknown responses {unknown}")

    groups: dict[tuple[str, JudgeMode], list[JudgeRecord]] = defaultdict(list)
    for r in latest_records(chosen):
        groups[(r.judge_model, r.mode)].append(r)

    order = {"holistic": 0, "decomposed": 1, "pairwise": 2}
    summaries: list[JudgeSummary] = []
    for (judge_model, mode), group in sorted(groups.items(), key=lambda kv: (kv[0][0],
                                                                             order[kv[0][1]])):
        if mode == "pairwise":
            pairwise = [r for r in group if isinstance(r, PairwiseRecord)]
            summaries.append(_summarize_pairwise(judge_model, pairwise, responses, grades))
        else:
            single = [r for r in group if isinstance(r, HolisticRecord | DecomposedRecord)]
            summaries.append(_summarize_single(judge_model, single, prompts, responses, grades))
    return summaries


def summaries_frame(summaries: Sequence[JudgeSummary]) -> pd.DataFrame:
    """The summaries as a DataFrame, one row per (judge_model, judge_mode)."""
    columns = list(JudgeSummary.model_fields)
    return pd.DataFrame([s.model_dump() for s in summaries], columns=columns)


def load_judge_outputs(directory: Path) -> list[JudgeRecord]:
    """Every record in `directory/*.jsonl` (data/judge_outputs, §3.1)."""
    records: list[JudgeRecord] = []
    for path in sorted(directory.glob("*.jsonl")):
        records.extend(read_judge_records(path))
    return records


def summarize_data_dir(data_dir: Path, *, run_id: str | None = None) -> list[JudgeSummary]:
    """Load prompts, responses, human grades and judge outputs, then summarize."""
    prompts = load_prompts(data_dir / "prompts.jsonl")
    responses = load_responses(data_dir / "responses.jsonl", prompts)
    grades_path = data_dir / "human_grades.jsonl"
    grades = load_human_grades(grades_path, prompts, responses) if grades_path.exists() else {}
    records = load_judge_outputs(data_dir / "judge_outputs")
    return compute_summaries(prompts, responses, grades, records, run_id=run_id)
