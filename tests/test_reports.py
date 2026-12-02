"""Tests for judge_bench.reports: formatting, the markdown report and the charts."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from judge_bench.metrics import JudgeSummary
from judge_bench.reports import (
    AGREEMENT_CHART,
    COLUMNS,
    FAILURE_CHART,
    MISSING,
    SUMMARY_FILE,
    ReportContext,
    fmt_ms,
    fmt_number,
    fmt_pair,
    fmt_rate,
    fmt_signed,
    fmt_usd,
    plot_agreement,
    plot_failure_modes,
    render_markdown,
    write_report,
)

PNG = b"\x89PNG\r\n\x1a\n"


def summary(model: str, mode: str, **kwargs: object) -> JudgeSummary:
    return JudgeSummary(judge_model=model, judge_mode=mode, n_records=10,  # type: ignore[arg-type]
                        n_parse_errors=1, n_scored=9, **kwargs)  # type: ignore[arg-type]


SUMMARIES = [
    summary("claude-a", "holistic", qwk=0.81234, spearman=0.7, rubber_stamp_rate=0.25,
            mean_latency_ms=1234.5, cost_per_100_evals_usd=0.4567, self_preference_delta=0.05),
    summary("claude-a", "decomposed", qwk=-0.1, criterion_f1_macro=0.5,
            criterion_f1_micro=0.6, rubber_stamp_rate=0.0),
    summary("claude-a", "pairwise", pairwise_agreement=0.9, flip_rate=0.125,
            flip_rate_excluding_ties=0.1, verbose_beats_concise_rate=None),
]


def context(**overrides: object) -> ReportContext:
    values: dict[str, object] = {
        "generated_at": datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        "n_prompts": 10, "n_responses": 50, "n_human_grades": 50, "n_judge_records": 30,
    }
    values.update(overrides)
    return ReportContext(**values)  # type: ignore[arg-type]


def test_formatters() -> None:
    assert fmt_rate(None) == MISSING and fmt_rate(0.125) == "12%" and fmt_rate(1.0) == "100%"
    assert fmt_number(0.81234) == "0.81" and fmt_number(None) == MISSING
    assert fmt_signed(0.05) == "+0.05" and fmt_signed(-0.2) == "-0.20"
    assert fmt_ms(1234.5) == "1,234 ms" and fmt_usd(0.4567) == "$0.46"
    assert fmt_pair("12%", "10%") == "12% / 10%" and fmt_pair(MISSING, MISSING) == MISSING


def section(text: str, heading: str) -> list[str]:
    """The table rows (lines starting with "| `") under one ## heading."""
    lines = text.splitlines()
    start = lines.index(f"## {heading}")
    rows: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("| `"):
            rows.append(line)
    return rows


def test_markdown_table_has_one_row_per_summary() -> None:
    text = render_markdown(SUMMARIES, context())
    rows = section(text, "All metrics")
    assert len(rows) == 3
    header = next(line for line in text.splitlines() if line.startswith("| Judge model | Mode |"))
    assert header.count("|") == len(COLUMNS) + 1
    holistic, decomposed, pairwise = rows
    assert "| 0.81 |" in holistic and "| 25% |" in holistic and "| $0.46 |" in holistic
    assert "| 0.50 / 0.60 |" in decomposed and "| -0.10 |" in decomposed
    assert "| 90% |" in pairwise and "| 12% / 10% |" in pairwise
    # [A6]: metrics that don't apply to a mode are shown as —
    assert pairwise.count(MISSING) >= 5 and holistic.count(MISSING) >= 3


def test_holistic_vs_decomposed_table() -> None:
    both = [*SUMMARIES, summary("gpt-b", "holistic", qwk=0.5, rubber_stamp_rate=0.4)]
    rows = section(render_markdown(both, context()), "Holistic vs decomposed rubric")
    claude, gpt = rows
    assert claude.startswith("| `claude-a` | 0.81 / -0.10 | -0.91 |")
    assert "| 25% / 0% |" in claude and "| 1 / 1 |" in claude
    assert gpt.startswith(f"| `gpt-b` | 0.50 / {MISSING} | {MISSING} |")  # no decomposed run


def test_pairwise_table() -> None:
    (row,) = section(render_markdown(SUMMARIES, context()), "Pairwise judges (swap-augmented)")
    assert row.startswith("| `claude-a` | 90% | 12% / 10% |")


def test_mode_tables_are_omitted_without_those_modes() -> None:
    pairwise_only = render_markdown([SUMMARIES[2]], context())
    assert "## Holistic vs decomposed rubric" not in pairwise_only
    assert "## Pairwise judges" not in render_markdown(SUMMARIES[:2], context())


def test_markdown_embeds_charts_and_definitions() -> None:
    text = render_markdown(SUMMARIES, context())
    assert f"]({AGREEMENT_CHART})" in text and f"]({FAILURE_CHART})" in text
    assert "## Definitions" in text and "positive class" in text


@pytest.mark.parametrize(
    ("overrides", "note"),
    [
        ({"n_human_grades": 0}, "No human grades yet"),
        ({"n_human_grades": 20}, "Human grades cover 20 of 50 responses"),
        ({"n_judge_records": 0}, "No judge outputs yet"),
        ({"run_id": "run-7"}, ", run `run-7` only."),
        ({"n_judgments_used": 25}, "30 judge records (25 used: the latest judgment per item)"),
    ],
)
def test_markdown_notes(overrides: dict[str, object], note: str) -> None:
    assert note in render_markdown(SUMMARIES, context(**overrides))


def test_full_grades_add_no_coverage_note() -> None:
    assert "Human grades cover" not in render_markdown(SUMMARIES, context())


def test_charts_render_with_missing_negative_and_zero_values(tmp_path: Path) -> None:
    mixed = [*SUMMARIES, summary("gpt-b", "holistic", qwk=None, rubber_stamp_rate=0.0)]
    plot_agreement(mixed, tmp_path / "a.png")
    plot_failure_modes(mixed, tmp_path / "f.png")
    for name in ("a.png", "f.png"):
        assert (tmp_path / name).read_bytes()[:8] == PNG


def test_charts_render_without_data(tmp_path: Path) -> None:
    plot_agreement([], tmp_path / "a.png")
    plot_failure_modes([], tmp_path / "f.png")
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "f.png").stat().st_size > 0


def test_write_report(tmp_path: Path) -> None:
    paths = write_report(SUMMARIES, context(), tmp_path / "reports")
    assert [p.name for p in paths] == [SUMMARY_FILE, AGREEMENT_CHART, FAILURE_CHART]
    assert all(p.exists() for p in paths)
