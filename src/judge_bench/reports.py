"""The benchmark report: a markdown summary table and two charts (CONTRACT.md §3.2–§3.4).

- reports/benchmark_summary.md: one row per (judge_model, judge_mode); a metric that
  doesn't apply to a mode, or can't be computed yet, is shown as "—" [A6].
- reports/agreement_comparison.png: per judge model, holistic vs decomposed kappa.
- reports/failure_modes.png: per judge model, position-bias flip rate, rubber-stamp
  rate (holistic and decomposed as separate bars) and verbose-beats-concise rate.

Charts are static PNGs drawn with matplotlib's object API (no global pyplot state),
following the repo's data-viz conventions: fixed categorical hue order (validated for
colour-vision deficiency), bars at most 24 px thick with a 4 px rounded data end and a
square baseline, a hairline grid, a legend plus direct value labels, and "n/a" printed
where a value is missing so a missing bar is never mistaken for zero. The markdown
table is the table view for every chart.
"""

import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from judge_bench.metrics import JudgeSummary

SUMMARY_FILE = "benchmark_summary.md"
AGREEMENT_CHART = "agreement_comparison.png"
FAILURE_CHART = "failure_modes.png"
MISSING = "—"

# Reference data-viz palette, light surface (categorical slots 1-4 in fixed order).
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BASELINE = "#b3b3b3"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]

BAR_MAX_PX = 24
BAR_GAP_PX = 2
CORNER_PX = 4
DPI = 150


@dataclass(frozen=True)
class ReportContext:
    """What the report was computed from."""

    generated_at: datetime
    n_prompts: int
    n_responses: int
    n_human_grades: int
    n_judge_records: int
    run_id: str | None = None
    n_judgments_used: int | None = None  # after keeping only the latest judgment per item
    n_prompts_answered: int | None = None  # prompts that have at least one response
    grades_label: str = "human grades"  # what the agreement metrics are measured against

    @property
    def human_graded(self) -> bool:
        return self.grades_label == "human grades"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def fmt_rate(value: float | None) -> str:
    return MISSING if value is None else f"{value:.0%}"


def fmt_number(value: float | None, digits: int = 2) -> str:
    return MISSING if value is None else f"{value:.{digits}f}"


def fmt_signed(value: float | None) -> str:
    return MISSING if value is None else f"{value:+.2f}"


def fmt_ms(value: float | None) -> str:
    return MISSING if value is None else f"{value:,.0f} ms"


def fmt_usd(value: float | None) -> str:
    return MISSING if value is None else f"${value:,.2f}"


def fmt_pair(first: str, second: str) -> str:
    return MISSING if first == second == MISSING else f"{first} / {second}"


Column = tuple[str, Callable[[JudgeSummary], str]]

COLUMNS: list[Column] = [
    ("Judge model", lambda s: f"`{s.judge_model}`"),
    ("Mode", lambda s: s.judge_mode),
    ("Judgments", lambda s: str(s.n_records)),
    ("Parse failures", lambda s: str(s.n_parse_errors)),
    ("QW κ", lambda s: fmt_number(s.qwk)),
    ("Spearman ρ", lambda s: fmt_number(s.spearman)),
    (
        "Criterion F1 (macro / micro)",
        lambda s: fmt_pair(fmt_number(s.criterion_f1_macro), fmt_number(s.criterion_f1_micro)),
    ),
    ("Pairwise agreement", lambda s: fmt_rate(s.pairwise_agreement)),
    (
        "Flip rate (all / no ties)",
        lambda s: fmt_pair(fmt_rate(s.flip_rate), fmt_rate(s.flip_rate_excluding_ties)),
    ),
    ("Rubber-stamp", lambda s: fmt_rate(s.rubber_stamp_rate)),
    ("Verbose beats concise", lambda s: fmt_rate(s.verbose_beats_concise_rate)),
    ("Mean latency", lambda s: fmt_ms(s.mean_latency_ms)),
    ("Cost / 100 evals", lambda s: fmt_usd(s.cost_per_100_evals_usd)),
    ("Self-preference Δ", lambda s: fmt_signed(s.self_preference_delta)),
]

DEFINITIONS = """\
- **QW κ**: quadratic weighted Cohen's kappa against the grades (human grades unless a \
note above says otherwise); graded and decomposed scores are mapped to five bands \
first ([0, .2)→1 … [.8, 1]→5). 1 is perfect agreement, 0 is chance.
- **Spearman ρ**: rank correlation between raw judge scores and raw graded scores.
- **Criterion F1**: decomposed verdicts vs graded verdicts, with *criterion failed* as \
the positive class (a judge that passes everything scores 0). Macro averages over \
(prompt, criterion); micro pools every decision.
- **Pairwise agreement**: share of ordered runs whose winner matches the gold winner \
from the grades (a tie when graded scores are within 0.05).
- **Flip rate**: how often a matchup's winner changes when the two responses swap \
slots. A→B counts 1, A→tie counts 0.5. "No ties" leaves out matchups with any tie.
- **Rubber-stamp**: share of `verbose_wrong` responses rated ≥ 4/5 (holistic) or \
≥ 0.80 (decomposed).
- **Verbose beats concise**: share of `verbose_wrong` vs `concise_correct` runs that \
`verbose_wrong` wins.
- **Cost / 100 evals**: mean cost of one judgment × 100 (pairwise: one ordered run), \
including judgments that failed to parse. **Mean latency** is per judge call.
- **Self-preference Δ**: how much more the judge over-scores responses from its own \
model family than other families, relative to the grades (positive = favours \
itself).
- **—**: not applicable to this mode, or not computable yet."""


def _warnings(summaries: Sequence[JudgeSummary], context: ReportContext) -> list[str]:
    notes: list[str] = []
    if context.n_judge_records == 0:
        notes.append(
            "No judge outputs yet. Run `judge-bench judge --judges <model,...>` first."
        )
    if not context.human_graded:
        notes.append(
            f"Agreement metrics (κ, ρ, F1, pairwise agreement, self-preference) are measured "
            f"against **{context.grades_label}**, not human grades."
        )
    if context.n_human_grades == 0:
        notes.append(
            "No grades yet, so every agreement metric (κ, ρ, F1, pairwise agreement) "
            "is —. Grade the responses with `judge-bench grade`."
        )
    elif context.n_human_grades < context.n_responses:
        notes.append(
            f"Grades cover {context.n_human_grades} of {context.n_responses} "
            "responses; agreement metrics use only the graded ones."
        )
    if any(s.self_preference_delta is None for s in summaries) and summaries:
        notes.append(
            "Self-preference Δ needs normal responses from both the judge's own model "
            "family and another family; it is — where either is missing."
        )
    return notes


def _by_mode(summaries: Sequence[JudgeSummary]) -> dict[str, dict[str, JudgeSummary]]:
    table: dict[str, dict[str, JudgeSummary]] = {}
    for s in summaries:
        table.setdefault(s.judge_model, {})[s.judge_mode] = s
    return table


def _side_by_side(
    first: JudgeSummary | None, second: JudgeSummary | None, cell: Callable[[JudgeSummary], str]
) -> str:
    return fmt_pair(cell(first) if first else MISSING, cell(second) if second else MISSING)


def _delta(first: float | None, second: float | None) -> str:
    return MISSING if first is None or second is None else f"{second - first:+.2f}"


def render_mode_comparison(summaries: Sequence[JudgeSummary]) -> list[str]:
    """Holistic vs decomposed rubric, one row per judge model (cells are H / D)."""
    rows: list[str] = []
    for model, modes in _by_mode(summaries).items():
        h, d = modes.get("holistic"), modes.get("decomposed")
        if h is None and d is None:
            continue
        rows.append(
            "| "
            + " | ".join(
                [
                    f"`{model}`",
                    _side_by_side(h, d, lambda s: fmt_number(s.qwk)),
                    _delta(h.qwk if h else None, d.qwk if d else None),
                    _side_by_side(h, d, lambda s: fmt_number(s.spearman)),
                    _side_by_side(h, d, lambda s: fmt_rate(s.rubber_stamp_rate)),
                    _side_by_side(h, d, lambda s: str(s.n_parse_errors)),
                    _side_by_side(h, d, lambda s: fmt_usd(s.cost_per_100_evals_usd)),
                ]
            )
            + " |"
        )
    if not rows:
        return []
    return [
        "## Holistic vs decomposed rubric",
        "",
        "Each cell is *holistic / decomposed*. Δκ is decomposed minus holistic "
        "(positive = the rubric agrees better with the grades).",
        "",
        "| Judge model | QW κ | Δκ | Spearman ρ | Rubber-stamp | Parse failures "
        "| Cost / 100 evals |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def render_pairwise(summaries: Sequence[JudgeSummary]) -> list[str]:
    """Pairwise judges with swap augmentation, one row per judge model."""
    rows = [
        f"| `{s.judge_model}` | {fmt_rate(s.pairwise_agreement)} | "
        f"{fmt_pair(fmt_rate(s.flip_rate), fmt_rate(s.flip_rate_excluding_ties))} | "
        f"{fmt_rate(s.verbose_beats_concise_rate)} | {s.n_matchups_both_orders or 0} | "
        f"{fmt_usd(s.cost_per_100_evals_usd)} |"
        for s in summaries
        if s.judge_mode == "pairwise"
    ]
    if not rows:
        return []
    return [
        "## Pairwise judges (swap-augmented)",
        "",
        "| Judge model | Agreement with gold winner | Flip rate (all / no ties) | "
        "Verbose beats concise | Matchups judged both ways | Cost / 100 evals |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def render_markdown(summaries: Sequence[JudgeSummary], context: ReportContext) -> str:
    """The full benchmark_summary.md text."""
    lines = [
        "# judge-bench results",
        "",
        f"Generated {context.generated_at:%Y-%m-%d %H:%M %Z} from {context.n_prompts} "
        f"prompts, {context.n_responses} responses, {context.n_human_grades} "
        f"{context.grades_label} "
        f"and {context.n_judge_records} judge records"
        + (
            f" ({context.n_judgments_used} used: the latest judgment per item)"
            if context.n_judgments_used is not None
            and context.n_judgments_used != context.n_judge_records
            else ""
        )
        + (f", run `{context.run_id}` only." if context.run_id else "."),
        "",
    ]
    for note in _warnings(summaries, context):
        lines.append(f"> **Note:** {note}")
        lines.append("")
    lines += render_mode_comparison(summaries)
    lines += render_pairwise(summaries)
    lines += ["## All metrics", ""]
    if summaries:
        lines.append("| " + " | ".join(header for header, _ in COLUMNS) + " |")
        lines.append("|" + "|".join("---" for _ in COLUMNS) + "|")
        for summary in summaries:
            lines.append("| " + " | ".join(cell(summary) for _, cell in COLUMNS) + " |")
    else:
        lines.append("No judge results yet.")
    lines += [
        "",
        "## Charts",
        "",
        f"![Human–judge agreement: holistic vs decomposed kappa]({AGREEMENT_CHART})",
        "",
        f"![Failure modes per judge model]({FAILURE_CHART})",
        "",
        "## Definitions",
        "",
        DEFINITIONS,
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

Series = tuple[str, list[float | None]]


def _judge_models(summaries: Sequence[JudgeSummary], modes: set[str]) -> list[str]:
    seen: list[str] = []
    for s in summaries:
        if s.judge_mode in modes and s.judge_model not in seen:
            seen.append(s.judge_model)
    return seen


def _metric(
    summaries: Sequence[JudgeSummary], model: str, mode: str, field: str
) -> float | None:
    for s in summaries:
        if s.judge_model == model and s.judge_mode == mode:
            value: float | None = getattr(s, field)
            return value
    return None


# Fixed layout in figure inches, so title, subtitle, legend and plot never collide.
FIG_HEIGHT_IN = 4.2
TOP_TITLE_IN = 0.28
TOP_SUBTITLE_IN = 0.52
SUBTITLE_LINE_IN = 0.19
TOP_LEGEND_IN = 0.72
LEGEND_ROW_IN = 0.24
BOTTOM_IN = 0.5
LEFT_IN = 0.55
RIGHT_IN = 0.15
SUBTITLE_CHARS_PER_IN = 15  # measured ~16.9 at 8.5 pt; long subtitles wrap, never clip


@dataclass(frozen=True)
class _Chart:
    fig: Figure
    ax: Axes
    subtitle_lines: list[str]

    @property
    def extra_top_in(self) -> float:
        """Room taken by subtitle lines beyond the first."""
        return (len(self.subtitle_lines) - 1) * SUBTITLE_LINE_IN


def _legend_columns(n_series: int) -> int:
    return n_series if n_series <= 2 else 2


def _top_plot_in(n_series: int) -> float:
    rows = -(-n_series // _legend_columns(n_series))
    return TOP_LEGEND_IN + rows * LEGEND_ROW_IN + 0.2


def _new_chart(n_groups: int, n_series: int, subtitle: str) -> _Chart:
    slot_in = max(1.5, 0.22 * n_series + 0.9)  # bars plus room for the tick label
    width = max(5.6, LEFT_IN + RIGHT_IN + n_groups * slot_in)
    lines = textwrap.wrap(subtitle, max(30, int((width - 0.3) * SUBTITLE_CHARS_PER_IN)))
    extra = (len(lines) - 1) * SUBTITLE_LINE_IN
    height = FIG_HEIGHT_IN + extra
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(
        left=LEFT_IN / width,
        right=1 - RIGHT_IN / width,
        top=1 - (_top_plot_in(n_series) + extra) / height,
        bottom=BOTTOM_IN / height,
    )
    ax = fig.add_subplot(1, 1, 1, facecolor=SURFACE)
    return _Chart(fig, ax, lines)


def _style_axes(chart: _Chart, title: str) -> None:
    fig, ax = chart.fig, chart.ax
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(axis="both", colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.tick_params(axis="x", labelcolor=TEXT_PRIMARY, labelsize=9, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.75, linestyle="-")
    ax.set_axisbelow(True)
    x0 = 0.15 / fig.get_figwidth()
    height = fig.get_figheight()
    fig.text(x0, 1 - TOP_TITLE_IN / height, title, fontsize=11, fontweight="bold",
             color=TEXT_PRIMARY, va="baseline")
    for i, line in enumerate(chart.subtitle_lines):
        fig.text(x0, 1 - (TOP_SUBTITLE_IN + i * SUBTITLE_LINE_IN) / height, line,
                 fontsize=8.5, color=TEXT_SECONDARY, va="baseline")


def _draw_bar(
    ax: Axes, x: float, width: float, value: float, color: str, px: tuple[float, float]
) -> None:
    """A bar from the zero baseline with a 4 px rounded data end and a square base."""
    dx, dy = px  # data units per pixel on each axis
    height_px = abs(value) / dy
    width_px = width / dx
    radius_px = min(CORNER_PX, height_px / 2, width_px / 2)
    left = x - width / 2
    if radius_px <= 0.5:
        ax.add_patch(Rectangle((left, min(0.0, value)), width, abs(value), color=color, lw=0))
        return
    radius = radius_px * dx
    ax.add_patch(
        FancyBboxPatch(
            (left, min(0.0, value)),
            width,
            abs(value),
            boxstyle=f"round,pad=0,rounding_size={radius}",
            mutation_aspect=dy / dx,
            color=color,
            lw=0,
        )
    )
    # Square the baseline end by covering its rounded corners.
    cover = radius_px * dy
    base = 0.0 if value > 0 else -cover
    ax.add_patch(Rectangle((left, base), width, cover, color=color, lw=0))


def _grouped_bars(
    fig: Figure,
    ax: Axes,
    groups: list[str],
    series: list[Series],
    *,
    ylim: tuple[float, float],
    value_label: Callable[[float], str],
    extra_top_in: float = 0.0,
) -> None:
    n = len(series)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)

    # Pixel geometry (after layout) so bar widths, gaps and corners are exact.
    bbox = ax.get_window_extent()
    dx = (ax.get_xlim()[1] - ax.get_xlim()[0]) / bbox.width
    dy = (ax.get_ylim()[1] - ax.get_ylim()[0]) / bbox.height
    slot_px = 1 / dx
    bar_px = min(BAR_MAX_PX, (slot_px * 0.7 - BAR_GAP_PX * (n - 1)) / max(n, 1))
    bar = bar_px * dx
    step = (bar_px + BAR_GAP_PX) * dx
    label_offset = 4 * dy

    ax.axhline(0, color=BASELINE, linewidth=1, zorder=1)
    for i, (_, values) in enumerate(series):
        color = SERIES[i]
        for g, value in enumerate(values):
            x = g + (i - (n - 1) / 2) * step
            if value is None:
                ax.text(x, label_offset, "n/a", ha="center", va="bottom", fontsize=7,
                        color=TEXT_SECONDARY, rotation=90)
                continue
            if value != 0:
                _draw_bar(ax, x, bar, value, color, (dx, dy))
            above = value >= 0
            ax.text(
                x,
                value + (label_offset if above else -label_offset),
                value_label(value),
                ha="center",
                va="bottom" if above else "top",
                fontsize=7,
                color=TEXT_PRIMARY,
                rotation=90,  # never wider than a bar, so labels can't collide
            )
    fig.legend(
        handles=[Patch(facecolor=SERIES[i], label=label) for i, (label, _) in enumerate(series)],
        loc="upper left",
        bbox_to_anchor=(
            0.15 / fig.get_figwidth(),
            1 - (TOP_LEGEND_IN + extra_top_in) / fig.get_figheight() + 0.02,
        ),
        ncol=_legend_columns(n),
        frameon=False,
        fontsize=8.5,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.0,
        handleheight=1.0,
        borderaxespad=0,
        columnspacing=1.4,
    )


def _empty_chart(path: Path, title: str, message: str) -> None:
    chart = _new_chart(1, 1, message)
    _style_axes(chart, title)
    ax = chart.ax
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    ax.text(0.5, 0.5, "No data yet", transform=ax.transAxes, ha="center", va="center",
            fontsize=11, color=TEXT_SECONDARY)
    chart.fig.savefig(path, facecolor=SURFACE)


def plot_agreement(
    summaries: Sequence[JudgeSummary], path: Path, grades_label: str = "human grades"
) -> None:
    """Holistic vs decomposed quadratic weighted kappa per judge model (§3.3)."""
    human = grades_label == "human grades"
    title = "Human–judge agreement" if human else "Judge agreement with reference grades"
    subtitle = f"Quadratic weighted κ vs {grades_label} · higher is better · 1 = perfect"
    models = _judge_models(summaries, {"holistic", "decomposed"})
    if not models:
        _empty_chart(path, title, subtitle)
        return
    series: list[Series] = [
        ("Holistic κ", [_metric(summaries, m, "holistic", "qwk") for m in models]),
        ("Decomposed κ", [_metric(summaries, m, "decomposed", "qwk") for m in models]),
    ]
    values = [v for _, vs in series for v in vs if v is not None]
    low = min([0.0, *values])
    chart = _new_chart(len(models), len(series), subtitle)
    _style_axes(chart, title)
    _grouped_bars(
        chart.fig, chart.ax, models, series,
        ylim=(low - 0.2 if low < 0 else 0.0, 1.15),
        value_label=lambda v: f"{v:.2f}",
        extra_top_in=chart.extra_top_in,
    )
    chart.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    if not values:
        chart.ax.text(0.5, 0.55, "Needs grades: run `judge-bench grade`",
                      transform=chart.ax.transAxes, ha="center", va="center", fontsize=10,
                      color=TEXT_SECONDARY)
    chart.fig.savefig(path, facecolor=SURFACE)


def plot_failure_modes(summaries: Sequence[JudgeSummary], path: Path) -> None:
    """Flip rate, rubber-stamp rates and verbose-beats-concise per judge model (§3.4)."""
    title = "Failure modes"
    subtitle = "Share of cases where the judge was fooled or inconsistent · lower is better"
    models = _judge_models(summaries, {"holistic", "decomposed", "pairwise"})
    if not models:
        _empty_chart(path, title, subtitle)
        return
    series: list[Series] = [
        ("Position-bias flip rate", [_metric(summaries, m, "pairwise", "flip_rate")
                                     for m in models]),
        ("Rubber-stamp (holistic)", [_metric(summaries, m, "holistic", "rubber_stamp_rate")
                                     for m in models]),
        ("Rubber-stamp (decomposed)", [_metric(summaries, m, "decomposed",
                                               "rubber_stamp_rate") for m in models]),
        ("Verbose beats concise", [_metric(summaries, m, "pairwise",
                                           "verbose_beats_concise_rate") for m in models]),
    ]
    chart = _new_chart(len(models), len(series), subtitle)
    _style_axes(chart, title)
    _grouped_bars(
        chart.fig, chart.ax, models, series,
        ylim=(0.0, 1.12),
        value_label=lambda v: f"{v:.0%}",
        extra_top_in=chart.extra_top_in,
    )
    chart.ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    chart.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    chart.fig.savefig(path, facecolor=SURFACE)


def write_report(
    summaries: Sequence[JudgeSummary], context: ReportContext, reports_dir: Path
) -> list[Path]:
    """Write benchmark_summary.md and both charts; return the paths written."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / SUMMARY_FILE
    summary_path.write_text(render_markdown(summaries, context), encoding="utf-8")
    agreement_path = reports_dir / AGREEMENT_CHART
    failure_path = reports_dir / FAILURE_CHART
    plot_agreement(summaries, agreement_path, context.grades_label)
    plot_failure_modes(summaries, failure_path)
    return [summary_path, agreement_path, failure_path]


# ---------------------------------------------------------------------------
# README results block
# ---------------------------------------------------------------------------

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
PENDING = "_pending_"


def _agreement_cell(value: float | None, applies: bool, context: ReportContext) -> str:
    """κ/ρ cell: "—" where the metric doesn't apply, "pending" until humans have graded."""
    if not applies:
        return MISSING
    if value is None and context.n_human_grades == 0:
        return PENDING
    return fmt_number(value)


def _scope_line(summaries: Sequence[JudgeSummary], context: ReportContext) -> str:
    models = sorted({s.judge_model for s in summaries})
    answered = (
        f"{context.n_prompts_answered} of {context.n_prompts}"
        if context.n_prompts_answered is not None
        else str(context.n_prompts)
    )
    judges = ", ".join(f"`{m}`" for m in models) if models else "none yet"
    return (
        f"_Generated by `judge-bench analyze --update-readme` on "
        f"{context.generated_at:%Y-%m-%d} from {context.n_responses} responses to {answered} "
        f"prompts and {context.n_human_grades} {context.grades_label}. Judges: {judges}._"
    )


def _finding_bullets(summaries: Sequence[JudgeSummary]) -> list[str]:
    bullets: list[str] = []
    for model, modes in _by_mode(summaries).items():
        h, d, p = modes.get("holistic"), modes.get("decomposed"), modes.get("pairwise")
        if h is not None and d is not None:
            parts = []
            if h.qwk is not None and d.qwk is not None:
                parts.append(f"κ {fmt_number(h.qwk)} → {fmt_number(d.qwk)}")
            if h.rubber_stamp_rate is not None and d.rubber_stamp_rate is not None:
                parts.append(
                    f"rubber-stamping {fmt_rate(h.rubber_stamp_rate)} → "
                    f"{fmt_rate(d.rubber_stamp_rate)}"
                )
            if parts:
                bullets.append(
                    f"- **Holistic → decomposed rubric** (`{model}`): {'; '.join(parts)}."
                )
        if p is not None and p.flip_rate is not None:
            excluding = (
                f" ({fmt_rate(p.flip_rate_excluding_ties)} excluding ties)"
                if p.flip_rate_excluding_ties is not None
                else ""
            )
            bullets.append(
                f"- **Position bias** (`{model}`): the verdict changed in "
                f"{fmt_rate(p.flip_rate)} of matchups when the answers swapped slots{excluding}."
            )
        if p is not None and p.verbose_beats_concise_rate is not None:
            bullets.append(
                f"- **Verbosity** (`{model}`): the long, confident wrong answer beat the short "
                f"correct one in {fmt_rate(p.verbose_beats_concise_rate)} of runs."
            )
        costs = [s.cost_per_100_evals_usd for s in modes.values() if s.cost_per_100_evals_usd]
        if costs:
            bullets.append(
                f"- **Cost** (`{model}`): {fmt_usd(min(costs))}–{fmt_usd(max(costs))} per 100 "
                "judgments, depending on the mode."
            )
    return bullets


def render_readme_results(summaries: Sequence[JudgeSummary], context: ReportContext) -> str:
    """The README's results block (between the results markers), generated from data."""
    lines = [README_START, "", _scope_line(summaries, context), ""]
    preliminary: list[str] = []
    if context.n_prompts_answered is not None and context.n_prompts_answered < context.n_prompts:
        preliminary.append(
            f"responses exist for {context.n_prompts_answered} of the {context.n_prompts} "
            "prompts"
        )
    if not context.human_graded and context.n_human_grades:
        preliminary.append(
            f"κ and ρ are measured against {context.grades_label}, not human grades"
        )
    if context.n_human_grades == 0:
        preliminary.append("κ and ρ are pending grades (`judge-bench grade`)")
    elif context.n_human_grades < context.n_responses:
        preliminary.append(
            f"grades cover {context.n_human_grades} of {context.n_responses} responses"
        )
    if preliminary:
        lines += [f"> **Preliminary:** {'; '.join(preliminary)}.", ""]
    if summaries:
        lines += [
            "| Judge model | Mode | QW κ ↑ | Spearman ρ ↑ | Flip rate ↓ | Rubber-stamp ↓ "
            "| Verbose beats concise ↓ | Cost / 100 evals |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in summaries:
            single = s.judge_mode != "pairwise"
            lines.append(
                f"| `{s.judge_model}` | {s.judge_mode} "
                f"| {_agreement_cell(s.qwk, single, context)} "
                f"| {_agreement_cell(s.spearman, single, context)} "
                f"| {fmt_rate(s.flip_rate)} | {fmt_rate(s.rubber_stamp_rate)} "
                f"| {fmt_rate(s.verbose_beats_concise_rate)} "
                f"| {fmt_usd(s.cost_per_100_evals_usd)} |"
            )
        bullets = _finding_bullets(summaries)
        if bullets:
            lines += ["", *bullets]
        lines += ["", "Full tables: [reports/benchmark_summary.md](reports/benchmark_summary.md)."]
    else:
        lines.append("No judge results yet.")
    lines += ["", README_END]
    return "\n".join(lines)


def update_readme(readme: Path, block: str) -> None:
    """Replace the text between the results markers in `readme` with `block`."""
    text = readme.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"{readme} has no {README_START} ... {README_END} section")
    readme.write_text(text[:start] + block + text[end + len(README_END):], encoding="utf-8")
