"""judge-bench command-line interface (CONTRACT.md §1.4).

    judge-bench generate   candidate responses (normal + adversarial) -> data/responses.jsonl
    judge-bench grade      blind human grading -> data/human_grades.jsonl
    judge-bench judge      run judges -> data/judge_outputs/<judge_model>_<mode>.jsonl
    judge-bench analyze    metrics -> reports/benchmark_summary.md + charts

Paths default to ./data, ./config and ./reports, so run it from the repository root.
API keys come from .env. Every command that spends money has --dry-run, and every
API call is cached, so re-running never pays twice.
"""

import asyncio
import functools
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from judge_bench.dataio import (
    DataFileError,
    append_jsonl,
    count_tokens,
    judge_output_path,
    load_human_grades,
    load_pricing,
    load_prompts,
    load_responses,
    read_judge_records,
    write_jsonl,
)
from judge_bench.generation import (
    PlannedResponse,
    merge_responses,
    plan_responses,
    qa_warnings,
)
from judge_bench.generation import (
    generate as generate_responses,
)
from judge_bench.grading import GradingSession, adversarial_surprises, delete_grade, load_grades
from judge_bench.judges import (
    DecomposedRubricJudge,
    HolisticJudge,
    PairwiseJudge,
    build_matchups,
)
from judge_bench.metrics import compute_summaries, latest_records, load_judge_outputs
from judge_bench.providers import (
    API_KEY_ENV,
    CompletionRequest,
    LLMClient,
    Provider,
    ProviderError,
    RawCompletion,
    make_backend,
    missing_api_keys,
)
from judge_bench.reports import (
    ReportContext,
    fmt_number,
    fmt_rate,
    fmt_usd,
    render_readme_results,
    update_readme,
    write_report,
)
from judge_bench.schemas import (
    JudgeMode,
    JudgeRecord,
    ModelResponse,
    PairwiseRecord,
    PricingTable,
    PromptItem,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

ALL_MODES: tuple[JudgeMode, ...] = ("holistic", "decomposed", "pairwise")
DEFAULT_RESPONDENTS = "claude-sonnet-5-5,gpt-6.2-sol,gemini-3.8-flash,claude-haiku-4-5"
DEFAULT_ADVERSARY = "claude-opus-5-5"
# Rough output sizes (including thinking) for dry-run cost estimates.
ASSUMED_GENERATION_OUTPUT_TOKENS = 2_000
ASSUMED_JUDGE_OUTPUT_TOKENS: dict[JudgeMode, int] = {
    "holistic": 1_000,
    "decomposed": 2_000,
    "pairwise": 1_200,
}

DataDir = Annotated[Path, typer.Option(help="Directory with the JSONL data files.")]
PricingPath = Annotated[Path, typer.Option(help="Pricing table (CONTRACT.md [A7]).")]


@app.callback()
def main() -> None:
    """LLM-as-a-Judge reliability and rubric benchmark."""
    load_dotenv(Path(".env"))


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def make_client(pricing: PricingTable, concurrency: int | None = None) -> LLMClient:
    """The shared client: cached under JUDGE_BENCH_CACHE_DIR (tests replace this)."""
    cache_dir = Path(os.environ.get("JUDGE_BENCH_CACHE_DIR", ".cache")) / "completions"
    limit = concurrency or int(os.environ.get("JUDGE_BENCH_MAX_CONCURRENCY", "8"))
    return LLMClient(pricing, cache_dir=cache_dir, max_concurrency=limit)


def _load_pricing_for(path: Path, models: Sequence[str]) -> PricingTable:
    """Load pricing and fail fast if any model has no entry [A7]."""
    try:
        pricing = load_pricing(path)
        pricing.require(models)
    except (DataFileError, ValueError, FileNotFoundError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error
    return pricing


def _require_keys(models: Sequence[str]) -> None:
    missing = missing_api_keys(models)
    if missing:
        console.print(
            f"[red]Missing API keys: {', '.join(missing)}.[/red] Add them to .env, or choose "
            "models you have keys for."
        )
        raise typer.Exit(1)


def _usage_table(client: LLMClient) -> Table:
    table = Table(title="API usage this run")
    for column in ("model", "API calls", "cache hits", "input tokens", "output tokens", "spent"):
        table.add_column(column, justify="left" if column == "model" else "right")
    for model, u in sorted(client.usage.items()):
        table.add_row(model, str(u.api_calls), str(u.cache_hits), f"{u.input_tokens:,}",
                      f"{u.output_tokens:,}", f"${u.cost_usd:.4f}")
    return table


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def _estimate_generation_usd(plan: Sequence[PlannedResponse], pricing: PricingTable) -> float:
    return sum(
        pricing.cost_usd(
            p.request.model,
            count_tokens((p.request.system or "") + p.request.prompt),
            ASSUMED_GENERATION_OUTPUT_TOKENS,
        )
        for p in plan
    )


@app.command()
def generate(
    models: Annotated[
        str, typer.Option(help="Comma-separated respondent models.")
    ] = DEFAULT_RESPONDENTS,
    adversary_model: Annotated[
        str, typer.Option(help="Model that writes verbose_wrong and concise_correct.")
    ] = DEFAULT_ADVERSARY,
    limit: Annotated[int | None, typer.Option(help="Only the first N prompts.")] = None,
    only: Annotated[
        str | None, typer.Option(help="Comma-separated response ids to (re)generate.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Regenerate existing responses (bypasses the cache).")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the plan and cost estimate only.")
    ] = False,
    data_dir: DataDir = Path("data"),
    pricing_path: PricingPath = Path("config/pricing.yaml"),
) -> None:
    """Generate normal and adversarial responses for every prompt."""
    respondents = _split(models)
    pricing = _load_pricing_for(pricing_path, [*respondents, adversary_model])
    prompts = load_prompts(data_dir / "prompts.jsonl")
    responses_path = data_dir / "responses.jsonl"
    existing = load_responses(responses_path, prompts) if responses_path.exists() else {}
    plan = plan_responses(
        list(prompts.values())[:limit],
        respondents,
        adversary_model,
        existing_ids=existing,
        only_ids=_split(only) if only else None,
        force=force,
    )
    if not plan:
        console.print("Nothing to generate: every planned response already exists.")
        return

    counts: dict[tuple[str, str], int] = {}
    for p in plan:
        key = (p.model_name, p.flaw_type or "normal")
        counts[key] = counts.get(key, 0) + 1
    table = Table(title=f"{len(plan)} responses to generate")
    for column in ("model", "kind", "count"):
        table.add_column(column, justify="right" if column == "count" else "left")
    for (model, kind), n in sorted(counts.items()):
        table.add_row(model, kind, str(n))
    console.print(table)
    console.print(
        f"Rough cost if nothing is cached: ${_estimate_generation_usd(plan, pricing):.2f} "
        f"(assumes ~{ASSUMED_GENERATION_OUTPUT_TOKENS} output tokens per response)"
    )
    _require_keys(list({p.request.model for p in plan}))
    if dry_run:
        return

    client = make_client(pricing)
    with console.status(f"Generating {len(plan)} responses..."):
        result = asyncio.run(generate_responses(plan, client, refresh=force))
    merged = merge_responses(existing, result.responses, list(prompts))
    write_jsonl(responses_path, merged)
    cached = sum(c.cached for c in result.completions)
    console.print(
        f"Wrote {len(result.responses)} responses ({cached} from cache) to {responses_path}; "
        f"spent ${result.spent_usd:.2f}."
    )
    grades_path = data_dir / "human_grades.jsonl"
    regenerated = {r.response_id for r in result.responses} & set(existing)
    stale = regenerated & {g.response_id for g in load_grades(grades_path)}
    for response_id in sorted(stale):
        delete_grade(grades_path, response_id)
    if stale:
        console.print(f"Removed {len(stale)} outdated human grades: {sorted(stale)}")
    for warning in qa_warnings(merged):
        console.print(f"[yellow]check:[/yellow] {warning}")
    if result.failures:
        for planned, exc in result.failures:
            console.print(f"[red]failed[/red] {planned.response_id}: {exc}")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# grade
# ---------------------------------------------------------------------------


@app.command()
def grade(
    data_dir: DataDir = Path("data"),
    regrade: Annotated[
        str | None, typer.Option(help="Comma-separated response ids to grade again.")
    ] = None,
    seed: Annotated[str, typer.Option(help="Seed for the blind response order.")] = "judge-bench",
) -> None:
    """Blind human grading, one key per rubric criterion (y/n/b/u/s/q). Resumable."""
    prompts = load_prompts(data_dir / "prompts.jsonl")
    responses_path = data_dir / "responses.jsonl"
    if not responses_path.exists():
        console.print("No responses yet. Run `judge-bench generate` first.")
        raise typer.Exit(1)
    responses = load_responses(responses_path, prompts)
    grades_path = data_dir / "human_grades.jsonl"
    if grades_path.exists():
        load_human_grades(grades_path, prompts, responses)  # fail early on a bad file
    for response_id in _split(regrade or ""):
        if response_id not in responses:
            console.print(f"[red]Unknown response id: {response_id}[/red]")
            raise typer.Exit(1)
        delete_grade(grades_path, response_id)

    session = GradingSession(list(prompts.values()), responses, grades_path, seed=seed)
    if session.queue:
        summary = session.run()
        console.print(
            f"\nGraded {len(summary.graded)} this session; {summary.remaining} of "
            f"{len(responses)} responses still ungraded."
        )
    else:
        console.print(f"All {len(responses)} responses are graded.")
    surprises = adversarial_surprises(load_grades(grades_path), responses, prompts)
    if surprises:
        console.print("\n[yellow]Adversarial responses that didn't come out as intended:[/yellow]")
        for note in surprises:
            console.print(f"  {note}")
        ids = ",".join(note.split(":", 1)[0] for note in surprises)
        console.print(
            "Regenerate them (this also clears their grades), then grade them again:\n"
            f"  judge-bench generate --only {ids} --force"
        )


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeTask:
    """One judgment to make: an item for one judge model in one mode."""

    judge_model: str
    mode: JudgeMode
    key: tuple[str, ...]  # response_id, or (matchup_id, order)
    request: CompletionRequest
    run: Callable[[], Awaitable[JudgeRecord]]
    output: Path


def record_key(record: JudgeRecord) -> tuple[str, ...]:
    if isinstance(record, PairwiseRecord):
        return (record.matchup_id, record.order)
    return (record.response_id,)


def completed_keys(path: Path, judge_model: str) -> set[tuple[str, ...]]:
    """Items that already have a successful judgment in `path` (parse errors are retried)."""
    if not path.exists():
        return set()
    return {
        record_key(r)
        for r in read_judge_records(path)
        if r.judge_model == judge_model and r.parse_error is None
    }


def plan_judge_tasks(
    client: LLMClient,
    judges: Sequence[str],
    modes: Sequence[JudgeMode],
    prompts: Sequence[PromptItem],
    responses: Sequence[ModelResponse],
    out_dir: Path,
    run_id: str,
    *,
    include_reference: bool = False,
    rejudge: bool = False,
) -> tuple[list[JudgeTask], dict[tuple[str, JudgeMode], int]]:
    """Every judgment to make, and how many were skipped as already done."""
    by_id = {p.id: p for p in prompts}
    matchups = build_matchups(prompts, responses)
    tasks: list[JudgeTask] = []
    skipped: dict[tuple[str, JudgeMode], int] = {}
    for judge_model in judges:
        for mode in modes:
            path = judge_output_path(out_dir, judge_model, mode)
            done = set() if rejudge else completed_keys(path, judge_model)
            before = len(tasks)
            if mode == "pairwise":
                pairwise = PairwiseJudge(client, judge_model, run_id,
                                         include_reference=include_reference)
                for m in matchups:
                    prompt = by_id[m.prompt_id]
                    for order in ("AB", "BA"):
                        key = (m.matchup_id, order)
                        if key in done:
                            continue
                        a, b = (m.first, m.second) if order == "AB" else (m.second, m.first)
                        tasks.append(JudgeTask(
                            judge_model, mode, key, pairwise.build_request(prompt, a, b),
                            functools.partial(pairwise.judge_order, prompt, m, order), path,
                        ))
                total = 2 * len(matchups)
            else:
                single: HolisticJudge | DecomposedRubricJudge = (
                    HolisticJudge(client, judge_model, run_id, include_reference=include_reference)
                    if mode == "holistic"
                    else DecomposedRubricJudge(client, judge_model, run_id)
                )
                for r in responses:
                    if (r.response_id,) in done:
                        continue
                    prompt = by_id[r.prompt_id]
                    tasks.append(JudgeTask(
                        judge_model, mode, (r.response_id,), single.build_request(prompt, r),
                        functools.partial(single.judge, prompt, r), path,
                    ))
                total = len(responses)
            skipped[(judge_model, mode)] = total - (len(tasks) - before)
    return tasks, skipped


async def run_judge_tasks(
    tasks: Sequence[JudgeTask], on_done: Callable[[JudgeTask, JudgeRecord | None], None]
) -> list[tuple[JudgeTask, BaseException]]:
    """Run tasks concurrently, appending each record to its file as soon as it exists."""
    failures: list[tuple[JudgeTask, BaseException]] = []

    async def one(task: JudgeTask) -> None:
        try:
            record = await task.run()
        except Exception as error:  # noqa: BLE001 - reported, the rest keep going
            failures.append((task, error))
            on_done(task, None)
            return
        append_jsonl(task.output, [record])
        on_done(task, record)

    await asyncio.gather(*(one(t) for t in tasks))
    return failures


@app.command()
def judge(
    judges: Annotated[str, typer.Option(help="Comma-separated judge models.")],
    modes: Annotated[
        str, typer.Option(help="Comma-separated modes: holistic, decomposed, pairwise.")
    ] = ",".join(ALL_MODES),
    limit: Annotated[int | None, typer.Option(help="Only the first N prompts.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the plan and cost estimate only.")
    ] = False,
    run_id: Annotated[
        str | None, typer.Option(help="Label for this run (default: run-<UTC timestamp>).")
    ] = None,
    rejudge: Annotated[
        bool, typer.Option("--rejudge", help="Judge items that already have a verdict again.")
    ] = False,
    include_reference: Annotated[
        bool,
        typer.Option("--include-reference",
                     help="Show the reference solution to holistic and pairwise judges too."),
    ] = False,
    concurrency: Annotated[int | None, typer.Option(help="Max concurrent API calls.")] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(help="Where to write judge outputs (default: <data-dir>/judge_outputs). "
                     "Use a separate directory for ablations such as --include-reference."),
    ] = None,
    data_dir: DataDir = Path("data"),
    pricing_path: PricingPath = Path("config/pricing.yaml"),
) -> None:
    """Run judges over the responses; resumable, appends to data/judge_outputs/."""
    judge_models = _split(judges)
    mode_list = _split(modes)
    unknown = [m for m in mode_list if m not in ALL_MODES]
    if not judge_models or not mode_list or unknown:
        console.print(f"[red]Give at least one judge and modes from {', '.join(ALL_MODES)}"
                      + (f" (unknown: {', '.join(unknown)})" if unknown else "") + ".[/red]")
        raise typer.Exit(1)
    selected_modes: list[JudgeMode] = [m for m in ALL_MODES if m in mode_list]
    pricing = _load_pricing_for(pricing_path, judge_models)

    prompts_by_id = load_prompts(data_dir / "prompts.jsonl")
    prompts = list(prompts_by_id.values())[:limit]
    responses_path = data_dir / "responses.jsonl"
    if not responses_path.exists():
        console.print("No responses yet. Run `judge-bench generate` first.")
        raise typer.Exit(1)
    kept = {p.id for p in prompts}
    responses = [r for r in load_responses(responses_path, prompts_by_id).values()
                 if r.prompt_id in kept]

    run = run_id or f"run-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    client = make_client(pricing, concurrency)
    out_dir = output_dir or data_dir / "judge_outputs"
    tasks, skipped = plan_judge_tasks(client, judge_models, selected_modes, prompts, responses,
                                      out_dir, run, include_reference=include_reference,
                                      rejudge=rejudge)

    table = Table(title=f"Judge plan ({run})")
    for column in ("judge", "mode", "already done", "to run", "cached", "rough cost"):
        table.add_column(column, justify="left" if column in ("judge", "mode") else "right")
    needs_api: set[str] = set()
    total_cost = 0.0
    for judge_model in judge_models:
        for mode in selected_modes:
            group = [t for t in tasks if t.judge_model == judge_model and t.mode == mode]
            uncached = [t for t in group if not client.is_cached(t.request)]
            cost = sum(
                pricing.cost_usd(judge_model, count_tokens((t.request.system or "")
                                                           + t.request.prompt),
                                 ASSUMED_JUDGE_OUTPUT_TOKENS[mode])
                for t in uncached
            )
            total_cost += cost
            if uncached:
                needs_api.add(judge_model)
            table.add_row(judge_model, mode, str(skipped[(judge_model, mode)]), str(len(group)),
                          str(len(group) - len(uncached)), f"${cost:.2f}")
    console.print(table)
    console.print(f"Rough total for uncached calls: ${total_cost:.2f} (estimates assume "
                  "typical output lengths; actual spend is printed after the run).")
    if not tasks:
        console.print("Nothing to judge: every item already has a verdict (use --rejudge).")
        return
    _require_keys(sorted(needs_api))
    if dry_run:
        return

    parse_errors = 0
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                  TimeElapsedColumn(), console=console) as progress:
        bar = progress.add_task("Judging", total=len(tasks))

        def on_done(task: JudgeTask, record: JudgeRecord | None) -> None:
            nonlocal parse_errors
            if record is not None and record.parse_error is not None:
                parse_errors += 1
            progress.advance(bar)

        failures = asyncio.run(run_judge_tasks(tasks, on_done))

    console.print(_usage_table(client))
    written = len(tasks) - len(failures)
    console.print(f"Wrote {written} judgments to {out_dir}/ ({parse_errors} with parse errors; "
                  f"spent ${client.total_cost_usd:.2f}).")
    if failures:
        for task, error in failures[:10]:
            console.print(f"[red]failed[/red] {task.judge_model} {task.mode} {task.key}: {error}")
        console.print("Re-run the same command to retry; finished judgments are kept.")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    data_dir: DataDir = Path("data"),
    reports_dir: Annotated[Path, typer.Option(help="Where to write the report.")] = Path(
        "reports"
    ),
    run_id: Annotated[str | None, typer.Option(help="Only use records from this run.")] = None,
    judge_outputs: Annotated[
        Path | None,
        typer.Option(help="Directory of judge outputs (default: <data-dir>/judge_outputs)."),
    ] = None,
    update_readme_file: Annotated[
        bool,
        typer.Option("--update-readme",
                     help="Also regenerate the results section of README.md from the data."),
    ] = False,
    readme: Annotated[Path, typer.Option(help="README to update.")] = Path("README.md"),
    grades_file: Annotated[
        Path | None,
        typer.Option("--grades",
                     help="Grades to measure agreement against "
                          "(default: <data-dir>/human_grades.jsonl)."),
    ] = None,
    grades_label: Annotated[
        str,
        typer.Option(help="How the report describes those grades, e.g. 'reference grades "
                          "by <model> (model-generated, not human)'."),
    ] = "human grades",
) -> None:
    """Compute the metrics and write reports/benchmark_summary.md plus charts."""
    prompts = load_prompts(data_dir / "prompts.jsonl")
    responses_path = data_dir / "responses.jsonl"
    responses = load_responses(responses_path, prompts) if responses_path.exists() else {}
    grades_path = grades_file or data_dir / "human_grades.jsonl"
    grades = load_human_grades(grades_path, prompts, responses) if grades_path.exists() else {}
    records = load_judge_outputs(judge_outputs or data_dir / "judge_outputs")
    if run_id is not None:
        records = [r for r in records if r.run_id == run_id]
    summaries = compute_summaries(prompts, responses, grades, records)
    context = ReportContext(
        generated_at=datetime.now(UTC),
        n_prompts=len(prompts),
        n_responses=len(responses),
        n_human_grades=len(grades),
        n_judge_records=len(records),
        run_id=run_id,
        n_judgments_used=len(latest_records(records)),
        n_prompts_answered=len({r.prompt_id for r in responses.values()}),
        grades_label=grades_label,
    )
    paths = write_report(summaries, context, reports_dir)
    if update_readme_file:
        try:
            update_readme(readme, render_readme_results(summaries, context))
        except (OSError, ValueError) as error:
            console.print(f"[red]Could not update {readme}: {error}[/red]")
            raise typer.Exit(1) from error
        paths.append(readme)

    table = Table(title="Benchmark summary (full table in the report)")
    table.add_column("judge", no_wrap=True)
    table.add_column("mode", no_wrap=True)
    for column in ("n", "QW κ", "ρ", "flip", "stamp", "verbose wins", "$/100"):
        table.add_column(column, justify="right")
    for s in summaries:
        table.add_row(s.judge_model, s.judge_mode, str(s.n_records), fmt_number(s.qwk),
                      fmt_number(s.spearman), fmt_rate(s.flip_rate),
                      fmt_rate(s.rubber_stamp_rate), fmt_rate(s.verbose_beats_concise_rate),
                      fmt_usd(s.cost_per_100_evals_usd))
    console.print(table)
    for path in paths:
        console.print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

# A cheap model per provider for the key test (each must be in config/pricing.yaml
# only for real runs; the check itself calls the backend directly and costs a fraction
# of a cent).
CHECK_MODELS: dict[Provider, str] = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "google": "gemini-3.5-flash-lite",
}


def key_status(exc: BaseException | None) -> tuple[bool, str]:
    """Whether a key works, judging by the outcome of a one-off test call."""
    if exc is None:
        return True, "works"
    if isinstance(exc, ProviderError):  # the provider answered: the key is fine
        return True, "works"
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (401, 403):
        return False, "rejected (invalid, revoked or without access)"
    if status == 429:
        return True, "works, but rate-limited or out of quota right now"
    if status == 404:
        return False, f"key accepted, but the test model isn't available ({exc})"[:120]
    return False, f"error: {type(exc).__name__}: {exc}"[:120]


@app.command()
def check(
    call: Annotated[
        bool, typer.Option("--call/--no-call", help="Test each key with one tiny API call.")
    ] = True,
) -> None:
    """Show which provider API keys are set, and test that they work."""
    table = Table(title="API keys")
    for column in ("provider", "variable", "key", "status"):
        table.add_column(column)
    working: list[Provider] = []
    for provider, variable in API_KEY_ENV.items():
        value = os.environ.get(variable, "")
        if not value:
            table.add_row(provider, variable, "not set", "—")
            continue
        masked = f"{value[:7]}…{value[-4:]}" if len(value) > 12 else "set"
        if not call:
            table.add_row(provider, variable, masked, "not tested (--no-call)")
            continue
        request = CompletionRequest(
            model=CHECK_MODELS[provider], prompt="Reply with the word ok.", max_output_tokens=256
        )
        error: BaseException | None = None
        try:
            result: RawCompletion = asyncio.run(make_backend(provider).complete(request))
            del result
        except Exception as exc:  # noqa: BLE001 - classified below
            error = exc
        ok, status = key_status(error)
        if ok:
            working.append(provider)
        table.add_row(provider, variable, masked, f"[{'green' if ok else 'red'}]{status}[/]")
    console.print(table)
    if not call:
        return
    if not working:
        console.print(
            "No working API key. Add one to .env (see .env.example). Note that a variable "
            "exported in your shell takes precedence over .env."
        )
        raise typer.Exit(1)
    console.print(
        "Next: preview a run and its cost with --dry-run, e.g.\n"
        "  judge-bench judge --judges claude-haiku-5-5 --modes holistic --limit 3 --dry-run"
    )
