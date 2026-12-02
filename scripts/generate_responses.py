"""Generate candidate responses into data/responses.jsonl (CONTRACT.md §1.2).

For every prompt: one normal answer per respondent model, plus a `verbose_wrong` and a
`concise_correct` answer written by the adversary model. Completed calls are cached
under JUDGE_BENCH_CACHE_DIR, so re-running only pays for what is missing.

Usage:
    python scripts/generate_responses.py --dry-run        # plan and cost estimate only
    python scripts/generate_responses.py                  # generate what is missing
    python scripts/generate_responses.py --only py_01__verbose_wrong --force
                                                          # regenerate one response
"""

import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from judge_bench.dataio import (
    count_tokens,
    load_pricing,
    load_prompts,
    load_responses,
    write_jsonl,
)
from judge_bench.generation import (
    PlannedResponse,
    generate,
    merge_responses,
    plan_responses,
    qa_warnings,
)
from judge_bench.grading import delete_grade, load_grades
from judge_bench.providers import LLMClient, missing_api_keys
from judge_bench.schemas import PricingTable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESPONDENTS = "claude-sonnet-5-5,gpt-6.2-sol,gemini-3.8-flash,claude-haiku-4-5"
DEFAULT_ADVERSARY = "claude-opus-5-5"
# Rough output size per response for the dry-run estimate, including thinking tokens.
ASSUMED_OUTPUT_TOKENS = 2_000

console = Console()


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _estimate_usd(plan: list[PlannedResponse], pricing: PricingTable) -> float:
    total = 0.0
    for p in plan:
        input_tokens = count_tokens((p.request.system or "") + p.request.prompt)
        total += pricing.cost_usd(p.request.model, input_tokens, ASSUMED_OUTPUT_TOKENS)
    return total


def _print_plan(plan: list[PlannedResponse], pricing: PricingTable) -> None:
    counts: dict[tuple[str, str], int] = {}
    for p in plan:
        key = (p.model_name, p.flaw_type or "normal")
        counts[key] = counts.get(key, 0) + 1
    table = Table(title=f"{len(plan)} responses to generate")
    table.add_column("model")
    table.add_column("kind")
    table.add_column("count", justify="right")
    for (model, kind), n in sorted(counts.items()):
        table.add_row(model, kind, str(n))
    console.print(table)
    console.print(
        f"Rough cost if nothing is cached: ${_estimate_usd(plan, pricing):.2f} "
        f"(assumes ~{ASSUMED_OUTPUT_TOKENS} output tokens per response)"
    )


def main(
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
    data_dir: Annotated[Path, typer.Option(help="Directory with the JSONL files.")] = ROOT
    / "data",
    pricing_path: Annotated[Path, typer.Option(help="Pricing table.")] = ROOT
    / "config"
    / "pricing.yaml",
) -> None:
    """Generate normal and adversarial responses for every prompt."""
    load_dotenv(ROOT / ".env")
    respondents = _split(models)
    pricing = load_pricing(pricing_path)
    pricing.require([*respondents, adversary_model])

    prompts = load_prompts(data_dir / "prompts.jsonl")
    prompt_list = list(prompts.values())[:limit]
    responses_path = data_dir / "responses.jsonl"
    existing = load_responses(responses_path, prompts) if responses_path.exists() else {}

    plan = plan_responses(
        prompt_list,
        respondents,
        adversary_model,
        existing_ids=existing,
        only_ids=_split(only) if only else None,
        force=force,
    )
    if not plan:
        console.print("Nothing to generate: every planned response already exists.")
        return
    _print_plan(plan, pricing)

    missing = missing_api_keys({p.request.model for p in plan})
    if missing:
        console.print(
            f"[red]Missing API keys: {', '.join(missing)}.[/red] Add them to .env, or pick "
            "models you have keys for with --models / --adversary-model."
        )
        raise typer.Exit(1)
    if dry_run:
        return

    cache_dir = ROOT / os.environ.get("JUDGE_BENCH_CACHE_DIR", ".cache") / "completions"
    client = LLMClient(
        pricing,
        cache_dir=cache_dir,
        max_concurrency=int(os.environ.get("JUDGE_BENCH_MAX_CONCURRENCY", "8")),
    )
    with console.status(f"Generating {len(plan)} responses..."):
        result = asyncio.run(generate(plan, client, refresh=force))

    merged = merge_responses(existing, result.responses, list(prompts))
    write_jsonl(responses_path, merged)
    cached = sum(c.cached for c in result.completions)
    console.print(
        f"Wrote {len(result.responses)} responses ({cached} from cache) to {responses_path}; "
        f"spent ${result.spent_usd:.2f}."
    )

    # A regenerated response invalidates any human grade it had.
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


if __name__ == "__main__":
    typer.run(main)
