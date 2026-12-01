"""Blind terminal grading tool that writes data/human_grades.jsonl (CONTRACT.md §1.3).

Shows one task, its reference solution, one response and the 5 rubric criteria, and
records each criterion with a single key:

    y = pass   n = fail   b = back one criterion   u = undo the previous response
    s = skip   q = quit (Ctrl-C also quits; grades are saved after every response)

Model names and flaw types are hidden, and each prompt's responses come in a shuffled
order. Run it again to resume where you stopped.

Usage:
    python scripts/human_grade.py
    python scripts/human_grade.py --regrade py_01__claude-sonnet-5-5
"""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from judge_bench.dataio import load_human_grades, load_prompts, load_responses
from judge_bench.grading import (
    GradingSession,
    adversarial_surprises,
    delete_grade,
    load_grades,
)

ROOT = Path(__file__).resolve().parent.parent
console = Console()


def main(
    data_dir: Annotated[Path, typer.Option(help="Directory with the JSONL files.")] = ROOT
    / "data",
    regrade: Annotated[
        str | None, typer.Option(help="Comma-separated response ids to grade again.")
    ] = None,
    seed: Annotated[str, typer.Option(help="Seed for the blind response order.")] = "judge-bench",
) -> None:
    """Grade every ungraded response, one criterion per keypress."""
    prompts = load_prompts(data_dir / "prompts.jsonl")
    responses_path = data_dir / "responses.jsonl"
    if not responses_path.exists():
        console.print("No responses yet. Run scripts/generate_responses.py first.")
        raise typer.Exit(1)
    responses = load_responses(responses_path, prompts)
    grades_path = data_dir / "human_grades.jsonl"
    if grades_path.exists():
        load_human_grades(grades_path, prompts, responses)  # fail early on a bad file

    for response_id in [r.strip() for r in (regrade or "").split(",") if r.strip()]:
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
            f"  python scripts/generate_responses.py --only {ids} --force"
        )


if __name__ == "__main__":
    typer.run(main)
