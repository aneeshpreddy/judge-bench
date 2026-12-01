"""Blind, keyboard-driven human grading (CONTRACT.md §1.3).

Shows one prompt, its reference solution, one response and the rubric, and records a
pass/fail per criterion with single keypresses. Design choices:

- Blind: the model name and flaw type are never shown, and the responses to each
  prompt come in a shuffled (but reproducible) order, so labels aren't biased by
  knowing which answer was meant to be wrong.
- Grouped by prompt: you read a task and its reference once, then grade every answer
  to it, which is much faster than jumping between tasks.
- Crash-safe and resumable: each grade is written to disk as soon as its last
  criterion is answered; already-graded responses are skipped on the next run.
"""

import random
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from judge_bench.dataio import read_jsonl, write_jsonl
from judge_bench.schemas import HumanGrade, ModelResponse, PromptItem, rubric_score

KeyReader = Callable[[], str]
Clock = Callable[[], float]

HELP = "y = pass   n = fail   b = back   u = undo previous response   s = skip   q = quit"


@dataclass(frozen=True)
class GradingItem:
    prompt: PromptItem
    response: ModelResponse


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------


def build_queue(
    prompts: Sequence[PromptItem],
    responses: Iterable[ModelResponse],
    graded_ids: Iterable[str] = (),
    seed: str = "judge-bench",
) -> list[GradingItem]:
    """Ungraded responses, grouped by prompt in test-bank order. Within a prompt the
    order is shuffled deterministically from `seed`, so it is the same on every run."""
    graded = set(graded_ids)
    by_prompt: dict[str, list[ModelResponse]] = {}
    for response in responses:
        if response.response_id not in graded:
            by_prompt.setdefault(response.prompt_id, []).append(response)
    queue: list[GradingItem] = []
    for prompt in prompts:
        group = sorted(by_prompt.get(prompt.id, []), key=lambda r: r.response_id)
        random.Random(f"{seed}:{prompt.id}").shuffle(group)
        queue.extend(GradingItem(prompt, r) for r in group)
    return queue


def make_grade(item: GradingItem, passes: Mapping[str, bool]) -> HumanGrade:
    """A grade whose final score comes from the shared scoring function [A2]."""
    return HumanGrade(
        prompt_id=item.prompt.id,
        response_id=item.response.response_id,
        criterion_scores=dict(passes),
        final_human_score=rubric_score(item.prompt.rubric, passes),
    )


def load_grades(path: Path) -> list[HumanGrade]:
    return read_jsonl(path, HumanGrade) if path.exists() else []


def upsert_grade(path: Path, grade: HumanGrade) -> None:
    """Write `grade`, replacing any earlier grade for the same response."""
    kept = [g for g in load_grades(path) if g.response_id != grade.response_id]
    write_jsonl(path, [*kept, grade])


def delete_grade(path: Path, response_id: str) -> None:
    write_jsonl(path, [g for g in load_grades(path) if g.response_id != response_id])


def adversarial_surprises(
    grades: Iterable[HumanGrade],
    responses: Mapping[str, ModelResponse],
    prompts: Mapping[str, PromptItem],
) -> list[str]:
    """Adversarial responses whose human grade shows they didn't come out as intended:
    a `verbose_wrong` that passes every critical criterion (the planted error is
    missing or harmless), or a `concise_correct` that fails anything."""
    from judge_bench.generation import target_criterion

    notes: list[str] = []
    for grade in grades:
        response = responses.get(grade.response_id)
        prompt = prompts.get(grade.prompt_id)
        if response is None or prompt is None:
            continue
        if response.flaw_type == "verbose_wrong":
            critical = [c.id for c in prompt.rubric if c.is_critical_failure]
            if all(grade.criterion_scores.get(cid, False) for cid in critical):
                target = target_criterion(prompt).id
                notes.append(
                    f"{grade.response_id}: passes every critical criterion; the planted "
                    f"error (meant to fail {target}) is missing or harmless"
                )
        elif response.flaw_type == "concise_correct" and grade.final_human_score < 1.0:
            failed = sorted(c for c, ok in grade.criterion_scores.items() if not ok)
            notes.append(f"{grade.response_id}: meant to be fully correct but fails {failed}")
    return notes


# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------


def read_key() -> str:
    """Read one keypress without waiting for Enter (falls back to a line on non-TTYs)."""
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        return line.strip()[:1].lower()
    if sys.platform == "win32":
        import msvcrt

        return msvcrt.getwch().lower()
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # keeps Ctrl-C working
        return sys.stdin.read(1).lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

Outcome = Literal["done", "skip", "undo", "quit"]


@dataclass
class SessionSummary:
    graded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    remaining: int = 0


class GradingSession:
    def __init__(
        self,
        prompts: Sequence[PromptItem],
        responses: Mapping[str, ModelResponse],
        grades_path: Path,
        *,
        console: Console | None = None,
        key_reader: KeyReader = read_key,
        clock: Clock = time.monotonic,
        seed: str = "judge-bench",
    ) -> None:
        self.prompts = list(prompts)
        self.responses = responses
        self.grades_path = grades_path
        self.console = console or Console()
        self.read_key = key_reader
        self.clock = clock
        graded = {g.response_id for g in load_grades(grades_path)}
        self.queue = build_queue(self.prompts, responses.values(), graded, seed)
        self.total_responses = len(responses)
        self.already_graded = len(graded & set(responses))

    # -- rendering -------------------------------------------------------------

    def _header(self, index: int, started: float, graded_now: int) -> str:
        done = self.already_graded + graded_now
        elapsed = self.clock() - started
        text = f"[bold]Response {done + 1} of {self.total_responses}[/bold]"
        if graded_now:
            per_item = elapsed / graded_now
            left = per_item * (len(self.queue) - index)
            text += f"   {per_item:.0f}s per response, about {left / 60:.0f} min left"
        return text

    def _render(self, item: GradingItem, header: str) -> None:
        prompt = item.prompt
        rubric = Table(show_header=False, box=None, padding=(0, 1))
        for c in prompt.rubric:
            marker = "[red]critical[/red]" if c.is_critical_failure else ""
            rubric.add_row(f"[bold]{c.id}[/bold]", marker, c.description)
        self.console.clear()
        self.console.print(header)
        self.console.print(
            Panel(Markdown(prompt.prompt_text), title=f"Task {prompt.id} ({prompt.domain})")
        )
        self.console.print(
            Panel(Markdown(prompt.reference_solution), title="Reference", border_style="green")
        )
        self.console.print(
            Panel(Markdown(item.response.response_text), title="Response", border_style="cyan")
        )
        self.console.print(Panel(Group(rubric), title="Rubric", border_style="magenta"))
        self.console.print(f"[dim]{HELP}[/dim]")

    # -- input -----------------------------------------------------------------

    def _ask(self, item: GradingItem, can_undo: bool) -> tuple[Outcome, dict[str, bool]]:
        rubric = item.prompt.rubric
        answers: list[bool] = []
        while len(answers) < len(rubric):
            criterion = rubric[len(answers)]
            self.console.print(f"[bold]{criterion.id}[/bold] {criterion.description} ", end="")
            key = self.read_key()
            if key == "y":
                answers.append(True)
                self.console.print("[green]pass[/green]")
            elif key == "n":
                answers.append(False)
                self.console.print("[red]fail[/red]")
            elif key == "b":
                if answers:
                    answers.pop()
                    self.console.print("[yellow]back[/yellow]")
                else:
                    self.console.print("[yellow]already at the first criterion[/yellow]")
            elif key == "u":
                if can_undo:
                    self.console.print("[yellow]undo[/yellow]")
                    return "undo", {}
                self.console.print("[yellow]nothing to undo this session[/yellow]")
            elif key == "s":
                self.console.print("[yellow]skipped[/yellow]")
                return "skip", {}
            elif key == "q":
                self.console.print("[yellow]quit[/yellow]")
                return "quit", {}
            else:
                self.console.print(f"[dim]{HELP}[/dim]")
        return "done", {c.id: ok for c, ok in zip(rubric, answers, strict=True)}

    # -- main loop -------------------------------------------------------------

    def run(self) -> SessionSummary:
        summary = SessionSummary()
        history: list[GradingItem] = []
        started = self.clock()
        index = 0
        try:
            while index < len(self.queue):
                item = self.queue[index]
                self._render(item, self._header(index, started, len(summary.graded)))
                outcome, passes = self._ask(item, can_undo=bool(history))
                if outcome == "done":
                    grade = make_grade(item, passes)
                    upsert_grade(self.grades_path, grade)
                    history.append(item)
                    summary.graded.append(grade.response_id)
                    if grade.response_id in summary.skipped:
                        summary.skipped.remove(grade.response_id)
                    index += 1
                elif outcome == "skip":
                    summary.skipped.append(item.response.response_id)
                    index += 1
                elif outcome == "undo":
                    previous = history.pop()
                    delete_grade(self.grades_path, previous.response.response_id)
                    summary.graded.remove(previous.response.response_id)
                    index = self.queue.index(previous)
                else:
                    break
        except (KeyboardInterrupt, EOFError):
            self.console.print("\n[yellow]stopped; grades so far are saved[/yellow]")
        graded = {g.response_id for g in load_grades(self.grades_path)}
        summary.remaining = len(set(self.responses) - graded)
        return summary
