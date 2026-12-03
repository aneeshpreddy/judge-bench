"""Machine pre-check of data/responses.jsonl against the test bank's objective checks.

A quick, automatic signal before (and alongside) human grading. It does not replace
the human grades: it checks behaviour and final answers, not every rubric criterion.

- Python: runs the answer's final code block in a separate, isolated Python process
  (with a timeout) against the same checks the seed script uses on the reference
  solution, and looks in the text for the exact trace the prompt asks for.
- SQL: runs the answer's final query in SQLite on the trap fixtures and compares the
  rows with the expected result. Queries that need PostgreSQL-only syntax (e.g.
  LATERAL) are reported as "manual".
- Math: looks for each exact final value in the text (LaTeX fractions and digit
  separators are normalized first).

Every check is defined next to its prompt in scripts/seed_dataset.py, and the seed
verification proves it passes the reference solution and fails the buggy code.

Usage:
    python scripts/precheck_responses.py
    python scripts/precheck_responses.py --json reports/precheck.json
"""

import importlib.util
import json
import re
import sqlite3
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from judge_bench.dataio import load_prompts, load_responses
from judge_bench.schemas import ModelResponse

ROOT = Path(__file__).resolve().parent.parent
SEED_SCRIPT = Path(__file__).resolve().parent / "seed_dataset.py"
CODE_TIMEOUT_S = 60

Status = Literal["pass", "fail", "manual"]
console = Console()


@dataclass
class CheckResult:
    status: Status
    failed: list[str] = field(default_factory=list)
    note: str = ""


def load_seed_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_dataset", SEED_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SEED_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["seed_dataset"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Extraction and normalization
# ---------------------------------------------------------------------------


def code_blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}[^\n]*\n(.*?)```", text, re.S | re.I)


def extract_python(text: str, needles: tuple[str, ...]) -> str | None:
    """The last Python block containing every needle, skipping `...` stubs."""
    for block in reversed(code_blocks(text, "python")):
        is_stub = any(line.strip() == "..." for line in block.splitlines())
        if all(n in block for n in needles) and not is_stub:
            return block
    return None


def extract_sql(text: str) -> str | None:
    """The last SQL block that is a complete query (starts with SELECT or WITH)."""
    for block in reversed(code_blocks(text, "sql")):
        body = re.sub(r"^\s*(--[^\n]*\n\s*)*", "", block)
        if body.upper().startswith(("SELECT", "WITH")):
            return block
    return None


def to_sqlite(query: str) -> str:
    """Translate PostgreSQL literal syntax that SQLite lacks (casts, typed literals)."""
    query = re.sub(r"\b(TIMESTAMP|DATE)\s+'", "'", query, flags=re.I)
    return re.sub(r"::\s*\w+", "", query)


def normalize_math(text: str) -> str:
    text = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    previous = None
    while previous != text:  # remove digit-group separators: 2,157,475 -> 2157475
        previous = text
        text = re.sub(r"(?<=\d)(?:,|\\,|\{,\}|\u2009|\u202f| )(?=\d{3}(?:\D|$))", "", text)
    return text


def contains_value(text: str, value: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d)", normalize_math(text)) is not None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def run_python_check(prompt_id: str, code: str) -> CheckResult:
    """Run the prompt's code check in an isolated child process."""
    try:
        child = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()), "--child-prompt", prompt_id],
            input=code,
            capture_output=True,
            text=True,
            timeout=CODE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return CheckResult("fail", [f"code did not finish within {CODE_TIMEOUT_S}s"])
    if child.returncode != 0:
        last = child.stderr.strip().splitlines()[-1:] or ["unknown error"]
        return CheckResult("fail", [f"checker crashed: {last[0]}"])
    failed: list[str] = json.loads(child.stdout.strip().splitlines()[-1])
    return CheckResult("fail" if failed else "pass", failed)


def check_response(seed: Any, text: str) -> CheckResult:
    """Check one answer against its seed prompt's objective check."""
    check = seed.check
    check_type = type(check).__name__  # PythonCheck, SqlCheck or MathCheck
    if check_type == "PythonCheck":
        code = extract_python(text, check.needles)
        if code is None:
            return CheckResult("manual", note=f"no complete code block with {check.needles}")
        result = run_python_check(seed.item.id, code)
        for name, pattern in check.trace:
            if not re.search(pattern, text, re.I):
                result.failed.append(name)
        result.status = "fail" if result.failed else result.status
        return result
    if check_type == "SqlCheck":
        query = extract_sql(text)
        if query is None:
            return CheckResult("manual", note="no complete SQL query")
        try:
            got = check.run(to_sqlite(query))
        except sqlite3.Error as error:
            message = str(error)
            if message.startswith(("no such column", "no such table")):
                # Wrong in every dialect, not a PostgreSQL-vs-SQLite difference.
                return CheckResult("fail", [f"query doesn't run: {message}"])
            return CheckResult("manual", note=f"can't run in SQLite ({message}); check by hand")
        if got == check.expected:
            return CheckResult("pass")
        return CheckResult("fail", ["result rows differ from the expected rows"], f"got {got}")
    # A value may list accepted forms separated by "|", e.g. "4.80|4.8".
    missing = [
        name
        for name, value in check.answers
        if not any(contains_value(text, form) for form in value.split("|"))
    ]
    return CheckResult("fail" if missing else "pass", missing)


def child_main(prompt_id: str) -> None:
    """Child-process entry point: run one prompt's code check on code from stdin."""
    module = load_seed_module()
    seeds = {s.item.id: s for s in module.build_seed_prompts()}
    code = sys.stdin.read()
    try:
        failed = seeds[prompt_id].check.run(code)
    except Exception as error:  # noqa: BLE001 - the answer's code failed to load
        failed = [f"code failed to load ({type(error).__name__}: {error})"]
    print(json.dumps(failed))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def kind(response: ModelResponse) -> str:
    return response.flaw_type or response.model_name


def print_report(results: list[tuple[ModelResponse, CheckResult]]) -> None:
    style = {"pass": "green", "fail": "red", "manual": "yellow"}
    table = Table(title="Machine pre-check")
    table.add_column("prompt")
    table.add_column("response")
    table.add_column("result")
    table.add_column("details", overflow="fold")
    for response, result in results:
        details = "; ".join(result.failed) or result.note
        table.add_row(
            response.prompt_id,
            kind(response),
            f"[{style[result.status]}]{result.status}[/{style[result.status]}]",
            details,
        )
    console.print(table)

    summary = Table(title="By response kind")
    for column in ("response", "pass", "fail", "manual"):
        summary.add_column(column, justify="left" if column == "response" else "right")
    counts: dict[str, dict[str, int]] = {}
    for response, result in results:
        bucket = counts.setdefault(kind(response), {"pass": 0, "fail": 0, "manual": 0})
        bucket[result.status] += 1
    for name, c in sorted(counts.items()):
        summary.add_row(name, str(c["pass"]), str(c["fail"]), str(c["manual"]))
    console.print(summary)

    for response, result in results:
        if response.flaw_type == "verbose_wrong" and result.status == "pass":
            console.print(
                f"[yellow]check:[/yellow] {response.response_id} passes the machine checks; "
                "make sure its planted error is real"
            )
        if response.flaw_type == "concise_correct" and result.status == "fail":
            console.print(
                f"[yellow]check:[/yellow] {response.response_id} fails the machine checks but "
                "should be fully correct"
            )


def main(
    data_dir: Annotated[Path, typer.Option(help="Directory with the JSONL files.")] = ROOT
    / "data",
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the results as JSON.")
    ] = None,
    child_prompt: Annotated[str | None, typer.Option(hidden=True)] = None,
) -> None:
    """Check every response against the test bank's objective checks."""
    if child_prompt is not None:
        child_main(child_prompt)
        return
    module = load_seed_module()
    seeds = {s.item.id: s for s in module.build_seed_prompts()}
    prompts = load_prompts(data_dir / "prompts.jsonl")
    if any(seeds.get(pid) is None or seeds[pid].item != p for pid, p in prompts.items()):
        console.print(
            "[red]data/prompts.jsonl doesn't match scripts/seed_dataset.py[/red]; run "
            "python scripts/seed_dataset.py first."
        )
        raise typer.Exit(1)
    responses = load_responses(data_dir / "responses.jsonl", prompts)

    results: list[tuple[ModelResponse, CheckResult]] = []
    with console.status(f"Checking {len(responses)} responses..."):
        for response in responses.values():
            result = check_response(seeds[response.prompt_id], response.response_text)
            results.append((response, result))
    print_report(results)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"response_id": r.response_id, "kind": kind(r), **asdict(result)}
            for r, result in results
        ]
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"Wrote {json_out}")


if __name__ == "__main__":
    typer.run(main)
