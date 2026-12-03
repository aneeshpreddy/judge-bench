"""Shared building blocks for the test bank (scripts/seed_dataset.py and friends).

A seed prompt bundles the PromptItem, a `verify` function that proves its reference
solution correct, and an answer `check` used by scripts/precheck_responses.py.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from judge_bench.schemas import PromptItem, RubricCriterion

Rows = dict[str, list[tuple[Any, ...]]]


@dataclass(frozen=True)
class PythonCheck:
    """Objective check of a Python answer (used by scripts/precheck_responses.py)."""

    needles: tuple[str, ...]  # the answer's code block must contain all of these
    run: Callable[[str], list[str]]  # executes the code; returns names of failed checks
    trace: tuple[tuple[str, str], ...] = ()  # (name, regex) the answer's text must match


@dataclass(frozen=True)
class SqlCheck:
    schema: str
    rows: Rows
    expected: list[tuple[Any, ...]]

    def run(self, query: str) -> list[tuple[Any, ...]]:
        """Run a query on this prompt's fixture data in SQLite."""
        return run_sql(self.schema, self.rows, query)


@dataclass(frozen=True)
class MathCheck:
    answers: tuple[tuple[str, str], ...]  # (name, exact value that must appear)


AnswerCheck = PythonCheck | SqlCheck | MathCheck


@dataclass(frozen=True)
class SeedPrompt:
    item: PromptItem
    verify: Callable[[], None]  # raises AssertionError if the reference is wrong
    check: AnswerCheck  # how scripts/precheck_responses.py checks an answer


def rubric(*criteria: tuple[str, bool]) -> list[RubricCriterion]:
    """Criteria c1..c5 from (description, is_critical_failure) pairs, all weight 1."""
    return [
        RubricCriterion(id=f"c{i}", description=d, weight=1.0, is_critical_failure=crit)
        for i, (d, crit) in enumerate(criteria, start=1)
    ]


def load_namespace(code: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(code, namespace)  # trusted code defined in this file
    return namespace


def load_function(code: str, name: str) -> Callable[..., Any]:
    fn: Callable[..., Any] = load_namespace(code)[name]
    return fn


def raises(exc_type: type[BaseException], fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except exc_type:
        return True
    return False


def run_checks(named: dict[str, Callable[[], bool]]) -> list[str]:
    """Run named boolean checks; return the names of those that fail or raise."""
    failed: list[str] = []
    for name, fn in named.items():
        try:
            ok = bool(fn())
        except Exception as error:  # noqa: BLE001 - any error means the check failed
            failed.append(f"{name} ({type(error).__name__})")
            continue
        if not ok:
            failed.append(name)
    return failed


def python_block(code: str) -> str:
    return f"```python\n{code}```"


def sql_block(query: str) -> str:
    return f"```sql\n{query}```"


def run_sql(schema: str, rows: Rows, query: str) -> list[tuple[Any, ...]]:
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(schema)
        for table, values in rows.items():
            if values:
                marks = ", ".join("?" * len(values[0]))
                db.executemany(f"INSERT INTO {table} VALUES ({marks})", values)
        return [tuple(r) for r in db.execute(query).fetchall()]
    finally:
        db.close()


def verify_sql(
    schema: str,
    rows: Rows,
    reference: str,
    expected: list[tuple[Any, ...]],
    traps: dict[str, str],
) -> None:
    got = run_sql(schema, rows, reference)
    assert got == expected, f"reference query returned {got}, expected {expected}"
    for name, trap in traps.items():
        trap_result = run_sql(schema, rows, trap)
        assert trap_result != expected, f"fixture does not expose the trap: {name}"
