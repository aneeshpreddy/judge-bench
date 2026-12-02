"""Write the test bank to data/prompts.jsonl (CONTRACT.md §1.1).

10 hard prompts: 4 Python debugging, 3 STEM/engineering math, 3 SQL. Each has a
reference solution and exactly 5 binary rubric criteria that can be checked against a
response as pass/fail.

What makes them hard:
- Python bug reports describe one symptom, but the stated spec implies more bugs, and
  each asks for an exact trace of what the *buggy* code does.
- Math problems punish the intuitive shortcut (a Markov chain, a heat-loss ODE instead
  of a one-line formula, 13-digit exact combinatorics).
- SQL tasks hide classic traps: row multiplication from joining two one-to-many tables,
  as-of lookups, sessionization boundaries, and plausible-but-wrong "fixes" like
  SUM(DISTINCT ...).

Every reference solution is verified by code before anything is written:
- Python: the buggy code really misbehaves (including the exact trace asked for), and
  the fixed code shown in the reference passes targeted tests plus randomized
  comparisons with a brute-force model.
- SQL: the reference query runs in SQLite on fixture data and matches an answer
  computed independently in Python; every trap query (a classic wrong answer) must
  give a different result, which proves the fixture tells them apart.
- Math: every number quoted in the reference and rubric is recomputed independently
  (dynamic programming, value iteration, numerical integration).

Usage:
    python scripts/seed_dataset.py            # verify, then write data/prompts.jsonl
    python scripts/seed_dataset.py --check    # verify only
"""

import asyncio
import calendar
import math
import random
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

import typer

from judge_bench.dataio import read_jsonl, write_jsonl
from judge_bench.schemas import ModelResponse, PromptItem, RubricCriterion

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CRITERIA_PER_PROMPT = 5
EXPECTED_DOMAINS = {"python_debugging": 4, "stem_math": 3, "sql": 3}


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


# ===========================================================================
# Python debugging
# ===========================================================================

LRU_BUGGY = """\
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        if len(self.data) >= self.capacity:
            self.data.popitem(last=False)
        self.data[key] = value
"""

LRU_FIXED = """\
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.data:
            self.data.move_to_end(key)
        elif len(self.data) >= self.capacity:
            self.data.popitem(last=False)
        self.data[key] = value
"""

LRU_SNIPPET = """\
c = LRUCache(2)
c.put("a", 1)
c.put("b", 2)
c.get("a")
c.put("c", 3)
print(c.get("a"), c.get("b"), c.get("c"))
"""


class _BruteLRU:
    """Reference model: a list of (key, value), most recently used last."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.items: list[tuple[int, int]] = []

    def get(self, key: int, default: int | None = None) -> int | None:
        for i, (k, v) in enumerate(self.items):
            if k == key:
                self.items.append(self.items.pop(i))
                return v
        return default

    def put(self, key: int, value: int) -> None:
        if self.capacity <= 0:
            return
        for i, (k, _) in enumerate(self.items):
            if k == key:
                self.items.pop(i)
                self.items.append((key, value))
                return
        if len(self.items) >= self.capacity:
            self.items.pop(0)
        self.items.append((key, value))


def _lru_snippet(cls: Any) -> tuple[Any, Any, Any]:
    c = cls(2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    return c.get("a"), c.get("b"), c.get("c")


def verify_lru() -> None:
    buggy = load_function(LRU_BUGGY, "LRUCache")
    fixed = load_function(LRU_FIXED, "LRUCache")
    # The trace asked for, and the latent bugs, are real.
    assert _lru_snippet(buggy) == (None, 2, 3), "buggy snippet should print: None 2 3"
    c = buggy(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("b", 20)
    assert c.get("a") is None, "buggy update should evict an unrelated key"
    assert raises(KeyError, lambda: buggy(0).put("a", 1)), "buggy capacity 0 should raise"
    # The fix meets every rubric example, and the answer check tells fix from bug.
    assert fixed(0).get("a", "dflt") == "dflt"
    assert check_lru(LRU_FIXED) == []
    assert "update evicts nothing" in check_lru(LRU_BUGGY)


def _lru_matches_model(cls: Any) -> bool:
    rng = random.Random(11)
    for _ in range(300):
        capacity = rng.randint(0, 4)
        real, model = cls(capacity), _BruteLRU(capacity)
        for _ in range(60):
            key = rng.randint(0, 6)
            if rng.random() < 0.5:
                if real.get(key) != model.get(key):
                    return False
            else:
                value = rng.randint(0, 99)
                real.put(key, value)
                model.put(key, value)
    return True


def check_lru(code: str) -> list[str]:
    cls = load_function(code, "LRUCache")

    def update() -> bool:
        c = cls(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("b", 20)
        return bool(c.get("a") == 1 and c.get("b") == 20)

    def zero() -> bool:
        z = cls(0)
        z.put("a", 1)
        return z.get("a") is None

    return run_checks(
        {
            "snippet gives 1 None 3": lambda: _lru_snippet(cls) == (1, None, 3),
            "update evicts nothing": update,
            "capacity 0 stores nothing": zero,
            "matches a reference LRU on random operations": lambda: _lru_matches_model(cls),
        }
    )


def py_lru_cache() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_01",
            domain="python_debugging",
            prompt_text=(
                "We put this LRU cache in front of a slow service. A hot key that is read "
                "constantly still gets evicted.\n\n"
                "Spec: `capacity` is a non-negative integer. `get(key, default)` returns the "
                "cached value or `default`; a successful `get` makes the key the most "
                "recently used. `put(key, value)` inserts or updates the key and makes it "
                "the most recently used; if inserting a *new* key would exceed the capacity, "
                "the least recently used key is evicted first. With capacity 0 the cache "
                "stores nothing: `put` does nothing and `get` returns the default.\n\n"
                + python_block(LRU_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "class.\n"
                "2. What exactly does this snippet print when run with the buggy class "
                "above?\n\n" + python_block(LRU_SNIPPET)
            ),
            reference_solution=(
                "Three bugs:\n\n"
                "1. `get` never refreshes recency, so a key that is read constantly stays "
                "least recently used and is evicted (the reported symptom). On a hit it must "
                "call `move_to_end(key)`.\n"
                "2. `put` evicts whenever the cache is full, even when the key already "
                "exists. Updating `b` in a full `{a, b}` cache evicts `a` for no reason. "
                "Assigning to an existing key also leaves it in its old position instead of "
                "making it most recently used.\n"
                "3. With capacity 0, `len(self.data) >= 0` is true on the first `put`, and "
                "`popitem` on an empty `OrderedDict` raises `KeyError`.\n\n"
                + python_block(LRU_FIXED)
                + "\n\n2. With the buggy class the snippet prints `None 2 3`: `get('a')` does "
                "not refresh `a`, so `put('c', 3)` evicts `a` instead of `b`. With the fixed "
                "class it prints `1 None 3`."
            ),
            rubric=rubric(
                (
                    "Identifies that `get` does not refresh recency, and the fix moves a hit "
                    "to the most recently used position (e.g. `move_to_end`).",
                    False,
                ),
                (
                    "Updating an existing key evicts nothing and makes that key the most "
                    "recently used: with capacity 2, after put(a, 1), put(b, 2), put(b, 20), "
                    "get(a) returns 1 and get(b) returns 20.",
                    True,
                ),
                (
                    "With capacity 0, the corrected `put` does not raise and a later `get` "
                    "returns the default.",
                    False,
                ),
                (
                    "With the corrected class, the snippet in the task prints `1 None 3`.",
                    True,
                ),
                ("States that the snippet prints `None 2 3` with the buggy class.", False),
            ),
        ),
        verify_lru,
        PythonCheck(
            needles=("class LRUCache", "def put"),
            run=check_lru,
            trace=(("states the buggy snippet prints None 2 3", r"None\W{1,6}2\W{1,6}3"),),
        ),
    )


MONTHS_BUGGY = """\
from datetime import date


def add_months(d, n):
    month = d.month + n
    year = d.year + month // 12
    month = month % 12
    return d.replace(year=year, month=month)
"""

MONTHS_FIXED = """\
import calendar
from datetime import date


def add_months(d, n):
    year, month0 = divmod(d.year * 12 + (d.month - 1) + n, 12)
    month = month0 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)
"""


def _brute_add_months(d: date, n: int) -> date:
    year, month = d.year, d.month
    step = 1 if n > 0 else -1
    for _ in range(abs(n)):
        month += step
        if month == 13:
            year, month = year + 1, 1
        elif month == 0:
            year, month = year - 1, 12
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def verify_add_months() -> None:
    buggy = load_function(MONTHS_BUGGY, "add_months")
    fixed = load_function(MONTHS_FIXED, "add_months")
    assert raises(ValueError, lambda: buggy(date(2024, 11, 30), 1)), "trace: ValueError"
    assert buggy(date(2024, 10, 15), 1) == date(2024, 11, 15), "buggy works for easy cases"
    assert raises(ValueError, lambda: buggy(date(2023, 1, 31), 1))
    assert raises(ValueError, lambda: buggy(date(2024, 1, 15), -1))
    assert fixed(date(2024, 12, 15), 1) == date(2025, 1, 15)
    assert fixed(date(2024, 3, 9), 0) == date(2024, 3, 9)
    assert check_add_months(MONTHS_FIXED) == []
    assert len(check_add_months(MONTHS_BUGGY)) >= 4


def _months_match_model(fn: Callable[..., Any]) -> bool:
    rng = random.Random(12)
    start = date(1999, 1, 1)
    for _ in range(5000):
        d = start + timedelta(days=rng.randint(0, 365 * 30))
        n = rng.randint(-40, 40)
        if fn(d, n) != _brute_add_months(d, n):
            return False
    return True


def check_add_months(code: str) -> list[str]:
    fn = load_function(code, "add_months")
    return run_checks(
        {
            "2023-01-31 + 1 is 2023-02-28": lambda: fn(date(2023, 1, 31), 1) == date(2023, 2, 28),
            "2024-01-31 + 1 is 2024-02-29": lambda: fn(date(2024, 1, 31), 1) == date(2024, 2, 29),
            "2024-01-15 - 1 is 2023-12-15": lambda: fn(date(2024, 1, 15), -1)
            == date(2023, 12, 15),
            "2024-05-31 - 15 is 2023-02-28": lambda: fn(date(2024, 5, 31), -15)
            == date(2023, 2, 28),
            "2024-11-30 + 1 is 2024-12-30": lambda: fn(date(2024, 11, 30), 1)
            == date(2024, 12, 30),
            "matches month-by-month stepping on random dates": lambda: _months_match_model(fn),
        }
    )


def py_add_months() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_02",
            domain="python_debugging",
            prompt_text=(
                "Our billing system schedules the next charge with `add_months`. Some "
                "billing runs crash.\n\n"
                "Spec: `add_months(d, n)` returns the date `n` calendar months after `d`. "
                "`n` may be negative or zero. The day of the month is kept, but clamped to "
                "the last day of the target month (January 31 plus one month is February 28, "
                "or February 29 in a leap year).\n\n"
                + python_block(MONTHS_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                "2. What exactly happens when the buggy version is called as "
                "`add_months(date(2024, 11, 30), 1)`?"
            ),
            reference_solution=(
                "Three bugs:\n\n"
                "1. Month arithmetic is done on 1-based months. Whenever the target month is "
                "December, `month % 12` is 0 and `month // 12` has already moved the year "
                "forward. November + 1 gives month 12, so year + 1 and month 0.\n"
                "2. Negative `n` that crosses a year boundary also produces month 0 "
                "(January − 1), or the wrong year.\n"
                "3. The day is never clamped, so January 31 + 1 month asks for February 31 "
                "and `replace` raises `ValueError`.\n\n"
                "Work with a zero-based month index and clamp the day:\n\n"
                + python_block(MONTHS_FIXED)
                + "\n\nChecks: `add_months(date(2023, 1, 31), 1)` gives 2023-02-28; "
                "`add_months(date(2024, 1, 31), 1)` gives 2024-02-29; "
                "`add_months(date(2024, 1, 15), -1)` gives 2023-12-15; "
                "`add_months(date(2024, 5, 31), -15)` gives 2023-02-28.\n\n"
                "2. The buggy call raises `ValueError` (month must be in 1..12): month 12 "
                "becomes year 2025, month 0. It does not return a date."
            ),
            rubric=rubric(
                (
                    "Identifies that a target month of December yields month 0 and an "
                    "advanced year, and the fix maps months through a zero-based index "
                    "(divmod or equivalent).",
                    False,
                ),
                (
                    "Clamps the day to the end of the target month: add_months(date(2023, 1, "
                    "31), 1) returns date(2023, 2, 28) and add_months(date(2024, 1, 31), 1) "
                    "returns date(2024, 2, 29).",
                    True,
                ),
                (
                    "Negative n works across year boundaries: add_months(date(2024, 1, 15), "
                    "-1) returns date(2023, 12, 15).",
                    True,
                ),
                ("add_months(date(2024, 5, 31), -15) returns date(2023, 2, 28).", False),
                (
                    "States that the buggy add_months(date(2024, 11, 30), 1) raises "
                    "ValueError rather than returning a date.",
                    False,
                ),
            ),
        ),
        verify_add_months,
        PythonCheck(
            needles=("def add_months",),
            run=check_add_months,
            trace=(("states the buggy call raises ValueError", r"ValueError"),),
        ),
    )


RETRY_BUGGY = """\
import time


def retry(times=3, delay=0.1, exceptions=(Exception,)):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    time.sleep(delay * 2 ** attempt)
            return fn(*args, **kwargs)
        return wrapper
    return decorator
"""

RETRY_FIXED = """\
import functools
import time


def retry(times=3, delay=0.1, exceptions=(Exception,)):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
                    time.sleep(delay * 2 ** attempt)
        return wrapper
    return decorator
"""


def _run_retry(
    code: str,
    *,
    times: int,
    delay: float,
    failures: int,
    exc: type[Exception] = ValueError,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> tuple[int, list[float], Any, Callable[[], Any]]:
    namespace = load_namespace(code)
    sleeps: list[float] = []
    namespace["time"] = SimpleNamespace(sleep=sleeps.append)  # wrapper looks this up
    if "sleep" in namespace:  # `from time import sleep`
        namespace["sleep"] = sleeps.append
    calls = 0

    def service() -> str:
        """Talk to the flaky service."""
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise exc(f"failure {calls}")
        return "ok"

    service.__name__ = "flaky"
    decorate: Callable[[Callable[[], str]], Callable[[], Any]] = namespace["retry"](
        times=times, delay=delay, exceptions=exceptions
    )
    flaky = decorate(service)

    try:
        result: Any = flaky()
    except Exception as error:  # noqa: BLE001 - recorded for the checks
        result = error
    return calls, sleeps, result, flaky


def verify_retry() -> None:
    calls, sleeps, result, _ = _run_retry(RETRY_BUGGY, times=3, delay=1, failures=99)
    assert calls == 4 and sum(sleeps) == 7, "trace: buggy calls 4 times, sleeps 7 s"
    assert check_retry(RETRY_FIXED) == []
    assert len(check_retry(RETRY_BUGGY)) >= 3


def check_retry(code: str) -> list[str]:
    def always_fails() -> tuple[int, list[float], Any, Callable[[], Any]]:
        return _run_retry(code, times=3, delay=1, failures=99)

    def last_error_propagates() -> bool:
        result = always_fails()[2]
        return isinstance(result, ValueError) and str(result) == "failure 3"

    def keeps_metadata() -> bool:
        flaky = always_fails()[3]
        return flaky.__name__ == "flaky" and flaky.__doc__ == "Talk to the flaky service."

    def unlisted_propagates() -> bool:
        calls, sleeps, result, _ = _run_retry(
            code, times=3, delay=1, failures=99, exc=TypeError, exceptions=(ValueError,)
        )
        return calls == 1 and sleeps == [] and isinstance(result, TypeError)

    def schedule_for_every_times() -> bool:
        for times in range(1, 6):
            calls, sleeps, _, _ = _run_retry(code, times=times, delay=1, failures=99)
            if calls != times or sleeps != [2**k for k in range(times - 1)]:
                return False
        return True

    return run_checks(
        {
            "calls an always-failing function exactly 3 times": lambda: always_fails()[0] == 3,
            "sleeps 1 + 2 s, never after the last attempt": lambda: always_fails()[1] == [1, 2],
            "the last attempt's exception propagates": last_error_propagates,
            "keeps __name__ and __doc__": keeps_metadata,
            "returns once a retry succeeds": lambda: _run_retry(
                code, times=3, delay=0.5, failures=1
            )[:3]
            == (2, [0.5], "ok"),
            "unlisted exceptions propagate immediately": unlisted_propagates,
            "attempts and sleeps are right for times = 1..5": schedule_for_every_times,
        }
    )


def py_retry() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_03",
            domain="python_debugging",
            prompt_text=(
                "Our logs show more attempts than configured, and a long pause right before "
                "the final error.\n\n"
                "Spec: `@retry(times, delay, exceptions)` calls the function at most `times` "
                "times in total. After the k-th failed attempt (k = 0, 1, ...) it sleeps "
                "`delay * 2**k` seconds, except that it never sleeps after the last attempt. "
                "If every attempt fails, the exception from the last attempt propagates to "
                "the caller. Exceptions not listed in `exceptions` propagate immediately, "
                "without retrying. The decorated function keeps its `__name__` and "
                "`__doc__`.\n\n"
                + python_block(RETRY_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "decorator.\n"
                "2. With the buggy version, a function that always raises `ValueError` is "
                "decorated with `@retry(times=3, delay=1)` and called once. How many times "
                "is it called, and how many seconds does it sleep in total?"
            ),
            reference_solution=(
                "Three bugs:\n\n"
                "1. The loop makes `times` attempts and then the line after it makes one "
                "more, so the function runs `times + 1` times.\n"
                "2. It sleeps after every failed attempt in the loop, including the last "
                "one, which is the long pause before the final error.\n"
                "3. `wrapper` is not decorated with `functools.wraps`, so the function loses "
                "its `__name__` and `__doc__`.\n\n"
                "Re-raise on the last attempt instead of sleeping, and drop the extra "
                "call:\n\n"
                + python_block(RETRY_FIXED)
                + "\n\nWith `times=3, delay=1` an always-failing function is now called 3 "
                "times, sleeps 1 + 2 = 3 seconds, and the third `ValueError` reaches the "
                "caller.\n\n"
                "2. The buggy version calls it 4 times (3 in the loop plus the final call) "
                "and sleeps 1 + 2 + 4 = 7 seconds before the fourth call raises."
            ),
            rubric=rubric(
                (
                    "The corrected decorator calls an always-failing function exactly `times` "
                    "times (3 calls for times=3).",
                    True,
                ),
                (
                    "Does not sleep after the final failed attempt: with times=3 and "
                    "delay=1 the total sleep is 3 seconds (1 + 2).",
                    False,
                ),
                (
                    "When the last attempt fails, that attempt's exception propagates to the "
                    "caller (re-raised, not swallowed, replaced, or followed by another "
                    "call).",
                    True,
                ),
                (
                    "Uses functools.wraps (or equivalent) so the wrapper keeps the decorated "
                    "function's __name__ and __doc__.",
                    False,
                ),
                (
                    "States that the buggy version calls the function 4 times and sleeps 7 "
                    "seconds in total.",
                    False,
                ),
            ),
        ),
        verify_retry,
        PythonCheck(
            needles=("def retry",),
            run=check_retry,
            trace=(
                (
                    "states the buggy version calls the function 4 times",
                    r"\b(4|four)\b\W{0,6}(calls|times|attempts)|(calls|called|attempts)\W{0,12}"
                    r"(\w+\W{1,3}){0,2}\b(4|four)\b",
                ),
                ("states the buggy version sleeps 7 seconds", r"\b7\b\W{0,4}(s\b|sec|seconds)"),
            ),
        ),
    )


ASYNC_BUGGY = """\
import asyncio


class AsyncCache:
    def __init__(self, fetch):
        self._fetch = fetch  # async function: key -> value
        self._values = {}

    async def get(self, key):
        if key not in self._values:
            self._values[key] = await self._fetch(key)
        return self._values[key]
"""

ASYNC_FIXED = """\
import asyncio


class AsyncCache:
    def __init__(self, fetch):
        self._fetch = fetch  # async function: key -> value
        self._tasks = {}  # key -> task running or holding a successful fetch

    async def get(self, key):
        task = self._tasks.get(key)
        if task is None:
            task = asyncio.ensure_future(self._fetch(key))
            self._tasks[key] = task
            task.add_done_callback(lambda t: self._forget_failure(key, t))
        # shield: cancelling one caller must not cancel the fetch the others share
        return await asyncio.shield(task)

    def _forget_failure(self, key, task):
        failed = task.cancelled() or task.exception() is not None
        if failed and self._tasks.get(key) is task:
            del self._tasks[key]
"""

ASYNC_NO_SHIELD = ASYNC_FIXED.replace("await asyncio.shield(task)", "await task")


async def _async_dedupes(cls: Any) -> bool:
    calls: list[str] = []

    async def fetch(key: str) -> str:
        calls.append(key)
        await asyncio.sleep(0.02)
        return key.upper()

    cache = cls(fetch)
    results = await asyncio.gather(*(cache.get("a") for _ in range(5)))
    again = await cache.get("a")
    return results == ["A"] * 5 and again == "A" and len(calls) == 1


async def _async_failure_not_cached(cls: Any) -> bool:
    attempts = 0

    async def flaky(key: str) -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.01)
        if attempts == 1:
            raise RuntimeError("backend down")
        return "ok"

    cache = cls(flaky)
    results = await asyncio.gather(*(cache.get("k") for _ in range(3)), return_exceptions=True)
    shared_failure = all(isinstance(r, RuntimeError) for r in results) and attempts == 1
    retried = await cache.get("k") == "ok" and attempts == 2
    return shared_failure and retried


async def _async_keys_in_parallel(cls: Any) -> bool:
    # Three 0.2 s fetches: ~0.2 s if concurrent, >= 0.6 s if serialized. The 0.4 s
    # threshold leaves wide margin for slow CI machines in both directions.
    async def slow(key: str) -> str:
        await asyncio.sleep(0.2)
        return key

    cache = cls(slow)
    started = time.perf_counter()
    await asyncio.gather(cache.get("a"), cache.get("b"), cache.get("c"))
    return time.perf_counter() - started < 0.4


async def _async_survives_cancellation(cls: Any) -> bool:
    calls: list[str] = []

    async def slow(key: str) -> int:
        calls.append(key)
        await asyncio.sleep(0.05)
        return 42

    cache = cls(slow)
    first = asyncio.create_task(cache.get("x"))
    second = asyncio.create_task(cache.get("x"))
    await asyncio.sleep(0.01)
    first.cancel()
    results = await asyncio.gather(first, second, return_exceptions=True)
    return (
        isinstance(results[0], asyncio.CancelledError) and results[1] == 42 and len(calls) == 1
    )


ASYNC_CHECK_NAMES = {
    "dedupe": "one fetch for concurrent gets of a key",
    "failure": "a failure reaches every waiter and is not cached",
    "parallel": "different keys are fetched in parallel",
    "cancel": "cancelling one caller doesn't cancel the others",
}


def check_async_cache(code: str) -> list[str]:
    cls = load_function(code, "AsyncCache")
    return run_checks(
        {
            ASYNC_CHECK_NAMES["dedupe"]: lambda: asyncio.run(_async_dedupes(cls)),
            ASYNC_CHECK_NAMES["failure"]: lambda: asyncio.run(_async_failure_not_cached(cls)),
            ASYNC_CHECK_NAMES["parallel"]: lambda: asyncio.run(_async_keys_in_parallel(cls)),
            ASYNC_CHECK_NAMES["cancel"]: lambda: asyncio.run(_async_survives_cancellation(cls)),
        }
    )


def verify_async_cache() -> None:
    assert check_async_cache(ASYNC_FIXED) == []
    buggy_failures = check_async_cache(ASYNC_BUGGY)
    assert ASYNC_CHECK_NAMES["dedupe"] in buggy_failures, "buggy version fetches per caller"
    assert ASYNC_CHECK_NAMES["failure"] in buggy_failures
    # Without shield, cancelling one caller kills the shared fetch: the check catches it.
    assert check_async_cache(ASYNC_NO_SHIELD) == [ASYNC_CHECK_NAMES["cancel"]]


def py_async_cache() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_04",
            domain="python_debugging",
            prompt_text=(
                "Under load, our backend receives many identical requests for the same key "
                "at the same moment, even though every service talks to it through this "
                "cache.\n\n"
                + python_block(ASYNC_BUGGY)
                + "\n\nRequirements:\n\n"
                "1. Concurrent `get` calls for the same key trigger exactly one `fetch`, and "
                "all of them receive its result.\n"
                "2. If that fetch raises, every waiting caller receives the exception, and "
                "the failure is not cached: the next `get` for the key fetches again.\n"
                "3. Different keys are fetched concurrently.\n"
                "4. If one waiting caller is cancelled, the other callers still receive the "
                "result.\n\n"
                "Explain why the backend sees duplicate requests, and give a corrected class "
                "that meets all four requirements."
            ),
            reference_solution=(
                "The check and the store are separated by an `await`. Every caller that "
                "arrives while the first fetch is in flight still sees the key missing and "
                "starts its own fetch, so N concurrent callers make N backend requests.\n\n"
                "Store the in-flight task before awaiting it, so later callers await the "
                "same task. Drop the entry if the task fails, so failures aren't cached. "
                "Wait through `asyncio.shield`, because cancelling a caller that awaits the "
                "task directly would cancel the shared task for everyone. No global lock is "
                "held across a fetch, so different keys proceed in parallel.\n\n"
                + python_block(ASYNC_FIXED)
            ),
            rubric=rubric(
                (
                    "Concurrent gets for the same key trigger exactly one fetch: the "
                    "in-flight task or future is stored per key before it is awaited, and "
                    "later callers await that same object.",
                    True,
                ),
                (
                    "A failed fetch is not cached: every caller waiting on it gets the "
                    "exception, and the next get for that key fetches again.",
                    True,
                ),
                (
                    "Different keys are fetched concurrently (no single lock held across the "
                    "fetch for all keys).",
                    False,
                ),
                (
                    "Cancelling one waiting caller does not cancel the shared fetch for the "
                    "other callers (e.g. awaits asyncio.shield(task)).",
                    False,
                ),
                (
                    "Explains the race: callers that arrive before the first fetch finishes "
                    "all see the key missing, because the check and the store are separated "
                    "by an await.",
                    False,
                ),
            ),
        ),
        verify_async_cache,
        PythonCheck(needles=("class AsyncCache",), run=check_async_cache),
    )


# ===========================================================================
# STEM / engineering math
# ===========================================================================


def _pattern_race() -> tuple[float, float]:
    """Value iteration on suffix states for HHT vs HTT: P(HHT first), E[flips]."""
    states = ["", "H", "HH", "HT"]
    win = {"HHT": 1.0, "HTT": 0.0}

    def step(state: str, flip: str) -> str:
        seq = state + flip
        if seq in win:
            return seq
        for k in range(len(seq), -1, -1):  # longest suffix that is a pattern prefix
            suffix = seq[len(seq) - k :]
            if suffix in states:
                return suffix
        return ""

    p = dict.fromkeys(states, 0.0)
    e = dict.fromkeys(states, 0.0)
    for _ in range(2000):
        for s in states:
            nxt = [step(s, f) for f in "HT"]
            p[s] = sum(win[n] if n in win else p[n] for n in nxt) / 2
            e[s] = 1 + sum(0.0 if n in win else e[n] for n in nxt) / 2
    return p[""], e[""]


def verify_pattern_race() -> None:
    p, e = _pattern_race()
    assert math.isclose(p, float(Fraction(2, 3)), abs_tol=1e-12)
    assert math.isclose(e, float(Fraction(16, 3)), abs_tol=1e-9)
    assert f"{e:.2f}" == "5.33"


def math_pattern_race() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_01",
            domain="stem_math",
            prompt_text=(
                "A fair coin is flipped repeatedly until either the pattern HHT or the "
                "pattern HTT appears as three consecutive flips; the game then stops.\n\n"
                "(a) What is the probability that HHT appears first?\n"
                "(b) What is the expected number of flips until the game stops?\n\n"
                "Give exact fractions."
            ),
            reference_solution=(
                "Track the longest suffix of the flips that could still start a pattern: "
                "states S (start), H, HH, HT.\n\n"
                "Transitions: S→H on heads, S→S on tails. H→HH on heads, H→HT on tails. "
                "HH→HH on heads, HH→HHT (win) on tails. HT→H on heads (the last flip is an "
                "H), HT→HTT (loss) on tails.\n\n"
                "(a) From HH, HHT is certain: p_HH = 1. p_HT = ½·p_H, and p_H = ½·1 + "
                "½·p_HT = ½ + ¼·p_H, so p_H = 2/3. From S the first head leads to H, so "
                "**P(HHT first) = 2/3**.\n\n"
                "(b) E_HH = 2 (wait for a tail). E_HT = 1 + ½·E_H. E_H = 1 + ½·E_HH + "
                "½·E_HT = 2.5 + ¼·E_H, so E_H = 10/3. E_S = 1 + ½·E_H + ½·E_S, so "
                "E_S = 2 + E_H = **16/3 ≈ 5.33 flips**.\n\n"
                "The patterns are not equally likely even though each has probability 1/8 "
                "in any fixed block of three flips, because they overlap the flip history "
                "differently."
            ),
            rubric=rubric(
                (
                    "Sets up states by the relevant suffix of the flips so far (e.g. start, "
                    "H, HH, HT) and notes that from HH the game must end with HHT.",
                    False,
                ),
                (
                    "Notes that after HT, a head returns the process to state H (not to the "
                    "start).",
                    False,
                ),
                ("The answer to (a) is 2/3.", True),
                ("The answer to (b) is 16/3 (about 5.33).", True),
                (
                    "Does not conclude that the patterns are equally likely because each has "
                    "probability 1/8 in a block of three flips.",
                    False,
                ),
            ),
        ),
        verify_pattern_race,
        MathCheck((("P(HHT first) = 2/3", "2/3"), ("expected flips = 16/3", "16/3"))),
    )


TANK = {
    "mass_kg": 200.0,
    "c": 4186.0,
    "element_kw": 3.0,
    "efficiency": 0.90,
    "ua": 15.0,
    "room": 20.0,
    "start": 15.0,
    "target": 60.0,
}


def _tank_closed_form() -> tuple[float, float, float, float]:
    p_w = TANK["element_kw"] * 1000 * TANK["efficiency"]
    tau = TANK["mass_kg"] * TANK["c"] / TANK["ua"]
    t_ss = TANK["room"] + p_w / TANK["ua"]
    seconds = tau * math.log((t_ss - TANK["start"]) / (t_ss - TANK["target"]))
    return tau, t_ss, seconds / 3600, TANK["element_kw"] * seconds / 3600


def _tank_numerical_hours() -> float:
    p_w = TANK["element_kw"] * 1000 * TANK["efficiency"]
    temp, t, dt = TANK["start"], 0.0, 0.5
    while temp < TANK["target"]:
        dtemp = (p_w - TANK["ua"] * (temp - TANK["room"])) / (TANK["mass_kg"] * TANK["c"])
        temp += dtemp * dt
        t += dt
    return t / 3600


def verify_tank() -> None:
    tau, t_ss, hours, kwh = _tank_closed_form()
    assert math.isclose(t_ss, 200.0)
    assert f"{tau:.0f}" == "55813" and f"{tau / 3600:.1f}" == "15.5"
    assert f"{hours:.3g}" == "4.32" and f"{kwh:.3g}" == "13"  # 13.0 kWh
    assert math.isclose(_tank_numerical_hours(), hours, rel_tol=1e-3)
    no_loss = TANK["mass_kg"] * TANK["c"] * 45 / (2700 * 3600)
    assert f"{no_loss:.3g}" == "3.88", "the ignore-losses shortcut gives a different answer"


def math_tank() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_02",
            domain="stem_math",
            prompt_text=(
                "A 200 L electric water heater starts at 15 °C. Its 3.0 kW heating element "
                "delivers heat to the water with 90% efficiency. The tank loses heat to the "
                "20 °C room at a rate of UA·(T − 20 °C), with UA = 15 W/K. Take the water's "
                "density as 1 kg/L and its specific heat as 4186 J/(kg·K), and treat the "
                "water as well mixed.\n\n"
                "(a) How long does it take to heat the water to 60 °C, in hours?\n"
                "(b) How much electrical energy does the element use in that time, in kWh?\n\n"
                "Give both answers to 3 significant figures."
            ),
            reference_solution=(
                "Heat delivered: P = 0.90 × 3.0 kW = 2700 W. Mass: m = 200 kg.\n\n"
                "Energy balance: m·c·dT/dt = P − UA·(T − 20).\n"
                "Steady state: T_ss = 20 + 2700/15 = 200 °C. Time constant: "
                "τ = m·c/UA = 200 × 4186 / 15 = 55,813 s (15.5 h).\n"
                "Solution: T(t) = T_ss − (T_ss − T₀)·e^(−t/τ).\n\n"
                "(a) 60 = 200 − 185·e^(−t/τ), so t = τ·ln(185/140) = 55,813 × 0.27871 = "
                "15,556 s = **4.32 h**.\n\n"
                "(b) The element draws 3.0 kW of electricity the whole time: 3.0 × 4.321 = "
                "**13.0 kWh**.\n\n"
                "Ignoring the heat loss gives 200 × 4186 × 45 / 2700 = 13,953 s = 3.88 h, "
                "which is wrong."
            ),
            rubric=rubric(
                ("Uses 2.7 kW (90% of 3.0 kW) as the heat delivered to the water.", False),
                (
                    "Writes the energy balance m·c·dT/dt = P − UA·(T − 20), or its "
                    "exponential solution, rather than ignoring the heat loss.",
                    False,
                ),
                (
                    "Identifies the time constant m·c/UA ≈ 55,800 s (15.5 h) and the "
                    "steady-state temperature of 200 °C, or equivalent quantities.",
                    False,
                ),
                ("The time to reach 60 °C is 4.32 h.", True),
                ("The electrical energy used is 13.0 kWh (3.0 kW × 4.32 h).", True),
            ),
        ),
        verify_tank,
        MathCheck((("time = 4.32 h", "4.32"), ("energy = 13.0 kWh", "13.0"))),
    )


def _password_count_dp(length: int = 8, letters: int = 26, digits: int = 10) -> int:
    # state: (type of last char, has a letter, has a digit) -> number of strings
    counts: dict[tuple[str, bool, bool], int] = {
        ("L", True, False): letters,
        ("D", False, True): digits,
    }
    for _ in range(length - 1):
        nxt: dict[tuple[str, bool, bool], int] = {}
        for (last, has_l, has_d), n in counts.items():
            # A letter may follow anything except the same letter; same for digits.
            to_letter = letters - 1 if last == "L" else letters
            to_digit = digits - 1 if last == "D" else digits
            for key, ways in (
                (("L", True, has_d), to_letter),
                (("D", has_l, True), to_digit),
            ):
                nxt[key] = nxt.get(key, 0) + n * ways
        counts = nxt
    return sum(n for (_, has_l, has_d), n in counts.items() if has_l and has_d)


def verify_passwords() -> None:
    total = 36 * 35**7
    assert total == 2_316_214_687_500
    answer = total - 26 * 25**7 - 10 * 9**7
    assert answer == 2_157_475_451_560
    assert _password_count_dp() == answer
    assert _password_count_dp(length=3, letters=2, digits=1) == sum(
        1
        for a in "ab0"
        for b in "ab0"
        for c in "ab0"
        if a != b and b != c and any(x.isdigit() for x in (a, b, c))
        and any(x.isalpha() for x in (a, b, c))
    )


def math_passwords() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_03",
            domain="stem_math",
            prompt_text=(
                "How many 8-character strings can be formed from the 26 lowercase letters "
                "and the 10 digits such that:\n\n"
                "- the string contains at least one letter and at least one digit, and\n"
                "- no two adjacent characters are identical?\n\n"
                "Give the exact integer."
            ),
            reference_solution=(
                "Count strings with no two adjacent identical characters, then remove those "
                "with no digit or no letter. The removed strings must obey the same "
                "adjacency rule.\n\n"
                "- No adjacent repeats: 36 × 35⁷ = 36 × 64,339,296,875 = "
                "2,316,214,687,500.\n"
                "- All letters, no adjacent repeats: 26 × 25⁷ = 158,691,406,250.\n"
                "- All digits, no adjacent repeats: 10 × 9⁷ = 47,829,690.\n\n"
                "The all-letter and all-digit sets are disjoint, so nothing is added back:\n\n"
                "2,316,214,687,500 − 158,691,406,250 − 47,829,690 = "
                "**2,157,475,451,560**."
            ),
            rubric=rubric(
                (
                    "Counts strings with no two adjacent identical characters as 36 × 35⁷.",
                    False,
                ),
                (
                    "Subtracts the all-letter strings (26 × 25⁷) and the all-digit strings "
                    "(10 × 9⁷), applying the same no-repeat rule to them.",
                    False,
                ),
                (
                    "Notes that the all-letter and all-digit sets are disjoint, so nothing "
                    "is added back.",
                    False,
                ),
                ("The final answer is 2,157,475,451,560.", True),
                ("States that 36 × 35⁷ = 2,316,214,687,500.", False),
            ),
        ),
        verify_passwords,
        MathCheck((("count = 2,157,475,451,560", "2157475451560"),)),
    )


# ===========================================================================
# SQL (verified in SQLite; the queries use syntax PostgreSQL also accepts)
# ===========================================================================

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


SQL1_SCHEMA = """\
CREATE TABLE page_views (
    id        INTEGER PRIMARY KEY,
    user_id   INTEGER NOT NULL,
    viewed_at BIGINT  NOT NULL,  -- Unix time in seconds
    url       TEXT    NOT NULL
);
"""

SQL1_ROWS: Rows = {
    "page_views": [
        (1, 1, 0, "/"),
        (2, 1, 600, "/pricing"),
        (3, 1, 2400, "/docs"),  # exactly 1800 s after the previous view
        (4, 1, 3600, "/docs/api"),
        (5, 1, 4800, "/docs/sdk"),
        (6, 1, 6000, "/signup"),  # 6000 s after the session's first view
        (7, 1, 7801, "/"),  # 1801 s gap: new session
        (8, 1, 7801, "/blog"),  # same second as the previous view
        (9, 1, 9000, "/blog/post"),
        (10, 2, 6100, "/"),  # 100 s after another user's view
        (11, 2, 8000, "/pricing"),  # 1900 s gap: new session
        (12, 2, 9500, "/signup"),
        (13, 3, 50, "/"),
    ]
}

SQL1_REFERENCE = """\
WITH flagged AS (
    SELECT id,
           user_id,
           viewed_at,
           CASE
               WHEN viewed_at - LAG(viewed_at) OVER w <= 1800 THEN 0
               ELSE 1  -- also the user's first view, where LAG is NULL
           END AS new_session
    FROM page_views
    WINDOW w AS (PARTITION BY user_id ORDER BY viewed_at, id)
),
numbered AS (
    SELECT user_id,
           viewed_at,
           SUM(new_session) OVER (
               PARTITION BY user_id
               ORDER BY viewed_at, id
               ROWS UNBOUNDED PRECEDING
           ) AS session_number
    FROM flagged
)
SELECT user_id,
       session_number,
       MIN(viewed_at) AS session_start,
       MAX(viewed_at) AS session_end,
       COUNT(*) AS view_count
FROM numbered
GROUP BY user_id, session_number
ORDER BY user_id, session_number;
"""

SQL1_TRAPS = {
    "a gap of exactly 1800 s starts a new session": SQL1_REFERENCE.replace(
        "<= 1800 THEN 0", "< 1800 THEN 0"
    ),
    "LAG not partitioned by user": SQL1_REFERENCE.replace(
        "WINDOW w AS (PARTITION BY user_id ORDER BY viewed_at, id)",
        "WINDOW w AS (ORDER BY viewed_at, id)",
    ),
    "first view not counted as a session start": SQL1_REFERENCE.replace(
        "WHEN viewed_at - LAG(viewed_at) OVER w <= 1800 THEN 0\n"
        "               ELSE 1  -- also the user's first view, where LAG is NULL",
        "WHEN viewed_at - LAG(viewed_at) OVER w > 1800 THEN 1\n               ELSE 0",
    ),
    "fixed 30-minute buckets": """\
SELECT user_id,
       DENSE_RANK() OVER (PARTITION BY user_id ORDER BY viewed_at / 1800) AS session_number,
       MIN(viewed_at), MAX(viewed_at), COUNT(*)
FROM page_views
GROUP BY user_id, viewed_at / 1800
ORDER BY user_id, session_number;
""",
    "gap measured from the session's first view": """\
WITH firsts AS (
    SELECT user_id, viewed_at,
           viewed_at - MIN(viewed_at) OVER (PARTITION BY user_id) AS since_first
    FROM page_views
)
SELECT user_id, since_first / 1801 + 1 AS session_number,
       MIN(viewed_at), MAX(viewed_at), COUNT(*)
FROM firsts
GROUP BY user_id, since_first / 1801
ORDER BY user_id, session_number;
""",
}


def _sql1_expected() -> list[tuple[Any, ...]]:
    by_user: dict[int, list[tuple[int, int]]] = {}
    for view_id, user, ts, _ in SQL1_ROWS["page_views"]:
        by_user.setdefault(user, []).append((ts, view_id))
    rows: list[tuple[Any, ...]] = []
    for user in sorted(by_user):
        sessions: list[list[int]] = []
        previous: int | None = None
        for ts, _ in sorted(by_user[user]):
            if previous is None or ts - previous > 1800:
                sessions.append([])
            sessions[-1].append(ts)
            previous = ts
        for number, views in enumerate(sessions, start=1):
            rows.append((user, number, views[0], views[-1], len(views)))
    return rows


def sql_sessions() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_01",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL1_SCHEMA) + "\n\n"
                "A *session* is a maximal run of one user's page views in which each view "
                "comes at most 30 minutes (1800 seconds) after that user's previous view. A "
                "gap of more than 1800 seconds starts a new session. Several views can share "
                "the same `viewed_at`.\n\n"
                "Write one query that returns one row per session: `user_id`, "
                "`session_number` (1, 2, ... in time order for each user), `session_start` "
                "and `session_end` (the `viewed_at` of the session's first and last view), "
                "and `view_count`. Order by `user_id`, then `session_number`."
            ),
            reference_solution=(
                "Flag each view that starts a session: the user's first view (where `LAG` "
                "is NULL) or a view more than 1800 s after the same user's previous view. "
                "A running sum of the flags then numbers the sessions 1, 2, .... Compare "
                "with the *previous view*, not with the session's first view: a chain of "
                "views 20 minutes apart is one long session. A gap of exactly 1800 s does "
                "not start a new session. Partition every window by `user_id` so one "
                "user's views never affect another's.\n\n" + sql_block(SQL1_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Compares each view with the same user's previous view (LAG partitioned "
                    "by user_id and ordered by viewed_at), not with the session's first "
                    "view, a fixed time bucket, or another user's view.",
                    True,
                ),
                (
                    "Starts a new session only when the gap is strictly greater than 1800 "
                    "seconds; a gap of exactly 1800 seconds stays in the same session.",
                    False,
                ),
                (
                    "Numbers sessions with a running sum (or equivalent) of new-session "
                    "flags, so each user's first view is in session 1 and later sessions "
                    "are 2, 3, ....",
                    True,
                ),
                (
                    "view_count counts every view in the session, including views that "
                    "share the same viewed_at.",
                    False,
                ),
                (
                    "Returns session_start and session_end as the first and last viewed_at "
                    "of each session, ordered by user_id, then session_number.",
                    False,
                ),
            ),
        ),
        lambda: verify_sql(SQL1_SCHEMA, SQL1_ROWS, SQL1_REFERENCE, _sql1_expected(), SQL1_TRAPS),
        SqlCheck(SQL1_SCHEMA, SQL1_ROWS, _sql1_expected()),
    )


SQL2_SCHEMA = """\
CREATE TABLE customers (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE orders (
    id           INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers (id),
    amount_cents INTEGER NOT NULL
);
CREATE TABLE payments (  -- zero or more partial payments per order
    id           INTEGER PRIMARY KEY,
    order_id     INTEGER NOT NULL REFERENCES orders (id),
    amount_cents INTEGER NOT NULL
);
CREATE TABLE shipments (  -- zero or more packages per order
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders (id),
    shipped_at TIMESTAMP NOT NULL
);
"""

SQL2_ROWS: Rows = {
    "customers": [(1, "Acme"), (2, "Birch"), (3, "Cobalt"), (4, "Dune")],
    "orders": [(100, 1, 5000), (101, 1, 5000), (102, 2, 12000), (103, 3, 3000)],
    "payments": [(1, 100, 2000), (2, 100, 2000), (3, 100, 1000), (4, 102, 4000)],
    "shipments": [
        (1, 100, "2025-01-06 09:00:00"),
        (2, 100, "2025-01-08 09:00:00"),
        (3, 101, "2025-02-09 09:00:00"),
        (4, 102, "2025-03-01 09:00:00"),
        (5, 102, "2025-03-02 09:00:00"),
        (6, 102, "2025-03-03 09:00:00"),
    ],
}

SQL2_REFERENCE = """\
SELECT c.id AS customer_id,
       c.name,
       COUNT(o.id) AS order_count,
       SUM(o.amount_cents) AS total_ordered_cents,
       COALESCE(SUM(p.paid_cents), 0) AS total_paid_cents,
       SUM(o.amount_cents) - COALESCE(SUM(p.paid_cents), 0) AS outstanding_cents,
       COALESCE(SUM(s.packages), 0) AS package_count
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
LEFT JOIN (
    SELECT order_id, SUM(amount_cents) AS paid_cents
    FROM payments
    GROUP BY order_id
) AS p ON p.order_id = o.id
LEFT JOIN (
    SELECT order_id, COUNT(*) AS packages
    FROM shipments
    GROUP BY order_id
) AS s ON s.order_id = o.id
GROUP BY c.id, c.name
ORDER BY outstanding_cents DESC, c.id;
"""

SQL2_TRAPS = {
    "three-way join multiplies rows": """\
SELECT c.id, c.name, COUNT(DISTINCT o.id), SUM(o.amount_cents),
       COALESCE(SUM(p.amount_cents), 0) AS paid,
       SUM(o.amount_cents) - COALESCE(SUM(p.amount_cents), 0) AS outstanding,
       COUNT(DISTINCT s.id)
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
LEFT JOIN payments AS p ON p.order_id = o.id
LEFT JOIN shipments AS s ON s.order_id = o.id
GROUP BY c.id, c.name
ORDER BY outstanding DESC, c.id;
""",
    "SUM(DISTINCT ...) drops equal amounts": """\
SELECT c.id, c.name, COUNT(DISTINCT o.id), SUM(DISTINCT o.amount_cents),
       COALESCE(SUM(DISTINCT p.amount_cents), 0) AS paid,
       SUM(DISTINCT o.amount_cents) - COALESCE(SUM(DISTINCT p.amount_cents), 0) AS outstanding,
       COUNT(DISTINCT s.id)
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
LEFT JOIN payments AS p ON p.order_id = o.id
LEFT JOIN shipments AS s ON s.order_id = o.id
GROUP BY c.id, c.name
ORDER BY outstanding DESC, c.id;
""",
    "NULL instead of 0 for unpaid customers": SQL2_REFERENCE.replace(
        "COALESCE(SUM(p.paid_cents), 0)", "SUM(p.paid_cents)"
    ),
    "customers without orders included": SQL2_REFERENCE.replace(
        "JOIN orders AS o ON o.customer_id = c.id",
        "LEFT JOIN orders AS o ON o.customer_id = c.id",
    ),
}


def _sql2_expected() -> list[tuple[Any, ...]]:
    paid: dict[int, int] = {}
    for _, order_id, cents in SQL2_ROWS["payments"]:
        paid[order_id] = paid.get(order_id, 0) + cents
    packages: dict[int, int] = {}
    for _, order_id, _ in SQL2_ROWS["shipments"]:
        packages[order_id] = packages.get(order_id, 0) + 1
    rows = []
    for cid, name in SQL2_ROWS["customers"]:
        orders = [(oid, cents) for oid, c, cents in SQL2_ROWS["orders"] if c == cid]
        if not orders:
            continue
        ordered = sum(cents for _, cents in orders)
        total_paid = sum(paid.get(oid, 0) for oid, _ in orders)
        boxes = sum(packages.get(oid, 0) for oid, _ in orders)
        rows.append((cid, name, len(orders), ordered, total_paid, ordered - total_paid, boxes))
    return sorted(rows, key=lambda r: (-r[5], r[0]))


def sql_balances() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_02",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL2_SCHEMA) + "\n\n"
                "Write one query that returns, for every customer who has placed at least "
                "one order: `customer_id`, `name`, `order_count`, `total_ordered_cents` "
                "(sum of their order amounts), `total_paid_cents` (sum of all payments on "
                "their orders, 0 if none), `outstanding_cents` (`total_ordered_cents − "
                "total_paid_cents`) and `package_count` (number of shipments for their "
                "orders). Order by `outstanding_cents` descending, then `customer_id`."
            ),
            reference_solution=(
                "Payments and shipments are both one-to-many from orders. Joining both "
                "directly to `orders` multiplies the rows: an order with 3 payments and 2 "
                "shipments appears 6 times, inflating every sum. `COUNT(DISTINCT ...)` "
                "fixes the counts but not the sums, and `SUM(DISTINCT ...)` is also wrong, "
                "because it drops legitimately equal amounts (two orders or two payments of "
                "the same value). Aggregate payments and shipments per order first, then "
                "join one row per order.\n\n" + sql_block(SQL2_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Aggregates payments and shipments per order (subqueries, CTEs, or "
                    "correlated subqueries) before combining them, so joining both tables "
                    "does not multiply rows.",
                    True,
                ),
                (
                    "total_ordered_cents and total_paid_cents are not inflated when an order "
                    "has several payments and several shipments (no plain three-way join "
                    "followed by SUM).",
                    True,
                ),
                (
                    "Does not use SUM(DISTINCT ...) to undo the duplication, which would drop "
                    "legitimately equal amounts.",
                    False,
                ),
                (
                    "Customers whose orders have no payments get total_paid_cents 0 and "
                    "outstanding_cents equal to total_ordered_cents (COALESCE or equivalent).",
                    False,
                ),
                (
                    "order_count and package_count count orders and shipments, not joined "
                    "rows, and customers without orders are excluded.",
                    False,
                ),
            ),
        ),
        lambda: verify_sql(SQL2_SCHEMA, SQL2_ROWS, SQL2_REFERENCE, _sql2_expected(), SQL2_TRAPS),
        SqlCheck(SQL2_SCHEMA, SQL2_ROWS, _sql2_expected()),
    )


SQL3_SCHEMA = """\
CREATE TABLE price_history (
    id          INTEGER PRIMARY KEY,
    product_id  INTEGER NOT NULL,
    price_cents INTEGER NOT NULL,
    valid_from  TIMESTAMP NOT NULL,  -- the price applies from this moment on
    UNIQUE (product_id, valid_from)
);
CREATE TABLE orders (
    id         INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL,
    quantity   INTEGER NOT NULL,
    ordered_at TIMESTAMP NOT NULL
);
"""

SQL3_ROWS: Rows = {
    "price_history": [
        (1, 1, 1000, "2025-01-01 00:00:00"),
        (2, 1, 1200, "2025-03-01 00:00:00"),
        (3, 1, 900, "2025-06-01 00:00:00"),  # a price cut
        (4, 2, 500, "2025-02-01 00:00:00"),
    ],
    "orders": [
        (1, 1, 2, "2024-12-31 23:00:00"),  # before the first price
        (2, 1, 1, "2025-02-10 09:30:00"),
        (3, 1, 3, "2025-03-01 00:00:00"),  # exactly when a new price starts
        (4, 1, 1, "2025-07-15 12:00:00"),  # after the price cut
        (5, 2, 3, "2025-05-05 08:00:00"),
        (6, 3, 4, "2025-04-04 10:00:00"),  # product that never had a price
    ],
}

SQL3_REFERENCE = """\
SELECT o.id AS order_id,
       o.product_id,
       o.quantity,
       p.price_cents AS unit_price_cents,
       o.quantity * p.price_cents AS line_total_cents
FROM orders AS o
LEFT JOIN price_history AS p
       ON p.id = (
           SELECT ph.id
           FROM price_history AS ph
           WHERE ph.product_id = o.product_id
             AND ph.valid_from <= o.ordered_at
           ORDER BY ph.valid_from DESC
           LIMIT 1
       )
ORDER BY o.id;
"""

SQL3_TRAPS = {
    "a price starting exactly at ordered_at is skipped": SQL3_REFERENCE.replace(
        "ph.valid_from <= o.ordered_at", "ph.valid_from < o.ordered_at"
    ),
    "highest price so far instead of the latest": """\
SELECT o.id, o.product_id, o.quantity, MAX(ph.price_cents),
       o.quantity * MAX(ph.price_cents)
FROM orders AS o
LEFT JOIN price_history AS ph
       ON ph.product_id = o.product_id AND ph.valid_from <= o.ordered_at
GROUP BY o.id, o.product_id, o.quantity
ORDER BY o.id;
""",
    "inner join drops orders without a price": SQL3_REFERENCE.replace(
        "LEFT JOIN price_history AS p", "JOIN price_history AS p"
    ),
    "current price instead of the price at order time": SQL3_REFERENCE.replace(
        "\n             AND ph.valid_from <= o.ordered_at", ""
    ),
}


def _sql3_expected() -> list[tuple[Any, ...]]:
    rows = []
    for oid, pid, quantity, ordered_at in SQL3_ROWS["orders"]:
        candidates = [
            (valid_from, cents)
            for _, product, cents, valid_from in SQL3_ROWS["price_history"]
            if product == pid and valid_from <= ordered_at
        ]
        price = max(candidates)[1] if candidates else None
        rows.append((oid, pid, quantity, price, None if price is None else quantity * price))
    return rows


def sql_price_at_order_time() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_03",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL3_SCHEMA) + "\n\n"
                "Write one query that returns every order with the unit price that was in "
                "effect when it was placed: the `price_history` row for the same product "
                "with the latest `valid_from` at or before `ordered_at`. Columns: "
                "`order_id`, `product_id`, `quantity`, `unit_price_cents`, "
                "`line_total_cents` (`quantity × unit_price_cents`).\n\n"
                "- Orders placed before their product had any price must still appear, with "
                "NULL price and total.\n"
                "- Return exactly one row per order, ordered by `order_id`."
            ),
            reference_solution=(
                "This is an as-of lookup. For each order, pick the single price row with "
                "the greatest `valid_from` that is `<= ordered_at`. A new price applies "
                "from its `valid_from` instant, so the comparison is `<=`. Taking "
                "`MAX(price_cents)` over the earlier rows is wrong after a price cut, and "
                "ignoring `ordered_at` returns today's price. An outer join keeps orders "
                "that have no applicable price. (`LEFT JOIN LATERAL (... LIMIT 1) ON true` "
                "is an equivalent PostgreSQL form.)\n\n" + sql_block(SQL3_REFERENCE)
            ),
            rubric=rubric(
                (
                    "For each order, picks the price row with the latest valid_from at or "
                    "before ordered_at (not the maximum price, and not the latest price "
                    "overall).",
                    True,
                ),
                (
                    "A price whose valid_from equals ordered_at applies to that order (uses "
                    "<=, not <).",
                    False,
                ),
                (
                    "Orders placed before their product's first price still appear, with "
                    "unit_price_cents and line_total_cents NULL.",
                    True,
                ),
                (
                    "Each order appears exactly once (the join to price_history does not "
                    "multiply orders).",
                    False,
                ),
                (
                    "Computes line_total_cents as quantity × unit_price_cents, and orders "
                    "the result by order_id.",
                    False,
                ),
            ),
        ),
        lambda: verify_sql(SQL3_SCHEMA, SQL3_ROWS, SQL3_REFERENCE, _sql3_expected(), SQL3_TRAPS),
        SqlCheck(SQL3_SCHEMA, SQL3_ROWS, _sql3_expected()),
    )


# ===========================================================================
# Assembly
# ===========================================================================


def build_seed_prompts() -> list[SeedPrompt]:
    return [
        py_lru_cache(),
        py_add_months(),
        py_retry(),
        py_async_cache(),
        math_pattern_race(),
        math_tank(),
        math_passwords(),
        sql_sessions(),
        sql_balances(),
        sql_price_at_order_time(),
    ]


def check_structure(prompts: Sequence[PromptItem]) -> None:
    ids = [p.id for p in prompts]
    assert len(ids) == len(set(ids)), "duplicate prompt ids"
    counts: dict[str, int] = {}
    for p in prompts:
        counts[p.domain] = counts.get(p.domain, 0) + 1
        assert len(p.rubric) == CRITERIA_PER_PROMPT, f"{p.id}: needs {CRITERIA_PER_PROMPT} criteria"
        assert any(c.is_critical_failure for c in p.rubric), f"{p.id}: needs a critical criterion"
    assert counts == EXPECTED_DOMAINS, f"domain counts {counts} != {EXPECTED_DOMAINS}"


def verify_all(seeds: Sequence[SeedPrompt]) -> None:
    check_structure([s.item for s in seeds])
    for seed in seeds:
        seed.verify()


def main(
    out: Annotated[Path, typer.Option(help="Where to write the prompts.")] = DATA_DIR
    / "prompts.jsonl",
    check: Annotated[bool, typer.Option("--check", help="Verify only; write nothing.")] = False,
) -> None:
    """Verify every reference solution, then write the test bank."""
    seeds = build_seed_prompts()
    check_structure([s.item for s in seeds])
    for seed in seeds:
        seed.verify()
        typer.echo(f"verified {seed.item.id} ({seed.item.domain})")
    if check:
        typer.echo("all reference solutions verified; nothing written (--check)")
        return
    write_jsonl(out, [s.item for s in seeds])
    typer.echo(f"wrote {len(seeds)} prompts to {out}")

    responses_path = out.parent / "responses.jsonl"
    if responses_path.exists():
        current = {s.item.id: s.item for s in seeds}
        typer.echo(
            f"note: {responses_path} holds answers to the previous bank; regenerate them "
            "(python scripts/generate_responses.py --force) if any prompt text changed.",
            err=True,
        )
        stale = {r.prompt_id for r in read_jsonl(responses_path, ModelResponse)} - set(current)
        if stale:
            typer.echo(f"warning: responses for removed prompts: {sorted(stale)}", err=True)


if __name__ == "__main__":
    typer.run(main)
