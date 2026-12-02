"""Write the starter test bank to data/prompts.jsonl (CONTRACT.md §1.1).

10 prompts: 4 Python debugging, 3 STEM/engineering math, 3 SQL. Each has a reference
solution and exactly 5 binary rubric criteria that can be checked against a response
as pass/fail.

Every reference solution is verified by code before anything is written:
- Python: the buggy code really fails, and the fixed code shown in the reference
  passes targeted tests plus a randomized comparison against a brute-force version.
- SQL: the reference query runs in SQLite on fixture data and matches an answer
  computed independently in Python; each prompt's trap queries (the classic wrong
  answers) must give a different result, which proves the fixture tells them apart.
- Math: every number quoted in the reference and rubric is recomputed.

Usage:
    python scripts/seed_dataset.py            # verify, then write data/prompts.jsonl
    python scripts/seed_dataset.py --check    # verify only
"""

import bisect
import math
import random
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from judge_bench.dataio import read_jsonl, write_jsonl
from judge_bench.schemas import ModelResponse, PromptItem, RubricCriterion

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CRITERIA_PER_PROMPT = 5
EXPECTED_DOMAINS = {"python_debugging": 4, "stem_math": 3, "sql": 3}


@dataclass(frozen=True)
class SeedPrompt:
    item: PromptItem
    verify: Callable[[], None]  # raises AssertionError if the reference is wrong


def rubric(*criteria: tuple[str, bool]) -> list[RubricCriterion]:
    """Criteria c1..c5 from (description, is_critical_failure) pairs, all weight 1."""
    return [
        RubricCriterion(id=f"c{i}", description=d, weight=1.0, is_critical_failure=crit)
        for i, (d, crit) in enumerate(criteria, start=1)
    ]


def load_function(code: str, name: str) -> Callable[..., Any]:
    namespace: dict[str, Any] = {}
    exec(code, namespace)  # trusted code defined in this file
    fn: Callable[..., Any] = namespace[name]
    return fn


def python_block(code: str) -> str:
    return f"```python\n{code}```"


def sql_block(query: str) -> str:
    return f"```sql\n{query}```"


# ===========================================================================
# Python debugging
# ===========================================================================

MERGE_BUGGY = """\
def merge_intervals(intervals):
    intervals.sort(key=lambda iv: iv[0])
    merged = []
    for start, end in intervals:
        if merged and start < merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged
"""

MERGE_FIXED = """\
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals, key=lambda iv: iv[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
"""


def _brute_merge(intervals: Sequence[Sequence[int]]) -> list[list[int]]:
    result = [list(iv) for iv in intervals]
    changed = True
    while changed:
        changed = False
        for i in range(len(result)):
            for j in range(i + 1, len(result)):
                a, b = result[i], result[j]
                if a[0] <= b[1] and b[0] <= a[1]:  # closed intervals overlap or touch
                    result[i] = [min(a[0], b[0]), max(a[1], b[1])]
                    del result[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(result)


def verify_merge() -> None:
    buggy = load_function(MERGE_BUGGY, "merge_intervals")
    fixed = load_function(MERGE_FIXED, "merge_intervals")
    # The reported bugs are real.
    assert buggy([[1, 10], [2, 3]]) != [[1, 10]]
    assert buggy([[1, 2], [2, 3]]) != [[1, 3]]
    arg = [[3, 4], [1, 2]]
    buggy(arg)
    assert arg != [[3, 4], [1, 2]], "buggy version should mutate its argument"
    # The fix matches every rubric example.
    assert fixed([[1, 10], [2, 3]]) == [[1, 10]]
    assert fixed([[1, 2], [2, 3]]) == [[1, 3]]
    arg = [[3, 4], [1, 2]]
    fixed(arg)
    assert arg == [[3, 4], [1, 2]], "fixed version must not mutate its argument"
    assert fixed([[12, 15], [2, 3], [1, 10], [10, 10]]) == [[1, 10], [12, 15]]
    assert buggy([[12, 15], [2, 3], [1, 10], [10, 10]]) != [[1, 10], [12, 15]]
    assert fixed([[5, 6], [1, 2]]) == [[1, 2], [5, 6]]
    assert fixed([]) == []
    rng = random.Random(1)
    for _ in range(3000):
        ivs = []
        for _ in range(rng.randint(0, 8)):
            start = rng.randint(0, 30)
            ivs.append([start, start + rng.randint(0, 8)])
        assert fixed([list(iv) for iv in ivs]) == _brute_merge(ivs), ivs


def py_merge_intervals() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_01",
            domain="python_debugging",
            prompt_text=(
                "Our calendar service merges busy intervals before computing free slots. "
                "Users report that some long meetings get cut short in the merged result, and "
                "that back-to-back meetings show a zero-length free slot between them. The "
                "caller also complains that its own list comes back reordered.\n\n"
                "Intervals are closed `[start, end]` pairs of integer minutes. Intervals that "
                "touch (one ends exactly when the next starts) must be merged. The function "
                "must not modify its argument. Find every bug and give a corrected function.\n\n"
                + python_block(MERGE_BUGGY)
            ),
            reference_solution=(
                "There are three bugs.\n\n"
                "1. `merged[-1][1] = end` overwrites the end. When the new interval lies "
                "inside the current one, the merged interval shrinks: `[[1, 10], [2, 3]]` "
                "gives `[[1, 3]]`. The end must be `max(merged[-1][1], end)`.\n"
                "2. `start < merged[-1][1]` does not merge touching intervals, so "
                "`[[1, 2], [2, 3]]` stays split. Closed intervals that touch must merge, so "
                "the test is `<=`.\n"
                "3. `intervals.sort(...)` sorts the caller's list in place. Iterate over "
                "`sorted(intervals, ...)` instead.\n\n"
                + python_block(MERGE_FIXED)
                + "\n\nChecks: `[[12, 15], [2, 3], [1, 10], [10, 10]]` gives "
                "`[[1, 10], [12, 15]]`; `[[5, 6], [1, 2]]` gives `[[1, 2], [5, 6]]`; "
                "`[]` gives `[]`."
            ),
            rubric=rubric(
                (
                    "Identifies that a contained interval shrinks the merged interval: the end "
                    "must become max(current end, new end), so [[1, 10], [2, 3]] gives "
                    "[[1, 10]].",
                    True,
                ),
                (
                    "Identifies that touching intervals are not merged because the comparison "
                    "is `<`; it must be `<=`, so [[1, 2], [2, 3]] gives [[1, 3]].",
                    False,
                ),
                (
                    "Identifies that `intervals.sort(...)` reorders the caller's list, and the "
                    "fix sorts a copy instead (e.g. `sorted(...)`).",
                    False,
                ),
                (
                    "The corrected code returns [[1, 10], [12, 15]] for "
                    "[[12, 15], [2, 3], [1, 10], [10, 10]].",
                    True,
                ),
                (
                    "The corrected code still sorts by start before merging: [[5, 6], [1, 2]] "
                    "gives [[1, 2], [5, 6]].",
                    False,
                ),
            ),
        ),
        verify_merge,
    )


NORMALIZE_BUGGY = """\
def normalize(scores):
    total = sum(scores)
    if total == 0:
        return []
    return [s / total for s in scores]
"""

NORMALIZE_FIXED = """\
def normalize(scores):
    values = list(scores)
    total = sum(values)
    if total == 0:
        return [0.0] * len(values)
    return [v / total for v in values]
"""


def verify_normalize() -> None:
    buggy = load_function(NORMALIZE_BUGGY, "normalize")
    fixed = load_function(NORMALIZE_FIXED, "normalize")
    assert buggy([1, 3]) == [0.25, 0.75], "buggy version works for lists"
    assert buggy(x for x in [1, 3]) == [], "buggy version fails for generators"
    assert buggy([0, 0, 0]) == []
    assert fixed(x for x in [1, 3]) == [0.25, 0.75]
    assert fixed(x for x in [0, 0, 0]) == [0.0, 0.0, 0.0]
    assert fixed([1, 3]) == [0.25, 0.75]
    assert fixed(iter([5])) == [1.0]
    assert fixed([]) == []
    rng = random.Random(2)
    for _ in range(2000):
        values = [rng.randint(0, 20) for _ in range(rng.randint(1, 10))]
        out = fixed(v for v in values)
        assert len(out) == len(values)
        total = sum(values)
        expected = [v / total for v in values] if total else [0.0] * len(values)
        assert out == expected


def py_normalize() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_02",
            domain="python_debugging",
            prompt_text=(
                "This helper turns raw scores into proportions. It passes all our unit tests, "
                "which call it with lists. In production `scores` is a generator streaming rows "
                "from a database cursor, and there it always returns an empty list.\n\n"
                "The spec: given any iterable of non-negative numbers, return each value "
                "divided by the total, in order. If every value is 0, return a list of `0.0` "
                "of the same length (never an empty list for non-empty input). Fix the "
                "function.\n\n" + python_block(NORMALIZE_BUGGY)
            ),
            reference_solution=(
                "1. `sum(scores)` consumes a generator. The list comprehension then iterates "
                "the same exhausted generator and produces `[]`. Lists can be iterated twice, "
                "which is why the unit tests pass.\n"
                "2. When the total is 0 the function returns `[]`, but the spec requires a "
                "list of zeros of the same length.\n\n"
                "Read the input once into a list and use it for both passes:\n\n"
                + python_block(NORMALIZE_FIXED)
                + "\n\nChecks: `normalize(x for x in [1, 3])` gives `[0.25, 0.75]`; "
                "`normalize(x for x in [0, 0, 0])` gives `[0.0, 0.0, 0.0]`; `normalize([])` "
                "gives `[]`."
            ),
            rubric=rubric(
                (
                    "Identifies that `sum(scores)` consumes a generator or iterator, so the "
                    "second pass over `scores` sees nothing and the result is [].",
                    False,
                ),
                (
                    "The fix reads the input exactly once into a list or tuple (e.g. "
                    "`values = list(scores)`) and uses it for both the total and the division.",
                    True,
                ),
                (
                    "Identifies that the all-zero case returns [] instead of a list of zeros "
                    "of the same length.",
                    False,
                ),
                (
                    "The corrected code returns [0.0, 0.0, 0.0] for "
                    "`normalize(x for x in [0, 0, 0])`.",
                    True,
                ),
                (
                    "The corrected code returns [0.25, 0.75] for "
                    "`normalize(x for x in [1, 3])`.",
                    False,
                ),
            ),
        ),
        verify_normalize,
    )


SPLIT_BUGGY = """\
def split_bill(total_cents, n):
    share = round(total_cents / n)
    return [share] * n
"""

SPLIT_FIXED = """\
def split_bill(total_cents, n):
    if n < 1:
        raise ValueError("n must be at least 1")
    base, remainder = divmod(total_cents, n)
    return [base + 1] * remainder + [base] * (n - remainder)
"""


def verify_split_bill() -> None:
    buggy = load_function(SPLIT_BUGGY, "split_bill")
    fixed = load_function(SPLIT_FIXED, "split_bill")
    assert sum(buggy(100, 3)) == 99, "buggy version loses a cent"
    assert sum(buggy(7, 2)) == 8, "buggy version overcharges (round-half-to-even: 3.5 -> 4)"
    try:
        buggy(100, 0)
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("buggy version should raise ZeroDivisionError for n = 0")
    assert fixed(100, 3) == [34, 33, 33]
    assert fixed(7, 2) == [4, 3]
    assert fixed(0, 4) == [0, 0, 0, 0]
    for bad_n in (0, -2):
        try:
            fixed(100, bad_n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"fixed version must raise ValueError for n = {bad_n}")
    rng = random.Random(3)
    for _ in range(5000):
        total, n = rng.randint(0, 100_000), rng.randint(1, 40)
        parts = fixed(total, n)
        assert len(parts) == n and sum(parts) == total
        assert max(parts) - min(parts) <= 1
        assert parts == sorted(parts, reverse=True)


def py_split_bill() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_03",
            domain="python_debugging",
            prompt_text=(
                "`split_bill` splits an amount in integer cents among `n` people. The parts "
                "must add up exactly to `total_cents`, any two parts may differ by at most "
                "1 cent, and larger parts come first. It must raise `ValueError` when "
                "`n < 1`.\n\n"
                "Finance reports that splitting 100 cents three ways loses a cent, and "
                "splitting 7 cents two ways overcharges by a cent. Fix it.\n\n"
                + python_block(SPLIT_BUGGY)
            ),
            reference_solution=(
                "Repeating one rounded share can only add up to the total when `total_cents` "
                "is divisible by `n`. `round(100 / 3)` is 33, so the parts sum to 99; "
                "`round(7 / 2)` is 4 (Python rounds halves to even), so the parts sum to 8. "
                "`n = 0` raises `ZeroDivisionError` instead of `ValueError`.\n\n"
                "Use integer division and give the remainder, one cent each, to the first "
                "people:\n\n"
                + python_block(SPLIT_FIXED)
                + "\n\nChecks: `split_bill(100, 3)` gives `[34, 33, 33]`; `split_bill(7, 2)` "
                "gives `[4, 3]`; `split_bill(100, 0)` raises `ValueError`."
            ),
            rubric=rubric(
                (
                    "Explains that repeating one rounded per-person share cannot make the parts "
                    "add up to the total when total_cents is not divisible by n.",
                    False,
                ),
                ("The corrected code returns [34, 33, 33] for `split_bill(100, 3)`.", True),
                ("The corrected code returns [4, 3] for `split_bill(7, 2)`.", True),
                (
                    "Computes the parts with integer arithmetic (`divmod`, or `//` and `%`), "
                    "not floating-point division.",
                    False,
                ),
                ("The corrected code raises ValueError for `split_bill(100, 0)`.", False),
            ),
        ),
        verify_split_bill,
    )


LOWER_BOUND_BUGGY = """\
def lower_bound(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
"""

LOWER_BOUND_FIXED = """\
def lower_bound(arr, target):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
"""


def verify_lower_bound() -> None:
    buggy = load_function(LOWER_BOUND_BUGGY, "lower_bound")
    fixed = load_function(LOWER_BOUND_FIXED, "lower_bound")
    assert buggy([1, 2, 3], 5) == 2, "buggy version can't return len(arr)"
    assert fixed([1, 2, 3], 5) == 3
    assert fixed([1, 2, 2, 2, 3], 2) == 1
    assert fixed([], 7) == 0
    assert fixed([1, 3], 2) == 1
    assert "bisect" not in LOWER_BOUND_FIXED
    rng = random.Random(4)
    for _ in range(5000):
        arr = sorted(rng.randint(0, 15) for _ in range(rng.randint(0, 12)))
        target = rng.randint(-2, 17)
        assert fixed(arr, target) == bisect.bisect_left(arr, target), (arr, target)


def py_lower_bound() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_04",
            domain="python_debugging",
            prompt_text=(
                "`lower_bound` must return the index of the first element `>= target` in a "
                "sorted list, or `len(arr)` if every element is smaller (the same contract as "
                "`bisect.bisect_left`). We use it to find where to insert new records, and "
                "records larger than everything already in the list end up in the wrong "
                "position. Find and fix the bug without using the `bisect` module.\n\n"
                + python_block(LOWER_BOUND_BUGGY)
            ),
            reference_solution=(
                "`hi` starts at `len(arr) - 1`, so the search range never includes the "
                "position after the last element and the function can never return "
                "`len(arr)`: `lower_bound([1, 2, 3], 5)` gives 2 instead of 3. With the "
                "half-open loop (`while lo < hi`, `hi = mid`), `hi` must start at "
                "`len(arr)`:\n\n"
                + python_block(LOWER_BOUND_FIXED)
                + "\n\nChecks: `lower_bound([1, 2, 3], 5)` gives 3; "
                "`lower_bound([1, 2, 2, 2, 3], 2)` gives 1; `lower_bound([], 7)` gives 0."
            ),
            rubric=rubric(
                (
                    "Identifies that `hi` starts at `len(arr) - 1`, so the function can never "
                    "return `len(arr)`.",
                    False,
                ),
                ("The corrected code returns 3 for `lower_bound([1, 2, 3], 5)`.", True),
                (
                    "The corrected code returns 1 for `lower_bound([1, 2, 2, 2, 3], 2)` (the "
                    "first of the duplicates).",
                    False,
                ),
                ("The corrected code returns 0 for `lower_bound([], 7)`.", False),
                (
                    "The fix does not use the `bisect` module or any other library search "
                    "function.",
                    False,
                ),
            ),
        ),
        verify_lower_bound,
    )


# ===========================================================================
# STEM / engineering math
# ===========================================================================


def _bayes() -> tuple[float, float, float]:
    prevalence, sensitivity, specificity = 0.01, 0.95, 0.90
    false_positive = 1 - specificity
    p_positive = prevalence * sensitivity + (1 - prevalence) * false_positive
    one = prevalence * sensitivity / p_positive
    two_num = prevalence * sensitivity**2
    two = two_num / (two_num + (1 - prevalence) * false_positive**2)
    return p_positive, one, two


def verify_bayes() -> None:
    p_positive, one, two = _bayes()
    assert math.isclose(p_positive, 0.1085)
    assert f"{one * 100:.1f}" == "8.8" and f"{one * 100:.2f}" == "8.76"
    assert f"{two * 100:.1f}" == "47.7"


def math_bayes() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_01",
            domain="stem_math",
            prompt_text=(
                "A screening test for a condition with 1% prevalence has 95% sensitivity and "
                "90% specificity.\n\n"
                "(a) A randomly selected person tests positive. What is the probability that "
                "they have the condition?\n"
                "(b) They take a second, independent test with the same sensitivity and "
                "specificity (errors are independent given their true status), and it is also "
                "positive. What is the probability now?\n\n"
                "Give both answers as percentages to one decimal place."
            ),
            reference_solution=(
                "(a) P(positive) = 0.01 × 0.95 + 0.99 × 0.10 = 0.0095 + 0.099 = 0.1085.\n"
                "P(condition | positive) = 0.0095 / 0.1085 = 0.0876, so **8.8%**.\n\n"
                "(b) Two positives: true-positive weight 0.01 × 0.95² = 0.009025; "
                "false-positive weight 0.99 × 0.10² = 0.0099.\n"
                "P(condition | two positives) = 0.009025 / (0.009025 + 0.0099) = 0.4769, so "
                "**47.7%**. (Equivalently, use 8.76% from (a) as the prior and update once "
                "more.)"
            ),
            rubric=rubric(
                (
                    "Computes the probability of one positive test as 0.1085 (0.0095 true "
                    "positives plus 0.099 false positives), or uses the equivalent counts.",
                    False,
                ),
                ("The final answer to (a) is 8.8% (8.76% unrounded).", True),
                (
                    "For (b), uses the (a) result as the new prior, or equivalently compares "
                    "0.01 × 0.95² with 0.99 × 0.10².",
                    False,
                ),
                ("The final answer to (b) is 47.7%.", True),
                (
                    "Never states that the probability after one positive test equals the "
                    "sensitivity (95%) or the specificity (90%).",
                    False,
                ),
            ),
        ),
        verify_bayes,
    )


def _projectile() -> tuple[float, float, float, float]:
    speed, angle_deg, height, g = 20.0, 30.0, 15.0, 9.81
    vx = speed * math.cos(math.radians(angle_deg))
    vy = speed * math.sin(math.radians(angle_deg))
    t = (vy + math.sqrt(vy**2 + 2 * g * height)) / g
    return vx, vy, t, vx * t


def verify_projectile() -> None:
    vx, vy, t, x = _projectile()
    assert f"{vx:.1f}" == "17.3" and f"{vy:.1f}" == "10.0"
    assert f"{t:.3g}" == "3.04"
    assert f"{x:.3g}" == "52.7"
    # Sanity: the root satisfies 0 = 15 + 10t - 4.905t^2, and the "ignore the cliff"
    # mistake gives a clearly different time.
    assert math.isclose(15 + vy * t - 0.5 * 9.81 * t**2, 0, abs_tol=1e-9)
    assert f"{2 * vy / 9.81:.3g}" == "2.04"


def math_projectile() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_02",
            domain="stem_math",
            prompt_text=(
                "A ball is launched at 20 m/s at 30° above the horizontal from the edge of a "
                "cliff 15 m above flat ground. Take g = 9.81 m/s² and ignore air resistance.\n\n"
                "(a) How long is the ball in the air before it hits the ground?\n"
                "(b) How far from the base of the cliff does it land?\n\n"
                "Give both answers to 3 significant figures."
            ),
            reference_solution=(
                "Components: v_x = 20 cos 30° = 17.32 m/s, v_y = 20 sin 30° = 10.0 m/s.\n\n"
                "(a) Taking up as positive with the ground at y = 0:\n"
                "0 = 15 + 10t − 4.905t²  →  4.905t² − 10t − 15 = 0\n"
                "t = (10 + √(100 + 294.3)) / 9.81 = (10 + 19.857) / 9.81 = **3.04 s** "
                "(the other root is negative and is discarded). Using 2v_y/g = 2.04 s would "
                "ignore the 15 m drop.\n\n"
                "(b) x = v_x t = 17.32 × 3.0435 = **52.7 m**."
            ),
            rubric=rubric(
                (
                    "Resolves the launch velocity into v_x = 17.3 m/s and v_y = 10.0 m/s "
                    "(to 3 significant figures).",
                    False,
                ),
                (
                    "Sets up the vertical motion with the 15 m starting height, e.g. "
                    "0 = 15 + 10t − 4.905t² (any consistent sign convention).",
                    False,
                ),
                ("Takes the positive root of the quadratic and discards the negative root.", False),
                ("The time of flight is 3.04 s.", True),
                ("The horizontal distance is 52.7 m.", True),
            ),
        ),
        verify_projectile,
    )


def _pump() -> tuple[float, float, float, float]:
    flow_m3_per_h, head_m, efficiency, rho, g = 72.0, 25.0, 0.70, 1000.0, 9.81
    hours, price_per_kwh = 8.0, 0.15
    q = flow_m3_per_h / 3600
    hydraulic_w = rho * g * q * head_m
    electrical_kw = hydraulic_w / efficiency / 1000
    cost = electrical_kw * hours * price_per_kwh
    return q, hydraulic_w, electrical_kw, cost


def verify_pump() -> None:
    q, hydraulic_w, electrical_kw, cost = _pump()
    assert math.isclose(q, 0.02)
    assert math.isclose(hydraulic_w, 4905.0)
    assert f"{electrical_kw:.3g}" == "7.01"
    assert f"{cost:.2f}" == "8.41"
    assert f"{electrical_kw * 8:.1f}" == "56.1"
    # The "multiply by efficiency" mistake gives clearly different answers.
    assert f"{hydraulic_w * 0.7 / 1000:.3g}" == "3.43"


def math_pump() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_03",
            domain="stem_math",
            prompt_text=(
                "A pump lifts water from a reservoir to a tank 25 m higher at a steady "
                "72 m³/h. The pump and motor together are 70% efficient. Take the density of "
                "water as 1000 kg/m³ and g = 9.81 m/s², and ignore pipe friction.\n\n"
                "(a) How much electrical power does the pump draw, in kW?\n"
                "(b) What does it cost to run for 8 hours at $0.15 per kWh?\n\n"
                "Give (a) to 3 significant figures and (b) to the nearest cent."
            ),
            reference_solution=(
                "Flow rate: Q = 72 / 3600 = 0.02 m³/s.\n\n"
                "Hydraulic power: P = ρgQH = 1000 × 9.81 × 0.02 × 25 = 4905 W.\n\n"
                "(a) The motor must supply more than the water receives, so divide by the "
                "efficiency: 4905 / 0.70 = 7007 W = **7.01 kW**. (Multiplying by 0.70 instead "
                "would give 3.43 kW.)\n\n"
                "(b) Energy: 7.007 kW × 8 h = 56.06 kWh. Cost: 56.06 × $0.15 = **$8.41**."
            ),
            rubric=rubric(
                ("Converts the flow rate to 0.02 m³/s.", False),
                ("Computes the hydraulic power as ρgQH = 4905 W (4.91 kW).", False),
                (
                    "Divides the hydraulic power by the efficiency (does not multiply by it) "
                    "to get the electrical power.",
                    False,
                ),
                ("The electrical power is 7.01 kW.", True),
                ("The cost of running for 8 hours is $8.41.", True),
            ),
        ),
        verify_pump,
    )


# ===========================================================================
# SQL (verified in SQLite; the queries use syntax PostgreSQL also accepts)
# ===========================================================================


Rows = dict[str, list[tuple[Any, ...]]]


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
    rows: dict[str, list[tuple[Any, ...]]],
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
CREATE TABLE departments (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE employees (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    department_id INTEGER REFERENCES departments (id),
    salary        NUMERIC NOT NULL
);
"""

SQL1_ROWS: dict[str, list[tuple[Any, ...]]] = {
    "departments": [(1, "Engineering"), (2, "Sales"), (3, "Legal"), (4, "Research")],
    "employees": [
        (1, "Ava", 1, 185000),
        (2, "Ben", 1, 185000),
        (3, "Cara", 1, 150000),
        (4, "Dan", 2, 120000),
        (5, "Eve", 2, 95000),
        (6, "Finn", 3, 130000),
        (7, "Gus", None, 250000),
        (8, "Hana", 3, 129999),
    ],
}

SQL1_REFERENCE = """\
SELECT d.name AS department_name,
       e.name AS employee_name,
       e.salary
FROM (
    SELECT name,
           department_id,
           salary,
           RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS salary_rank
    FROM employees
    WHERE department_id IS NOT NULL
) AS e
JOIN departments AS d ON d.id = e.department_id
WHERE e.salary_rank = 1
ORDER BY d.name, e.name;
"""

SQL1_TRAPS = {
    "ROW_NUMBER drops ties": SQL1_REFERENCE.replace("RANK()", "ROW_NUMBER()"),
    "maximum over the whole company": """\
SELECT d.name, e.name, e.salary
FROM employees AS e JOIN departments AS d ON d.id = e.department_id
WHERE e.salary = (SELECT MAX(salary) FROM employees)
ORDER BY d.name, e.name;
""",
}


def _sql1_expected() -> list[tuple[Any, ...]]:
    depts = dict(SQL1_ROWS["departments"])
    best: dict[int, int] = {}
    for _, _, dept, salary in SQL1_ROWS["employees"]:
        if dept is not None:
            best[dept] = max(best.get(dept, salary), salary)
    rows = [
        (depts[dept], name, salary)
        for _, name, dept, salary in SQL1_ROWS["employees"]
        if dept is not None and salary == best[dept]
    ]
    return sorted(rows, key=lambda r: (r[0], r[1]))


def sql_top_earners() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_01",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL1_SCHEMA) + "\n\n"
                "Write one query that returns the highest-paid employee(s) of every department, "
                "with columns `department_name`, `employee_name`, `salary`.\n\n"
                "- If several employees tie for the top salary in a department, return all of "
                "them.\n"
                "- Departments with no employees must not appear.\n"
                "- Ignore employees whose `department_id` is NULL.\n"
                "- Order by `department_name`, then `employee_name`."
            ),
            reference_solution=(
                "Rank salaries within each department and keep rank 1. `RANK()` (or "
                "`DENSE_RANK()`) gives tied salaries the same rank, so every tied top earner is "
                "kept; `ROW_NUMBER()` would keep only one of them. The inner join to "
                "`departments` drops employees without a department and departments without "
                "employees.\n\n"
                + sql_block(SQL1_REFERENCE)
                + "\n\nAn equivalent alternative joins each employee to "
                "`MAX(salary)` computed per `department_id`."
            ),
            rubric=rubric(
                (
                    "Returns every employee tied for the top salary in a department (RANK, "
                    "DENSE_RANK, or a comparison with MAX(salary) per department), not just "
                    "one (ROW_NUMBER or LIMIT 1 per department fails).",
                    True,
                ),
                (
                    "Computes the maximum per department (PARTITION BY or GROUP BY "
                    "department), not over the whole company.",
                    True,
                ),
                (
                    "Does not select non-aggregated employee columns next to a GROUP BY "
                    "without aggregating them (no reliance on MySQL-style loose GROUP BY).",
                    False,
                ),
                (
                    "Excludes employees with a NULL department_id and departments with no "
                    "employees (inner join or equivalent).",
                    False,
                ),
                ("Orders the result by department_name, then employee_name.", False),
            ),
        ),
        lambda: verify_sql(SQL1_SCHEMA, SQL1_ROWS, SQL1_REFERENCE, _sql1_expected(), SQL1_TRAPS),
    )


SQL2_SCHEMA = """\
CREATE TABLE customers (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    order_date  DATE NOT NULL,
    amount      NUMERIC NOT NULL
);
"""

# Verification-only DDL: in SQLite `INTEGER PRIMARY KEY` makes `id` the rowid, so table
# scans return rows in id order and an arbitrary tie-break would happen to look right.
# `INT PRIMARY KEY` keeps insertion order instead; same-day orders are inserted in
# reverse id order below, so only an explicit `id` tie-breaker gives the right answer.
SQL2_FIXTURE_SCHEMA = SQL2_SCHEMA.replace(
    "    id          INTEGER PRIMARY KEY,", "    id          INT PRIMARY KEY,"
)

SQL2_ROWS: dict[str, list[tuple[Any, ...]]] = {
    "customers": [(1, "Ana"), (2, "Bo"), (3, "Cy"), (4, "Di")],
    "orders": [
        (12, 1, "2025-03-01", 30),
        (11, 1, "2025-01-15", 20),
        (10, 1, "2025-03-01", 50),
        (13, 2, "2025-02-02", 40),
        (15, 4, "2025-05-05", 12),
        (14, 4, "2025-05-05", 10),
    ],
}

SQL2_REFERENCE = """\
SELECT c.id AS customer_id,
       c.name,
       o.id AS second_order_id
FROM customers AS c
LEFT JOIN (
    SELECT id,
           customer_id,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, id) AS order_number
    FROM orders
) AS o
    ON o.customer_id = c.id
   AND o.order_number = 2
ORDER BY c.id;
"""

SQL2_TRAPS = {
    "filter in WHERE drops customers": """\
SELECT c.id, c.name, o.id
FROM customers AS c
LEFT JOIN (
    SELECT id, customer_id,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, id) AS order_number
    FROM orders
) AS o ON o.customer_id = c.id
WHERE o.order_number = 2
ORDER BY c.id;
""",
    "RANK by date alone gives same-day orders the same number": SQL2_REFERENCE.replace(
        "ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date, id)",
        "RANK() OVER (PARTITION BY customer_id ORDER BY order_date)",
    ),
    "ordering by id alone ignores the date": SQL2_REFERENCE.replace(
        "ORDER BY order_date, id", "ORDER BY id"
    ),
    "no tie-breaker for same-day orders": SQL2_REFERENCE.replace(
        "ORDER BY order_date, id", "ORDER BY order_date"
    ),
    "tie-breaker on a column that is constant per customer": SQL2_REFERENCE.replace(
        "ORDER BY order_date, id", "ORDER BY order_date, customer_id"
    ),
}


def _sql2_expected() -> list[tuple[Any, ...]]:
    rows = []
    for cid, name in SQL2_ROWS["customers"]:
        orders = sorted((date, oid) for oid, c, date, _ in SQL2_ROWS["orders"] if c == cid)
        rows.append((cid, name, orders[1][1] if len(orders) >= 2 else None))
    return rows


def sql_second_order() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_02",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL2_SCHEMA) + "\n\n"
                "Write one query that returns, for every customer, `customer_id`, `name` and "
                "`second_order_id`: the id of the customer's second order by `order_date`, "
                "breaking ties between orders on the same date by the lower order id.\n\n"
                "- Customers with fewer than two orders (including none) must appear with "
                "`second_order_id` NULL.\n"
                "- Return exactly one row per customer, ordered by `customer_id`."
            ),
            reference_solution=(
                "Number each customer's orders with `ROW_NUMBER()` ordered by `order_date` "
                "and then `id`, so same-day orders still get distinct numbers (`RANK()` "
                "ordered by `order_date` alone would give them the same number). Put the "
                "`order_number = 2` condition in the `LEFT JOIN`'s `ON` clause: in a "
                "`WHERE` clause it would remove the customers who have no second order.\n\n"
                + sql_block(SQL2_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Numbers each customer's orders by order_date with the order id as the "
                    "tie-breaker (e.g. ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY "
                    "order_date, id)).",
                    True,
                ),
                (
                    "Two orders on the same date get different numbers: ROW_NUMBER, or "
                    "RANK/DENSE_RANK with the order id in the ORDER BY. RANK or DENSE_RANK "
                    "ordered by order_date alone fails.",
                    False,
                ),
                (
                    "Customers with zero or one order appear with a NULL second_order_id "
                    "(LEFT JOIN from customers with the second-order condition in the ON "
                    "clause, or equivalent).",
                    True,
                ),
                ("Returns exactly one row per customer.", False),
                ("Orders the result by customer_id.", False),
            ),
        ),
        lambda: verify_sql(
            SQL2_FIXTURE_SCHEMA, SQL2_ROWS, SQL2_REFERENCE, _sql2_expected(), SQL2_TRAPS
        ),
    )


SQL3_SCHEMA = """\
CREATE TABLE products (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE orders (
    id         INTEGER PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    status     TEXT NOT NULL  -- 'paid', 'refunded' or 'cancelled'
);
CREATE TABLE order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders (id),
    product_id INTEGER NOT NULL REFERENCES products (id),
    quantity   INTEGER NOT NULL
);
"""

SQL3_ROWS: dict[str, list[tuple[Any, ...]]] = {
    "products": [(1, "Widget"), (2, "Gadget"), (3, "Gizmo"), (4, "Doohickey"), (5, "Sprocket")],
    "orders": [
        (100, "2025-01-10 09:00:00", "paid"),
        (101, "2025-06-01 12:00:00", "refunded"),
        (102, "2025-12-31 18:30:00", "paid"),
        (103, "2024-12-31 23:59:59", "paid"),
        (104, "2026-01-01 00:00:00", "paid"),
        (105, "2025-07-04 08:00:00", "cancelled"),
        (106, "2025-03-03 10:00:00", "paid"),
    ],
    "order_items": [
        (1, 100, 1, 3),
        (2, 102, 1, 2),
        (3, 101, 2, 7),
        (4, 106, 2, 1),
        (5, 103, 3, 4),
        (6, 104, 3, 6),
        (7, 102, 4, 2),
        (8, 105, 4, 9),
    ],
}

SQL3_REFERENCE = """\
SELECT p.id AS product_id,
       p.name AS product_name,
       COALESCE(SUM(s.quantity), 0) AS total_quantity
FROM products AS p
LEFT JOIN (
    SELECT oi.product_id, oi.quantity
    FROM order_items AS oi
    JOIN orders AS o ON o.id = oi.order_id
    WHERE o.status = 'paid'
      AND o.created_at >= '2025-01-01'
      AND o.created_at < '2026-01-01'
) AS s ON s.product_id = p.id
GROUP BY p.id, p.name
ORDER BY total_quantity DESC, p.id;
"""

SQL3_TRAPS = {
    "filters in WHERE drop unsold products": """\
SELECT p.id, p.name, COALESCE(SUM(oi.quantity), 0) AS total_quantity
FROM products AS p
LEFT JOIN order_items AS oi ON oi.product_id = p.id
LEFT JOIN orders AS o ON o.id = oi.order_id
WHERE o.status = 'paid' AND o.created_at >= '2025-01-01' AND o.created_at < '2026-01-01'
GROUP BY p.id, p.name
ORDER BY total_quantity DESC, p.id;
""",
    "filters in the second ON still count unqualified items": """\
SELECT p.id, p.name, COALESCE(SUM(oi.quantity), 0) AS total_quantity
FROM products AS p
LEFT JOIN order_items AS oi ON oi.product_id = p.id
LEFT JOIN orders AS o
       ON o.id = oi.order_id AND o.status = 'paid'
      AND o.created_at >= '2025-01-01' AND o.created_at < '2026-01-01'
GROUP BY p.id, p.name
ORDER BY total_quantity DESC, p.id;
""",
    "BETWEEN misses Dec 31 after midnight": SQL3_REFERENCE.replace(
        "o.created_at >= '2025-01-01'\n      AND o.created_at < '2026-01-01'",
        "o.created_at BETWEEN '2025-01-01' AND '2025-12-31'",
    ),
    "COUNT instead of SUM": SQL3_REFERENCE.replace(
        "COALESCE(SUM(s.quantity), 0)", "COUNT(s.quantity)"
    ),
    "NULL instead of 0": SQL3_REFERENCE.replace(
        "COALESCE(SUM(s.quantity), 0)", "SUM(s.quantity)"
    ),
}


def _sql3_expected() -> list[tuple[Any, ...]]:
    qualifying = {
        oid
        for oid, created_at, status in SQL3_ROWS["orders"]
        if status == "paid" and created_at.startswith("2025-")
    }
    totals = {pid: 0 for pid, _ in SQL3_ROWS["products"]}
    for _, oid, pid, quantity in SQL3_ROWS["order_items"]:
        if oid in qualifying:
            totals[pid] += quantity
    names = dict(SQL3_ROWS["products"])
    rows = [(pid, names[pid], total) for pid, total in totals.items()]
    return sorted(rows, key=lambda r: (-r[2], r[0]))


def sql_product_sales() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_03",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL3_SCHEMA) + "\n\n"
                "Write one query listing every product with the total quantity sold in "
                "calendar year 2025, counting only orders whose status is `'paid'`. Columns: "
                "`product_id`, `product_name`, `total_quantity`.\n\n"
                "- Products with no qualifying sales must appear with `total_quantity` 0, not "
                "NULL.\n"
                "- `created_at` includes the time of day.\n"
                "- Order by `total_quantity` descending, then `product_id`."
            ),
            reference_solution=(
                "Filter the order lines to paid 2025 orders first, then left-join that result "
                "to `products` so products without qualifying sales survive, and turn their "
                "NULL sum into 0 with `COALESCE`. Use a half-open range "
                "(`>= '2025-01-01' AND < '2026-01-01'`): `BETWEEN '2025-01-01' AND "
                "'2025-12-31'` stops at midnight at the start of Dec 31 and misses that day's "
                "orders. Two common mistakes: putting the filters in the outer `WHERE` (drops "
                "unsold products), or left-joining `orders` with the filters in its `ON` clause "
                "(still sums the quantities of unqualified order lines).\n\n"
                + sql_block(SQL3_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Products with no qualifying 2025 paid sales appear with total_quantity 0 "
                    "(an outer join from products plus COALESCE or equivalent).",
                    True,
                ),
                (
                    "Sums only quantities from orders that are 'paid' and created in 2025; "
                    "order lines from other orders are not added to any product's total.",
                    True,
                ),
                (
                    "The 2025 range includes orders on 2025-12-31 after midnight (e.g. "
                    "created_at < '2026-01-01'); BETWEEN '2025-01-01' AND '2025-12-31' fails "
                    "this.",
                    False,
                ),
                ("Sums quantity rather than counting rows.", False),
                ("Orders the result by total_quantity descending, then product_id.", False),
            ),
        ),
        lambda: verify_sql(SQL3_SCHEMA, SQL3_ROWS, SQL3_REFERENCE, _sql3_expected(), SQL3_TRAPS),
    )


# ===========================================================================
# Assembly
# ===========================================================================


def build_seed_prompts() -> list[SeedPrompt]:
    return [
        py_merge_intervals(),
        py_normalize(),
        py_split_bill(),
        py_lower_bound(),
        math_bayes(),
        math_projectile(),
        math_pump(),
        sql_top_earners(),
        sql_second_order(),
        sql_product_sales(),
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
        ids = {s.item.id for s in seeds}
        stale = {r.prompt_id for r in read_jsonl(responses_path, ModelResponse)} - ids
        if stale:
            typer.echo(
                f"warning: {responses_path} has responses for prompts no longer in the bank: "
                f"{sorted(stale)}",
                err=True,
            )


if __name__ == "__main__":
    typer.run(main)
