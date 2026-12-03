"""Tests for scripts/precheck_responses.py.

The key property: every prompt's check passes that prompt's own reference solution,
and fails clearly wrong answers.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


precheck = load_script("precheck_responses")
seed = precheck.load_seed_module()
SEEDS = {s.item.id: s for s in seed.build_seed_prompts()}


@pytest.mark.parametrize("prompt_id", list(SEEDS))
def test_reference_solution_passes_its_own_check(prompt_id: str) -> None:
    entry = SEEDS[prompt_id]
    result = precheck.check_response(entry, entry.item.reference_solution)
    assert result.status == "pass", result


def test_buggy_python_fails_in_the_child_process() -> None:
    text = f"Here is the fix:\n\n```python\n{seed.LRU_BUGGY}```\n\nIt prints None 2 3."
    result = precheck.check_response(SEEDS["py_01"], text)
    assert result.status == "fail"
    assert "update evicts nothing" in result.failed


def test_missing_trace_is_reported() -> None:
    text = f"```python\n{seed.LRU_FIXED}```\n\nThe snippet prints something."
    result = precheck.check_response(SEEDS["py_01"], text)
    assert result.failed == ["states the buggy snippet prints None 2 3"]


def test_code_that_never_finishes_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(precheck, "CODE_TIMEOUT_S", 2)
    code = "def add_months(d, n):\n    while True:\n        pass\n"
    result = precheck.check_response(SEEDS["py_02"], f"```python\n{code}```\nValueError")
    assert result.status == "fail" and "did not finish" in result.failed[0]


def test_code_that_does_not_load_fails() -> None:
    result = precheck.check_response(
        SEEDS["py_02"], "```python\ndef add_months(d, n):\n    return (\n```\nValueError"
    )
    assert result.status == "fail" and "failed to load" in result.failed[0]


def test_no_code_block_is_manual() -> None:
    assert precheck.check_response(SEEDS["py_04"], "Just use a lock.").status == "manual"


def test_wrong_sql_fails_and_postgres_only_sql_is_manual() -> None:
    trap = seed.SQL2_TRAPS["three-way join multiplies rows"]
    assert precheck.check_response(SEEDS["sql_02"], f"```sql\n{trap}```").status == "fail"
    lateral = "SELECT o.id FROM orders o LEFT JOIN LATERAL (SELECT 1) AS p ON TRUE;"
    assert precheck.check_response(SEEDS["sql_03"], f"```sql\n{lateral}```").status == "manual"


def test_sql_referencing_a_missing_column_fails() -> None:
    query = "SELECT user_id, missing_column FROM page_views;"
    result = precheck.check_response(SEEDS["sql_01"], f"```sql\n{query}```")
    assert result.status == "fail" and "no such column" in result.failed[0]


def test_math_values_are_normalized() -> None:
    entry = SEEDS["math_01"]
    assert precheck.check_response(entry, r"$\frac{2}{3}$ and $\dfrac{16}{3}$").status == "pass"
    assert precheck.check_response(SEEDS["math_03"], "2,157,475,451,560").status == "pass"
    assert precheck.check_response(SEEDS["math_03"], "2 157 475 451 560").status == "pass"
    wrong = precheck.check_response(SEEDS["math_03"], "2,157,435,451,560")
    assert wrong.status == "fail"


def test_math_alternative_forms() -> None:
    entry = SEEDS["math_05"]
    assert precheck.check_response(entry, "4.8 A, 9.6 V and 30.72 W").status == "pass"
    assert precheck.check_response(entry, "4.80 A, 9.60 V and 30.7 W").status == "pass"
    assert precheck.check_response(entry, "6.00 A, 12.0 V and 48.0 W").failed == [
        "current 4.80 A", "terminal voltage 9.60 V", "power in R2 30.7 W"
    ]


def test_math_value_must_not_be_part_of_another_number() -> None:
    assert not precheck.contains_value("the answer is 113.05 kWh", "13.0")
    assert not precheck.contains_value("12.96 kWh", "13.0")
    assert precheck.contains_value("**13.0 kWh**", "13.0")


def test_extract_python_skips_stubs_and_takes_the_last_full_block() -> None:
    text = (
        "```python\ndef add_months(d, n):\n    return 1\n```\n"
        "```python\ndef add_months(d, n):\n    return 2\n```\n"
        "```python\ndef add_months(d: date, n: int) -> date:\n    ...\n```"
    )
    assert precheck.extract_python(text, ("def add_months",)) == (
        "def add_months(d, n):\n    return 2\n"
    )


def test_extract_sql_ignores_fragments() -> None:
    text = (
        "```sql\nSELECT 1;\n```\n"
        "```sql\n-- WRONG: drops customers\nLEFT JOIN numbered o ON o.customer_id = c.id\n```"
    )
    assert precheck.extract_sql(text) == "SELECT 1;\n"
    assert precheck.extract_sql("```sql\n-- final\nWITH x AS (SELECT 1) SELECT * FROM x;\n```")


def test_postgres_literals_are_translated() -> None:
    query = "SELECT * FROM t WHERE ts >= TIMESTAMP '2025-01-01' AND n::int > 0"
    assert precheck.to_sqlite(query) == "SELECT * FROM t WHERE ts >= '2025-01-01' AND n > 0"
