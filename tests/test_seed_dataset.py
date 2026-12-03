"""Tests for scripts/seed_dataset.py: the prompt bank and its verifiers."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from judge_bench.dataio import load_prompts

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


seed = load_script("seed_dataset")
SEEDS = seed.build_seed_prompts()


def test_bank_structure() -> None:
    items = [s.item for s in SEEDS]
    seed.check_structure(items)
    assert len(items) == 30
    for item in items:
        assert len(item.rubric) == 5
        assert all(c.weight == 1.0 for c in item.rubric)


@pytest.mark.parametrize("entry", SEEDS, ids=[s.item.id for s in SEEDS])
def test_reference_solution_verifies(entry: object) -> None:
    entry.verify()  # type: ignore[attr-defined]


def test_committed_bank_matches_the_script() -> None:
    committed = load_prompts(ROOT / "data" / "prompts.jsonl")
    assert list(committed.values()) == [s.item for s in SEEDS], (
        "data/prompts.jsonl is out of date: run python scripts/seed_dataset.py"
    )


def test_python_verifier_catches_a_wrong_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(seed, "LRU_FIXED", seed.LRU_BUGGY)
    with pytest.raises(AssertionError):
        seed.verify_lru()


def test_async_verifier_requires_cancellation_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(seed, "ASYNC_FIXED", seed.ASYNC_NO_SHIELD)
    with pytest.raises(AssertionError):
        seed.verify_async_cache()


def test_sql_verifier_catches_a_wrong_reference() -> None:
    wrong = seed.SQL3_TRAPS["a price starting exactly at ordered_at is skipped"]
    with pytest.raises(AssertionError, match="reference query returned"):
        seed.verify_sql(seed.SQL3_SCHEMA, seed.SQL3_ROWS, wrong, seed._sql3_expected(), {})


def test_sql_verifier_catches_a_fixture_that_misses_a_trap() -> None:
    with pytest.raises(AssertionError, match="does not expose the trap"):
        seed.verify_sql(
            seed.SQL1_SCHEMA,
            seed.SQL1_ROWS,
            seed.SQL1_REFERENCE,
            seed._sql1_expected(),
            {"identical query": seed.SQL1_REFERENCE},
        )
