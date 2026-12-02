"""Generate candidate responses into data/responses.jsonl (CONTRACT.md §1.2).

Same as `judge-bench generate`; kept as a script for convenience. Works from any
directory (paths resolve against the repository root).

Usage:
    python scripts/generate_responses.py --dry-run
    python scripts/generate_responses.py
    python scripts/generate_responses.py --only py_01__verbose_wrong --force
"""

import os
from pathlib import Path

import typer
from dotenv import load_dotenv

from judge_bench.cli import generate

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")
    typer.run(generate)
