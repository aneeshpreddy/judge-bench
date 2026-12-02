"""Blind terminal grading tool that writes data/human_grades.jsonl (CONTRACT.md §1.3).

Same as `judge-bench grade`; kept as a script for convenience. Shows one task, its
reference solution, one response and the rubric, and records each criterion with a
single key:

    y = pass   n = fail   b = back one criterion   u = undo the previous response
    s = skip   q = quit (Ctrl-C also quits; grades are saved after every response)

Usage:
    python scripts/human_grade.py
    python scripts/human_grade.py --regrade py_01__claude-sonnet-5-5
"""

import os
from pathlib import Path

import typer

from judge_bench.cli import grade

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    os.chdir(ROOT)
    typer.run(grade)
