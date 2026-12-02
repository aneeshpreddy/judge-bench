# judge-bench

An LLM-as-a-Judge reliability and rubric benchmark.

judge-bench measures how closely LLM judges agree with human graders on Python
debugging, STEM math, and SQL answers. It also measures how much judges are swayed by
answer order (position bias), answer length (verbosity bias), and confidently wrong
answers (rubber-stamping). It compares three judging modes: a holistic 1–5 score, a
decomposed pass/fail rubric, and pairwise A/B comparison.

> **Status:** the full pipeline works end to end: test bank, response generation,
> blind human grading, three judge modes, metrics and reports.

## Install

Requires Python 3.11+.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
cp .env.example .env              # then add your API keys
```

## Usage

Run everything from the repository root. Every command that spends money supports
`--dry-run`, and every API call is cached in `.cache/`, so re-running never pays twice.

```bash
# 1. Verify every reference solution, then write data/prompts.jsonl (10 prompts).
python scripts/seed_dataset.py

# 2. Candidate answers: one per respondent model, plus a verbose_wrong and a
#    concise_correct answer per prompt.
judge-bench generate --dry-run
judge-bench generate

# 3. Optional machine pre-check (runs code in an isolated process, runs SQL on the
#    trap fixtures, checks final math answers).
python scripts/precheck_responses.py

# 4. Blind human grading, one key per rubric criterion (y/n). Resumable.
judge-bench grade

# 5. Run the judges in all three modes (holistic, decomposed, pairwise with swap
#    augmentation). Resumable: finished judgments are skipped, failures retried.
judge-bench judge --judges claude-haiku-5-5,claude-sonnet-5-5 --dry-run
judge-bench judge --judges claude-haiku-5-5,claude-sonnet-5-5

# 6. Metrics and report: reports/benchmark_summary.md and two charts.
judge-bench analyze
```

`judge` options: `--modes holistic,decomposed,pairwise`, `--limit N` (first N prompts),
`--run-id`, `--rejudge`, `--include-reference` (show the reference solution to the
holistic and pairwise judges too), `--concurrency`. A judge without an entry in
`config/pricing.yaml` stops the run before any call is made.

The pre-check is a quick signal, not a grade: it checks behaviour and final answers,
not every rubric criterion, and marks queries that need PostgreSQL-only syntax as
"manual". Each check lives next to its prompt in `scripts/seed_dataset.py` and is
verified to pass the reference solution and fail the buggy code.

## Layout

| Path | Contents |
|---|---|
| `CONTRACT.md` | The input/output data contract every file and command follows |
| `data/` | `prompts.jsonl`, `responses.jsonl`, `human_grades.jsonl`; judge outputs go to `data/judge_outputs/` |
| `config/pricing.yaml` | USD per 1M tokens for each model |
| `scripts/` | `seed_dataset.py`, `precheck_responses.py`; `generate_responses.py` and `human_grade.py` are shortcuts for the CLI commands |
| `src/judge_bench/schemas.py` | Pydantic v2 models and the shared rubric scoring function |
| `src/judge_bench/dataio.py` | JSONL and YAML loading with cross-file checks |
| `src/judge_bench/providers.py` | Async Claude, OpenAI and Gemini client: structured JSON output, retry, cache, per-run cost tracking |
| `src/judge_bench/judges.py` | Holistic, decomposed-rubric and pairwise (swap-augmented) judges |
| `src/judge_bench/generation.py` | Planning and generating normal and adversarial responses |
| `src/judge_bench/grading.py` | The blind grading session behind `scripts/human_grade.py` |
| `src/judge_bench/metrics.py` | Kappa, Spearman, criterion F1, pairwise agreement, flip rate, rubber-stamping, cost, self-preference (CONTRACT.md §3.2) |
| `src/judge_bench/cli.py` | The `judge-bench` CLI: `generate`, `grade`, `judge`, `analyze` |
| `src/judge_bench/reports.py` | `benchmark_summary.md` and the two charts (CONTRACT.md §3.2–§3.4) |
| `reports/` | Generated markdown tables and charts |
| `tests/` | pytest suite; `tests/fixtures/` holds a small hand-checked data set |

## Development

```bash
pytest
ruff check .
mypy src scripts
```
