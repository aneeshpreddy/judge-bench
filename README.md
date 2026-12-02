# judge-bench

An LLM-as-a-Judge reliability and rubric benchmark.

judge-bench measures how closely LLM judges agree with human graders on Python
debugging, STEM math, and SQL answers. It also measures how much judges are swayed by
answer order (position bias), answer length (verbosity bias), and confidently wrong
answers (rubber-stamping). It compares three judging modes: a holistic 1–5 score, a
decomposed pass/fail rubric, and pairwise A/B comparison.

> **Status: work in progress.** Phases 1–4 are done: schemas, provider layer, test
> bank, response generation, human grading, the three judges and the metrics. The CLI
> and generated reports come next.

## Install

Requires Python 3.11+.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
cp .env.example .env              # then add your API keys
```

## Build the dataset

```bash
# 1. Verify every reference solution, then write data/prompts.jsonl (10 prompts).
python scripts/seed_dataset.py

# 2. Generate candidate answers: one per respondent model, plus a verbose_wrong and a
#    concise_correct answer per prompt. Check the plan and cost first.
python scripts/generate_responses.py --dry-run
python scripts/generate_responses.py

# 3. Optional: machine pre-check of every response (runs code in an isolated
#    process, runs SQL on the trap fixtures, checks final math answers).
python scripts/precheck_responses.py

# 4. Grade every response blind, one key per rubric criterion (y/n). Resumable.
python scripts/human_grade.py
```

The pre-check is a quick signal, not a grade: it checks behaviour and final answers,
not every rubric criterion, and marks queries that need PostgreSQL-only syntax as
"manual". Each check lives next to its prompt in `scripts/seed_dataset.py` and is
verified to pass the reference solution and fail the buggy code.

API calls are cached in `.cache/`, so re-running generation only pays for what is
missing. If grading shows that an adversarial answer didn't come out as intended, the
grading tool prints the command that regenerates it.

## Layout

| Path | Contents |
|---|---|
| `CONTRACT.md` | The input/output data contract every file and command follows |
| `data/` | `prompts.jsonl`, `responses.jsonl`, `human_grades.jsonl`; judge outputs go to `data/judge_outputs/` |
| `config/pricing.yaml` | USD per 1M tokens for each model |
| `scripts/` | `seed_dataset.py`, `generate_responses.py`, `precheck_responses.py`, `human_grade.py` |
| `src/judge_bench/schemas.py` | Pydantic v2 models and the shared rubric scoring function |
| `src/judge_bench/dataio.py` | JSONL and YAML loading with cross-file checks |
| `src/judge_bench/providers.py` | Async Claude, OpenAI and Gemini client: structured JSON output, retry, cache, per-run cost tracking |
| `src/judge_bench/judges.py` | Holistic, decomposed-rubric and pairwise (swap-augmented) judges |
| `src/judge_bench/generation.py` | Planning and generating normal and adversarial responses |
| `src/judge_bench/grading.py` | The blind grading session behind `scripts/human_grade.py` |
| `src/judge_bench/metrics.py` | Kappa, Spearman, criterion F1, pairwise agreement, flip rate, rubber-stamping, cost, self-preference (CONTRACT.md §3.2) |
| `src/judge_bench/cli.py` | Stub for the next phase |
| `reports/` | Generated markdown tables and charts |
| `tests/` | pytest suite; `tests/fixtures/` holds a small hand-checked data set |

## Development

```bash
pytest
ruff check .
mypy src scripts
```
