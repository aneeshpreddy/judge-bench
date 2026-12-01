# judge-bench

An LLM-as-a-Judge reliability and rubric benchmark.

judge-bench measures how closely LLM judges agree with human graders on Python
debugging, STEM math, and SQL answers. It also measures how much judges are swayed by
answer order (position bias), answer length (verbosity bias), and confidently wrong
answers (rubber-stamping). It compares three judging modes: a holistic 1–5 score, a
decomposed pass/fail rubric, and pairwise A/B comparison.

> **Status: work in progress.** Phase 1 (project skeleton, schemas, data loading) is
> done. Providers, judges, metrics, and the CLI are stubs.

## Install

Requires Python 3.11+.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
cp .env.example .env              # then add your API keys
```

## Layout

| Path | Contents |
|---|---|
| `CONTRACT.md` | The input/output data contract every file and command follows |
| `data/` | `prompts.jsonl`, `responses.jsonl`, `human_grades.jsonl`; judge outputs go to `data/judge_outputs/` |
| `config/pricing.yaml` | USD per 1M tokens for each judge model |
| `src/judge_bench/schemas.py` | Pydantic v2 models and the shared rubric scoring function |
| `src/judge_bench/dataio.py` | JSONL and YAML loading with cross-file checks |
| `src/judge_bench/{providers,judges,metrics,cli}.py` | Stubs for later phases |
| `reports/` | Generated markdown tables and charts |
| `tests/` | pytest suite |

## Development

```bash
pytest
ruff check .
mypy src
```
