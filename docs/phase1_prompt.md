# Phase 1 prompt (aligned with CONTRACT.md v1.1)

The build spec for Phase 1. When it disagrees with `CONTRACT.md`, the contract wins.
Phase 1 is implemented; this file records what it was built to.

---

I am building an open-source Python repository called `judge-bench`, an LLM-as-a-Judge
Reliability & Rubric Benchmark. Every schema must follow `CONTRACT.md` (v1.1) in the repo
root. Read it first.

This is PHASE 1: project skeleton, core schemas, and data loading. Providers, judges,
metrics, and the CLI are stubs (a module docstring describing the future job, plus a TODO).

## 1. Layout (src layout)

```
data/prompts.jsonl, responses.jsonl, human_grades.jsonl   # 2 seed lines each
config/pricing.yaml                                        # [A7]
src/judge_bench/{__init__,schemas,dataio}.py               # implement
src/judge_bench/{providers,judges,metrics,cli}.py          # stubs; cli = Typer app
reports/.gitkeep
tests/test_schemas.py, tests/test_dataio.py
pyproject.toml, .env.example, .gitignore, README.md
```

Seed data: two prompts; for one of them, a `verbose_wrong` and a `concise_correct`
response with human grades. Compute `token_count` and `final_human_score` with the
library functions rather than writing them by hand.

## 2. Tooling

Python >=3.11, hatchling. Runtime deps: pydantic>=2.7, anthropic, openai, google-genai,
typer, python-dotenv, pyyaml, numpy, scipy, matplotlib, tiktoken. No LangChain, LlamaIndex,
tenacity, or similar. Dev extras: pytest, pytest-asyncio, ruff, mypy, types-PyYAML.
Console script `judge-bench = "judge_bench.cli:app"`. ruff (line length 100, E/F/I/UP/B),
mypy strict with the pydantic plugin, pytest `asyncio_mode = "auto"`.

`.env.example`: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY,
JUDGE_BENCH_CACHE_DIR, JUDGE_BENCH_MAX_CONCURRENCY. `.gitignore` covers `.env`, `.cache/`,
`data/judge_outputs/`, and `reports/*` except `.gitkeep`.

## 3. schemas.py

Global rules:
- Base `StrictModel` with `ConfigDict(extra="forbid", frozen=True, strict=True)`.
  A judge reply of `"score": "4"` is a parse failure, not a 4.
- Models an LLM fills in: reasoning fields come before verdict fields; no dicts with
  arbitrary keys; no defaults; every field has a description; non-empty text is
  checked with a validator, not `min_length` (OpenAI strict mode rejects `minLength`).

Types: `Domain`, `FlawType = Literal["verbose_wrong", "concise_correct"]`, `JudgeMode`,
`WinnerPosition = Literal["A", "B", "tie"]`, `PairOrder = Literal["AB", "BA"]`.

Inputs (§1):
- `RubricCriterion(id, description, weight > 0, is_critical_failure = False)`
- `PromptItem(id, domain, prompt_text, reference_solution, rubric)`: the rubric is
  non-empty with unique ids; the prompt id contains no `__`.
- `ModelResponse(response_id, prompt_id, model_name, response_text, is_adversarial_flawed,
  flaw_type, token_count)`: `is_adversarial_flawed` is true exactly when
  `flaw_type == "verbose_wrong"`, and `response_id` follows [A1].
- `HumanGrade(prompt_id, response_id, criterion_scores: dict[str, bool],
  final_human_score in [0, 1])`

Shared scoring (§2.1, [A2]): `rubric_score(rubric, passes)` returns the weighted pass
fraction, or 0.0 if a critical criterion failed. It raises unless `passes` covers exactly
the rubric ids.

LLM output models (§2.2):
- `HolisticGrade(reasoning, score 1-5)`
- `CriterionVerdict(criterion_id, reasoning, passed)`
- `DecomposedGrade(criteria: list[CriterionVerdict])`: ids unique; has `verdicts()` and
  `reasonings()` (the dicts stored in §3.1) and `derived_score(rubric)`.
- `PairwiseVerdict(reasoning, winner)`

Judge output records (§3.1), one per line, with the contract's flat field names:
- Common fields: `run_id, judge_model, prompt_id, timestamp (timezone-aware), latency_ms,
  input_tokens, output_tokens, cost_usd, raw_response, parse_error`.
- `HolisticRecord(mode="holistic", response_id, score, reasoning)`
- `DecomposedRecord(mode="decomposed", response_id, criterion_verdicts,
  criterion_reasoning, score in [0, 1])`
- `PairwiseRecord(mode="pairwise", matchup_id, order, response_a_id, response_b_id,
  winner_position, winner_response_id, reasoning)`: `winner_response_id` must match
  the winning slot, or be `"tie"`.
- The result fields are all set when `parse_error` is null and all null when it is set.
  Response ids must belong to `prompt_id`.
- `JudgeRecord` is a union discriminated on `mode`, with a `JUDGE_RECORD_ADAPTER`.

Pricing ([A7]): `ModelPrice(input_usd_per_mtok, output_usd_per_mtok)` and
`PricingTable(models)` with `missing()`, `require()` (fail fast), and `cost_usd()`.

Naming: `make_response_id`, `response_belongs_to`, `sanitize_model_name` ([A8]).

## 4. dataio.py

`read_jsonl` / `read_judge_records` / `write_jsonl` (blank lines skipped; errors
reported as `path:line`); `load_prompts`, `load_responses`, `load_human_grades` (cross-file
checks; `final_human_score` recomputed, with a warning on mismatch [A2]); `load_pricing`;
`judge_output_path` ([A8]); `count_tokens` (tiktoken `o200k_base`).

## 5. Acceptance

`pip install -e ".[dev]"`, `pytest`, `ruff check .`, `mypy src` all pass on Python 3.11+.
