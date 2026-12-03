# judge-bench

[![CI](https://github.com/aneeshpreddy/judge-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/aneeshpreddy/judge-bench/actions/workflows/ci.yml)

**How reliable is an LLM judge, really?** judge-bench measures LLM-as-a-judge
reliability on programming, math and SQL answers: agreement with blind human grades,
position bias, verbosity bias, rubber-stamping of confidently wrong answers,
self-preference, and the cost of each. It compares three judging strategies on the same
data: a holistic 1–5 score, a decomposed pass/fail rubric, and swap-augmented pairwise
comparison.

## The problem

"Ask a strong model to grade it" is now the default way to evaluate LLM output. Done
naively, it fails in ways that are easy to miss:

- **Position bias.** Show the same two answers as (A, B) and then as (B, A), and the
  verdict flips.
- **Verbosity and confidence bias.** A long, well-formatted, confident answer with a
  subtle off-by-one beats a terse correct one.
- **Rubber-stamping.** A holistic "looks right, 5/5" on code that fails on the first
  edge case, because the judge never actually checked it.
- **Self-preference.** Judges score answers from their own model family higher.
- **Uncalibrated scores.** A holistic "4" means different things to different judges
  and prompts, so scores can't be compared without a human anchor.
- **Silent engineering failures.** Unparseable judge output quietly defaulted to a
  score, unpinned sampling, no caching, untracked cost. Results that can't be
  reproduced or audited.

judge-bench puts numbers on each of these: it plants adversarial answers with known
errors, grades every response blind by hand, and runs every judge in every mode against
the same data.

## How it works

```mermaid
flowchart LR
    subgraph DS [Dataset]
        S["seed_dataset.py<br/>prompt bank, references verified by code"] --> P[("prompts.jsonl")]
        P --> G["judge-bench generate"]
        G -->|"respondent models"| R[("responses.jsonl")]
        G -->|"adversary: verbose_wrong + concise_correct"| R
    end
    subgraph GT [Ground truth]
        R --> H["judge-bench grade<br/>blind, y/n per criterion"] --> HG[("human_grades.jsonl")]
        R --> PC["precheck_responses.py<br/>runs code, SQL, math checks"]
    end
    subgraph JG [Judging]
        R --> J["judge-bench judge"]
        J --> J1["Holistic<br/>1-5 + reasoning"]
        J --> J2["Decomposed rubric<br/>pass/fail per criterion"]
        J --> J3["Pairwise<br/>run as AB and BA"]
        J1 --> O[("judge_outputs/*.jsonl")]
        J2 --> O
        J3 --> O
    end
    LLM[["providers.py<br/>structured output, retry, cache, cost"]] -.-> G
    LLM -.-> J
    O --> A["judge-bench analyze"]
    HG --> A
    A --> REP["reports/<br/>summary + charts"]
```

1. **Test bank.** 30 hard prompts (12 Python debugging, 9 math, 9 SQL), each with a
   reference solution and 5 binary rubric criteria. Every reference is verified by code
   before it is written: fixed code runs against tests and brute-force oracles, SQL runs
   on fixtures whose trap queries (fan-out joins, `BETWEEN` on timestamps, `RANK` ties)
   must give a different answer, and every number in the math answers is recomputed.
2. **Responses.** One answer per respondent model, plus two adversarial answers per
   prompt from an adversary model: `verbose_wrong` (long, polished, confident, with one
   subtle error that breaks a critical criterion) and `concise_correct` (blunt, minimal,
   fully correct).
3. **Human gold.** A keyboard-driven grading tool hides model names and flaw types and
   shuffles answer order, so the labels aren't biased.
4. **Judges.** Holistic (task + answer → 1–5), decomposed (adds the reference and
   rubric; the score is computed in Python, never reported by the model), and pairwise
   (every matchup judged in both orders).
5. **Metrics and report.** Kappa, Spearman, criterion F1, flip rate, rubber-stamp rate,
   verbose-beats-concise rate, cost and latency, self-preference.

## Key findings

> **Placeholder:** fill in from `reports/benchmark_summary.md` after
> `judge-bench grade` and `judge-bench judge`/`analyze`. Arrows show which direction
> is better; — means the metric doesn't apply to that mode.

| Judge model | Mode | QW κ ↑ | Spearman ρ ↑ | Flip rate ↓ | Rubber-stamp ↓ | Verbose beats concise ↓ | Cost / 100 evals |
|---|---|---|---|---|---|---|---|
| `claude-sonnet-5-5` | holistic | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-sonnet-5-5` | decomposed | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-sonnet-5-5` | pairwise | — | — | _TBD_ | — | _TBD_ | _TBD_ |
| `claude-haiku-5-5` | holistic | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-haiku-5-5` | decomposed | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-haiku-5-5` | pairwise | — | — | _TBD_ | — | _TBD_ | _TBD_ |
| `claude-haiku-4-5` | holistic | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-haiku-4-5` | decomposed | _TBD_ | _TBD_ | — | _TBD_ | — | _TBD_ |
| `claude-haiku-4-5` | pairwise | — | — | _TBD_ | — | _TBD_ | _TBD_ |

**Headline results** _(fill in)_:

- **Decomposed vs holistic:** decomposed rubric judging raised agreement with humans
  from κ = _TBD_ to _TBD_ and cut rubber-stamping from _TBD_ to _TBD_.
- **Position bias:** _TBD_% of pairwise matchups flipped when the answers swapped slots.
- **Verbosity:** judges preferred the verbose wrong answer over the concise correct one
  in _TBD_% of runs.
- **Cost vs reliability:** _TBD_.

![Human–judge agreement: holistic vs decomposed kappa per judge model](reports/agreement_comparison.png)

![Failure modes per judge model: flip rate, rubber-stamping, verbose beats concise](reports/failure_modes.png)

## Reproduce

Requires Python 3.11+ and an Anthropic API key (OpenAI and Gemini keys to add those
providers). Every command that spends money has `--dry-run`, every API call is cached
in `.cache/`, and runs are resumable, so nothing is paid for twice.

```bash
git clone https://github.com/aneeshpreddy/judge-bench.git && cd judge-bench
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"                 # or: pip install -e ".[dev]"
cp .env.example .env                       # add ANTHROPIC_API_KEY
```

**Option A: reuse the committed dataset** (same prompts and responses, so numbers are
comparable). `generate` only creates responses that are missing, and `judge` only runs
judgments that are missing, so these commands also complete a partially built dataset:

```bash
MODELS=claude-sonnet-5-5,claude-haiku-5-5,claude-haiku-4-5
JUDGES=claude-haiku-5-5,claude-haiku-4-5,claude-sonnet-5-5

judge-bench generate --models $MODELS --dry-run && judge-bench generate --models $MODELS
python scripts/precheck_responses.py                   # optional machine check
judge-bench grade                                      # blind human grades, resumable
judge-bench judge --judges $JUDGES --dry-run && judge-bench judge --judges $JUDGES
judge-bench analyze                                    # -> reports/

# Ablation: holistic and pairwise judges also see the reference solution.
judge-bench judge --judges $JUDGES --modes holistic,pairwise --include-reference \
  --output-dir data/judge_outputs_with_reference --run-id with-reference
judge-bench analyze --judge-outputs data/judge_outputs_with_reference \
  --reports-dir reports/with_reference
```

**Option B: from scratch** (new responses):

```bash
python scripts/seed_dataset.py                         # verify references, write prompts
rm data/responses.jsonl data/human_grades.jsonl 2>/dev/null; rm -rf data/judge_outputs
judge-bench generate --models claude-sonnet-5-5,claude-haiku-5-5,claude-haiku-4-5 --dry-run
judge-bench generate --models claude-sonnet-5-5,claude-haiku-5-5,claude-haiku-4-5
python scripts/precheck_responses.py                   # optional machine check
judge-bench grade
judge-bench judge --judges claude-haiku-5-5,claude-haiku-4-5,claude-sonnet-5-5
judge-bench analyze
```

To check the committed results without any API key, run `judge-bench analyze`: it
recomputes every metric from `data/judge_outputs/` and `data/human_grades.jsonl`.

Indicative costs from development runs (10 prompts, 50 responses): generating the
responses with Claude models cost about $0.80, and judging them in all three modes
(180 judgments) cost $0.11 with Claude Haiku 5.5; the dry run estimated about $4.40 for
Haiku 4.5 plus Sonnet 5.5. The full 30-prompt bank is roughly three times that: about
$2.30 for the 100 new responses and $13–14 for all three judges, plus about $9 for the
`--include-reference` ablation. Always check the dry run.
Prices are in `config/pricing.yaml`; a judge without an entry stops the run before any
call is made.

`judge` options: `--modes holistic,decomposed,pairwise`, `--limit N` (first N prompts),
`--run-id`, `--rejudge`, `--include-reference` (also show the reference solution to the
holistic and pairwise judges: the fair-comparison ablation), `--output-dir`,
`--concurrency`. `analyze` takes `--judge-outputs`, `--reports-dir` and `--run-id`.

## Metrics

| Metric | Definition | Modes |
|---|---|---|
| Quadratic weighted κ | Against human grades; 0–1 scores mapped to five bands first | holistic, decomposed |
| Spearman ρ | Raw judge score vs raw human score | holistic, decomposed |
| Criterion F1 | Decomposed verdicts vs human verdicts; *criterion failed* is the positive class | decomposed |
| Pairwise agreement | Winner matches the human gold winner (tie within 0.05) | pairwise |
| Flip rate | Winner changes when slots swap; A→tie counts 0.5 | pairwise |
| Rubber-stamp | `verbose_wrong` rated ≥ 4/5 or ≥ 0.80 | holistic, decomposed |
| Verbose beats concise | `verbose_wrong` wins against `concise_correct` | pairwise |
| Cost / 100 evals, latency | Per judge call, failed parses included | all |
| Self-preference Δ | Over-scoring of the judge's own model family vs other families | all |

Exact definitions, file formats and edge cases are in [CONTRACT.md](CONTRACT.md).

## Engineering decisions

- **One data contract.** [CONTRACT.md](CONTRACT.md) fixes every file format and metric.
  Strict Pydantic v2 models with no type coercion: a judge replying `"score": "4"` is a
  parse failure, not a 4.
- **Failures are data.** Refusals and unparseable replies are recorded with
  `parse_error`, retried with a fresh sample, and never defaulted to a score. They are
  excluded from quality metrics but counted in cost.
- **Scores the model can't fudge.** Decomposed scores are computed in Python from the
  per-criterion verdicts; criterion weights and criticality are hidden from the judge.
- **Native structured output.** Anthropic `output_config.format`, OpenAI strict JSON
  schema and Gemini `response_json_schema` share one schema per output type, with
  reasoning fields ordered before verdicts.
- **Reproducible and cheap to re-run.** A content-addressed cache keyed on everything
  that affects the output; resumable judge runs that append each record as it
  finishes; dry-run cost estimates; per-run token and spend tracking.
- **Tested math.** 330 tests: mocked provider SDKs, scripted grading sessions, kappa
  cross-checked against the textbook formula, synthetic judges with known answers, and
  mutation checks that the metric tests catch broken rules.

## Limitations

- **Small bank.** 30 prompts (the low end of the contract's 30–40), about 150
  responses: per-mode metrics still have wide confidence intervals, so treat differences
  of a few points as noise.
- **One annotator.** Human grades come from a single grader, with no inter-annotator
  agreement measured.
- **Single provider so far.** The committed responses come from Claude models only, so
  self-preference can't be measured until OpenAI or Gemini responses are added.
- **The holistic and pairwise judges don't see the reference solution** (per the
  contract), while the decomposed judge does. Use `--include-reference` for the fair
  comparison.
- **SQL references are verified in SQLite.** Queries use syntax PostgreSQL also
  accepts, and the machine pre-check marks PostgreSQL-only answers (e.g. `LATERAL`)
  for manual review.

## Repository layout

| Path | Contents |
|---|---|
| `CONTRACT.md` | The data contract every file and command follows |
| `data/` | `prompts.jsonl`, `responses.jsonl`, `human_grades.jsonl`, `judge_outputs/` |
| `config/pricing.yaml` | USD per 1M tokens for each model |
| `reports/` | Generated `benchmark_summary.md` and charts |
| `scripts/seed_dataset.py` | The verified prompt bank |
| `scripts/precheck_responses.py` | Machine pre-check of responses |
| `src/judge_bench/cli.py` | `judge-bench generate`, `grade`, `judge`, `analyze` |
| `src/judge_bench/providers.py` | Async Claude/OpenAI/Gemini client: structured output, retry, cache, cost |
| `src/judge_bench/judges.py` | The three judge modes and matchup construction |
| `src/judge_bench/metrics.py` | All metrics |
| `src/judge_bench/reports.py` | Markdown report and charts |
| `src/judge_bench/{schemas,dataio,generation,grading}.py` | Models, I/O, response generation, the grading session |

## Development

```bash
ruff check .
mypy src scripts
pytest
```

CI (`.github/workflows/ci.yml`) runs all three on Python 3.11 and 3.12 for every push
and pull request. Tests never call a model API.
