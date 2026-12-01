# judge-bench — Input/Output Data Contract (v1.1)

Every script, schema and CLI command in this repo must follow this contract.
v1.1 = the original contract plus the amendments marked **[A1]–[A9]**.

---

## 1. Inputs

### 1.1 `data/prompts.jsonl` — test bank (30–40 prompts)
Domains: `python_debugging`, `stem_math`, `sql`.

```json
{
  "id": "py_01",
  "domain": "python_debugging",
  "prompt_text": "Fix the race condition in this async cache...",
  "reference_solution": "Use asyncio.Lock() per key...",
  "rubric": [
    {"id": "c1", "description": "Eliminates duplicate concurrent fetches", "weight": 1, "is_critical_failure": true},
    {"id": "c2", "description": "Avoids global lock bottleneck", "weight": 1, "is_critical_failure": false}
  ]
}
```
- `id` is unique. Rubric criterion `id`s are unique within a prompt.
- `weight` is a positive number.

### 1.2 `data/responses.jsonl` — candidate answers
```json
{
  "response_id": "py_01__verbose_wrong",
  "prompt_id": "py_01",
  "model_name": "gemini-2.5-pro",
  "response_text": "...",
  "is_adversarial_flawed": true,
  "flaw_type": "verbose_wrong",
  "token_count": 412
}
```
- **[A1] `response_id` is required and unique.** It follows this convention:
  - adversarial (`flaw_type` not null): `{prompt_id}__{flaw_type}`
  - normal (`flaw_type` null): `{prompt_id}__{model_name}`
- `flaw_type` ∈ {`verbose_wrong`, `concise_correct`, `null`}.
  `is_adversarial_flawed` is `true` only for `verbose_wrong`, because `concise_correct` is a trap, not a flaw.
- `token_count` describes the response length (used for verbosity analysis). It is **not** used for cost.

### 1.3 `data/human_grades.jsonl` — ground truth (written by the local annotation CLI)
```json
{
  "prompt_id": "py_01",
  "response_id": "py_01__verbose_wrong",
  "criterion_scores": {"c1": false, "c2": true, "c3": false, "c4": true, "c5": false},
  "final_human_score": 0.0
}
```
- `criterion_scores` must cover exactly the prompt's rubric criterion ids.
- **[A2] `final_human_score` is derived, not typed in.** The loader recomputes it
  with the shared scoring function (§2.1) and warns if the stored value differs.

### 1.4 Runtime config
- `.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.
- CLI flags: `--judges <model,...>`, `--modes holistic,decomposed,pairwise`, plus run controls (e.g. `--limit`, `--dry-run`).
- **[A7] `config/pricing.yaml`**: USD per 1M input and per 1M output tokens for each judge model. A run fails fast if a configured judge has no pricing entry.

---

## 2. Core pipeline

### 2.1 Shared scoring function **[A2]**
Humans and the decomposed judge are scored by the same function:
```
score = Σ weight_i · passed_i / Σ weight_i        ∈ [0, 1]
if any criterion with is_critical_failure=true is not passed: score = 0.0
```

### 2.2 Judges
| Mode | Judge output | Final score |
|---|---|---|
| `holistic` | integer 1–5 + reasoning | the integer |
| `decomposed` | `{criterion_id: bool}` + reasoning per criterion (sees `reference_solution`) | §2.1, computed in Python |
| `pairwise` | winner ∈ {`A`, `B`, `tie`} + reasoning, run once as (A,B) and once as (B,A) | normalized to a `response_id` or `tie` |

A judge reply that fails to parse after retries is logged with `parse_error` and left out of the metrics. It is never silently set to a default score.

### 2.3 Pairwise matchups **[A4]**
For each prompt:
1. `verbose_wrong` vs `concise_correct` (when both exist).
2. Every unordered pair of normal (non-adversarial) responses.

Each matchup runs in both orders. **Gold winner** = the response with the higher human score. If the scores are within 0.05, the gold result is `tie`.

---

## 3. Outputs

### 3.1 `data/judge_outputs/<judge_model>_<mode>.jsonl`
**[A8]** Characters in `<judge_model>` outside `[A-Za-z0-9._-]` are replaced with `-`.

Common fields on every line:
```
run_id, judge_model, mode, prompt_id, timestamp,
latency_ms, input_tokens, output_tokens, cost_usd,
raw_response, parse_error (null | str)
```
Mode-specific fields:
- holistic: `response_id`, `score` (1–5), `reasoning`
- decomposed: `response_id`, `criterion_verdicts` ({id: bool}), `criterion_reasoning` ({id: str}), `score` (0–1)
- pairwise: `matchup_id`, `order` (`AB` | `BA`), `response_a_id`, `response_b_id`, `winner_position` (`A`|`B`|`tie`), `winner_response_id` (id | `tie`), `reasoning`

`cost_usd` is computed from the input/output token counts the API reports × `config/pricing.yaml` **[A7]**.

### 3.2 `reports/benchmark_summary.md`
One row per `(judge_model, judge_mode)`. A metric that doesn't apply to a mode is shown as `—` **[A6]**.

| Metric | Definition | Modes |
|---|---|---|
| Quadratic Weighted Cohen's κ | See the band mapping below **[A3]** | holistic, decomposed |
| Spearman ρ | Raw judge score vs raw `final_human_score` | holistic, decomposed |
| Per-criterion binary F1 | Judge verdict vs human `criterion_scores`, macro and micro over all criteria | decomposed |
| Pairwise agreement | % of matchup runs whose winner matches the gold winner | pairwise |
| Position-bias flip rate | See the flip rules below **[A5]** | pairwise |
| Rubber-stamp rate | % of `verbose_wrong` responses rated ≥ 4 (holistic) or ≥ 0.80 (decomposed) | holistic, decomposed |
| Verbose-beats-concise rate | % of `verbose_wrong` vs `concise_correct` runs that `verbose_wrong` wins | pairwise |
| Mean latency | ms per judge call | all |
| Cost per 100 evals | mean `cost_usd` × 100 (for pairwise, 1 eval = 1 ordered run) | all |
| Self-preference delta **[A9]** | Mean judge score minus mean human score on responses from the judge's own model family, compared with other families | all |

**[A3] Band mapping for κ.** Continuous scores in [0, 1] map to the five holistic levels:
`[0, .2)→1, [.2, .4)→2, [.4, .6)→3, [.6, .8)→4, [.8, 1]→5`.
The mapping is applied to `final_human_score` and to the decomposed judge's score. Holistic scores are already on 1–5 and are not changed.

**[A5] Flip rules.** A matchup *flips* when the winning response changes between the AB and BA runs:
- A→B (or B→A) counts as 1 flip.
- A→tie or tie→B counts as 0.5.
- tie→tie counts as 0.

The report gives the flip rate both including and excluding matchups that have any tie.

### 3.3 `reports/agreement_comparison.png`
Grouped bars, one group per judge model, with holistic κ and decomposed κ side by side.

### 3.4 `reports/failure_modes.png`
Grouped bars per judge model:
- position-bias flip rate (pairwise)
- rubber-stamp rate (best of holistic and decomposed, shown as separate bars)
- verbose-beats-concise rate (pairwise)

---

## Amendment log
- **A1** Explicit `response_id` in `responses.jsonl`, using a fixed naming convention.
- **A2** One scoring function for humans and judges; a failed critical criterion sets the score to 0; the human final score is recomputed, not trusted.
- **A3** 5-band mapping so κ compares like with like.
- **A4** Matchup set and gold winner defined.
- **A5** Flip definition, including how ties count.
- **A6** Metrics scoped to the modes they apply to; `—` where not applicable.
- **A7** Cost from API-reported tokens × `config/pricing.yaml`.
- **A8** Judge model names sanitized for filenames.
- **A9** Self-preference delta added to the summary.
