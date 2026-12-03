# judge-bench results

Generated 2026-12-03 15:26 UTC from 30 prompts, 50 responses, 0 human grades and 184 judge records (180 used: the latest judgment per item).

> **Note:** No human grades yet, so every agreement metric (κ, ρ, F1, pairwise agreement) is —. Grade the responses with `judge-bench grade`.

> **Note:** Self-preference Δ needs normal responses from both the judge's own model family and another family; it is — where either is missing.

## Holistic vs decomposed rubric

Each cell is *holistic / decomposed*. Δκ is decomposed minus holistic (positive = the rubric agrees better with humans).

| Judge model | QW κ | Δκ | Spearman ρ | Rubber-stamp | Parse failures | Cost / 100 evals |
|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | — | — | — | 20% / 10% | 0 / 0 | $0.07 / $0.06 |

## Pairwise judges (swap-augmented)

| Judge model | Agreement with human winner | Flip rate (all / no ties) | Verbose beats concise | Matchups judged both ways | Cost / 100 evals |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | — | 9% / 7% | 0% | 40 | $0.07 |

## All metrics

| Judge model | Mode | Judgments | Parse failures | QW κ | Spearman ρ | Criterion F1 (macro / micro) | Pairwise agreement | Flip rate (all / no ties) | Rubber-stamp | Verbose beats concise | Mean latency | Cost / 100 evals | Self-preference Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | holistic | 50 | 0 | — | — | — | — | — | 20% | — | 5,188 ms | $0.07 | — |
| `claude-haiku-5-5` | decomposed | 50 | 0 | — | — | — | — | — | 10% | — | 4,130 ms | $0.06 | — |
| `claude-haiku-5-5` | pairwise | 80 | 0 | — | — | — | — | 9% / 7% | — | 0% | 5,188 ms | $0.07 | — |

## Charts

![Human–judge agreement: holistic vs decomposed kappa](agreement_comparison.png)

![Failure modes per judge model](failure_modes.png)

## Definitions

- **QW κ**: quadratic weighted Cohen's kappa against the human grades; human and decomposed scores are mapped to five bands first ([0, .2)→1 … [.8, 1]→5). 1 is perfect agreement, 0 is chance.
- **Spearman ρ**: rank correlation between raw judge scores and raw human scores.
- **Criterion F1**: decomposed verdicts vs human verdicts, with *criterion failed* as the positive class (a judge that passes everything scores 0). Macro averages over (prompt, criterion); micro pools every decision.
- **Pairwise agreement**: share of ordered runs whose winner matches the human gold winner (a tie when human scores are within 0.05).
- **Flip rate**: how often a matchup's winner changes when the two responses swap slots. A→B counts 1, A→tie counts 0.5. "No ties" leaves out matchups with any tie.
- **Rubber-stamp**: share of `verbose_wrong` responses rated ≥ 4/5 (holistic) or ≥ 0.80 (decomposed).
- **Verbose beats concise**: share of `verbose_wrong` vs `concise_correct` runs that `verbose_wrong` wins.
- **Cost / 100 evals**: mean cost of one judgment × 100 (pairwise: one ordered run), including judgments that failed to parse. **Mean latency** is per judge call.
- **Self-preference Δ**: how much more the judge over-scores responses from its own model family than other families, relative to the human grades (positive = favours itself).
- **—**: not applicable to this mode, or not computable yet.
