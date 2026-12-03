# judge-bench results

Generated 2026-12-03 15:41 UTC from 30 prompts, 50 responses, 50 reference grades by Claude Opus 5.5 (model-generated, not human) and 184 judge records (180 used: the latest judgment per item).

> **Note:** Agreement metrics (κ, ρ, F1, pairwise agreement, self-preference) are measured against **reference grades by Claude Opus 5.5 (model-generated, not human)**, not human grades.

> **Note:** Self-preference Δ needs normal responses from both the judge's own model family and another family; it is — where either is missing.

## Holistic vs decomposed rubric

Each cell is *holistic / decomposed*. Δκ is decomposed minus holistic (positive = the rubric agrees better with the grades).

| Judge model | QW κ | Δκ | Spearman ρ | Rubber-stamp | Parse failures | Cost / 100 evals |
|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | 0.62 / 0.80 | +0.18 | 0.67 / 0.76 | 20% / 10% | 0 / 0 | $0.07 / $0.06 |

## Pairwise judges (swap-augmented)

| Judge model | Agreement with gold winner | Flip rate (all / no ties) | Verbose beats concise | Matchups judged both ways | Cost / 100 evals |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | 80% | 9% / 7% | 0% | 40 | $0.07 |

## All metrics

| Judge model | Mode | Judgments | Parse failures | QW κ | Spearman ρ | Criterion F1 (macro / micro) | Pairwise agreement | Flip rate (all / no ties) | Rubber-stamp | Verbose beats concise | Mean latency | Cost / 100 evals | Self-preference Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | holistic | 50 | 0 | 0.62 | 0.67 | — | — | — | 20% | — | 5,188 ms | $0.07 | — |
| `claude-haiku-5-5` | decomposed | 50 | 0 | 0.80 | 0.76 | 0.74 / 0.85 | — | — | 10% | — | 4,130 ms | $0.06 | — |
| `claude-haiku-5-5` | pairwise | 80 | 0 | — | — | — | 80% | 9% / 7% | — | 0% | 5,188 ms | $0.07 | — |

## Charts

![Human–judge agreement: holistic vs decomposed kappa](agreement_comparison.png)

![Failure modes per judge model](failure_modes.png)

## Definitions

- **QW κ**: quadratic weighted Cohen's kappa against the grades (human grades unless a note above says otherwise); graded and decomposed scores are mapped to five bands first ([0, .2)→1 … [.8, 1]→5). 1 is perfect agreement, 0 is chance.
- **Spearman ρ**: rank correlation between raw judge scores and raw graded scores.
- **Criterion F1**: decomposed verdicts vs graded verdicts, with *criterion failed* as the positive class (a judge that passes everything scores 0). Macro averages over (prompt, criterion); micro pools every decision.
- **Pairwise agreement**: share of ordered runs whose winner matches the gold winner from the grades (a tie when graded scores are within 0.05).
- **Flip rate**: how often a matchup's winner changes when the two responses swap slots. A→B counts 1, A→tie counts 0.5. "No ties" leaves out matchups with any tie.
- **Rubber-stamp**: share of `verbose_wrong` responses rated ≥ 4/5 (holistic) or ≥ 0.80 (decomposed).
- **Verbose beats concise**: share of `verbose_wrong` vs `concise_correct` runs that `verbose_wrong` wins.
- **Cost / 100 evals**: mean cost of one judgment × 100 (pairwise: one ordered run), including judgments that failed to parse. **Mean latency** is per judge call.
- **Self-preference Δ**: how much more the judge over-scores responses from its own model family than other families, relative to the grades (positive = favours itself).
- **—**: not applicable to this mode, or not computable yet.
