"""Benchmark metrics and reports (Phase 3).

TODO: implement the metrics in CONTRACT.md §3.2, scoped to the modes they apply to
[A6]:
- Quadratic weighted Cohen's kappa, with continuous scores mapped to 5 bands [A3].
- Spearman rho between raw judge scores and `final_human_score`.
- Per-criterion binary F1 (macro and micro) for the decomposed judge.
- Pairwise agreement with the gold winner (human scores within 0.05 = tie) [A4].
- Position-bias flip rate, with ties counted as 0.5 [A5]; reported with and without ties.
- Rubber-stamp rate and verbose-beats-concise rate.
- Mean latency, cost per 100 evals, and self-preference delta [A9].
Write reports/benchmark_summary.md, reports/agreement_comparison.png and
reports/failure_modes.png (§3.2-§3.4).
"""
