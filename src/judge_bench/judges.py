"""Judge implementations (Phase 2).

TODO: implement, following CONTRACT.md §2.2-§2.3 and §3.1:
- Holistic judge: 1-5 score with reasoning -> `schemas.HolisticRecord`.
- Decomposed judge: one pass/fail verdict per rubric criterion, sees the reference
  solution; score computed in Python with `schemas.rubric_score` -> `DecomposedRecord`.
- Pairwise judge: A/B/tie, every matchup run as AB and BA; the winning slot is mapped
  back to a response_id -> `PairwiseRecord`.
- Matchup building (§2.3): verbose_wrong vs concise_correct, plus every unordered pair
  of normal responses.
- A reply that fails to parse after retries is recorded with `parse_error`, never
  given a default score.
"""
