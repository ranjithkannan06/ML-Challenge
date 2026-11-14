matching_results.tsv = blend of two independently trained V2 models (saved test probabilities, no labels):
  p = 0.6 * p(today's v5 V2, holdout 0.98746) + 0.4 * p(previous run V2, holdout 0.98361)
  (pairs the previous run never scored keep today's probability), exclusivity on, threshold 0.78
  (chosen so the match count equals the 0.98123 submission: 5.82M). Validation F0.5 at equal
  strictness: 0.98727 (single) -> ~0.9886 (blend). Official validator: PASS.
