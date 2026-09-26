# A1000_final: method and changes

Use this folder instead of any earlier `A1000` copy. The steps are the same: `SETUP.bat`, then `RUN.bat`. See `README.md`.

## Method (every part kept because it measurably improved validation macro F0.5)

| Step | What | Measured effect |
|---|---|---|
| New features | Legal form (Pvt Ltd vs LLP vs Inc…), name frequency (key for empty-address records), IDF-weighted differing words, name flags, sibling legal-form agreement | 0.9644 → **0.9771** |
| Cross-encoder (V2) | Multilingual MiniLM-L12 (MIT, 118M), fine-tuned on entities not used for XGBoost; scores only the uncertain 3% of pairs; used as a Stage 3 | 0.9768 → **0.9818** |
| Full-density exclusivity | Every training entity is searched, so "is this record claimed by another entity" matches the test set | +0.0025 |
| Orphan matching (`context_drop: 0.19`) | Test has 40% unclaimed records vs 26% in train; 19% of training entities are left out of the exclusivity context to match | +0.0011 test-like, −32% wrong matches |
| Untouched holdout | 40k extra validation entities that nothing is tuned on; `RESULTS.md` recommends by holdout | honest estimate |

## Tried and rejected (no gain)

- Bigger XGBoost
- LightGBM and blends
- Entity-context features
- Per-country decision rules
- Stage-3 recursion
- Wider cross-encoder band
- Deeper search (98% recall at 3.7× candidates)
- Exact-key candidate expansion

## Changes since the first A1000 copy

- Orphan matching is on (`context_drop 0.19`).
- New untouched holdout column in `RESULTS.md`.
- Test probabilities are saved, so `src\redecide.py` makes a new submission (for example a more conservative one) in seconds.
- A failed phase is retried once automatically (the GPU dropped out once on the RTX 3050 laptop).
- The cross-encoder scores in batches of 256 (lower GPU load).
- 16 GB RAM machines automatically train on 150k entities; the A1000's 32 GB uses 300k.

## Expected result on the A1000 (32 GB, 300k entities)

| Variant | Validation / holdout (estimate) |
|---|---|
| V1 | ~0.980–0.982 |
| V2 | **~0.985–0.987** |

The leaderboard has been about 0.02 below validation because the test set is harder.

## Fix (11:00)
- Test inference releases the cross-encoder's GPU memory after every chunk and uses 50k-entity chunks.
  Before this fix, XGBoost ran out of GPU memory in India on a 6 GB GPU.
- A restarted inference resumes per country from the saved probabilities.
