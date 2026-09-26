# A1000 overnight run: results

Finished 2026-09-26 16:06

| Variant | What | Val macro F0.5 | Precision | Recall | India | US | Validator | Test matches |
|---|---|---|---|---|---|---|---|---|
| V0 | reference: LB-0.943 recipe on full-density data | 0.97429 | 0.9934 | 0.9475 | 0.9648 | 0.9807 | PASS | 5929987 |
| V1 | new features (legal form, name frequency, token difference, flags) + sibling | 0.98168 | 0.9962 | 0.9566 | 0.9750 | 0.9861 | PASS | 5879502 |
| V2 | V1 + multilingual cross-encoder (stage 3) | 0.98468 | 0.9979 | 0.9597 | 0.9790 | 0.9885 | PASS | 5715055 |

Previous best: local validation 0.96444, public leaderboard 0.943.

**Recommended upload: `results/output_V2/matching_results.tsv`** (highest validation F0.5 0.98468 among outputs that passed the validator).

## Phase timings (minutes)

- prepare: 3.3
- retrieve_train: 83.5
- retrieve_test: 48.4
- features: 176.6
- train: 14.3
- ce: 36.6
- infer: 262.1
- verify: 12.3
