# Entity resolution: architecture search report (status 2026-09-26 09:30)

Status: the architecture is selected from measured experiments. Full-scale test results are pending the `D:\ml\A1000` run.

## Hardware and data

| | |
|---|---|
| Primary laptop | i5-13420H, RTX 3050 6 GB, 15.6 GB RAM |
| Second machine | i7, RTX A1000 6 GB, 32 GB RAM |
| Dataset | Clean copy of the challenge zip (all 7 files MD5-verified) |
| Train | 2.21M Source-1, 10.3M Source-2/3 (India, US) |
| Test | 1.73M Source-1, 9.97M Source-2/3 (India, US, France) |

## Baseline (reproduced exactly)

Stage 2 scores **validation 0.96444** and **public leaderboard 0.943**. Details are in `baseline_stage2.json`.

## Experiments (validation = the 24.6k-entity split used for the baseline)

| ID | Hypothesis | Result | Decision |
|---|---|---|---|
| v3-features | Decisive evidence is discarded by normalization (legal form, name flags, name frequency, one-word differences) | 0.96444 → **0.97713** | **KEEP** |
| E1 | Entity-context features of the score distribution | +0.0000 | reject |
| E2 | Per-country decision rules | +0.0002 | reject |
| E3 | Larger XGBoost | +0.0001 | reject |
| E4 | Stage-3 recursion (sibling features on stage-2 probabilities) | +0.0002 | reject |
| E5 | LightGBM / blend | −0.0003 / +0.0002 | reject |
| CE | Multilingual MiniLM cross-encoder on uncertain pairs (Stage 3, AUC 0.965) | 0.97682 → **0.98182** | **KEEP** |
| CE-band | Wider cross-encoder band (0.0005–0.9995, 2.5× pairs) | −0.0003 | reject |
| Density | Full-density exclusivity context (India, test-like validation) | +0.0025 (train-like) | **KEEP** |
| Orphan match | Leave 19% of Source-1 out of the context (test has 40% vs 26% unclaimed records) | +0.0011 test-like, −32% wrong matches | **KEEP** |
| Retrieval k | Retrieve more per view | 97.06% → 98.02% recall at 3.7× candidates | reject (cost) |
| Exact expansion | Expand candidates by exact address/name keys of top candidates | +0.26 recall points | reject |
| 2-hop | Search from top retrieved candidates | +0.56 points (+31% candidates) | deferred |
| 2-hop oracle | Search from true found matches (upper bound) | +0.5–0.9 points for +2–10 candidates/entity | next retrieval experiment |

## Error analysis

- **Candidate misses** (`missed_candidate_analysis.csv`): 33% empty address, 33% ranked just outside the top-k, 15% Indian script, 9% name corruption, 5% alias names. For 97.8% of these, the entity already has another true match retrieved, and 71% have a near-identical found sibling.
- **Model errors after v3** (`v3_errors.csv`):
  - Missed matches: 45% empty address, 23% changed house number, 16% alias at the same address.
  - Wrong matches: 38% one word differs, 27% house number differs.
- **After the cross-encoder:** about 65% of the remaining misses are candidate-search misses.
- **Validation → leaderboard gap:** test entities have 18% more look-alike candidates and 40% vs 26% unclaimed records. Probabilities are well calibrated on validation, so the gap is harder data, not a calibration bug. Orphan-matched training targets it.

## Selected architecture (A1000 / primary-laptop pipeline)

```
normalization (+ legal form, name flags, raw names)
  -> 5-view GPU retrieval (~38 candidates/entity), full-density exclusivity context with 19% orphan matching
  -> 92 pair features -> stage 1 XGBoost (2 out-of-fold models)
  -> 19 sibling features -> stage 2 XGBoost                         (V1)
  -> multilingual cross-encoder on 0.005 < p1 < 0.995 -> stage 3 XGBoost   (V2)
  -> expected-F0.5 / threshold rule chosen on validation, scored on an untouched 40k holdout
```

- **Compatibility:** 6 GB VRAM. 32 GB RAM trains on 300k entities; 16 GB automatically switches to 150k.
- **Robustness:** every phase is checkpointed, and a failed phase is retried once.

## 99% gates

| Gate | Status |
|---|---|
| Candidate recall ≥ 99.5% | **Not reached.** 97.1% now; the best measured channel reaches about 98% |
| Macro F0.5 ≥ 0.97 | **Reached** (validation 0.9771) |
| Macro F0.5 ≥ 0.98 | **Reached** (validation 0.9818, 100k scale) |
| Macro F0.5 ≥ 0.99 | Not yet. Full data and density are expected to add +0.003–0.006; the leaderboard will be lower |

## Limitations

- France has no labels; its accuracy is only observable on the leaderboard.
- The validation → leaderboard gap was 0.021 for the baseline.
- The candidate-recall ceiling limits the attainable F0.5 to about 0.99 even for a perfect matcher.
