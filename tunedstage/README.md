# tunedstage: the system behind public leaderboard 0.974479 (rank 392, 2026-09-26 12:19)

| | Validation macro F0.5 | Public leaderboard |
|---|---|---|
| Previous Stage 2 | 0.9644 | 0.943 |
| **tunedstage V2 (this folder)** | **0.9818** | **0.974479** |

## Architecture

```
normalize names/addresses (+ legal form, name flags, raw name)                 src/prepare.py, ber/text.py, ber/extras.py
  -> 5-view GPU candidate search, ~38 candidates/entity                        src/retrieve.py, ber/search.py, ber/vectors.py
  -> 92 pair features = 47 base + 19 house-number + 26 new (v3)                ber/pairfeat.py, ber/strfeat.py, ber/numfeat.py, ber/genfeat.py
       v3: legal form conflicts, name frequency (for empty-address records),
           IDF-weighted differing words, name flags (id suffix, .com, #, script)
  -> Stage 1 XGBoost (2 out-of-fold models)                                    ber/modeling.py
  -> 19 sibling features (agreement with the entity's confident matches)      ber/sibling.py
  -> multilingual MiniLM cross-encoder on uncertain pairs (0.005<p1<0.995)     ber/crossenc.py
  -> Stage 3 XGBoost -> decision rule chosen on validation                     ber/decide.py
```

## How 0.974479 was produced (the "fast path")

1. `lab/make_extras.py`: legal form and name flags for all training records.
2. `lab/v3_cache.py`: v3 features for the stage2_001 split (100k training / 24.6k validation entities, 13.6% search density).
3. `lab/ce_exp.py`: fine-tuned the cross-encoder on 100k entities outside train and validation (1.14M pairs, 23.5 min on an RTX 3050). Saved to `models/ce_model`.
4. `lab/fast_models.py`: Stage 1, then V1 Stage 2 and V2 Stage 3 (with the cross-encoder). Saved to `models/V1` and `models/V2`.
5. `src/infer.py --variants V1,V2`: test inference with exclusivity features in 7 density-matched groups. Took 49 min, peak RAM 9.5 GiB.
6. `src/verify.py`: 0 integrity errors, official validator PASS.
7. Output: `output/matching_results.tsv` is the submitted file.

## Full pipeline (for the next, bigger runs)

`package/` holds the one-click files (`SETUP.bat`, `RUN.bat`, `config.json`); the code is `src/`. See `package/README.md` and `package/CHANGES.md`. `src/run_overnight.py` runs every phase at full scale:
- full-density exclusivity context with orphan matching (`context_drop 0.19`)
- 150k–300k training entities
- a fresh cross-encoder
- an untouched 40k holdout

## Experiments (details in `reports/final_report.md`)

**Kept:**
- v3 features: +0.0127
- cross-encoder: +0.0050
- full-density context: +0.0025
- orphan matching: +0.0011 under test-like conditions

**Rejected (no gain):** bigger XGBoost, LightGBM and blends, entity-context features, per-country rules, Stage-3 recursion, wider cross-encoder band, deeper search, exact-key expansion.

**Next:** second-hop candidate search from the found matches (upper bound +0.5–0.9 recall points).

## Folder

| Path | Contents |
|---|---|
| `src/` | pipeline code (the same as the `D:\ml\A1000_final` package) |
| `lab/` | experiment scripts behind every number above (some use absolute paths of this laptop) |
| `models/` | V1/V2 XGBoost models and bundles, fine-tuned cross-encoder, `fast_models.json` scores |
| `output/` | submitted `matching_results.tsv`, `candidate_pairs.tsv`, `verify.json` |
| `reports/` | audit, baseline, error analyses, experiment results, final report |
| `package/` | the one-click files for the A1000 laptop |

Rules:
- Only challenge data is used.
- The only pretrained model is Multilingual-MiniLM-L12-H384 (MIT, 118M parameters).
- Test inference has a label-leakage guard.
