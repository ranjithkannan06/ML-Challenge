# Business Entity Resolution — Team cloudwarrior

End-to-end pipeline for the Amazon ML Challenge 2026 entity-resolution task:
**normalization → 5-view GPU candidate retrieval (blocking) → pair features → GPU XGBoost → per-entity decision → submission TSVs.**
Only the provided training data is used: no external data, APIs, pretrained language models or geocoding.

## Stage 2 (current best)

Stage 2 extends the v2 pipeline below with 19 street-number features (`ber/numfeat.py`), a Stage-1 model
(mean of 2 out-of-fold XGBoost models) whose probabilities feed 17 sibling features (`ber/sibling.py`), and a
Stage-2 XGBoost on all 83 features. Exclusivity (competition) features are computed in random Source-1 groups
at test time so their density matches training (`ber/context.py`).

| | Macro F0.5 |
|---|---|
| Local validation (24,577 train entities) | 0.9644 (v2 recipe: 0.9498) |
| Public leaderboard (2026-09-26) | 0.943 (v2 submission: 0.709) |

```bash
export BER_DATA=/path/to/dataset BER_ARTIFACTS=/path/to/artifacts
export VALIDATOR=/path/to/student_resource/utils/validate_submission.py
bash src/run_stage2.sh                      # full rebuild: retrieval, features, training, test inference
```

To rebuild only the test outputs with the saved models (`../models/stage2`), after steps 1 and test retrieval:

```bash
python src/scripts/stage2_infer.py --tag all --models ../models/stage2 --out output_stage2
python src/scripts/verify_outputs.py --out output_stage2 --validator $VALIDATOR
```

| Stage-2 script | What it does |
|---|---|
| `src/scripts/stage2_experiment.py` | Ablation (champion / +number / +sibling / both) and decision-rule selection on validation |
| `src/scripts/stage2_train_production.py` | Re-trains the chosen variant, refuses to save unless validation F0.5 reproduces |
| `src/scripts/stage2_infer.py` | Test inference (label-leakage guard, schema checks, RAM/VRAM stats) |
| `src/scripts/verify_outputs.py` | Integrity checks + official validator (`--check-ids`) + integration report |

Tested on an RTX 3050 6 GB / 16 GB RAM: test retrieval ~49 min, Stage-2 inference ~21 min (peak RAM 9.4 GiB).

## Requirements

- Python 3.10+ and an NVIDIA GPU with CUDA (tested on a 6 GB RTX 3050 and a 16 GB T4)
- 12 GB+ RAM, about 10 GB free disk for intermediate files
- `pip install -r requirements.txt` (exact tested versions are pinned there)

## Reproduce end to end

```bash
cd code/business_entity_resolution
pip install -r requirements.txt
export BER_DATA=/path/to/student_resource/dataset     # folder containing train/ and test/
bash src/run_all.sh                                   # writes output/matching_results.tsv + output/candidate_pairs.tsv
python /path/to/student_resource/utils/validate_submission.py \
    --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv \
    --test-dir $BER_DATA/test
```

`run_all.sh` runs these steps (each can also be run alone; finished steps are skipped on re-run):

| Step | Command | What it does | Output (under `artifacts/`) |
|---|---|---|---|
| 1 | `python src/step1_prepare.py` | Normalizes names/addresses of all 6 source files; builds the phonetic name skeleton | `norm/*.parquet` |
| 2 | `python src/step2_retrieve.py --split train --queries all` | GPU top-k search for every train Source 1 entity over all train S2/S3 records of its country | `cand/train_all_*.pt` |
| 3 | `python src/step3_features.py --tag all --fit 250000 --val 40000` | ~50 pair features for 250k fit and 40k validation entities, with labels | `feat/*.parquet` |
| 4 | `python src/step4_train.py` | Trains XGBoost (GPU); picks the decision rule by validation macro F0.5 | `models/v2_xgb.json`, `policy.json` |
| 5 | `python src/step2_retrieve.py --split test --queries all` | Same retrieval for the test split | `cand/test_all_*.pt` |
| 6 | `python src/step5_infer.py --tag all --out output` | Scores all test candidates, applies the policy, writes both TSVs | `output/*.tsv` |

Optional: `python src/tool_recall_report.py --tag <tag>` prints blocking recall for a validation retrieval run
(for example after `python src/step2_retrieve.py --split train --queries val --sample 30000`).

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `BER_DATA` | `code/business_entity_resolution/dataset` | Folder with `train/` and `test/` TSVs |
| `BER_ARTIFACTS` | `code/business_entity_resolution/artifacts` | Intermediate files, model, policy |
| `BER_WORKERS` | CPU count − 1 | CPU worker processes for normalization and n-gram hashing |
| `GPU_ARGS` (run_all.sh) | 16 GB GPU settings | For a 6 GB GPU use `--qbatch 400000 --block 1000000` |

### Google Colab

`src/BER_v2_colab.ipynb` runs the same steps on Colab and checkpoints to Google Drive. Upload the code zip
and the dataset zip to `MyDrive/amazon_ml/`, choose a GPU runtime, and run all cells.

Runtimes on a T4 with 2 CPUs: step 1 ~15 min, step 2 ~40 min, steps 3–4 ~25 min, step 5 ~30 min, step 6 ~40 min.

## Code layout

```
src/
├── ber/
│   ├── config.py      # paths and worker count from environment variables
│   ├── text.py        # name/address normalization, phonetic skeleton
│   ├── hashing.py     # char n-gram hashing (CPU worker processes)
│   ├── vectors.py     # IDF weighting + fixed random projection to dense vectors (GPU)
│   ├── search.py      # streaming 5-view exact top-k cosine search (GPU)
│   ├── pairs.py       # candidate de-duplication, rank and exclusivity (competition) features
│   ├── strfeat.py     # string-similarity features (rapidfuzz), feature list
│   ├── featurize.py   # feature assembly, entity-id <-> index mapping
│   ├── decide.py      # decision rules and the official macro F0.5 metric
│   ├── numfeat.py     # Stage 2: 19 street-number features
│   ├── sibling.py     # Stage 2: 17 sibling features from Stage-1 probabilities
│   └── context.py     # Stage 2: density-matched exclusivity features for inference
├── scripts/                            # Stage-2 experiment, training, inference, verification
├── step1_prepare.py … step5_infer.py   # pipeline entry points (see table above)
├── tool_recall_report.py               # blocking-recall diagnostics
├── run_stage2.sh                       # one-command Stage-2 reproduction (current best)
├── run_all.sh                          # one-command v2 reproduction
├── BER_v2_colab.ipynb                  # Colab version of run_all.sh
└── splits/val_s1_ids.txt               # fixed validation entities (10% of train Source 1)
```

## Determinism

The random projection matrices use fixed seeds (11, 22, 33), and the fit/validation samples use `random_state=1`.
XGBoost on GPU can differ in the last decimal places between GPU models.
