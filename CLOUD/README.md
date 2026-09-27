# CLOUD: entity-resolution pipeline built to the 0.9938 gates

This folder is self-contained: code, config, a notebook and a small rehearsal dataset. It targets **one 24 GB GPU**
(AWS SageMaker `ml.g5.4xlarge` / EC2 `g5.4xlarge`: A10G, 16 vCPU, 64 GB RAM) with **≥ 200 GB disk**.

```
CLOUD/
├── CLOUD_pipeline.ipynb          ← run this (SageMaker / any Jupyter)
├── smoke_data/                   small dataset for a 10–15 min rehearsal
└── business_entity_resolution/   the code package (also goes into the final zip)
    ├── run_pipeline.py           one command, checkpointed, resumable
    ├── config.json               all settings
    ├── requirements.txt
    ├── Documentation.md          methodology (appended with the run's results)
    ├── model/multilingual_minilm MIT cross-encoder base weights (118M)
    └── src/                      phases (below) + ber/ engine
```

## Run on SageMaker

1. **Create a notebook instance** `ml.g5.4xlarge` with a **200 GB** volume, or a Studio JupyterLab space on the same instance type. Upload the `CLOUD` folder.
2. **Put the challenge zip in S3**, or upload it into Jupyter.
3. **Open `CLOUD_pipeline.ipynb`:**
   - Run cells 1–2.
   - Optionally run cell 3, the rehearsal.
   - Run cell 4, which starts the full run in the background. It takes ~8–10 h, and closing the browser doesn't stop it.
   - Use cell 5 for progress and cell 6 for results.
4. **Upload** the file named in `results/RESULTS.md` ("Recommended upload") to the leaderboard. `results/final_submission.zip` is the package in the challenge layout: `output/`, `code/business_entity_resolution/` and `Documentation.md`.

Internet access is needed once, to download `intfloat/multilingual-e5-base` and `microsoft/mdeberta-v3-base` (both MIT) from Hugging Face.

**Without a notebook:**
```
pip install -r business_entity_resolution/requirements.txt
python business_entity_resolution/run_pipeline.py --config my_config.json --work work --results results
```
Set `"dataset_zip"` (the challenge zip) or `"dataset_dir"` (a folder containing `train/` and `test/`) in the config.

## Architecture and phases

| Phase | Script | Layer |
|---|---|---|
| check | run_overnight.py | GPU/RAM/disk check; extracts the zip and verifies every file's MD5 |
| prepare | prepare.py | 0: multi-view normalization, legal form, name flags |
| retrieve_train / retrieve_test | retrieve.py | 1a: forward lexical 5-view GPU search |
| neural | neural.py | 1c: fine-tunes multilingual-e5 (InfoNCE, hard negatives) and embeds every record |
| candidates_train / candidates_test | candidates.py | 1b reverse, 1c neural both directions, 1d second hop, 1e name-only; builds the union; **gate G1** (recall) |
| features | features.py | 2: 135 features; **stage 0 + probability competition** (full graph, out-of-fold) |
| train | train.py | 2: Stage 1 (out-of-fold) → sibling → Stage 2 (variants V1 and reference V0), validation + untouched holdout |
| ce | ce_stage.py | 2d/2e: cross-encoders (MiniLM + mDeBERTa) on the uncertain and top-3 pairs → Stage 3 = **V2** |
| infer | infer.py | test inference for V0/V1/V2 (leakage guard) |
| verify | verify.py | integrity checks + official validator |
| report | run_overnight.py | RESULTS.md with **gates G1/G2**, recommended file, final_submission.zip |

## Gates (see `results/RESULTS.md`)

| Gate | Target | Why |
|---|---|---|
| G1: candidate recall on validation + holdout | ≥ 0.995 | Records never retrieved cost ~0.0094 F0.5 at 97% recall |
| G2: untouched holdout macro F0.5 | ≥ 0.9955 | The leaderboard has been 0.006–0.008 below the holdout |

If a gate fails, the report says so. Don't expect 0.9938 on the leaderboard in that case.

## Main settings (`config.json`)

| Key | Default | Meaning |
|---|---|---|
| `retrieval_args` | `--k n=15,a=15,c=25,k=15,d=15 --qbatch 1000000 --block 2000000` | forward search depth and batch sizes (24 GB GPU) |
| `rev_ks`, `hop_anchors`, `hop_k`, `key_cap` | `c=2,d=2,n=1,a=1`, 2, 6, 20 | reverse, second-hop and name-only channels (0 disables) |
| `use_neural`, `neural_model` | true, `intfloat/multilingual-e5-base` | neural channel (`-small` is ~2× faster) |
| `nn_k`, `nn_rev_k` | 20, 2 | neural top-k per direction |
| `fit_entities` | 300000 | training entities (automatically 150000 below 24 GB RAM) |
| `ce_models` | MiniLM + mDeBERTa-v3-base | cross-encoders (MIT / Apache-2.0 only) |
| `ce_top_k`, `ce_band` | 3, [0.005, 0.995] | which pairs the cross-encoders score |
| `context_drop` | 0.19 | makes training's share of unclaimed records match test |

**Faster or cheaper run:** set `"neural_model": "intfloat/multilingual-e5-small"`, remove the mDeBERTa entry from `ce_models`, and set `fit_entities` to 150000.

## Rules

- Only challenge data is used; there are no external lookups.
- Models: XGBoost (Apache-2.0), multilingual-e5-base (MIT, 278M), Multilingual-MiniLM-L12 (MIT, 118M), mDeBERTa-v3-base (MIT, 280M). All are well under 8B parameters.
