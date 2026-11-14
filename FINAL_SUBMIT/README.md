# Business Entity Resolution — how to reproduce our submission (team cloudwarrior)

Our submitted files were produced **entirely on our own laptop**, with no cloud compute:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, 6 GB (driver 592.82) |
| CPU / RAM | Intel Core i5-13420H (12 threads), 16 GB |
| OS / Python | Windows 11, Python 3.13.11 |
| PyTorch | 2.11.0 + CUDA 12.8 |

The final `matching_results.tsv` (public score 0.98288) is a blend of two pipeline runs, both trained on
that laptop. This folder contains everything needed to redo it: Run A's code (this folder), Run B's code
(`earlier_run/`), and the blending script.

## What's in this folder

```
business_entity_resolution/
├── README.md                  # this file
├── requirements.txt           # pinned package versions (the ones installed on our laptop)
├── run_pipeline.py            # Run A entry point: runs every phase in order
├── config_laptop.json         # Run A: the exact configuration we used on the laptop
├── config*.json               # other presets (bigger cloud GPUs, a fast 2-hour baseline)
├── make_blend_submission.py   # final step: blends Run A + Run B into matching_results.tsv
├── model/multilingual_minilm/ # cross-encoder tokenizer + config (weights: see "Model weights")
├── src/                       # Run A source code
│   ├── run_overnight.py       #   phase orchestrator (resumes after the last finished phase)
│   ├── prepare.py             #   multi-view normalization of names and addresses
│   ├── retrieve.py            #   forward 5-view TF-IDF search on the GPU
│   ├── neural.py              #   fine-tunes and encodes the multilingual-e5-small bi-encoder
│   ├── candidates.py          #   reverse, second-hop and name-only channels + the candidate union
│   ├── features.py            #   135 pair features, stage-0 model, competition features
│   ├── train.py               #   XGBoost stages 1-2 with sibling features
│   ├── ce_stage.py            #   cross-encoder stage 3
│   ├── infer.py               #   test inference -> matching_results.tsv + candidate_pairs.tsv
│   ├── verify.py              #   runs the official validator
│   └── ber/                   #   shared library (normalization, hashing, GPU search, features, decisions)
└── earlier_run/               # Run B: our earlier pipeline version (its own src/, config, README)
```

## 1. Set up the environment

```bash
pip install -r requirements.txt
```

Install PyTorch with the CUDA build that matches your GPU driver (we used `torch==2.11.0` with CUDA 12.8), e.g.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

## 2. Model weights

We don't ship the weights; both models are MIT-licensed and download from Hugging Face.

- **multilingual-e5-small** (retrieval) downloads automatically on the first run.
- **Multilingual-MiniLM-L12** (cross-encoder) must be placed in `model/multilingual_minilm/` (and, for Run B,
  in `earlier_run/model/multilingual_minilm/`). We used the unmodified model at a pinned revision:

```bash
huggingface-cli download microsoft/Multilingual-MiniLM-L12-H384 \
    --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf --local-dir model/multilingual_minilm
```

(`model/multilingual_minilm/model_metadata.json` records the exact source and revision.)

## 3. Run A — the main pipeline

Edit `config_laptop.json` so that `dataset_dir` points at the folder containing `train/` and `test/`, and
`validator` points at the official `validate_submission.py`. Then:

```bash
python run_pipeline.py --config config_laptop.json --work <runA_work> --results <runA_results>
```

- `<runA_work>` needs about 45 GB free (intermediate files).
- On our laptop it took about 10 hours. If it stops, run the same command again: it continues after the last
  finished phase.
- Outputs: `<runA_results>/output_V2/matching_results.tsv`, `<runA_results>/output_V2/candidate_pairs.tsv`,
  and `<runA_results>/RESULTS.md` (validation and untouched-holdout scores).

**The submitted `candidate_pairs.tsv` is exactly Run A's `output_V2/candidate_pairs.tsv`.**

## 4. Run B — the earlier pipeline

```bash
cd earlier_run
set A1000_CONFIG=config_laptop.json      # on Linux/macOS: export A1000_CONFIG=config_laptop.json
set A1000_WORK=<runB_work>
set A1000_RESULTS=<runB_results>
python src/run_overnight.py
```

Edit `earlier_run/config_laptop.json` the same way (`dataset_dir`). It took about 8 hours on the laptop.

## 5. Blend the two runs into the final file

```bash
python make_blend_submission.py --work-a <runA_work> --work-b <runB_work> --out matching_results.tsv
```

This averages the two runs' saved test probabilities (0.6 × Run A + 0.4 × Run B), keeps each record only for
its most likely Source-1 entity, and keeps matches with a blended probability of at least 0.78. It uses no
labels. We checked that it reproduces our submitted `matching_results.tsv` byte for byte.

## Good to know

- Only the challenge data is used. Test inference stops if any code path tries to read a ground-truth file.
- Decision rules are chosen on validation entities only; the holdout entities are scored once.
- For a quick, simpler baseline (retrieval + XGBoost only, about 2 hours on a cloud T4), use
  `config_kaggle_fast.json`. It scores lower than the submitted blend.
