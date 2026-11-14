# Business Entity Resolution — reproducing our final submission (team cloudwarrior)

Our final `matching_results.tsv` (public leaderboard **0.98288**) is a **blend of two pipeline runs**:

| | What it is | Code in this folder | Holdout F0.5 | Weight in blend |
|---|---|---|---|---|
| **Run A** | our final pipeline: five-channel candidate search, 135 features, XGBoost stages 0–2, MiniLM cross-encoder | `src/` + `config_laptop.json` | 0.98746 | 0.6 |
| **Run B** | our earlier pipeline: forward candidate search only, smaller feature set, XGBoost stages 1–2, MiniLM cross-encoder | `earlier_run/` | 0.98361 | 0.4 |

`make_blend_submission.py` averages the two runs' saved test probabilities and writes the final file.
The submitted `candidate_pairs.tsv` is Run A's candidate set.

Both runs were trained and run entirely **on our laptop** — no cloud compute:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, 6 GB |
| CPU / RAM | Intel Core i5-13420H (12 threads), 16 GB |
| OS / Python | Windows 11, Python 3.13.11 |
| PyTorch | 2.11.0 with CUDA 12.8 |

## Folder contents

```
business_entity_resolution/
├── README.md                  # this file
├── requirements.txt           # pinned versions (as installed on our laptop)
├── run_pipeline.py            # Run A: one command, all phases
├── config_laptop.json         # Run A: the exact configuration we used
├── make_blend_submission.py   # blends Run A + Run B into matching_results.tsv
├── model/multilingual_minilm/ # cross-encoder tokenizer + config (weights: Step 3)
├── dataset/                   # ← you add: the challenge data (Step 1)
├── utils/                     # ← you add: the challenge's validate_submission.py (Step 1)
├── src/                       # Run A source code
│   ├── run_overnight.py       #   runs the phases in order; resumes after the last finished phase
│   ├── prepare.py             #   normalization of names and addresses
│   ├── retrieve.py            #   forward five-view GPU search
│   ├── neural.py              #   fine-tunes and encodes the multilingual-e5-small retriever
│   ├── candidates.py          #   reverse, neural, second-hop and name-key channels + union
│   ├── features.py            #   135 pair features, stage 0, competition features
│   ├── train.py               #   XGBoost stages 1-2 + decision rule
│   ├── ce_stage.py            #   cross-encoder stage 3
│   ├── infer.py               #   test scoring -> matching_results.tsv, candidate_pairs.tsv, saved probabilities
│   ├── verify.py              #   official validator + integrity checks
│   └── ber/                   #   shared library
└── earlier_run/               # Run B: its own src/, config_laptop.json, requirements.txt, README.md
```

## Quick start

All commands run from this folder (`code/business_entity_resolution/`). Steps 1–3 are one-time setup.

```bash
# 1. put the challenge data here:  dataset/train, dataset/test, utils/validate_submission.py   (see Step 1)
# 2. environment
pip install -r requirements.txt
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# 3. cross-encoder weights (both runs)
hf download microsoft/Multilingual-MiniLM-L12-H384 pytorch_model.bin --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf --local-dir model/multilingual_minilm
hf download microsoft/Multilingual-MiniLM-L12-H384 pytorch_model.bin --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf --local-dir earlier_run/model/multilingual_minilm
# 4. Run A (~10 h on our laptop)
python run_pipeline.py --config config_laptop.json --work work_A --results results_A
# 5. Run B (~8 h on our laptop)
cd earlier_run
set A1000_CONFIG=config_laptop.json
set A1000_WORK=../work_B
set A1000_RESULTS=../results_B
python src/run_overnight.py
cd ..
# 6. blend, assemble output/, validate
python make_blend_submission.py --work-a work_A --work-b work_B --out ../../output/matching_results.tsv
copy results_A\output_V2\candidate_pairs.tsv ..\..\output\candidate_pairs.tsv
python utils/validate_submission.py --matching ../../output/matching_results.tsv --candidate ../../output/candidate_pairs.tsv --test-dir dataset/test --check-ids
```

On Linux/macOS use `export A1000_CONFIG=...` instead of `set`, and `cp results_A/output_V2/candidate_pairs.tsv ../../output/`.
The steps below explain each command.

## Step 1 — Where to put the dataset

Copy the challenge data into this folder, keeping the challenge's own folder names:

```
code/business_entity_resolution/
├── dataset/                          ← the challenge "dataset" folder
│   ├── train/
│   │   ├── train_source1.tsv
│   │   ├── train_source2.tsv
│   │   ├── train_source3.tsv
│   │   └── train_ground_truth.tsv
│   └── test/
│       ├── test_source1.tsv
│       ├── test_source2.tsv
│       └── test_source3.tsv
├── utils/
│   └── validate_submission.py        ← the challenge's official validator
├── src/ ...
└── earlier_run/ ...
```

Both configs already point here (`"dataset_dir": "dataset"` for Run A, `"../dataset"` for Run B; relative
paths are resolved against each run's own code folder), and the validator is found automatically at
`utils/validate_submission.py`. Nothing needs editing. If you keep the data somewhere else, put its absolute
path in `dataset_dir` of both `config_laptop.json` files instead.

The ground-truth file is read only when training. Test inference never opens it.

## Step 2 — Environment

```bash
pip install -r requirements.txt
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

PyTorch is installed separately so it matches your GPU driver. Any CUDA build of torch 2.11 works.

## Step 3 — Model weights

Both models are MIT-licensed and come from Hugging Face; we don't ship the weights.

- `intfloat/multilingual-e5-small` (Run A's neural retriever) downloads automatically on the first run
  (internet needed once).
- `microsoft/Multilingual-MiniLM-L12-H384` (the cross-encoder in both runs): download **only the weights file**
  into the two model folders. The tokenizer and config files we used are already there; downloading the
  whole repository would overwrite them.

```bash
hf download microsoft/Multilingual-MiniLM-L12-H384 pytorch_model.bin \
    --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf --local-dir model/multilingual_minilm
hf download microsoft/Multilingual-MiniLM-L12-H384 pytorch_model.bin \
    --revision 6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf --local-dir earlier_run/model/multilingual_minilm
```

(`hf` comes with `huggingface_hub`, installed in Step 2. We checked that these weights are identical to the
ones we trained with.)

## Step 4 — Run A

```bash
python run_pipeline.py --config config_laptop.json --work work_A --results results_A
```

- `work_A` needs about 45 GB of free disk.
- About 10 hours on our laptop. If it stops, run the same command again; it resumes after the last finished phase.
- Produces `results_A/output_V2/candidate_pairs.tsv` (**the submitted candidate file**),
  `results_A/RESULTS.md` (validation and holdout scores) and the saved test probabilities in
  `work_A/artifacts/probs/`.

## Step 5 — Run B

```bash
cd earlier_run
set A1000_CONFIG=config_laptop.json      # Linux/macOS: export A1000_CONFIG=config_laptop.json
set A1000_WORK=../work_B                 # Linux/macOS: export A1000_WORK=../work_B
set A1000_RESULTS=../results_B           # Linux/macOS: export A1000_RESULTS=../results_B
python src/run_overnight.py
cd ..
```

About 8 hours on our laptop; it also resumes after interruptions. Its saved test probabilities land in
`work_B/artifacts/probs/`.

## Step 6 — Blend, assemble `output/`, validate

```bash
python make_blend_submission.py --work-a work_A --work-b work_B --out ../../output/matching_results.tsv
copy results_A\output_V2\candidate_pairs.tsv ..\..\output\candidate_pairs.tsv      # Linux/macOS: cp
python utils/validate_submission.py --matching ../../output/matching_results.tsv \
    --candidate ../../output/candidate_pairs.tsv --test-dir dataset/test --check-ids
```

`make_blend_submission.py` computes `0.6 × Run A + 0.4 × Run B` for every (business, record) pair (a pair
Run B never scored keeps Run A's probability), keeps each record only for its most likely business, and keeps
matches with a blended probability of at least 0.78. No labels are used. On our machine this reproduces the
submitted `output/matching_results.tsv` byte for byte. The validator should end with
`PASS — no blocking issues found`.

## Good to know

- Only the challenge data is used. Test inference stops if any code path tries to read a ground-truth file.
- Decision rules are chosen on validation businesses only; the holdout businesses are scored once.
- Both runs use the same entity-level splits, so neither run ever trained on the validation or holdout businesses.
