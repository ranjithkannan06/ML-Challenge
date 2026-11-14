# Run B — our earlier pipeline version (weight 0.4 in the final blend)

This is the version of our pipeline we built a day before the final one. It was trained end-to-end on the
same laptop (RTX 3050 Laptop 6 GB, i5-13420H, 16 GB RAM) and reached an untouched-holdout macro F0.5 of
0.98361 on its own. Its test probabilities make up 40% of the final blended submission.

How it differs from Run A (the main folder):
- candidates come from the forward 5-view TF-IDF search only (no reverse, neural, second-hop or name-only
  channels), which gives a validation candidate recall of 0.970 versus 0.9937 for Run A;
- a smaller feature set (retrieval, string, house-number, legal-form, name-frequency and word-difference
  features) without the stage-0 competition features;
- XGBoost stages 1-2 with sibling features, then the same Multilingual-MiniLM-L12 cross-encoder as stage 3.

## Run it

1. `pip install -r requirements.txt`, plus PyTorch 2.11 with CUDA (see the main README, Step 2).
2. Put the Multilingual-MiniLM-L12 weights in `model/multilingual_minilm/` (main README, Step 3).
3. The data: `config_laptop.json` already points at `../dataset`, the same `dataset/` folder Run A uses
   (main README, Step 1). Nothing to edit. Then, from this folder:

```bash
set A1000_CONFIG=config_laptop.json      # Linux/macOS: export A1000_CONFIG=config_laptop.json
set A1000_WORK=../work_B                 # Linux/macOS: export A1000_WORK=../work_B
set A1000_RESULTS=../results_B           # Linux/macOS: export A1000_RESULTS=../results_B
python src/run_overnight.py
```

It resumes after the last finished phase if interrupted. On our laptop it took about 8 hours. Its saved
test probabilities land in `work_B/artifacts/probs/` (next to Run A's `work_A/`), which is what
`make_blend_submission.py` reads.
