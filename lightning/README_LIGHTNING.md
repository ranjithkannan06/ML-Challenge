# Lightning AI Studio: step by step

## 1. Pick a GPU machine
A **CPU 4x** or **TPU** machine will not work. The code runs on CUDA GPUs only: PyTorch CUDA, XGBoost CUDA and the cross-encoder.

In the Studio, click the machine name at the top right (it shows **CPU**) and choose a GPU:

| GPU | Expected time | Notes |
|---|---|---|
| L40S / A100 / H100 | ~2.5-3.5 h | full config (neural candidates + cross-encoder) |
| L4 / A10G (24 GB) | ~3.5-5 h | T4 settings + neural candidates |
| T4 (16 GB) | ~4-6 h | T4 settings, no neural candidates |

In the Studio settings, turn auto-sleep **off** or set it to the longest option.

## 2. Upload the code
Drag **`lightning_upload.zip`** into the Studio file browser (left panel). Do not unzip it; cell 1 does that.
Then open **`LIGHTNING_pipeline.ipynb`**, either from the zip after cell 1 unpacks it, or upload the notebook itself.
You do **not** upload the dataset. Cell 1 downloads it from the Google Drive link (1.1 GB, about 1-3 min).

## 3. Run the cells in order
1. **Cell 1:** GPU check, unpack, dataset download, packages (~5 min)
2. **Cell 2:** picks the config for your GPU and RAM, and prints the expected time
3. **Cell 3:** rehearsal on a small dataset (10-15 min). If it prints `rehearsal exit code 0`, continue.
4. **Cell 4:** starts the full run in the background. You may close the browser tab.
5. **Cell 5:** progress. Run it whenever you want. Set `FOLLOW = True` to watch it live.
6. **Cell 6:** after the run ends, it shows `RESULTS.md` and copies the leaderboard file to `UPLOAD_THIS/matching_results.tsv`.

If the run stops, for example after a Studio restart, run cells 1, 2 and 4 again. It resumes after the last finished phase.

## 4. What to download
- `UPLOAD_THIS/matching_results.tsv` is the leaderboard file. Upload it yourself; nothing is submitted automatically.
- `results/final_submission.zip` is the final package (output, code, documentation).
- `results/RESULTS.md` has the holdout F0.5 and the gates (G1 candidate recall ≥ 0.995, G2 holdout ≥ 0.9955).

Only upload the new file if `RESULTS.md` shows a holdout score above your current best.
