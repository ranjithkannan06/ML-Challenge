# A1000 overnight run (team cloudwarrior)

Everything needed to train and generate the new submission on the RTX A1000 laptop.

## 3 steps

1. **Double-click `SETUP.bat`.** This is a one-time step that needs internet and takes 10–20 minutes. It installs Python 3.13 if missing, an isolated environment (`.venv`), PyTorch for this GPU and the pinned packages. Then it tests the GPU. It must end with `SETUP OK`.
2. **Check that `input\6ab10eb3b23ba_student_resource.zip` is there.** It's already included and checksum-verified; don't unzip it.
3. **Plug in the charger, keep the lid open, double-click `RUN.bat`.** It runs for about 8–10 hours.
   - It keeps the laptop awake by itself.
   - If it stops for any reason, double-click `RUN.bat` again and it continues from the last finished phase.

Prefer a notebook? Open `A1000_run.ipynb` (after SETUP.bat) with the `.venv` kernel and run the cells. It does the same as `RUN.bat`, but `RUN.bat` is safer for an 8-hour job.

## Bring back

| File | Purpose |
|---|---|
| `results\send_to_claude.zip` | Small summary for Claude (scores, logs, timings) |
| `results\RESULTS.md` | Readable results table with the recommended upload |
| `results\output_V1\matching_results.tsv`, `results\output_V2\matching_results.tsv` | Leaderboard upload candidates |

## What it does

| Phase | Time (est.) | What |
|---|---|---|
| check | 5 min | GPU/RAM/disk check; extracts the zip; verifies every file's size and MD5 (a corrupted copy stops the run) |
| prepare | 30 min | Normalizes names/addresses; extracts legal form, name flags and raw names |
| retrieve_train | 80 min | GPU 5-view search for **all** 2.2M training entities (full density) |
| retrieve_test | 60 min | Same for the 1.73M test entities |
| features | 50 min | 92 pair features for 300k training + 40k validation entities; cross-encoder pairs for 150k more |
| train | 50 min | XGBoost variants V0 (old recipe) and V1 (new features) |
| ce | 170 min | Fine-tunes the multilingual cross-encoder, then Stage 3 (V2) |
| infer | 100 min | Scores every test candidate with V0/V1/V2 and writes the TSVs |
| verify | 15 min | Integrity checks and the official validator for each output |

## Variants

| Variant | Architecture |
|---|---|
| V0 | Reference: the LB-0.943 recipe, retrained on the same bigger data |
| V1 | New features: legal form, name frequency, token difference and name flags, plus sibling legal-form agreement. On the old data this took validation from 0.9644 to 0.9771 |
| V2 | V1 plus the cross-encoder (Multilingual-MiniLM-L12, MIT, 118M parameters) on uncertain pairs, as a Stage 3 |

`RESULTS.md` shows two scores per variant:
- **Validation:** the decision rule is chosen on it.
- **Untouched holdout:** 40k more entities that nothing is tuned on. It's the honest estimate.

It recommends the variant with the best holdout F0.5 that passed the validator.

The exclusivity features are trained with 19% of training entities left out (`context_drop: 0.19`). That makes the share of unclaimed records match the test set (40% vs 26% in train). A test-like experiment measured −32% wrong matches with it.

**Re-deciding without re-running:** test probabilities are saved in `work\artifacts\probs`. For example, `.venv\Scripts\python src\redecide.py --variant V2 --odds 1.3 --out results\output_V2_odds1.3` writes a more conservative submission in seconds.


## If something goes wrong

- **SETUP fails at the NVIDIA check:** install the latest RTX A1000 driver from nvidia.com, reboot, then run SETUP again.
- **"need >= 35 GiB free disk":** free space on this drive, or move the `A1000` folder to a bigger drive.
- **Out of memory (RAM):** in `config.json`, set `"fit_entities": 150000`. Then run `RUN.bat --from features`.
- **Cross-encoder phase fails:** the run continues without it and V0/V1 are still produced. The error is saved in `results\ERROR_ce.txt`.
- **A phase fails:** it's retried once automatically after 2 minutes.
- **Any other stop:** `results\ERROR.txt` has the reason. Send it to Claude.

Rules respected:
- Only the challenge data is used.
- The only pretrained model is the MIT MiniLM (118M parameters, well under 8B).
- Test inference cannot open ground-truth files; a guard aborts the run if anything tries.
- Nothing is uploaded anywhere.
