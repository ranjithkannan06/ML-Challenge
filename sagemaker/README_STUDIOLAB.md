# Amazon SageMaker Studio Lab: procedure

## Before you start
- You need an **approved** Studio Lab account. Request one at https://studiolab.sagemaker.aws. Approval takes 1-5 business days.
- Studio Lab gives you a T4 GPU (16 GB), **4 h per GPU session**, and **15 GB of persistent storage**.
- The run needs about 4-6 h on a T4, so plan on **2 sessions**. It resumes after the last finished phase.
- This version uses a lean config so that it fits in 15 GB: no neural embeddings, and smaller training sets. It scores somewhat lower than the full Lightning/Kaggle config.

## Session 1
1. Sign in → **Compute type: GPU** → **Start runtime** → **Open project**.
2. In the file browser, click **Upload** (up-arrow icon) and upload `sagemaker_upload.zip`.
3. Open `sagemaker/STUDIOLAB_pipeline.ipynb`. It appears after cell 1 unpacks the zip. Alternatively, upload the notebook itself as well.
4. Run **cell 1**. If it says *"PyTorch installed → restart kernel"*, click Kernel → Restart Kernel and run cell 1 again.
5. Run **cell 2**, which sets the config, and **cell 3**, the rehearsal (10-15 min). Continue only if you see `rehearsal exit code 0`.
6. Run **cell 4**, which starts the full run in the background.
7. Keep the tab open. Run **cell 5** every 20-30 min to see progress and to keep the session active.

## Session 2 and later (after the 4 h limit)
1. Start the GPU runtime again → Open project → open the notebook.
2. Run **cells 1, 2 and 4**. Skip cell 3. The run continues from the last finished phase.

## When finished
- Run **cell 6**. It shows `RESULTS.md` (holdout F0.5, gates) and copies the leaderboard file to `UPLOAD_THIS/matching_results.tsv`.
- Download that file and `results/final_submission.zip` (right-click → Download).
- Upload to the leaderboard yourself, and only if the holdout score beats your current best. Nothing is submitted automatically.
