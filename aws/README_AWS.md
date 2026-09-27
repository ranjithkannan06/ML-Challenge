# AWS version (same tested pipeline as CLOUD/Kaggle)

## Option A: SageMaker notebook
1. **Create the instance:** Notebook instance **`ml.g6e.4xlarge`** (L40S 48 GB, 16 vCPU, 128 GB RAM) for the 2.5 h run, or `ml.g5.4xlarge` (A10G) with MODE="a10g". Volume **200 GB**.
2. **Upload** this `aws` folder, and put the challenge zip in S3.
3. **Open `SAGEMAKER_pipeline.ipynb`:**
   - In cell 2, set `S3_ZIP` and `MODE` (`fast` is the default, about 2.5 h; `max`; `a10g`).
   - Run cells 1 → 2 → (3 is the rehearsal) → 4 (background run) → 5 (progress) → 6 (results).

## Option B: EC2 (cheapest; use spot with S3 sync)
1. **Launch** `g6e.4xlarge` (fast config), or `g5.4xlarge` (pass `business_entity_resolution/config.json` as the 3rd argument) with the Deep Learning AMI (Ubuntu, PyTorch) and a 200 GB gp3 disk, plus an IAM role with S3 access.
2. **Copy the folder over:** `scp -r aws ubuntu@HOST:~/`
3. **Start the run:** `bash aws/run_ec2.sh s3://BUCKET/6ab10eb3b23ba_student_resource.zip s3://BUCKET/run1/`
   - Results are synced to S3 when the run ends.
   - To resume after a stop, re-run the same command.

## Output (`results/`)
- `RESULTS.md`: validation and holdout scores, **gates G1/G2**, and the file to upload
- `output_V*/matching_results.tsv`: leaderboard upload
- `final_submission.zip`: output, code and documentation in the challenge layout

## Configs
| File | GPU | Time |
|---|---|---|
| `config.json` | 24 GB (A10G). The full architecture: e5-base, MiniLM + mDeBERTa, 300k entities | 8–10 h |
| `config_rtx6000_2h30.json` | 48–96 GB (L40S, RTX PRO 6000, A100/H100). The **tuned fast version, default** | ~2.5–3 h |
| `config_max.json` | 48–96 GB. Strongest: e5-base, MiniLM + mDeBERTa, 300k entities | ~6–9 h |

## About 99.38%
Nobody can guarantee a leaderboard score before the run. The report checks the two gates it needs:
- **G1:** candidate recall ≥ 0.995
- **G2:** untouched holdout ≥ 0.9955

The expected leaderboard is roughly the holdout minus 0.006–0.008.
