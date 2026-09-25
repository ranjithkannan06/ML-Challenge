#!/usr/bin/env bash
# Stage-2 pipeline (current best: local validation macro F0.5 0.9644, public leaderboard 0.943).
# data -> normalization -> GPU blocking -> base + street-number features -> Stage 1 (2 OOF fold models)
# -> sibling features -> Stage 2 -> expected-F0.5 decision -> submission TSVs -> checks + official validator.
#
# Usage (from stage2_pipeline):
#   BER_DATA=/path/to/dataset BER_ARTIFACTS=/path/to/artifacts \
#   VALIDATOR=/path/to/student_resource/utils/validate_submission.py bash src/run_stage2.sh
# Finished retrieval/feature steps are skipped on re-run; experiments are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BER_DATA:?set BER_DATA to the folder that contains train/ and test/}"
GPU_ARGS=${GPU_ARGS:-""}          # defaults suit a 6 GB GPU; on a 16 GB GPU: "--qbatch 1100000 --block 2000000"
OUT=${OUT:-output_stage2}

python src/step1_prepare.py
python src/step2_retrieve.py --split train --queries all --sample 300000 $GPU_ARGS
python src/step3_features.py --tag all300000 --fit 100000 --val 40000
python src/scripts/stage2_experiment.py --exp-id stage2_001                    # ablation + decision rule
python src/scripts/stage2_train_production.py --source-exp stage2_001 --exp-id stage2_test   # saved models
python src/step2_retrieve.py --split test --queries all $GPU_ARGS
python src/scripts/stage2_infer.py --tag all --out "$OUT"
if [ -n "${VALIDATOR:-}" ]; then
    python src/scripts/verify_outputs.py --out "$OUT" --validator "$VALIDATOR"
fi
echo "Outputs written to $(pwd)/$OUT"
