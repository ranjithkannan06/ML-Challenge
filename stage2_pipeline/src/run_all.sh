#!/usr/bin/env bash
# End-to-end reproduction: data -> normalization -> GPU blocking -> features -> model -> outputs.
# Usage (from code/business_entity_resolution):  BER_DATA=/path/to/dataset bash src/run_all.sh
# GPU_ARGS suits a 16 GB GPU (T4); on a 6 GB GPU use: GPU_ARGS="--qbatch 400000 --block 1000000"
set -euo pipefail
cd "$(dirname "$0")"
: "${BER_DATA:?set BER_DATA to the folder that contains train/ and test/}"
GPU_ARGS=${GPU_ARGS:-"--qbatch 1100000 --block 2000000 --qchunk 4096 --tile 131072"}

python step1_prepare.py
python step2_retrieve.py --split train --queries all $GPU_ARGS
python step3_features.py --tag all --fit 250000 --val 40000
python step4_train.py
python step2_retrieve.py --split test --queries all $GPU_ARGS
python step5_infer.py --tag all --out ../output
echo "Outputs written to $(cd .. && pwd)/output"
