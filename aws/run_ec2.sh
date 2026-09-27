#!/usr/bin/env bash
# AWS EC2 (Deep Learning AMI, Ubuntu, PyTorch) one-command run.
# usage: bash run_ec2.sh s3://BUCKET/path/6ab10eb3b23ba_student_resource.zip [s3://BUCKET/output/] [config.json]
set -euo pipefail
cd "$(dirname "$0")"
ZIP_S3=${1:?give the S3 path of the challenge zip}; OUT_S3=${2:-}; CFG=${3:-business_entity_resolution/config_rtx6000_2h30.json}   # fast (~2.5 h on 48-96 GB GPU); use config_max.json or config.json (A10G)
mkdir -p data work results
[ -f data/student_resource.zip ] || aws s3 cp "$ZIP_S3" data/student_resource.zip
pip install -q -r business_entity_resolution/requirements.txt
python - "$CFG" <<'PY'
import json, sys; c = json.load(open(sys.argv[1])); c["dataset_zip"] = "data/student_resource.zip"
json.dump(c, open("run_config.json", "w"), indent=2)
PY
sync_out() { [ -n "$OUT_S3" ] && aws s3 sync results "$OUT_S3" --exclude "candidates/*" || true; }
trap sync_out EXIT
nohup python -u business_entity_resolution/run_pipeline.py --config run_config.json --work work --results results \
  > results/console.log 2>&1 &
echo "started (pid $!). Follow: tail -f results/console.log   | re-run this script to resume after a stop"
wait $!
