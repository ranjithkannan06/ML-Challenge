"""One command for the whole pipeline (checkpointed; re-running resumes after the last finished phase).

python run_pipeline.py                                   # uses ./config_laptop.json, writes ./work and ./results
python run_pipeline.py --config my.json --work /data/work --results /data/results
python run_pipeline.py --from infer                      # redo from a phase
Phases: check, prepare, retrieve_train, retrieve_test, neural, candidates_train, candidates_test, features, train,
ce, infer, verify, report (+ final_submission.zip in the results folder).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config_laptop.json"))
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--from", dest="start", default="")
    a = ap.parse_args()
    env = dict(os.environ, RUN_CONFIG=str(Path(a.config).resolve()), RUN_WORK=str(Path(a.work).resolve()),
               RUN_RESULTS=str(Path(a.results).resolve()))
    cmd = [sys.executable, "-u", str(ROOT / "src" / "run_overnight.py")] + (["--from", a.start] if a.start else [])
    sys.exit(subprocess.call(cmd, env=env))
