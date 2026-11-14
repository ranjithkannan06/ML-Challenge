"""Rebuild the final leaderboard file (public score 0.98288) from two pipeline runs.

Both runs were trained on our laptop with run_pipeline.py. Each run saves its test probabilities
per country in <work>/artifacts/probs/V2_<country>.parquet (columns qid, t, p). This script:

  1. averages the two runs' probabilities per (entity, record) pair: p = 0.6 * run_a + 0.4 * run_b
     (a pair that run_b never scored keeps run_a's probability),
  2. keeps each record only for its single most likely Source-1 entity (exclusivity),
  3. keeps pairs with blended probability >= 0.78,
  4. writes matching_results.tsv with one row per test Source-1 entity (empty if no match).

No labels are used; it only reads saved test probabilities.

Usage:
  python make_blend_submission.py --work-a <run A work dir> --work-b <run B work dir> --out matching_results.tsv
"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--work-a", required=True, help="work dir of run A (weight 0.6)")
ap.add_argument("--work-b", required=True, help="work dir of run B (weight 0.4)")
ap.add_argument("--weight-b", type=float, default=0.4)
ap.add_argument("--threshold", type=float, default=0.78)
ap.add_argument("--out", default="matching_results.tsv")
args = ap.parse_args()

os.environ["BER_ARTIFACTS"] = str(Path(args.work_a) / "artifacts")   # run A: normalized test data + target ids
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # Run A's library (ber/)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ber.config import V2  # noqa: E402
from ber.decide import exclusive, select_threshold  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

probs_b = Path(args.work_b) / "artifacts" / "probs"
tid = TargetIds("test")
s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id"])
matches = {}
for f in sorted((V2 / "probs").glob("V2_*.parquet")):
    country = f.stem.split("_", 1)[1]
    a = pd.read_parquet(f)
    b = pd.read_parquet(probs_b / f"V2_{country}.parquet").rename(columns={"p": "p_b"})
    d = a.merge(b, on=["qid", "t"], how="left")
    d["p_b"] = d.p_b.fillna(d.p)
    d["p"] = ((1 - args.weight_b) * d.p + args.weight_b * d.p_b).astype(np.float32)
    d = d[["qid", "t", "p"]]
    d["qkey"] = pd.factorize(d.qid)[0]
    sel = select_threshold(exclusive(d), args.threshold).copy()
    sel["tid"] = tid.ids(sel.t.values.astype(np.int64))
    matches.update(sel.groupby("qid", sort=False).tid.agg(",".join).to_dict())
    print(f"{country}: {len(sel):,} matches", flush=True)

out = pd.DataFrame({"source1_entity_id": s1.entity_id.values})
out["matched_entity_ids"] = [matches.get(q, "") for q in out.source1_entity_id.values]
out.to_csv(args.out, sep="\t", index=False)
print("written", args.out)
