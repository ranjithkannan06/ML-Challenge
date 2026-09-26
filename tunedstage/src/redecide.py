"""Re-run only the final decision on saved test probabilities (seconds; no retrieval, features or models).

python src/redecide.py --variant V2 --odds 1.5 --out results/output_V2_odds1.5
  --odds r    : prior-odds correction p' = p / (p + (1 - p) * r); r > 1 = more conservative (fewer matches)
  --rule/--param/--excl : override the validation-chosen decision rule (default: the variant's own rule)
Writes matching_results.tsv + candidate_pairs.tsv (hardlink) into --out, ready for src/verify.py.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import V2  # noqa: E402
from ber.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--odds", type=float, default=1.0)
    ap.add_argument("--rule", choices=["thr", "expF"])
    ap.add_argument("--param", type=float)
    ap.add_argument("--excl", choices=["0", "1"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = json.load(open(V2 / "models" / args.variant / "bundle.json"))
    pol = dict(meta["policy"])
    if args.rule:
        pol["rule"] = args.rule
    if args.param is not None:
        pol["param"] = args.param
    if args.excl is not None:
        pol["excl"] = args.excl == "1"
    files = sorted((V2 / "probs").glob(f"{args.variant}_*.parquet"))
    if not files:
        sys.exit(f"STOP: no saved probabilities for {args.variant} (run infer first)")
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if args.odds != 1.0:
        d["p"] = d.p / (d.p + (1 - d.p) * args.odds)
    d["qkey"] = pd.factorize(d.qid)[0]
    if pol["excl"]:
        d = exclusive(d)
    sel = select_threshold(d, pol["param"]) if pol["rule"] == "thr" else select_expected_f(d, floor=pol["param"])
    tid = TargetIds("test")
    sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
    m = sel.groupby("qid", sort=False).tid.agg(",".join)
    ids = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id"]).entity_id
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "matching_results.tsv", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("source1_entity_id\tmatched_entity_ids\n")
        fo.writelines(f"{q}\t{m.get(q, '')}\n" for q in ids)
    dst, src = out / "candidate_pairs.tsv", RESULTS / "candidates" / "candidate_pairs.tsv"
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy(src, dst)
    print(f"{args.variant} policy {pol} odds {args.odds}: {len(sel):,} matches, {m.size:,} entities with matches -> {out}")


if __name__ == "__main__":
    main()
