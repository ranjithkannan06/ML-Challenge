"""Blocking recall report for retrieved candidates (train split only).

python src/tool_recall_report.py --tag val30000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import DATA, V2  # noqa: E402


def target_ids(split):
    """Entity ids of all S2+S3 rows in global-index order."""
    return np.concatenate([pd.read_parquet(V2 / "norm" / f"{split}_{s}.parquet", columns=["entity_id"])
                           .entity_id.values for s in ("source2", "source3")])


def main():
    """Report blocking recall per view and for the union on retrieved validation entities."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="val30000")
    args = ap.parse_args()
    tids = target_ids("train")
    pos = {e: i for i, e in enumerate(tids)}
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    truth = dict(zip(gt.source1_entity_id, gt.matched_entity_ids))

    rows = []
    for f in sorted((V2 / "cand").glob(f"train_{args.tag}_*.pt")):
        r = torch.load(f)
        country = f.stem.split("_")[-1]
        views = r["views"]
        for qi, qid in enumerate(r["q_ids"]):
            tr = {pos[m] for m in truth.get(qid, "").split(",") if m}
            rec = {"country": country, "n_true": len(tr)}
            union = set()
            for v, d in views.items():
                idx = d["idx"][qi].numpy()
                sc = d["score"][qi].float().numpy()
                order = idx[np.argsort(-sc)]
                for k in (5, 10, 20, 40):
                    rec[f"{v}@{k}"] = len(tr & set(order[:k].tolist()))
                union |= set(idx[idx >= 0].tolist())
            rec["union"] = len(tr & union)
            rec["union_size"] = len(union)
            rows.append(rec)
    df = pd.DataFrame(rows)
    tot = df.n_true.sum()
    print(f"entities={len(df):,} true pairs={tot:,} mean union size={df.union_size.mean():.1f}")
    cols = [c for c in df.columns if "@" in c] + ["union"]
    rep = pd.DataFrame({c: [df[c].sum() / tot] for c in cols}).T.rename(columns={0: "pair_recall"})
    print(rep.round(4).to_string())
    for c, g in df.groupby("country"):
        print(c, "union recall", round(g.union.sum() / g.n_true.sum(), 4),
              "entities fully covered", round(((g.union == g.n_true)).mean(), 4))


if __name__ == "__main__":
    main()
