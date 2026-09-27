"""Quick tuning on saved probabilities: blend V1/V2, re-pick the decision rule on VALIDATION only,
apply it to the saved TEST probabilities. No retraining, no test labels.

python src/blend_tune.py --results <results dir> --out <output dir>   (env BER_ARTIFACTS, BER_DATA)"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import DATA, V2  # noqa: E402
from ber.decide import exclusive, select_expected_f, select_threshold  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402
from ber.modeling import decide, entity_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R = Path(args.results)
    v1 = pd.read_parquet(R / "val_pred_V1.parquet")
    v2 = pd.read_parquet(R / "val_pred_V2.parquet")
    assert (v1.qid.values == v2.qid.values).all() and (v1.t.values == v2.t.values).all()
    val = v1[["qid", "t", "label", "country"]].copy()
    val["qkey"] = pd.factorize(val.qid)[0]
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    gt = gt[gt.source1_entity_id.isin(set(val.qid))].set_index("source1_entity_id").matched_entity_ids
    truth_n = gt.map(lambda s: len([x for x in s.split(",") if x])).reindex(val.qid.unique()).fillna(0).astype(int)

    best = None
    for w in (0.0, 0.2, 0.35, 0.5):
        p = (w * v1.p_V1.values + (1 - w) * v2.p_V2.values).astype(np.float32)
        for excl in (True, False):
            for rule, params in (("thr", np.round(np.arange(0.55, 0.91, 0.025), 3)), ("expF", (0.01, 0.02, 0.05, 0.1))):
                for prm in params:
                    f = entity_scores(val, decide(val, p, rule, float(prm), excl), truth_n).f.mean()
                    if best is None or f > best[0]:
                        best = (f, w, rule, float(prm), excl)
        print(f"w_V1={w}: best so far F0.5 {best[0]:.5f} (w={best[1]} {best[2]} {best[3]} excl={best[4]})", flush=True)
    base = entity_scores(val, decide(val, v2.p_V2.values, "thr", 0.75, True), truth_n).f.mean()
    f, w, rule, prm, excl = best
    print(f"VALIDATION: current V2 rule {base:.5f} -> tuned {f:.5f} (+{f - base:.5f}) with w_V1={w} {rule} {prm} excl={excl}")

    tid = TargetIds("test")
    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id"])
    matches = {}
    for f2 in sorted((V2 / "probs").glob("V2_*.parquet")):
        c = f2.stem.split("_", 1)[1]
        a = pd.read_parquet(V2 / "probs" / f"V1_{c}.parquet").rename(columns={"p": "p1"})
        b = pd.read_parquet(f2).rename(columns={"p": "p2"})
        d = a.merge(b, on=["qid", "t"], how="outer").fillna(0.0)
        d["p"] = (w * d.p1 + (1 - w) * d.p2).astype(np.float32)
        d = d[["qid", "t", "p"]]
        d["qkey"] = pd.factorize(d.qid)[0]
        if excl:
            d = exclusive(d)
        sel = select_threshold(d, prm) if rule == "thr" else select_expected_f(d, floor=prm)
        sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
        matches.update(sel.groupby("qid", sort=False).tid.agg(",".join).to_dict())
        print(f"test {c}: {len(sel):,} matches", flush=True)
    out = pd.DataFrame({"source1_entity_id": s1.entity_id.values})
    out["matched_entity_ids"] = [matches.get(q, "") for q in out.source1_entity_id.values]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(args.out) / "matching_results.tsv", sep="\t", index=False)
    print("written", Path(args.out) / "matching_results.tsv")


if __name__ == "__main__":
    main()
