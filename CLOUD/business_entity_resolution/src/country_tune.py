"""Quick tuning: per-country decision rule on saved V1/V2 probabilities, chosen on VALIDATION only.
Countries without validation data (France) use the best global rule.

python src/country_tune.py --results <results dir> --out <output dir>   (env BER_ARTIFACTS, BER_DATA)"""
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

GRID = [(r, float(p), e) for e in (True, False)
        for r, ps in (("thr", np.round(np.arange(0.55, 0.91, 0.025), 3)), ("expF", (0.01, 0.02, 0.05, 0.1))) for p in ps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R = Path(args.results)
    v1, v2 = pd.read_parquet(R / "val_pred_V1.parquet"), pd.read_parquet(R / "val_pred_V2.parquet")
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    gt = gt.set_index("source1_entity_id").matched_entity_ids
    policy, gains = {}, {}
    for c in sorted(v1.country.unique()):
        m = (v1.country == c).values
        val = v1.loc[m, ["qid", "t", "label"]].reset_index(drop=True)
        val["qkey"] = pd.factorize(val.qid)[0]
        tn = gt.reindex(val.qid.unique()).fillna("").map(lambda s: len([x for x in s.split(",") if x])).astype(int)
        base = entity_scores(val, decide(val, v2.p_V2.values[m], "thr", 0.75, True), tn).f.mean()
        best = None
        for w in (0.0, 0.2, 0.35):
            p = (w * v1.p_V1.values[m] + (1 - w) * v2.p_V2.values[m]).astype(np.float32)
            for rule, prm, excl in GRID:
                f = entity_scores(val, decide(val, p, rule, prm, excl), tn).f.mean()
                if best is None or f > best[0]:
                    best = (f, w, rule, prm, excl)
        policy[c] = best[1:]
        gains[c] = (base, best[0], int(val.qid.nunique()))
        print(f"{c}: current {base:.5f} -> tuned {best[0]:.5f} (+{best[0] - base:.5f}) {best[1:]}", flush=True)
    n = sum(g[2] for g in gains.values())
    b = sum(g[0] * g[2] for g in gains.values()) / n
    t = sum(g[1] * g[2] for g in gains.values()) / n
    print(f"VALIDATION overall: {b:.5f} -> {t:.5f} (+{t - b:.5f})")
    default = (0.0, "thr", 0.75, True)   # France: the V2 rule chosen on all validation data

    tid = TargetIds("test")
    s1 = pd.read_parquet(V2 / "norm" / "test_source1.parquet", columns=["entity_id"])
    matches = {}
    for f2 in sorted((V2 / "probs").glob("V2_*.parquet")):
        c = f2.stem.split("_", 1)[1]
        w, rule, prm, excl = policy.get(c, default)
        a = pd.read_parquet(V2 / "probs" / f"V1_{c}.parquet").rename(columns={"p": "p1"})
        d = a.merge(pd.read_parquet(f2).rename(columns={"p": "p2"}), on=["qid", "t"], how="outer").fillna(0.0)
        d["p"] = (w * d.p1 + (1 - w) * d.p2).astype(np.float32)
        d = d[["qid", "t", "p"]]
        d["qkey"] = pd.factorize(d.qid)[0]
        if excl:
            d = exclusive(d)
        sel = select_threshold(d, prm) if rule == "thr" else select_expected_f(d, floor=prm)
        sel = sel.assign(tid=tid.ids(sel.t.values.astype(np.int64)))
        matches.update(sel.groupby("qid", sort=False).tid.agg(",".join).to_dict())
        print(f"test {c}: rule {(w, rule, prm, excl)} -> {len(sel):,} matches", flush=True)
    out = pd.DataFrame({"source1_entity_id": s1.entity_id.values})
    out["matched_entity_ids"] = [matches.get(q, "") for q in out.source1_entity_id.values]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(args.out) / "matching_results.tsv", sep="\t", index=False)
    print("written", Path(args.out) / "matching_results.tsv")


if __name__ == "__main__":
    main()
