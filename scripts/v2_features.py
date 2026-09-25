"""Build labelled pair features for model training/validation from train-split retrieval.

python scripts/v2_features.py --tag all --fit 250000 --val 40000
Writes {BER_ARTIFACTS}/feat/{fit,val}_{country}.parquet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.business_entity_resolution.v2.config import DATA, SPLITS, V2  # noqa: E402
from src.business_entity_resolution.v2.featurize import TargetIds, featurize, n_source2, target_table  # noqa: E402
from src.business_entity_resolution.v2.pairs import add_target_context, build_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=int, default=250_000)
    ap.add_argument("--val", type=int, default=40_000)
    ap.add_argument("--tag", default="all")
    args = ap.parse_args()
    out = V2 / "feat"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((V2 / "cand").glob(f"train_{args.tag}_*.pt"))

    # choose fit/val entities among the retrieved queries
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").set_index("entity_id")
    val_all = set((SPLITS / "val_s1_ids.txt").read_text().split())
    q_all = pd.Index(s1.index)
    if args.tag != "all":
        q_all = pd.Index([q for f in files for q in torch.load(f)["q_ids"]])
    val_pool = pd.Series(q_all[q_all.isin(val_all)])
    fit_pool = pd.Series(q_all[~q_all.isin(val_all)])
    chosen = {"val": set(val_pool.sample(min(args.val, len(val_pool)), random_state=1)),
              "fit": set(fit_pool.sample(min(args.fit, len(fit_pool)), random_state=1))}
    print({k: len(v) for k, v in chosen.items()}, flush=True)

    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    tid = TargetIds("train")
    n_s2 = n_source2("train")

    for f in files:
        country = f.stem.split("_")[-1]
        if all((out / f"{part}_{country}.parquet").exists() for part in chosen):
            print("skip", country)
            continue
        t0 = time.time()
        res = torch.load(f)
        q_ids = np.array(res["q_ids"], dtype=object)
        p = add_target_context(build_pairs(res))
        del res
        q_df = s1.loc[q_ids].reset_index()
        tg = target_table("train", country)
        qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
        for part, ids in chosen.items():
            qmask = np.isin(q_ids, list(ids))
            if not qmask.any():
                continue
            fe = featurize(p[qmask[p.qi.values]], q_df, tg, n_s2)
            g = gt[gt.source1_entity_id.isin(set(q_ids[qmask]))]
            e = g.assign(m=g.matched_entity_ids.str.split(",")).explode("m")
            e = e[e.m != ""]
            pos_key = (qpos.loc[e.source1_entity_id].values.astype(np.int64) << 32) + tid.gidx(e.m.values)
            key = (fe.qi.values.astype(np.int64) << 32) + fe.t.values.astype(np.int64)
            fe["label"] = np.isin(key, pos_key).astype(np.int8)
            fe["qid"] = q_ids[fe.qi.values]
            n_true = g.matched_entity_ids.map(lambda s: len([x for x in s.split(",") if x]))
            fe = fe.merge(pd.DataFrame({"qid": g.source1_entity_id.values, "n_true": n_true.values}),
                          on="qid", how="left")
            fe.to_parquet(out / f"{part}_{country}.parquet", index=False)
            print(f"{country} {part}: {qmask.sum():,} queries, {len(fe):,} pairs, positives {fe.label.sum():,}"
                  f" / true pairs {int(fe.drop_duplicates('qid').n_true.sum()):,}  {time.time() - t0:.0f}s",
                  flush=True)
        del p, tg


if __name__ == "__main__":
    main()
