"""Density experiment (India): exclusivity context at FULL density (A1000 design) vs orphan-matched density
(19% of Source-1 left out, as at test where ~40% of records are unclaimed) vs the 13.6% sample (current).

Same fit/val entities as the cached stage2_001 split (India part). Model = v3 (stage 1 OOF -> sibling -> stage 2).
Every model is scored on a train-like val (full context) and a test-like val (19% of other entities left out).
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import DATA, V2  # noqa: E402
from ber.featurize import TargetIds, n_source2  # noqa: E402
from ber.genfeat import RecordContext  # noqa: E402
from ber.modeling import evaluate, oof_stage, predict, train  # noqa: E402
from ber.pairfeat import STAGE1_V1, pair_features  # noqa: E402
from ber.pairs import add_target_context, build_pairs  # noqa: E402
from ber.sibling import SIB3_FEATURES, sibling_features  # noqa: E402
from features import labels_for  # noqa: E402

SCR = r"C:\Users\Ranjith\AppData\Local\Temp\claude\d--ml\e4ebe718-7ad4-4133-9b4f-7eed775b8177\scratchpad"
CACHE = r"D:\ml\ber_work\lab\cache"
OUT = r"D:\ml\ber_work\lab\cache_density"
C = "India"
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731

ids = {part: set(pd.read_parquet(f"{CACHE}/{part}.parquet", columns=["qid", "country"]).query("country == @C").qid)
       for part in ("fit", "val")}
s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").merge(pd.read_parquet(f"{SCR}/extras_train_source1.parquet"),
                                                                  on="entity_id")
ext = pd.concat([pd.read_parquet(f"{SCR}/extras_train_source{k}.parquet") for k in (2, 3)], ignore_index=True)
s1c = s1[s1.country == C].reset_index(drop=True)
tg = pd.read_parquet(V2 / "norm" / f"train_targets_{C}.parquet")
tg["lf"], tg["nflag"] = ext.lf.values[tg.gidx.values], ext.nflag.values[tg.gidx.values]
res = torch.load(V2 / "cand" / f"train_all_{C}.pt")
q_ids = np.array(res["q_ids"], dtype=object)
p0 = build_pairs(res)
del res
q_df = s1.set_index("entity_id").loc[q_ids].reset_index()
ctx = RecordContext(q_df, tg, s1c)
gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
tid, n_s2 = TargetIds("train"), n_source2("train")
qpos = pd.Series(np.arange(len(q_ids)), index=q_ids)
free = q_ids[~np.isin(q_ids, list(ids["fit"] | ids["val"]))]
drop = set(pd.Series(free).sample(int(round(0.19 * len(q_ids))), random_state=3))
log(f"{C}: {len(q_ids):,} queries, {len(p0):,} pairs; fit {len(ids['fit']):,} val {len(ids['val']):,}; drop {len(drop):,}")

tabs = {}
for dname, dset in (("full", set()), ("drop19", drop)):
    p = p0[~np.isin(q_ids, list(dset))[p0.qi.values]].reset_index(drop=True) if dset else p0.copy()
    p = add_target_context(p)
    for part in ("fit", "val"):
        qmask = np.isin(q_ids, list(ids[part]))
        sub = p[qmask[p.qi.values]]
        qsel = np.flatnonzero(qmask)
        chunks = []
        for c0 in range(0, len(qsel), 20000):
            m = np.zeros(len(q_ids), bool)
            m[qsel[c0:c0 + 20000]] = True
            fe = pair_features(sub[m[sub.qi.values]], q_df, tg, n_s2, ctx)
            fe["label"], _ = labels_for(q_ids, m, qpos, gt, tid, fe.qi.values, fe.t.values)
            chunks.append(fe)
        fe = pd.concat(chunks, ignore_index=True)
        _, n_true = labels_for(q_ids, qmask, qpos, gt, tid, fe.qi.values[:0], fe.t.values[:0])
        fe["qid"] = q_ids[fe.qi.values]
        fe["n_true"] = fe.qid.map(n_true).fillna(0).astype(int).values
        fe["country"] = C
        fe["qkey"] = pd.factorize(fe.qid)[0]
        tabs[(dname, part)] = fe
        log(f"{dname} {part}: {len(fe):,} pairs, positives {int(fe.label.sum()):,}")
    del p


def sib(d, p1):
    x = pd.DataFrame({"qkey": d.qkey.values, "t": d.t.values, "is_s3": d.is_s3.values, "p1": p1, "trow": d.trow.values},
                     index=d.index)
    return sibling_features(x, ctx.T, extra=True)


f1, f2 = STAGE1_V1, STAGE1_V1 + SIB3_FEATURES
rows = []
for train_on in ("full", "drop19"):
    fit = tabs[(train_on, "fit")]
    oof, _, folds = oof_stage(fit, tabs[(train_on, "val")], f1)
    fit2 = pd.concat([fit[f1 + ["qid", "label"]], sib(fit, oof)], axis=1)
    b2 = train(fit2, f2)
    for eval_on in ("full", "drop19"):
        val = tabs[(eval_on, "val")]
        pv = np.mean([predict(b, val, f1) for b in folds], axis=0)
        p2 = predict(b2, pd.concat([val[f1], sib(val, pv)], axis=1), f2)
        tn = val.drop_duplicates("qid").set_index("qid").n_true
        r = evaluate(val, p2, tn, val.drop_duplicates("qid").set_index("qid").country)
        rows.append({"train_context": train_on, "eval_context": eval_on, **r})
        log(f"train {train_on:6} eval {eval_on:6}: F0.5 {r['macro_f05']:.5f} P {r['precision']:.4f} R {r['recall']:.4f} "
            f"wrong {r['wrong_match_pairs']} missed {r['missed_match_pairs']} ({r['rule']} {r['param']})")
json.dump(rows, open(r"D:\ml\ber_work\artifacts\experiments\density_exp.json", "w"), indent=2, default=float)
print("reference: 13.6% sample context, same India val entities: F0.5 0.9712 (v3 BASE)")
