"""Cross-encoder experiment on the cached v3 split (100k fit / 24.6k val).

CE trained on entities of the 300k retrieval sample that are in neither fit nor val (no leakage), pairs =
all positives + 8 hardest negatives per entity. Then: uncertain band of stage-1 p1 scored by the CE ->
stage 3 = stage-2 features + CE features. Compared with BASE (same run, same folds)."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.config import DATA, V2  # noqa: E402
from ber.crossenc import CE_FEATURES, auc, ce_features, load, record_texts, score, train_ce  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402
from ber.modeling import evaluate, oof_stage, predict, train  # noqa: E402
from ber.pairfeat import STAGE1_V1  # noqa: E402
from ber.pairs import build_pairs  # noqa: E402
from ber.sibling import SIB3_FEATURES, sibling_features  # noqa: E402
from features import labels_for  # noqa: E402

CACHE = Path(r"D:\ml\ber_work\lab\cache")
CE_DIR = Path(r"D:\ml\ber_work\lab\ce_model")
N_CE = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
MAX_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 25
LO, HI = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.005, 0.995)
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731

raw1 = pd.read_csv(DATA / "train" / "train_source1.tsv", sep="\t", dtype=str, keep_default_na=False,
                   usecols=["entity_id", "business_name"]).set_index("entity_id").business_name
rawt = pd.concat([pd.read_csv(DATA / "train" / f"train_source{k}.tsv", sep="\t", dtype=str, keep_default_na=False,
                              usecols=["business_name"]).business_name for k in (2, 3)], ignore_index=True).values
s1n = pd.read_parquet(V2 / "norm" / "train_source1.parquet", columns=["entity_id", "addr_n"]).set_index("entity_id").addr_n
tadr = pd.concat([pd.read_parquet(V2 / "norm" / f"train_source{k}.parquet", columns=["addr_n"]).addr_n for k in (2, 3)],
                 ignore_index=True).fillna("").values
log("raw texts loaded")


def texts(qid, t):
    a = record_texts(raw1.reindex(qid).fillna("").values, s1n.reindex(qid).fillna("").values)
    b = record_texts(rawt[t], tadr[t])
    return a, b


fit = pd.read_parquet(CACHE / "fit.parquet")
val = pd.read_parquet(CACHE / "val.parquet")
Ts = pickle.load(open(CACHE / "T.pkl", "rb"))
used = set(fit.qid) | set(val.qid)

if not (CE_DIR / "config.json").exists():
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    tid = TargetIds("train")
    parts = []
    for c in ("India", "US"):
        r = torch.load(V2 / "cand" / f"train_all300000_{c}.pt")
        q = np.array(r["q_ids"], dtype=object)
        p = build_pairs(r)
        free = np.flatnonzero(~np.isin(q, list(used)))
        parts.append((c, q, p, free))
    allfree = np.concatenate([q[f] for _, q, _, f in parts])
    pick = set(pd.Series(allfree).sample(min(N_CE, len(allfree)), random_state=2))
    rows = []
    for c, q, p, _ in parts:
        qmask = np.isin(q, list(pick))
        sub = p[qmask[p.qi.values]]
        qpos = pd.Series(np.arange(len(q)), index=q)
        lab, _ = labels_for(q, qmask, qpos, gt, tid, sub.qi.values, sub.t.values)
        d = pd.DataFrame({"qid": q[sub.qi.values], "t": sub.t.values, "sc": sub.sc.values, "label": lab})
        nr = d[d.label == 0].groupby("qid").sc.rank(ascending=False, method="first")
        d = d[((d.label == 1) | (nr.reindex(d.index).fillna(1e9) <= 8)).values]
        rows.append(d)
    ce = pd.concat(rows, ignore_index=True)
    a, b = texts(ce.qid.values, ce.t.values)
    log(f"CE training: {ce.qid.nunique():,} entities, {len(ce):,} pairs, positives {int(ce.label.sum()):,}")
    stats = train_ce(r"D:\ml\A1000\model\multilingual_minilm", CE_DIR, a, b, ce.label.values.astype(np.float32),
                     max_minutes=MAX_MIN, log=log)
    log(f"CE trained: {stats}")
tok, model = load(CE_DIR)


def sib(d, p):
    out = []
    for c, T in Ts.items():
        m = (d.cty == c).values
        x = pd.DataFrame({"qkey": d.qkey.values[m], "t": d.t.values[m], "is_s3": d.is_s3.values[m], "p1": p[m],
                          "trow": d.trow_c.values[m]}, index=d.index[m])
        out.append(sibling_features(x, T, extra=True))
    return pd.concat(out).loc[d.index]


truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
country = val.drop_duplicates("qid").set_index("qid").country
f1, f2 = STAGE1_V1, STAGE1_V1 + SIB3_FEATURES
oof, pv, _ = oof_stage(fit, val, f1)
X = {}
for name, d, p1 in (("fit", fit, oof), ("val", val, pv)):
    band = (p1 > LO) & (p1 < HI)
    a, b = texts(d.qid.values[band], d.t.values[band])
    t1 = time.time()
    sc = score(model, tok, a, b, bs=256)
    log(f"CE scored {name} band {band.sum():,}/{len(d):,} ({band.sum() / (time.time() - t1):.0f} pairs/s) "
        f"AUC {auc(d.label.values[band], sc):.4f}")
    cf = ce_features(d.qkey.values, band, sc)
    cf.index = d.index
    X[name] = pd.concat([d[f1 + (["qid", "label"] if name == "fit" else [])], sib(d, p1), cf], axis=1)
del model
torch.cuda.empty_cache()
b2 = train(X["fit"], f2)
r2 = evaluate(val, predict(b2, X["val"], f2), truth_n, country)
b3 = train(X["fit"], f2 + CE_FEATURES)
r3 = evaluate(val, predict(b3, X["val"], f2 + CE_FEATURES), truth_n, country)
for n, r in (("BASE (no CE)", r2), ("+ cross-encoder", r3)):
    log(f"{n:16} F0.5 {r['macro_f05']:.5f} P {r['precision']:.4f} R {r['recall']:.4f} India {r['f05_India']:.4f} "
        f"US {r['f05_US']:.4f} wrong {r['wrong_match_pairs']} missed {r['missed_match_pairs']} ({r['rule']} {r['param']})")
imp = pd.Series(b3.get_score(importance_type="gain")).sort_values(ascending=False)
log("CE feature gain rank: " + str({k: int(list(imp.index).index(k)) + 1 for k in CE_FEATURES if k in imp.index}))
json.dump({"base": r2, "ce": r3, "n_ce_entities": N_CE}, open(r"D:\ml\ber_work\artifacts\experiments\ce_exp.json", "w"),
          indent=2, default=float)
