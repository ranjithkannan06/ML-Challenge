"""Fast path: V1 / V2 bundles from the validated lab setup (cached v3 features of the 100k/24.6k split,
13.6% retrieval density, cross-encoder already fine-tuned on disjoint entities). Output = infer.py bundles."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.crossenc import CE_FEATURES, auc, ce_features, load, record_texts, score  # noqa: E402
from ber.modeling import PARAMS, evaluate, oof_stage, predict, save_bundle, train  # noqa: E402
from ber.pairfeat import STAGE1_V1  # noqa: E402
from ber.sibling import SIB3_FEATURES, sibling_features  # noqa: E402

CACHE = Path(r"D:\ml\ber_work\lab\cache")
CE_DIR = Path(r"D:\ml\ber_work\lab\ce_model")
NORM = Path(r"D:\ml\laptop_run\work\artifacts\norm")
OUT = Path(r"D:\ml\fast_run\artifacts\models")
LO, HI, DENSITY = 0.005, 0.995, 300000 / 2206821
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
fit = pd.read_parquet(CACHE / "fit.parquet")
val = pd.read_parquet(CACHE / "val.parquet")
Ts = pickle.load(open(CACHE / "T.pkl", "rb"))
truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
country = val.drop_duplicates("qid").set_index("qid").country
f1, f2 = STAGE1_V1, STAGE1_V1 + SIB3_FEATURES


def sib(d, p):
    out = []
    for c, T in Ts.items():
        m = (d.cty == c).values
        x = pd.DataFrame({"qkey": d.qkey.values[m], "t": d.t.values[m], "is_s3": d.is_s3.values[m], "p1": p[m],
                          "trow": d.trow_c.values[m]}, index=d.index[m])
        out.append(sibling_features(x, T, extra=True))
    return pd.concat(out).loc[d.index]


oof, pv, folds = oof_stage(fit, val, f1)
log("stage 1 done")
fs, vs = sib(fit, oof), sib(val, pv)
X = {"fit": pd.concat([fit[f1 + ["qid", "label"]], fs], axis=1), "val": pd.concat([val[f1], vs], axis=1)}
b2 = train(X["fit"], f2)
r2 = evaluate(val, predict(b2, X["val"], f2), truth_n, country)
log(f"V1 val F0.5 {r2['macro_f05']:.5f} ({r2['rule']} {r2['param']} excl={r2['excl']})")
common = {"stage1_features": f1, "sib_extra": True, "stage1_best_iterations": [b.best_iteration for b in folds],
          "competition_density_train": DENSITY, "xgb_params": PARAMS,
          "trained_on": "fast path: cached v3 split 100k fit / 24.6k val, 13.6% retrieval density"}
for name in ("V1", "V2"):
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(folds):
        b.save_model(OUT / name / f"stage1_fold{k}.json")
b2.save_model(OUT / "V1" / "stage2.json")
save_bundle(OUT / "V1", {**common, "variant": "V1", "stage2_features": f2, "stage2_best_iteration": b2.best_iteration,
                         "policy": {"rule": r2["rule"], "param": r2["param"], "excl": r2["excl"]}, "val": r2, "ce": None})

s1 = pd.read_parquet(NORM / "train_source1.parquet", columns=["entity_id", "name_raw", "addr_n"]).set_index("entity_id")
tn = pd.concat([pd.read_parquet(NORM / f"train_source{k}.parquet", columns=["name_raw", "addr_n"]) for k in (2, 3)],
               ignore_index=True)
tok, model = load(CE_DIR)
for name, d, p1 in (("fit", fit, oof), ("val", val, pv)):
    band = (p1 > LO) & (p1 < HI)
    q = s1.loc[d.qid.values[band]]
    t = tn.iloc[d.t.values[band]]
    sc = score(model, tok, record_texts(q.name_raw.values, q.addr_n.fillna("").values),
               record_texts(t.name_raw.values, t.addr_n.fillna("").values))
    log(f"CE {name} band {band.sum():,} AUC {auc(d.label.values[band], sc):.4f}")
    cf = ce_features(d.qkey.values, band, sc)
    cf.index = d.index
    X[name] = pd.concat([X[name], cf], axis=1)
f3 = f2 + CE_FEATURES
b3 = train(X["fit"], f3)
r3 = evaluate(val, predict(b3, X["val"], f3), truth_n, country)
log(f"V2 val F0.5 {r3['macro_f05']:.5f} ({r3['rule']} {r3['param']} excl={r3['excl']})")
b3.save_model(OUT / "V2" / "stage2.json")
save_bundle(OUT / "V2", {**common, "variant": "V2", "stage2_features": f3, "stage2_best_iteration": b3.best_iteration,
                         "policy": {"rule": r3["rule"], "param": r3["param"], "excl": r3["excl"]}, "val": r3,
                         "ce": {"model_dir": str(CE_DIR), "lo": LO, "hi": HI, "features": CE_FEATURES}})
json.dump({"V1": r2, "V2": r3}, open(OUT.parent / "fast_models.json", "w"), indent=2, default=float)
log("bundles saved")
