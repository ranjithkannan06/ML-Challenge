"""Model-side experiment batch on cached v3 features (stage2_001 split: 100k fit / 24.6k val).

Each experiment changes ONE thing vs the v3 baseline and is scored with the official per-entity macro F0.5
(decision rule swept on validation, the same sweep for every experiment).
  BASE  v3: stage 1 (93 feats, 2 OOF folds) -> 19 sibling -> stage 2 XGBoost
  E1    + entity-context features of the stage-1 score distribution (top1/2/3, counts, share of top1)
  E2    per-country decision rule (vs one global rule)
  E3    XGBoost capacity: depth 10, eta 0.05, min_child_weight 2, colsample 0.7
  E4    stage 3 recursion: out-of-fold stage-2 -> sibling features on p2 -> stage 3
  E5    LightGBM stage 2 blended 50/50 with XGBoost stage 2
Writes D:/ml/ber_work/artifacts/experiments/<EXP_ID>/result.json and prints a comparison.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ml\A1000\src")
from ber.modeling import decide, entity_scores, evaluate, oof_stage, predict, train  # noqa: E402
from ber.pairfeat import STAGE1_V1  # noqa: E402
from ber.sibling import SIB3_FEATURES, sibling_features  # noqa: E402

CACHE = Path(r"D:\ml\ber_work\lab\cache")
EXPR = Path(r"D:\ml\ber_work\artifacts\experiments")
only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
t0 = time.time()
fit = pd.read_parquet(CACHE / "fit.parquet")
val = pd.read_parquet(CACHE / "val.parquet")
Ts = pickle.load(open(CACHE / "T.pkl", "rb"))
truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
country = val.drop_duplicates("qid").set_index("qid").country
f1 = STAGE1_V1
log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
results = {}


def sib(d, p):
    out = []
    for c, T in Ts.items():
        m = (d.cty == c).values
        x = pd.DataFrame({"qkey": d.qkey.values[m], "t": d.t.values[m], "is_s3": d.is_s3.values[m], "p1": p[m],
                          "trow": d.trow_c.values[m]}, index=d.index[m])
        out.append(sibling_features(x, T, extra=True))
    return pd.concat(out).loc[d.index]


def ctx_feats(d, p):
    """Entity-context features of a score distribution."""
    s = pd.DataFrame({"q": d.qkey.values, "p": p})
    g = s.groupby("q").p
    srt = s.sort_values(["q", "p"], ascending=[True, False])
    srt["r"] = srt.groupby("q").cumcount()
    top = srt[srt.r < 3].pivot(index="q", columns="r", values="p").reindex(columns=[0, 1, 2])
    o = pd.DataFrame(index=d.index)
    for j in range(3):
        o[f"ctx_top{j + 1}"] = s.q.map(top[j]).values.astype(np.float32)
    o["ctx_n05"] = g.transform(lambda x: (x > 0.5).sum()).values.astype(np.float32)
    o["ctx_n09"] = g.transform(lambda x: (x > 0.9).sum()).values.astype(np.float32)
    o["ctx_share_top1"] = (p / np.maximum(o.ctx_top1.values, 1e-6)).astype(np.float32)
    return o


def record(name, p, extra=None):
    r = evaluate(val, p, truth_n, country)
    r.update(extra or {})
    results[name] = r
    d = EXPR / f"v3lab_{name}"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(d / "result.json", "w"), indent=2, default=float)
    log(f"{name:10} F0.5 {r['macro_f05']:.5f} P {r['precision']:.4f} R {r['recall']:.4f} India {r['f05_India']:.4f} "
        f"US {r['f05_US']:.4f} wrong {r['wrong_match_pairs']} missed {r['missed_match_pairs']} "
        f"({r['rule']} {r['param']} excl={r['excl']})")
    return r


log(f"loaded fit {len(fit):,} val {len(val):,}")
oof, pv, folds = oof_stage(fit, val, f1)
fs, vs = sib(fit, oof), sib(val, pv)
f2 = f1 + SIB3_FEATURES
fit2 = pd.concat([fit[f1 + ["qid", "label", "qkey", "cty", "t", "trow_c"]], fs], axis=1)
val2 = pd.concat([val[f1 + ["qid", "label", "qkey", "cty", "t", "trow_c"]], vs], axis=1)
b2 = train(fit2, f2)
p2 = predict(b2, val2, f2)
record("BASE", p2)

if not only or "E1" in only:
    fc, vc = ctx_feats(fit2, oof), ctx_feats(val2, pv)
    fe = f2 + list(fc.columns)
    b = train(pd.concat([fit2, fc], axis=1), fe)
    record("E1_ctx", predict(b, pd.concat([val2, vc], axis=1), fe))

if not only or "E2" in only:
    best = []
    for c in sorted(val.country.unique()):
        m = (val.country == c).values
        sub = val[m].reset_index(drop=True)
        tn = truth_n[country == c]
        r = evaluate(sub, p2[m], tn, country[country == c])
        best.append((c, r["rule"], r["param"], r["excl"], r["macro_f05"], len(tn)))
    sel = np.zeros(len(val), bool)
    for c, rule, prm, excl, _, _ in best:
        m = (val.country == c).values
        sub = val[m].reset_index(drop=True)
        sel[np.flatnonzero(m)] = decide(sub, p2[m], rule, prm, excl)
    es = entity_scores(val, sel, truth_n)
    r = {"macro_f05": float(es.f.mean()), "per_country_rules": best}
    results["E2_country_rule"] = r
    log(f"E2_country_rule F0.5 {r['macro_f05']:.5f}  rules {[(b[0], b[1], b[2], b[3]) for b in best]}")

if not only or "E3" in only:
    params = {"max_depth": 10, "eta": 0.05, "min_child_weight": 2, "colsample_bytree": 0.7}
    b = train(fit2, f2, params=params)
    record("E3_capacity", predict(b, val2, f2), {"best_iteration": b.best_iteration})

if not only or "E4" in only:
    o2, pv2, _ = oof_stage(fit2, val2, f2)
    fs3 = sib(fit2.assign(), o2).add_prefix("s2_")
    vs3 = sib(val2.assign(), pv2).add_prefix("s2_")
    f3 = f2 + list(fs3.columns)
    b = train(pd.concat([fit2, fs3], axis=1), f3)
    record("E4_stage3", predict(b, pd.concat([val2, vs3], axis=1), f3))

if not only or "E5" in only:
    import lightgbm as lgb
    es_ = fit2.qid.isin(set(np.unique(fit2.qid)[np.random.default_rng(100).random(fit2.qid.nunique()) < 0.1])).values
    ds = lgb.Dataset(fit2.loc[~es_, f2], fit2.label[~es_], free_raw_data=True)
    de = lgb.Dataset(fit2.loc[es_, f2], fit2.label[es_], reference=ds)
    m = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 255, "min_data_in_leaf": 50,
                   "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1,
                   "num_threads": 10}, ds, 3000, valid_sets=[de], callbacks=[lgb.early_stopping(60, verbose=False)])
    pl = m.predict(val2[f2], num_iteration=m.best_iteration)
    record("E5_lgbm", pl)
    record("E5_blend", (pl + p2) / 2)

json.dump(results, open(EXPR / "v3lab_summary.json", "w"), indent=2, default=float)
base = results["BASE"]["macro_f05"]
print("\n| Experiment | Val macro F0.5 | Delta vs BASE | Keep (>= +0.002) |\n|---|---|---|---|")
for k, r in results.items():
    dlt = r["macro_f05"] - base
    print(f"| {k} | {r['macro_f05']:.5f} | {dlt:+.5f} | {'KEEP' if dlt >= 0.002 else ('-' if k == 'BASE' else 'reject')} |")
