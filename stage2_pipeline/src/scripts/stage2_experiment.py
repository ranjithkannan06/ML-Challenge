"""Stage A (street-number) + Stage B (sibling) experiment against the champion recipe, leakage-safe.

Protocol
- fit/val entities come from step3 feature files (entity-level split: val = fixed validation Source-1 ids).
- Stage 1 (XGBoost) is trained with 2 entity folds on fit -> out-of-fold p1 for fit rows; val p1 = mean of the
  2 fold models. Early stopping uses 10% of the *training* entities, never validation.
- Sibling features are computed from p1 only (never labels). Stage 2 trains on fit with OOF sibling features.
- Every variant is scored on val with the official per-entity macro F0.5 and the same decision-rule sweep.

python src/scripts/stage2_experiment.py --exp-id stage2_001
Outputs: <experiments root>/<exp-id>/ (experiment.json, comparison.csv/.md, val_predictions.parquet)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from ber.config import V2  # noqa: E402
from ber.decide import select_expected_f  # noqa: E402
from ber.numfeat import NUM_FEATURES, number_features, record_numbers  # noqa: E402
from ber.sibling import SIB_FEATURES, sibling_features  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

PARAMS = {"objective": "binary:logistic", "eval_metric": "logloss", "device": "cuda", "tree_method": "hist",
          "max_depth": 9, "eta": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
          "max_bin": 256, "seed": 0}


def code_hash() -> str:
    """Hash of all source files (no git in this project)."""
    h = hashlib.sha256()
    for p in sorted(SRC.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load_features():
    """fit and val pair features with country, from step3 output."""
    parts = {}
    for part in ("fit", "val"):
        dfs = []
        for f in sorted((V2 / "feat").glob(f"{part}_*.parquet")):
            d = pd.read_parquet(f)
            d["country"] = f.stem.split("_", 1)[1]
            dfs.append(d)
        parts[part] = pd.concat(dfs, ignore_index=True)
    return parts["fit"], parts["val"]


def attach_records(df: pd.DataFrame, s1: pd.DataFrame):
    """Add number features and a target-row index; return df plus target field arrays for sibling features."""
    qa = s1.loc[df.qid.unique()]
    hq_rec, nq_rec = record_numbers(qa.addr_n)
    qpos = pd.Series(np.arange(len(qa)), index=qa.index)
    tg = []
    for c in df.country.unique():
        t = pd.read_parquet(V2 / "norm" / f"train_targets_{c}.parquet")
        tg.append(t[t.gidx.isin(df.t.unique())])
    tg = pd.concat(tg).drop_duplicates("gidx").sort_values("gidx").reset_index(drop=True)
    ht_rec, nt_rec = record_numbers(tg.addr_n)
    df["trow"] = np.searchsorted(tg.gidx.values, df.t.values)
    qi = qpos.loc[df.qid].values
    nf = number_features(hq_rec[qi], nq_rec[qi], ht_rec[df.trow.values], nt_rec[df.trow.values])
    df = pd.concat([df.reset_index(drop=True), nf], axis=1)
    T = {"name": tg.name_n.to_numpy(object), "addr": tg.addr_n.to_numpy(object),
         "nosp": tg.name_n.str.replace(" ", "", regex=False).to_numpy(object), "hn": ht_rec}
    return df, T


def entity_split(qids: np.ndarray, frac: float, seed: int) -> set:
    """Deterministic subset of entities."""
    u = np.unique(qids)
    rng = np.random.default_rng(seed)
    return set(u[rng.random(len(u)) < frac])


def train(df: pd.DataFrame, feats: list, seed: int = 0):
    """XGBoost with early stopping on 10% of the given (training) entities."""
    es = df.qid.isin(entity_split(df.qid.values, 0.10, 100 + seed)).values
    dtr = xgb.QuantileDMatrix(df.loc[~es, feats], df.label[~es])
    des = xgb.DMatrix(df.loc[es, feats], df.label[es])
    bst = xgb.train({**PARAMS, "seed": seed}, dtr, num_boost_round=2000, evals=[(des, "es")],
                    early_stopping_rounds=60, verbose_eval=False)
    return bst


def predict(bst, df, feats):
    """Probabilities at the best early-stopping iteration."""
    return bst.predict(xgb.DMatrix(df[feats]), iteration_range=(0, bst.best_iteration + 1))


def oof_stage(fit: pd.DataFrame, val: pd.DataFrame, feats: list, folds: int = 2, return_models: bool = False):
    """Out-of-fold probabilities on fit and fold-averaged probabilities on val (optionally the fold models)."""
    u = np.unique(fit.qid.values)
    rng = np.random.default_rng(7)
    fold_of = pd.Series(rng.integers(0, folds, len(u)), index=u)
    f = fold_of.loc[fit.qid].values
    oof = np.zeros(len(fit), np.float32)
    pv = np.zeros(len(val), np.float32)
    iters, models = [], []
    for k in range(folds):
        bst = train(fit[f != k], feats, seed=k)
        oof[f == k] = predict(bst, fit[f == k], feats)
        pv += predict(bst, val, feats) / folds
        iters.append(bst.best_iteration)
        if return_models:
            models.append(bst)
    return (oof, pv, iters, models) if return_models else (oof, pv, iters)


def entity_scores(val: pd.DataFrame, sel_mask: np.ndarray, truth_n: pd.Series) -> pd.DataFrame:
    """Per-entity TP / #pred / #true / F0.5 exactly as the official metric (singletons included)."""
    s = val[sel_mask]
    tp = s.groupby("qid").label.sum().reindex(truth_n.index, fill_value=0)
    npred = s.groupby("qid").size().reindex(truth_n.index, fill_value=0)
    nt = truth_n
    prec = np.where(npred > 0, tp / npred.clip(lower=1), 1.0)
    rec = np.where(nt > 0, tp / nt.clip(lower=1), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(tp > 0, 1.25 * prec * rec / (0.25 * prec + rec), 0.0)
    f = np.where((nt == 0) & (npred == 0), 1.0, f)
    return pd.DataFrame({"tp": tp.values, "npred": npred.values, "ntrue": nt.values, "prec": prec, "rec": rec,
                         "f": f}, index=truth_n.index)


def decide(val: pd.DataFrame, p: np.ndarray, rule: str, param: float, excl: bool) -> np.ndarray:
    """Boolean selection mask for one decision rule."""
    d = val[["qid", "t"]].copy()
    d["p"] = p
    d["qkey"] = val.qkey.values
    keep = np.ones(len(d), bool)
    if excl:
        keep = (d.p >= d.groupby("t").p.transform("max")).values
    if rule == "thr":
        return keep & (d.p.values >= param)
    sel = select_expected_f(d[keep], floor=param)
    m = np.zeros(len(d), bool)
    m[d.index.get_indexer(sel.index)] = True
    return m


def evaluate(val: pd.DataFrame, p: np.ndarray, truth_n: pd.Series, country: pd.Series):
    """Sweep decision rules; return best config metrics + slices + error categories."""
    best = None
    for excl in (False, True):
        for rule, params in (("thr", np.round(np.arange(0.3, 0.96, 0.05), 2)), ("expF", (0.02, 0.05, 0.1, 0.2))):
            for prm in params:
                m = decide(val, p, rule, float(prm), excl)
                es = entity_scores(val, m, truth_n)
                if best is None or es.f.mean() > best[0]:
                    best = (es.f.mean(), rule, float(prm), excl, es, m)
    f, rule, prm, excl, es, m = best
    sing = es.ntrue == 0
    fp = es.npred - es.tp
    fn = es.ntrue - es.tp
    cat = np.select([(es.npred == es.tp) & (es.tp == es.ntrue), sing & (es.npred > 0), (~sing) & (fp > 0),
                     (fp == 0) & (fn > 0) & (es.npred == 0)], ["correct", "false_merge", "wrong_match", "missed_match"],
                    "partial_match")
    res = {"rule": rule, "param": prm, "excl": excl, "macro_f05": f, "precision": es.prec.mean(),
           "recall": es.rec.mean(), "singleton_acc": float((sing & (es.npred == 0)).sum() / max(sing.sum(), 1)),
           "false_merge_rate": float((sing & (es.npred > 0)).sum() / max(sing.sum(), 1)),
           "entities_with_wrong_match": int((fp > 0).sum()), "wrong_match_pairs": int(fp.sum()),
           "missed_match_pairs": int(fn.sum())}
    for c in sorted(country.unique()):
        res[f"f05_{c}"] = float(es.f[country.loc[es.index].values == c].mean())
    res.update({f"n_{k}": int(v) for k, v in pd.Series(cat).value_counts().items()})
    return res, m


def main():
    """Run champion recipe vs +number vs +sibling vs +number+sibling and write the comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--exp-root", default=os.environ.get("BER_EXPERIMENTS", str(V2.parent / "experiments")))
    args = ap.parse_args()
    out = Path(args.exp_root) / args.exp_id
    if out.exists():
        sys.exit(f"{out} exists; choose a new --exp-id (experiments are never overwritten)")
    out.mkdir(parents=True)
    t0 = time.time()
    fit, val = load_features()
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").set_index("entity_id")
    print(f"fit {fit.qid.nunique():,} entities / {len(fit):,} pairs; val {val.qid.nunique():,} / {len(val):,}", flush=True)
    fit, Tf = attach_records(fit, s1)
    val, Tv = attach_records(val, s1)
    for d in (fit, val):
        d["qkey"] = pd.factorize(d.qid)[0]
    truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
    country = val.drop_duplicates("qid").set_index("qid").country
    true_pairs = int(truth_n.sum())
    cand_recall = float(val.label.sum() / true_pairs)
    print(f"features ready {time.time() - t0:.0f}s; val candidate recall {cand_recall:.4f}", flush=True)

    rows, preds, iters = [], {}, {}

    def record(name, p, feats):
        r, m = evaluate(val, p, truth_n, country)
        r.update({"experiment": name, "n_features": len(feats)})
        rows.append(r)
        preds[name] = p
        print(f"{name:28} F0.5={r['macro_f05']:.5f} P={r['precision']:.4f} R={r['recall']:.4f} "
              f"single={r['singleton_acc']:.4f} ({r['rule']} {r['param']} excl={r['excl']}) {time.time() - t0:.0f}s", flush=True)

    base = FEATURES
    champ = train(fit, base)
    iters["champion"] = champ.best_iteration
    record("Current champion (recipe)", predict(champ, val, base), base)
    del champ

    oof_b, pv_b, iters["stage1_base"] = oof_stage(fit, val, base)
    record("Stage1 base (2-fold avg)", pv_b, base)
    feats_n = base + NUM_FEATURES
    oof_n, pv_n, iters["stage1_num"] = oof_stage(fit, val, feats_n)
    record("+ Number features", pv_n, feats_n)

    for name, oof, pv, feats in (("+ Sibling features", oof_b, pv_b, base),
                                 ("+ Number + Sibling", oof_n, pv_n, feats_n)):
        fs = sibling_features(fit.assign(p1=oof), Tf)
        vs = sibling_features(val.assign(p1=pv), Tv)
        f2 = feats + SIB_FEATURES
        fit2 = pd.concat([fit[feats + ["qid", "label"]], fs], axis=1)
        val2 = pd.concat([val[feats], vs], axis=1)
        bst = train(fit2, f2)
        iters[name] = bst.best_iteration
        record(name, predict(bst, val2, f2), f2)
        imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
        imp.to_csv(out / f"importance_{name.strip('+ ').replace(' ', '_').lower()}.csv")
        del bst, fit2, val2, fs, vs

    comp = pd.DataFrame(rows)
    champ_f = comp.macro_f05.iloc[0]
    comp["delta_vs_champion"] = comp.macro_f05 - champ_f
    comp["passes_gate(+0.002)"] = comp.delta_vs_champion >= 0.002
    comp.to_csv(out / "comparison.csv", index=False)
    cols = ["experiment", "macro_f05", "precision", "recall", "singleton_acc", "false_merge_rate"] + \
           [c for c in comp.columns if c.startswith("f05_")] + ["wrong_match_pairs", "missed_match_pairs",
                                                               "delta_vs_champion", "passes_gate(+0.002)"]
    (out / "comparison.md").write_text(comp[cols].to_markdown(index=False, floatfmt=".5f"), encoding="utf-8")
    pv = val[["qid", "t", "label", "country"]].copy()
    for k, v in preds.items():
        pv[k] = v
    pv.to_parquet(out / "val_predictions.parquet", index=False)
    import torch
    meta = {"experiment_id": args.exp_id, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "code_hash": code_hash(),
            "stage": "A+B (street-number + sibling)", "model": "XGBoost (gpu hist)", "model_license": "Apache-2.0",
            "xgb_params": PARAMS, "best_iterations": iters,
            "train_entity_count": int(fit.qid.nunique()), "validation_entity_count": int(val.qid.nunique()),
            "train_pair_count": len(fit), "positive_count": int(fit.label.sum()), "negative_count": int((1 - fit.label).sum()),
            "hard_negative_note": "all negatives are retrieved candidates (5-view top-k), i.e. hard negatives",
            "val_candidate_recall": cand_recall, "val_true_pairs": true_pairs,
            "split": "entity-level; val = fixed val_s1_ids.txt entities in the retrieval sample; 2 OOF folds on fit (seed 7)",
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "runtime_s": round(time.time() - t0),
            "data_root": os.environ.get("BER_DATA", ""), "artifacts": str(V2), "results": rows}
    json.dump(meta, open(out / "experiment.json", "w"), indent=2, default=float)
    print((out / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
