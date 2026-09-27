"""XGBoost training, out-of-fold stage 1, official per-entity macro F0.5, decision-rule sweep, bundles."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .decide import select_expected_f

PARAMS = {"objective": "binary:logistic", "eval_metric": "logloss", "device": "cuda", "tree_method": "hist",
          "max_depth": 9, "eta": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
          "max_bin": 256, "seed": 0}


def entity_split(qids: np.ndarray, frac: float, seed: int) -> set:
    """Deterministic subset of entities."""
    u = np.unique(qids)
    rng = np.random.default_rng(seed)
    return set(u[rng.random(len(u)) < frac])


class _Batches(xgb.DataIter):
    """Feeds rows `idx` of df[feats] to XGBoost in float32 batches (low peak host RAM)."""

    def __init__(self, df, feats, idx, batch=1_000_000):
        self.df, self.cols, self.idx, self.batch, self.i = df, [df.columns.get_loc(c) for c in feats], idx, batch, 0
        self.feats = list(feats)
        super().__init__()

    def next(self, input_data):
        if self.i >= len(self.idx):
            return False
        rows = self.idx[self.i:self.i + self.batch]
        input_data(data=self.df.iloc[rows, self.cols].to_numpy(np.float32),
                   label=self.df.label.values[rows], feature_names=self.feats)
        self.i += self.batch
        return True

    def reset(self):
        self.i = 0


def train(df: pd.DataFrame, feats: list, seed: int = 0, params: dict = None):
    """XGBoost with early stopping on 10% of the given (training) entities, never validation."""
    es = df.qid.isin(entity_split(df.qid.values, 0.10, 100 + seed)).values
    tr = ~es
    cap = int(os.environ.get("BER_XGB_MAX_ROWS", 3_600_000))   # rows that fit a 6 GB GPU with ~150 features
    if tr.sum() > cap:  # whole entities are sampled (never single pairs), so entity context stays intact
        keep = entity_split(df.qid.values[tr], cap / tr.sum(), 200 + seed)
        tr &= df.qid.isin(keep).values
        print(f"  xgb: training on {tr.sum():,} rows (entity sample, cap {cap:,})", flush=True)
    # training matrix streamed in 1M-row float32 batches: XGBoost never needs one huge host copy of the table
    dtr = xgb.QuantileDMatrix(_Batches(df, feats, np.flatnonzero(tr)), max_bin=PARAMS["max_bin"])
    des = xgb.DMatrix(df.loc[es, feats].to_numpy(np.float32), df.label.values[es], feature_names=list(feats))
    return xgb.train({**PARAMS, **(params or {}), "seed": seed}, dtr, num_boost_round=3000, evals=[(des, "es")],
                     early_stopping_rounds=60, verbose_eval=False)


def predict(bst, df, feats, it=None):
    """Probabilities at the best early-stopping iteration."""
    it = bst.best_iteration if it is None else it
    out = np.empty(len(df), np.float32)
    for i in range(0, len(df), 2_000_000):  # chunked float32 conversion keeps peak RAM low
        out[i:i + 2_000_000] = bst.predict(xgb.DMatrix(df[feats].iloc[i:i + 2_000_000].to_numpy(np.float32),
                                                       feature_names=list(feats)), iteration_range=(0, it + 1))
    return out


def oof_stage(fit: pd.DataFrame, val: pd.DataFrame, feats: list, folds: int = 2):
    """Out-of-fold probabilities on fit, fold-averaged probabilities on val, and the fold models."""
    u = np.unique(fit.qid.values)
    rng = np.random.default_rng(7)
    fold_of = pd.Series(rng.integers(0, folds, len(u)), index=u)
    f = fold_of.loc[fit.qid].values
    oof = np.zeros(len(fit), np.float32)
    pv = np.zeros(len(val), np.float32)
    models = []
    for k in range(folds):
        bst = train(fit[f != k], feats, seed=k)
        oof[f == k] = predict(bst, fit[f == k], feats)
        pv += predict(bst, val, feats) / folds
        models.append(bst)
    return oof, pv, models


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
    """Boolean selection mask for one decision rule (same rules as test inference)."""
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


def evaluate(val: pd.DataFrame, p: np.ndarray, truth_n: pd.Series, country: pd.Series) -> dict:
    """Sweep decision rules on validation; return the best rule and its metrics."""
    best = None
    for excl in (False, True):
        for rule, params in (("thr", np.round(np.arange(0.3, 0.96, 0.05), 2)), ("expF", (0.02, 0.05, 0.1, 0.2, 0.3))):
            for prm in params:
                m = decide(val, p, rule, float(prm), excl)
                es = entity_scores(val, m, truth_n)
                if best is None or es.f.mean() > best[0]:
                    best = (es.f.mean(), rule, float(prm), excl, es)
    f, rule, prm, excl, es = best
    sing = es.ntrue == 0
    res = {"macro_f05": float(f), "rule": rule, "param": prm, "excl": bool(excl), "precision": float(es.prec.mean()),
           "recall": float(es.rec.mean()),
           "singleton_acc": float((sing & (es.npred == 0)).sum() / max(sing.sum(), 1)),
           "wrong_match_pairs": int((es.npred - es.tp).sum()), "missed_match_pairs": int((es.ntrue - es.tp).sum())}
    for c in sorted(country.unique()):
        res[f"f05_{c}"] = float(es.f[country.loc[es.index].values == c].mean())
    return res


def save_bundle(path: Path, meta: dict):
    """Write a model bundle description (feature schema, policy, validation metrics)."""
    path.mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(path / "bundle.json", "w"), indent=2, default=float)
