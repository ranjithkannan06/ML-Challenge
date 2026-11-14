"""Layer 2b: probability-level competition between Source-1 entities (the 'twin business' problem).

74% of the measured false positives are records that truly belong to ANOTHER Source-1 entity. A cheap stage-0
XGBoost (retrieval + channel + context features only, no string features, so it can score EVERY pair of the full
candidate graph) gives p0 for all pairs; each pair then gets:
  p0              its own stage-0 probability
  p0_gap_q/rank_q how it compares with the entity's other candidates
  p0_best_other_t the best p0 of any OTHER Source-1 entity for the same record
  p0_margin_t     p0 - p0_best_other_t
  p0_rank_t       rank of this Source-1 among all entities competing for the record
  p0_nclaim_t     how many entities claim the record with p0 >= 0.5
Fit rows use out-of-fold p0 (never their own labels); every other row uses the average of the fold models.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .modeling import entity_split, train
from .pairs import _margin_rank, add_query_context

CH_FEATURES = ["f_fwd", "f_rev", "rev_best", "f_hop", "hop_score", "f_nn", "nn_score", "nn_rank_q", "nn_rank_t",
               "f_key", "n_src"]
S0_FEATURES = ["sn", "sa", "sk", "sc", "sd", "rank_n", "rank_a", "rank_c", "rank_k", "rank_d", "n_views",
               "sc_margin_t", "rank_sc_t", "n_q_t", "sd_margin_t", "sn_margin_t", "sc_gap_q", "sn_gap_q", "sa_gap_q",
               "sk_gap_q", "sd_gap_q", "rank_sc_q", "n_cand_q", "n_strong_q", "n_top_t_q", "is_s3"] + CH_FEATURES
COMP_FEATURES = ["p0", "p0_gap_q", "p0_rank_q", "p0_best_other_t", "p0_margin_t", "p0_rank_t", "p0_nclaim_t"]
S0_PARAMS = {"max_depth": 8, "eta": 0.1}


def prepare(p: pd.DataFrame, n_s2: int) -> pd.DataFrame:
    """Query context + source flag for every pair (target context must already be present)."""
    p = add_query_context(p)
    p["is_s3"] = (p.t.values >= n_s2).astype(np.int8)
    return p


def fit_stage0(df: pd.DataFrame, out: Path, folds: int = 2):
    """df: fit rows with S0_FEATURES, label, qid. Returns out-of-fold p0 (aligned with df) and saves the fold models."""
    u = np.unique(df.qid.values)
    fold_of = pd.Series(np.random.default_rng(11).integers(0, folds, len(u)), index=u)
    f = fold_of.loc[df.qid].values
    oof = np.zeros(len(df), np.float32)
    out.mkdir(parents=True, exist_ok=True)
    iters = []
    for k in range(folds):
        b = train(df[f != k].reset_index(drop=True), S0_FEATURES, seed=20 + k, params=S0_PARAMS)
        oof[f == k] = predict(b, df[f == k], b.best_iteration)
        b.save_model(out / f"fold{k}.json")
        iters.append(b.best_iteration)
    json.dump({"features": S0_FEATURES, "iterations": iters, "folds": folds}, open(out / "bundle.json", "w"), indent=2)
    return oof, f


def load_stage0(out: Path):
    meta = json.load(open(out / "bundle.json"))
    models = []
    for k in range(meta["folds"]):
        b = xgb.Booster()
        b.load_model(out / f"fold{k}.json")
        b.set_param({"device": "cuda"})
        models.append(b)
    return models, meta["iterations"]


def predict(b, df: pd.DataFrame, it: int, chunk: int = 4_000_000) -> np.ndarray:
    out = np.empty(len(df), np.float32)
    cols = [df.columns.get_loc(c) for c in S0_FEATURES]
    for i in range(0, len(df), chunk):
        X = df.iloc[i:i + chunk, cols].to_numpy(np.float32)
        out[i:i + chunk] = b.predict(xgb.DMatrix(X, feature_names=S0_FEATURES), iteration_range=(0, it + 1))
    return out


def predict_all(models, iters, df: pd.DataFrame) -> np.ndarray:
    return np.mean([predict(b, df, it) for b, it in zip(models, iters)], axis=0).astype(np.float32)


def add_competition(p: pd.DataFrame, p0: np.ndarray) -> pd.DataFrame:
    """Adds COMP_FEATURES computed over every Source-1 entity present in p."""
    p["p0"] = p0
    g = p.groupby("qi", sort=False).p0
    p["p0_gap_q"] = (p0 - g.transform("max").values).astype(np.float32)
    p["p0_rank_q"] = g.rank(ascending=False, method="first").astype(np.int16).values
    m, r, _ = _margin_rank(p.t.values, p0)
    p["p0_margin_t"] = m
    p["p0_best_other_t"] = (p0 - m).astype(np.float32)
    p["p0_rank_t"] = r
    p["p0_nclaim_t"] = (p0 >= 0.5).astype(np.int16)
    p["p0_nclaim_t"] = p.groupby("t", sort=False).p0_nclaim_t.transform("sum").astype(np.int16).values
    return p


__all__ = ["CH_FEATURES", "S0_FEATURES", "COMP_FEATURES", "prepare", "fit_stage0", "load_stage0", "predict_all",
           "add_competition", "entity_split"]
