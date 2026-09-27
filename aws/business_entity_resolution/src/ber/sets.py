"""Deterministic, disjoint Source-1 entity sets (shared by every phase so no model sees evaluation entities).

fit  : trains the XGBoost stages and the stage-0 competition model
val  : fixed validation pool; picks every decision rule
hold : untouched holdout from the same pool; scored once at the end (the honest number)
aux  : trains the neural bi-encoder and the cross-encoders (never fit / val / hold)
"""
from pathlib import Path

import pandas as pd


def choose_sets(ids: pd.Series, splits_dir: Path, n_fit: int, n_val: int, n_hold: int, n_aux: int) -> dict:
    """ids: all train Source-1 entity ids. Same seeds as the original pipeline (reproducible)."""
    val_all = set((splits_dir / "val_s1_ids.txt").read_text().split())
    val_pool = ids[ids.isin(val_all)]
    rest = ids[~ids.isin(val_all)]
    fit_ids = rest.sample(min(n_fit, len(rest)), random_state=1)
    rest2 = rest[~rest.isin(set(fit_ids))]
    val_ids = set(val_pool.sample(min(n_val, len(val_pool)), random_state=1))
    hold_pool = val_pool[~val_pool.isin(val_ids)]
    return {"fit": set(fit_ids), "val": val_ids,
            "hold": set(hold_pool.sample(min(n_hold, len(hold_pool)), random_state=4)),
            "ce": set(rest2.sample(min(n_aux, len(rest2)), random_state=2))}
