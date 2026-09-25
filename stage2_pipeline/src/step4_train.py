"""Train the GPU XGBoost pair model and pick the decision policy on validation.

python src/step4_train.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.decide import (exclusive, macro_f05, select_expected_f,  # noqa: E402
                                                      select_threshold)
from ber.config import DATA, MODELS, V2  # noqa: E402
from ber.featurize import TargetIds  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402



def load(part):
    """Concatenate all feature parquet files of one part (fit or val)."""
    return pd.concat([pd.read_parquet(f) for f in sorted((V2 / "feat").glob(f"{part}_*.parquet"))],
                     ignore_index=True)


def truth_frame(val: pd.DataFrame) -> pd.DataFrame:
    """Ground-truth match counts and true pairs for the validation entities."""
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str).fillna("")
    g = gt[gt.source1_entity_id.isin(set(val.qid))]
    e = g.assign(tid=g.matched_entity_ids.str.split(",")).explode("tid")
    e = e[e.tid != ""]
    tr = pd.DataFrame({"qid": g.source1_entity_id.values,
                       "n_true": g.matched_entity_ids.map(lambda s: len([x for x in s.split(",") if x])).values})
    tr.attrs["pairs"] = pd.DataFrame({"qid": e.source1_entity_id.values, "tid": e.tid.values})
    return tr


def evaluate(val, truth, col="p"):
    """Score every decision rule on validation with the official macro F0.5."""
    rows = []
    for excl in (False, True):
        d = exclusive(val, col) if excl else val
        for thr in np.arange(0.3, 0.96, 0.05):
            s = select_threshold(d, thr, col)
            rows.append({"rule": "thr", "param": round(float(thr), 2), "excl": excl,
                         **macro_f05(s[["qid", "tid"]], truth)})
        for floor in (0.02, 0.05, 0.1, 0.2):
            s = select_expected_f(d, col, floor)
            rows.append({"rule": "expF", "param": floor, "excl": excl, **macro_f05(s[["qid", "tid"]], truth)})
    return pd.DataFrame(rows).sort_values("f05", ascending=False)


def main():
    """Train the GPU XGBoost pair model and save the best decision policy."""
    t0 = time.time()
    fit, val = load("fit"), load("val")
    print(f"fit {len(fit):,} pairs ({fit.label.mean():.3f} pos), val {len(val):,} pairs", flush=True)
    params = {"objective": "binary:logistic", "eval_metric": "logloss", "device": "cuda",
              "tree_method": "hist", "max_depth": 9, "eta": 0.08, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 5, "max_bin": 256}
    dfit = xgb.QuantileDMatrix(fit[FEATURES], fit.label)
    dval = xgb.DMatrix(val[FEATURES], val.label)
    del fit
    bst = xgb.train(params, dfit, num_boost_round=1500, evals=[(dval, "val")],
                    early_stopping_rounds=60, verbose_eval=100)
    MODELS.mkdir(exist_ok=True)
    bst.save_model(MODELS / "v2_xgb.json")
    val["p"] = bst.predict(dval, iteration_range=(0, bst.best_iteration + 1))
    val["qkey"] = pd.factorize(val.qid)[0]
    tid = TargetIds("train")
    val["tid"] = tid.ids(val.t.values)
    truth = truth_frame(val)
    res = evaluate(val, truth)
    print(res.head(15).to_string(index=False))
    best = res.iloc[0].to_dict()
    json.dump({k: (v if not isinstance(v, (np.floating, np.bool_)) else v.item()) for k, v in best.items()},
              open(V2 / "policy.json", "w"), indent=2)
    val[["qid", "tid", "t", "qi", "p", "label"]].to_parquet(V2 / "val_pred.parquet", index=False)
    imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
    print(imp.head(20).round(1).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
