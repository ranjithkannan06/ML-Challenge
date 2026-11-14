"""Phase 5: train and validate the XGBoost variants on the full-density features.

V1 (new architecture): stage 1 = base 47 + number 19 + v3 26 features (2 out-of-fold models)
                       -> 19 sibling features -> stage 2
V0 (reference = the LB 0.943 recipe on the same data): base + number -> 17 sibling -> stage 2
Every variant's decision rule is chosen on validation only; validation entities are never trained on.
Writes {BER_ARTIFACTS}/models/<variant>/, p1 tables for the cross-encoder phase, and <results>/train_summary.json
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import V2  # noqa: E402
from ber.featurize import target_table  # noqa: E402
from ber.genfeat import target_T  # noqa: E402
from ber.modeling import PARAMS, decide, entity_scores, evaluate, oof_stage, predict, save_bundle, train  # noqa: E402
from ber.pairfeat import STAGE1_V0, STAGE1_V1  # noqa: E402
from ber.sibling import SIB3_FEATURES, SIB_FEATURES, sibling_features  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))


def load(part: str) -> pd.DataFrame:
    """All countries of one feature part, with a country column."""
    dfs = []
    for f in sorted((V2 / "feat").glob(f"{part}_*.parquet")):
        d = pd.read_parquet(f)
        d["country"] = f.stem.split("_", 1)[1]
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def sib(d: pd.DataFrame, p: np.ndarray, Ts: dict, extra: bool) -> pd.DataFrame:
    """Sibling features per country (target arrays are per country)."""
    out = []
    for c, T in Ts.items():
        m = (d.country == c).values
        if not m.any():
            continue
        x = pd.DataFrame({"qkey": d.qkey.values[m], "t": d.t.values[m], "is_s3": d.is_s3.values[m], "p1": p[m],
                          "trow": d.trow.values[m]}, index=d.index[m])
        out.append(sibling_features(x, T, extra=extra))
    return pd.concat(out).loc[d.index]


def score_fixed(d: pd.DataFrame, p: np.ndarray, policy: dict) -> dict:
    """Official macro F0.5 of a FIXED decision rule (holdout: nothing is chosen on it)."""
    tn = d.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
    es = entity_scores(d, decide(d, p, policy["rule"], policy["param"], policy["excl"]), tn)
    cty = d.drop_duplicates("qid").set_index("qid").country
    out = {"macro_f05": float(es.f.mean()), "precision": float(es.prec.mean()), "recall": float(es.rec.mean()),
           "entities": int(len(tn))}
    for c in sorted(cty.unique()):
        out[f"f05_{c}"] = float(es.f[cty.loc[es.index].values == c].mean())
    return out


def density() -> float:
    """Share of train Source-1 entities present in the exclusivity context (retrieval coverage x context drop)."""
    import pyarrow.parquet as pq
    import torch
    n_total = pq.ParquetFile(V2 / "norm" / "train_source1.parquet").metadata.num_rows
    n_q = sum(len(torch.load(f)["q_ids"]) for f in (V2 / "cand").glob("train_all_*.pt"))
    ctx = V2 / "feat" / "context.json"
    dropped = json.load(open(ctx))["dropped_entities"] if ctx.exists() else 0
    return (n_q - dropped) / n_total


def main():
    """Train V1 and V0, evaluate on validation, save models and p1 tables."""
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    fit, val, hold = load("fit"), load("val"), load("hold")
    for d in (fit, val, hold):
        d["qkey"] = pd.factorize(d.qid)[0]
    truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
    country = val.drop_duplicates("qid").set_index("qid").country
    Ts = {c: target_T(target_table("train", c)) for c in sorted(fit.country.unique())}
    d_train = density()
    cand_recall = float(val.label.sum() / max(truth_n.sum(), 1))
    info = {"fit_entities": int(fit.qid.nunique()), "fit_pairs": len(fit), "val_entities": int(val.qid.nunique()),
            "val_pairs": len(val), "val_candidate_recall": cand_recall, "competition_density_train": d_train}
    print(json.dumps(info), flush=True)
    summary = {"info": info, "variants": {}}

    variants = (("V1", STAGE1_V1, True), ("V0", STAGE1_V0, False))
    if os.environ.get("BER_SKIP_V0") == "1":  # V0 is only a reference (old feature set); skip it when time is short
        variants = variants[:1]
    for name, f1, extra in variants:
        t1 = time.time()
        oof, pv, folds = oof_stage(fit, val, f1)
        r1 = evaluate(val, pv, truth_n, country)
        print(f"{name} stage 1: F0.5 {r1['macro_f05']:.5f}  {time.time() - t1:.0f}s", flush=True)
        fs, vs = sib(fit, oof, Ts, extra), sib(val, pv, Ts, extra)
        f2 = f1 + (SIB3_FEATURES if extra else SIB_FEATURES)
        # sibling columns are added in place (no 2nd copy of the multi-GB fit table: peak RAM)
        for c in fs.columns:
            fit[c] = fs[c].values
        for c in vs.columns:
            val[c] = vs[c].values
        del fs, vs
        gc.collect()
        fit2, val2 = fit, val
        b2 = train(fit2, f2)
        p2 = predict(b2, val2, f2)
        r2 = evaluate(val, p2, truth_n, country)
        print(f"{name} stage 2: F0.5 {r2['macro_f05']:.5f} P {r2['precision']:.4f} R {r2['recall']:.4f} "
              f"({r2['rule']} {r2['param']} excl={r2['excl']})  {time.time() - t1:.0f}s", flush=True)
        ph1 = np.mean([predict(b, hold, f1) for b in folds], axis=0)
        ph2 = predict(b2, pd.concat([hold[f1], sib(hold, ph1, Ts, extra)], axis=1), f2)
        rh = score_fixed(hold, ph2, {"rule": r2["rule"], "param": r2["param"], "excl": r2["excl"]})
        print(f"{name} HOLDOUT (untouched, rule fixed on val): F0.5 {rh['macro_f05']:.5f}", flush=True)
        out = V2 / "models" / name
        out.mkdir(parents=True, exist_ok=True)
        for k, b in enumerate(folds):
            b.save_model(out / f"stage1_fold{k}.json")
        b2.save_model(out / "stage2.json")
        imp = pd.Series(b2.get_score(importance_type="gain")).sort_values(ascending=False)
        imp.to_csv(RESULTS / f"importance_{name}.csv")
        meta = {"variant": name, "stage1_features": f1, "stage2_features": f2, "sib_extra": extra,
                "stage1_best_iterations": [b.best_iteration for b in folds], "stage2_best_iteration": b2.best_iteration,
                "policy": {"rule": r2["rule"], "param": r2["param"], "excl": r2["excl"]},
                "val_stage1": r1, "val": r2, "holdout": rh, "competition_density_train": d_train, "xgb_params": PARAMS, "ce": None}
        save_bundle(out, meta)
        summary["variants"][name] = {"stage1": r1, "stage2": r2, "holdout": rh}
        pd.DataFrame({"qid": val.qid, "t": val.t, "label": val.label, "country": val.country, f"p_{name}": p2}) \
            .to_parquet(RESULTS / f"val_pred_{name}.parquet", index=False)
        if name == "V1":  # inputs of the cross-encoder / stage-3 phase
            keep = ["qid", "t", "trow", "country", "label", "qkey", "is_s3"]
            fit[keep].assign(p1=oof).to_parquet(V2 / "feat" / "p1_fit.parquet", index=False)
            val[keep].assign(p1=pv).to_parquet(V2 / "feat" / "p1_val.parquet", index=False)
            hold[keep].assign(p1=ph1).to_parquet(V2 / "feat" / "p1_hold.parquet", index=False)
        del oof, pv, folds, fit2, val2, b2, ph1, ph2
        gc.collect()
        json.dump(summary, open(RESULTS / "train_summary.json", "w"), indent=2, default=float)
    print(f"train phase done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
