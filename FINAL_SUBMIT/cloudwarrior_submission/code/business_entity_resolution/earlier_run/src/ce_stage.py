"""Phase 6: cross-encoder + stage 3 (variant V2).

1. Fine-tune the cross-encoder on the 'ce' entities (disjoint from fit and val).
2. Score the uncertain band (lo < V1 stage-1 p1 < hi) of fit and val pairs.
3. Stage 3 = V1 stage-2 features + cross-encoder features, trained on fit, decision rule chosen on validation.
Writes {BER_ARTIFACTS}/models/ce/ (fine-tuned model), {BER_ARTIFACTS}/models/V2/, <results>/ce_summary.json
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from ber.config import CODE_ROOT, V2  # noqa: E402
from ber.crossenc import CE_FEATURES, auc, ce_features, load, record_texts, score, train_ce  # noqa: E402
from ber.featurize import target_table  # noqa: E402
from ber.genfeat import target_T  # noqa: E402
from ber.modeling import PARAMS, evaluate, predict, save_bundle, train  # noqa: E402
from train import load as load_part, score_fixed, sib  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))


def texts(df: pd.DataFrame, s1: pd.DataFrame, tgs: dict):
    """(Source-1 texts, target texts) for rows with qid, country, trow."""
    q = s1.loc[df.qid.values]
    a = record_texts(q.name_raw.values, q.addr_n.fillna("").values)
    b = [None] * len(df)
    for c, tg in tgs.items():
        m = np.flatnonzero((df.country == c).values)
        if len(m):
            rows = tg.iloc[df.trow.values[m]]
            for j, s in zip(m, record_texts(rows.name_raw.values, rows.addr_n.fillna("").values)):
                b[j] = s
    return a, b


def main():
    """Train the cross-encoder, score uncertain fit/val pairs, train and validate stage 3."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(CODE_ROOT / "model" / "multilingual_minilm"))
    ap.add_argument("--lo", type=float, default=0.005)
    ap.add_argument("--hi", type=float, default=0.995)
    ap.add_argument("--max-minutes", type=float, default=120)
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet", columns=["entity_id", "name_raw", "addr_n"]) \
        .set_index("entity_id")
    countries = sorted(f.stem.split("_", 1)[1] for f in (V2 / "feat").glob("fit_*.parquet"))
    tgs = {c: target_table("train", c)[["name_raw", "addr_n", "gidx"]] for c in countries}

    ce_dir = V2 / "models" / "ce"
    ce = pd.concat([pd.read_parquet(f).assign(country=f.stem.split("_", 1)[1])
                    for f in sorted((V2 / "feat").glob("ce_*.parquet"))], ignore_index=True)
    if len(ce) > args.max_pairs:
        ce = ce.sample(args.max_pairs, random_state=0).reset_index(drop=True)
    if not (ce_dir / "config.json").exists():
        a, b = texts(ce, s1, tgs)
        log(f"CE training pairs: {len(ce):,} (positives {int(ce.label.sum()):,})")
        stats = train_ce(args.model, ce_dir, a, b, ce.label.values.astype(np.float32),
                         max_minutes=args.max_minutes, log=log)
        json.dump(stats, open(RESULTS / "ce_train.json", "w"), indent=2)
    tok, model = load(ce_dir)

    band_scores = {}
    for part in ("fit", "val", "hold"):
        p1 = pd.read_parquet(V2 / "feat" / f"p1_{part}.parquet")
        band = ((p1.p1 > args.lo) & (p1.p1 < args.hi)).values
        a, b = texts(p1[band], s1, tgs)
        t1 = time.time()
        sc = score(model, tok, a, b)
        log(f"CE scored {part} band: {band.sum():,} of {len(p1):,} pairs in {time.time() - t1:.0f}s "
            f"({band.sum() / max(time.time() - t1, 1e-6):.0f} pairs/s), AUC {auc(p1.label.values[band], sc):.4f}")
        band_scores[part] = (p1, band, sc)
    del model
    import torch
    torch.cuda.empty_cache()

    fit, val, hold = load_part("fit"), load_part("val"), load_part("hold")
    for d, part in ((fit, "fit"), (val, "val"), (hold, "hold")):
        p1 = band_scores[part][0]
        if not (np.array_equal(p1.qid.values, d.qid.values) and np.array_equal(p1.t.values, d.t.values)):
            sys.exit(f"STOP: p1_{part} rows do not align with {part} features")
        d["qkey"] = p1.qkey.values
    truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
    country = val.drop_duplicates("qid").set_index("qid").country
    Ts = {c: target_T(target_table("train", c)) for c in countries}
    v1 = json.load(open(V2 / "models" / "V1" / "bundle.json"))
    f2 = v1["stage2_features"]
    f1 = v1["stage1_features"]
    X = {}
    for d, part in ((fit, "fit"), (val, "val"), (hold, "hold")):
        p1, band, sc = band_scores[part]
        s = sib(d, p1.p1.values, Ts, True)
        cf = ce_features(d.qkey.values, band, sc)
        cf.index = d.index
        X[part] = pd.concat([d[f1 + (["qid", "label"] if part == "fit" else [])], s, cf], axis=1)
        del s, cf
    slim = ["qid", "t", "label", "qkey", "n_true", "country"]
    val, hold = val[slim].copy(), hold[slim].copy()  # free the full feature tables before stage-3 training
    del fit, band_scores
    import gc
    gc.collect()
    f3 = f2 + CE_FEATURES
    b3 = train(X["fit"], f3)
    p3 = predict(b3, X["val"], f3)
    r3 = evaluate(val, p3, truth_n, country)
    log(f"V2 stage 3 (with cross-encoder): F0.5 {r3['macro_f05']:.5f} P {r3['precision']:.4f} R {r3['recall']:.4f} "
        f"({r3['rule']} {r3['param']} excl={r3['excl']})  vs V1 {v1['val']['macro_f05']:.5f}")
    rh = score_fixed(hold, predict(b3, X["hold"], f3), {"rule": r3["rule"], "param": r3["param"], "excl": r3["excl"]})
    log(f"V2 HOLDOUT (untouched, rule fixed on val): F0.5 {rh['macro_f05']:.5f}  vs V1 {v1['holdout']['macro_f05']:.5f}")
    out = V2 / "models" / "V2"
    out.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        shutil.copy(V2 / "models" / "V1" / f"stage1_fold{k}.json", out / f"stage1_fold{k}.json")
    b3.save_model(out / "stage2.json")
    pd.Series(b3.get_score(importance_type="gain")).sort_values(ascending=False).to_csv(RESULTS / "importance_V2.csv")
    meta = {"variant": "V2", "stage1_features": f1, "stage2_features": f3, "sib_extra": True,
            "stage1_best_iterations": v1["stage1_best_iterations"], "stage2_best_iteration": b3.best_iteration,
            "policy": {"rule": r3["rule"], "param": r3["param"], "excl": r3["excl"]}, "val": r3, "holdout": rh,
            "competition_density_train": v1["competition_density_train"], "xgb_params": PARAMS,
            "ce": {"model_dir": str(ce_dir), "lo": args.lo, "hi": args.hi, "features": CE_FEATURES}}
    save_bundle(out, meta)
    pd.DataFrame({"qid": val.qid, "t": val.t, "label": val.label, "country": val.country, "p_V2": p3}) \
        .to_parquet(RESULTS / "val_pred_V2.parquet", index=False)
    json.dump({"V2": r3, "V2_holdout": rh, "runtime_s": round(time.time() - t0)}, open(RESULTS / "ce_summary.json", "w"), indent=2,
              default=float)
    log(f"ce phase done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
