"""Phase: cross-encoders + stage 3 (variant V2), layer 2d/2e.

1. Fine-tune every configured cross-encoder (and seed) on the 'ce' entities (disjoint from fit / val / hold).
2. Score the pairs each model sees: uncertain stage-1 band (lo < p1 < hi) OR the entity's top-k stage-1 candidates.
3. Stage 3 = V1 stage-2 features + every cross-encoder's score/gap/rank, trained on fit; decision rule chosen on
   validation; untouched holdout scored once.
Models must be MIT / Apache-2.0 and <= 8B parameters (e.g. Multilingual-MiniLM-L12 MIT, mdeberta-v3-base MIT,
BAAI/bge-reranker-v2-m3 Apache-2.0).
Writes {BER_ARTIFACTS}/models/ce_<name>_s<seed>/, {BER_ARTIFACTS}/models/V2/, <results>/ce_summary.json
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
from ber.crossenc import CE_FEATURES, auc, band_mask, ce_features, load, prefixed, record_texts, score, train_ce  # noqa: E402
from ber.featurize import target_table  # noqa: E402
from ber.genfeat import target_T  # noqa: E402
from ber.modeling import PARAMS, evaluate, predict, save_bundle, train  # noqa: E402
from train import load as load_part, score_fixed, sib  # noqa: E402

RESULTS = Path(os.environ.get("BER_RESULTS", str(V2.parent / "results")))
DEFAULT_MODELS = json.dumps([{"name": "minilm", "base": str(CODE_ROOT / "model" / "multilingual_minilm")}])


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
    """Train every configured cross-encoder, score the fit/val/hold bands, train and validate stage 3 (V2)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help='JSON list of {"name", "base"}; base = local dir or Hugging Face id (MIT / Apache-2.0 only)')
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--lo", type=float, default=0.005)
    ap.add_argument("--hi", type=float, default=0.995)
    ap.add_argument("--top-k", type=int, default=0, help="also score each entity's top-k stage-1 candidates")
    ap.add_argument("--max-minutes", type=float, default=120, help="training cap per model and seed")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    models = json.loads(args.models)
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet", columns=["entity_id", "name_raw", "addr_n"]) \
        .set_index("entity_id")
    countries = sorted(f.stem.split("_", 1)[1] for f in (V2 / "feat").glob("fit_*.parquet"))
    tgs = {c: target_table("train", c)[["name_raw", "addr_n", "gidx"]] for c in countries}
    ce = pd.concat([pd.read_parquet(f).assign(country=f.stem.split("_", 1)[1])
                    for f in sorted((V2 / "feat").glob("ce_*.parquet"))], ignore_index=True)
    if len(ce) > args.max_pairs:
        ce = ce.sample(args.max_pairs, random_state=0).reset_index(drop=True)

    p1s = {part: pd.read_parquet(V2 / "feat" / f"p1_{part}.parquet") for part in ("fit", "val", "hold")}
    bands = {part: band_mask(d.qkey.values, d.p1.values, args.lo, args.hi, args.top_k) for part, d in p1s.items()}
    band_texts = {part: texts(p1s[part][bands[part]], s1, tgs) for part in p1s}
    ce_scores, used = {part: [] for part in p1s}, []
    import torch
    for m in models:
        for seed in range(args.seeds):
            name = f"{m['name']}_s{seed}"
            ce_dir = V2 / "models" / f"ce_{name}"
            if not (ce_dir / "config.json").exists():
                a, b = texts(ce, s1, tgs)
                log(f"CE {name}: training on {len(ce):,} pairs (positives {int(ce.label.sum()):,}), base {m['base']}")
                stats = train_ce(m["base"], ce_dir, a, b, ce.label.values.astype(np.float32), bs=args.batch,
                                 max_minutes=args.max_minutes, log=log, seed=seed)
                stats["base_model"] = m["base"]
                json.dump(stats, open(RESULTS / f"ce_train_{name}.json", "w"), indent=2)
            tok, model = load(ce_dir)
            for part in p1s:
                a, b = band_texts[part]
                t1 = time.time()
                sc = score(model, tok, a, b)
                lab = p1s[part].label.values[bands[part]]
                log(f"CE {name} scored {part}: {bands[part].sum():,} of {len(p1s[part]):,} pairs in {time.time() - t1:.0f}s, "
                    f"AUC {auc(lab, sc):.4f}")
                ce_scores[part].append(sc)
            used.append({"name": name, "dir": str(ce_dir), "prefix": f"{name}_"})
            del model
            torch.cuda.empty_cache()

    fit, val, hold = load_part("fit"), load_part("val"), load_part("hold")
    for d, part in ((fit, "fit"), (val, "val"), (hold, "hold")):
        p1 = p1s[part]
        if not (np.array_equal(p1.qid.values, d.qid.values) and np.array_equal(p1.t.values, d.t.values)):
            sys.exit(f"STOP: p1_{part} rows do not align with {part} features")
        d["qkey"] = p1.qkey.values
    truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)
    country = val.drop_duplicates("qid").set_index("qid").country
    Ts = {c: target_T(target_table("train", c)) for c in countries}
    v1 = json.load(open(V2 / "models" / "V1" / "bundle.json"))
    f2 = v1["stage2_features"]
    f1 = v1["stage1_features"]
    ce_cols = [f"{u['prefix']}{c}" for u in used for c in CE_FEATURES]
    X = {}
    for d, part in ((fit, "fit"), (val, "val"), (hold, "hold")):
        s = sib(d, p1s[part].p1.values, Ts, True)
        cfs = []
        for u, sc in zip(used, ce_scores[part]):
            cf = prefixed(ce_features(d.qkey.values, bands[part], sc), u["prefix"])
            cf.index = d.index
            cfs.append(cf)
        X[part] = pd.concat([d[f1 + (["qid", "label"] if part == "fit" else [])], s] + cfs, axis=1)
        del s, cfs
    slim = ["qid", "t", "label", "qkey", "n_true", "country"]
    val, hold = val[slim].copy(), hold[slim].copy()  # free the full feature tables before stage-3 training
    del fit, ce_scores
    import gc
    gc.collect()
    f3 = f2 + ce_cols
    b3 = train(X["fit"], f3)
    p3 = predict(b3, X["val"], f3)
    r3 = evaluate(val, p3, truth_n, country)
    log(f"V2 stage 3 ({len(used)} cross-encoder(s)): F0.5 {r3['macro_f05']:.5f} P {r3['precision']:.4f} "
        f"R {r3['recall']:.4f} ({r3['rule']} {r3['param']} excl={r3['excl']})  vs V1 {v1['val']['macro_f05']:.5f}")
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
            "ce": {"lo": args.lo, "hi": args.hi, "top_k": args.top_k, "models": used, "features": CE_FEATURES}}
    save_bundle(out, meta)
    pd.DataFrame({"qid": val.qid, "t": val.t, "label": val.label, "country": val.country, "p_V2": p3}) \
        .to_parquet(RESULTS / "val_pred_V2.parquet", index=False)
    json.dump({"V2": r3, "V2_holdout": rh, "cross_encoders": used, "runtime_s": round(time.time() - t0)},
              open(RESULTS / "ce_summary.json", "w"), indent=2, default=float)
    log(f"ce phase done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
