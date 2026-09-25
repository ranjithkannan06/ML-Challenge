"""Re-create and save the validated Stage-2 models (experiment stage2_001, "+ Number + Sibling").

stage2_001 measured the recipe but did not persist models. This reruns the identical code path, data and
seeds, saves the two Stage-1 fold models and the Stage-2 model, reuses the decision rule selected in
stage2_001 (no re-tuning), and refuses to save if validation macro F0.5 does not reproduce.

python src/scripts/stage2_train_production.py --source-exp stage2_001 --exp-id stage2_test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
import stage2_experiment as S  # noqa: E402
from ber.config import V2  # noqa: E402
from ber.numfeat import NUM_FEATURES  # noqa: E402
from ber.sibling import SIB_FEATURES, sibling_features  # noqa: E402
from ber.strfeat import FEATURES  # noqa: E402

VARIANT = "+ Number + Sibling"


def main():
    """Train, verify reproduction on validation, and save models + schema + policy."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-exp", default="stage2_001")
    ap.add_argument("--exp-id", default="stage2_test")
    ap.add_argument("--exp-root", default=str(V2.parent / "experiments"))
    ap.add_argument("--tolerance", type=float, default=0.001)
    args = ap.parse_args()
    root = Path(args.exp_root)
    src = pd.read_csv(root / args.source_exp / "comparison.csv").set_index("experiment").loc[VARIANT]
    out = root / args.exp_id / "models"
    if out.exists():
        sys.exit(f"{out} exists; experiments are never overwritten")
    out.mkdir(parents=True)
    policy = {"rule": src["rule"], "param": float(src["param"]), "excl": bool(src["excl"])}
    print(f"reproducing {args.source_exp} / {VARIANT}: expected val F0.5 {src['macro_f05']:.5f}, policy {policy}")

    t0 = time.time()
    fit, val = S.load_features()
    s1 = pd.read_parquet(V2 / "norm" / "train_source1.parquet").set_index("entity_id")
    fit, Tf = S.attach_records(fit, s1)
    val, Tv = S.attach_records(val, s1)
    for d in (fit, val):
        d["qkey"] = pd.factorize(d.qid)[0]
    truth_n = val.drop_duplicates("qid").set_index("qid").n_true.fillna(0).astype(int)

    f1 = FEATURES + NUM_FEATURES
    oof, pv, iters, folds = S.oof_stage(fit, val, f1, return_models=True)
    fs = sibling_features(fit.assign(p1=oof), Tf)
    vs = sibling_features(val.assign(p1=pv), Tv)
    f2 = f1 + SIB_FEATURES
    fit2 = pd.concat([fit[f1 + ["qid", "label"]], fs], axis=1)
    val2 = pd.concat([val[f1], vs], axis=1)
    stage2 = S.train(fit2, f2)
    p2 = S.predict(stage2, val2, f2)
    m = S.decide(val, p2, policy["rule"], policy["param"], policy["excl"])
    es = S.entity_scores(val, m, truth_n)
    f05 = float(es.f.mean())
    diff = f05 - float(src["macro_f05"])
    print(f"reproduced val F0.5 {f05:.5f} (diff {diff:+.5f}); stage1 iters {iters}, stage2 iter {stage2.best_iteration}")
    if abs(diff) > args.tolerance:
        sys.exit(f"reproduction failed (|diff| > {args.tolerance}); models NOT saved")

    for k, b in enumerate(folds):
        b.save_model(out / f"stage1_fold{k}.json")
    stage2.save_model(out / "stage2.json")
    meta = {"source_experiment": args.source_exp, "variant": VARIANT, "policy": policy,
            "stage1_features": f1, "stage2_features": f2, "n_base": len(FEATURES), "n_number": len(NUM_FEATURES),
            "n_sibling": len(SIB_FEATURES), "stage1_best_iterations": iters, "stage2_best_iteration": stage2.best_iteration,
            "val_f05_expected": float(src["macro_f05"]), "val_f05_reproduced": f05,
            "val_precision": float(es.prec.mean()), "val_recall": float(es.rec.mean()),
            "train_entities": int(fit.qid.nunique()), "val_entities": int(val.qid.nunique()),
            "competition_density_train": 300000 / 2206821,
            "competition_density_note": "fit/val competition features came from a retrieval run over 300,000 of "
                                        "2,206,821 train Source-1 entities; inference must match this density",
            "xgb_params": S.PARAMS, "code_hash": S.code_hash(), "runtime_s": round(time.time() - t0),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(out / "stage2_bundle.json", "w"), indent=2)
    print(f"saved to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
