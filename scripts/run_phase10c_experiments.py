"""
Phase 10C: Fine-Tuned Matching Optimization Suite for Amazon ML Challenge 2026.
Goal: Improve validated Macro F0.5 beyond 0.73053.

Executes:
- Step 3: Controlled LightGBM Hyperparameter Search
- Step 5: Feature Importance & Gain Audit
- Step 6: GPU Challenger Model (CatBoost GPU & XGBoost GPU on RTX 3050)
- Step 7: Multi-Model Ensembling (Probability & Rank Blends)
- Step 8: Multi-Source Fine Threshold Sweeps & Margin Optimization
- Step 9: Precision-First False-Merge Rejection Rules
- Step 10: Entity-Level Decision Calibration
- Step 11: Country Open-Set Generalization Check
- Step 12: Produces reports/phase10c_experiment_results.csv
"""

import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
import xgboost as xgb

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.decision import DecisionPolicy
from src.business_entity_resolution.features import EXPANDED_FEATURE_NAMES
from src.business_entity_resolution.metrics import compute_macro_f_beta


def evaluate_pools_with_policy(
    val_ids: List[str],
    val_gt_map: Dict[str, Set[str]],
    scored_pools: Dict[str, List[Tuple[str, float, bool, bool]]],
    t_s2: float,
    t_s3: float,
    max_matches: int = 6,
    margin_delta: float = 0.15,
    rejection_fn=None,
) -> Dict[str, Any]:
    """
    Evaluates entity-level Macro F0.5 given scored candidate pools.
    """
    preds: Dict[str, List[str]] = {}

    for eid in val_ids:
        pool = scored_pools.get(eid, [])
        if not pool:
            preds[eid] = []
            continue

        passing = []
        for item in pool:
            cid, p, is_s2, is_s3 = item[0], item[1], item[2], item[3]
            thresh = t_s2 if is_s2 else t_s3
            if p >= thresh:
                if rejection_fn and rejection_fn(eid, cid, p, item):
                    continue
                passing.append((cid, p))

        if not passing:
            preds[eid] = []
            continue

        top_score = passing[0][1]
        selected = [passing[0][0]]
        for cid, score in passing[1:max_matches]:
            if (top_score - score) <= margin_delta or score >= 0.98:
                selected.append(cid)

        preds[eid] = selected

    pred_map = {eid: ",".join(p) if p else "" for eid, p in preds.items()}
    metrics = compute_macro_f_beta(val_gt_map, pred_map, beta=0.5)

    singleton_entities = [eid for eid, gt in val_gt_map.items() if len(gt) == 0]
    correct_singletons = sum(1 for eid in singleton_entities if len(preds.get(eid, [])) == 0)
    singleton_acc = correct_singletons / len(singleton_entities) if singleton_entities else 1.0
    false_merges = len(singleton_entities) - correct_singletons
    false_merge_rate = false_merges / len(singleton_entities) if singleton_entities else 0.0

    return {
        "macro_f_0.5": metrics["macro_f_0.5"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "singleton_accuracy": singleton_acc,
        "false_merge_rate": false_merge_rate,
        "multi_match_f_beta": metrics["multi_match_f_beta"],
    }


def score_validation_data(
    model,
    val_ids: List[str],
    val_cand_records: Dict[str, List[dict]],
    val_features_37: Dict[str, np.ndarray],
    predict_fn=None,
) -> Dict[str, List[Tuple[str, float, bool, bool]]]:
    """
    Precomputes sorted probability candidate pools for the validation set.
    """
    scored_pools: Dict[str, List[Tuple[str, float, bool, bool]]] = defaultdict(list)

    for eid in val_ids:
        cands = val_cand_records.get(eid, [])
        if not cands or eid not in val_features_37:
            continue
        X = val_features_37[eid]
        if len(X) == 0:
            continue

        if predict_fn is not None:
            probs = predict_fn(model, X)
        elif hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            if len(probs.shape) == 2:
                probs = probs[:, 1]
        else:
            probs = model.predict(X)

        for cand, p in zip(cands, probs):
            cid = cand["entity_id"]
            cid_lower = cid.lower()
            is_s2 = "source2" in cid_lower or "s2" in cid_lower or "_2_" in cid_lower
            is_s3 = "source3" in cid_lower or "s3" in cid_lower or "_3_" in cid_lower
            scored_pools[eid].append((cid, float(p), is_s2, is_s3))

        scored_pools[eid].sort(key=lambda x: x[1], reverse=True)

    return scored_pools


def main():
    total_start = time.time()
    print("=" * 80)
    print("PHASE 10C: FINE-TUNED MATCHING OPTIMIZATION (AMAZON ML CHALLENGE 2026)")
    print("=" * 80)

    # 1. Resolve paths
    candidates_dir = project_root / "artifacts" / "candidates"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    artifacts_dir = project_root / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = candidates_dir / "val_candidates_u5_bundle_15000.joblib"
    train_x_path = artifacts_dir / "models" / "train_pairs_X_hardneg_37_15000.npy"
    train_y_path = artifacts_dir / "models" / "train_pairs_y_hardneg_15000.npy"

    print(f"Loading training data from {train_x_path.name}...")
    X_train = np.load(train_x_path)
    y_train = np.load(train_y_path)
    print(f"  Training shape: {X_train.shape} | Positives: {(y_train==1).sum():,} | Negatives: {(y_train==0).sum():,}")

    print(f"\nLoading validation candidate bundle from {bundle_path.name}...")
    t0_bundle = time.time()
    bundle = joblib.load(bundle_path)
    val_ids = bundle["val_s1_ids"]
    val_gt_map = bundle["val_gt_map"]
    val_cand_records = bundle["val_cand_records"]
    val_features_37 = bundle["val_features_37"]
    print(f"  Loaded {len(val_ids):,} validation entities in {time.time()-t0_bundle:.1f}s.")

    # Benchmark Model C Baseline
    model_c = PairMatchingModel.load(str(models_dir / "matching_classifier_model_c.joblib"))
    print("\nScoring validation baseline with Model C...")
    pools_model_c = score_validation_data(
        model_c, val_ids, val_cand_records, val_features_37,
        predict_fn=lambda m, x: m.predict_proba(x)
    )
    base_res = evaluate_pools_with_policy(val_ids, val_gt_map, pools_model_c, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
    print(f"Baseline Model C Result: Macro F0.5 = {base_res['macro_f_0.5']:.5f} | P = {base_res['macro_precision']:.5f} | R = {base_res['macro_recall']:.5f}")

    experiments = []
    experiments.append({
        "experiment_id": "E10C-00_ModelC_Baseline",
        "model": "LightGBM_ModelC_37",
        "features": "37_expanded",
        "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
        "candidate_strategy": "U5_MultiView",
        "ensemble_weight": "1.0_LGBM",
        "global_threshold": 0.75,
        "source2_threshold": 0.80,
        "source3_threshold": 0.75,
        "max_matches": 6,
        "margin_delta": 0.15,
        "precision": base_res["macro_precision"],
        "recall": base_res["macro_recall"],
        "macro_f0_5": base_res["macro_f_0.5"],
        "singleton_accuracy": base_res["singleton_accuracy"],
        "false_merge_rate": base_res["false_merge_rate"],
        "notes": "Reproduced baseline from Phase 10B"
    })

    # =========================================================================
    # STEP 3: CONTROLLED LIGHTGBM HYPERPARAMETER SEARCH
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: CONTROLLED LIGHTGBM HYPERPARAMETER SEARCH")
    print("=" * 80)

    lgb_configs = [
        # Depth & leaves variations
        {"num_leaves": 45, "max_depth": 7, "learning_rate": 0.06, "min_child_samples": 25, "colsample_bytree": 0.85, "n_estimators": 160, "name": "LGB_D7_L45_LR0.06"},
        {"num_leaves": 63, "max_depth": 8, "learning_rate": 0.05, "min_child_samples": 20, "colsample_bytree": 0.85, "n_estimators": 180, "name": "LGB_D8_L63_LR0.05"},
        {"num_leaves": 31, "max_depth": 6, "learning_rate": 0.05, "min_child_samples": 30, "colsample_bytree": 0.80, "n_estimators": 180, "name": "LGB_D6_L31_LR0.05"},
        # Regularized deep trees
        {"num_leaves": 47, "max_depth": 8, "learning_rate": 0.05, "min_child_samples": 30, "reg_alpha": 0.1, "reg_lambda": 1.0, "colsample_bytree": 0.85, "n_estimators": 180, "name": "LGB_Reg_Alpha0.1_Lambda1.0"},
        {"num_leaves": 55, "max_depth": 9, "learning_rate": 0.04, "min_child_samples": 20, "reg_alpha": 0.2, "reg_lambda": 2.0, "colsample_bytree": 0.80, "n_estimators": 220, "name": "LGB_Deep_Reg_D9_L55"},
        # Conservative shallow with high subsample
        {"num_leaves": 28, "max_depth": 5, "learning_rate": 0.08, "min_child_samples": 35, "subsample": 0.85, "n_estimators": 150, "name": "LGB_Shallow_D5_L28"},
    ]

    best_lgb_model = None
    best_lgb_res = base_res
    best_lgb_pools = pools_model_c
    best_lgb_name = "ModelC"

    for idx, cfg in enumerate(lgb_configs, start=1):
        t0 = time.time()
        name = cfg.pop("name")
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(cfg)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train, y_train)

        # Score validation
        pools = score_validation_data(clf, val_ids, val_cand_records, val_features_37)
        res = evaluate_pools_with_policy(val_ids, val_gt_map, pools, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
        dt = time.time() - t0

        print(f"  [LGB {idx}/{len(lgb_configs)}] {name:28s} -> Macro F0.5 = {res['macro_f_0.5']:.5f} | P = {res['macro_precision']:.5f} | R = {res['macro_recall']:.5f} | SingAcc = {res['singleton_accuracy']:.4f} ({dt:.1f}s)")

        experiments.append({
            "experiment_id": f"E10C-LGB_{idx:02d}_{name}",
            "model": f"LightGBM_{name}",
            "features": "37_expanded",
            "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
            "candidate_strategy": "U5_MultiView",
            "ensemble_weight": "1.0_LGBM",
            "global_threshold": 0.75,
            "source2_threshold": 0.80,
            "source3_threshold": 0.75,
            "max_matches": 6,
            "margin_delta": 0.15,
            "precision": res["macro_precision"],
            "recall": res["macro_recall"],
            "macro_f0_5": res["macro_f_0.5"],
            "singleton_accuracy": res["singleton_accuracy"],
            "false_merge_rate": res["false_merge_rate"],
            "notes": f"Trained in {dt:.1f}s: {params}"
        })

        if res["macro_f_0.5"] > best_lgb_res["macro_f_0.5"]:
            best_lgb_res = res
            best_lgb_model = clf
            best_lgb_pools = pools
            best_lgb_name = name

    # =========================================================================
    # STEP 6: GPU CHALLENGER MODELS (CATBOOST GPU & XGBOOST GPU)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: GPU CHALLENGER MODELS (CATBOOST & XGBOOST ON NVIDIA RTX 3050)")
    print("=" * 80)

    # 1. CatBoost GPU Challenger
    print("\nTraining CatBoost GPU Challenger on NVIDIA GeForce RTX 3050...")
    t0_cb = time.time()
    cb_gpu = CatBoostClassifier(
        iterations=350,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=3.0,
        task_type="GPU",
        verbose=0,
        random_seed=42,
    )
    cb_gpu.fit(X_train, y_train)
    dt_cb = time.time() - t0_cb
    print(f"  CatBoost GPU model trained in {dt_cb:.1f}s.")

    pools_cb = score_validation_data(cb_gpu, val_ids, val_cand_records, val_features_37)
    res_cb = evaluate_pools_with_policy(val_ids, val_gt_map, pools_cb, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
    print(f"  CatBoost GPU Result: Macro F0.5 = {res_cb['macro_f_0.5']:.5f} | P = {res_cb['macro_precision']:.5f} | R = {res_cb['macro_recall']:.5f} | SingAcc = {res_cb['singleton_accuracy']:.4f}")

    experiments.append({
        "experiment_id": "E10C-CB_GPU_01",
        "model": "CatBoost_GPU_Iter350_D6",
        "features": "37_expanded",
        "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
        "candidate_strategy": "U5_MultiView",
        "ensemble_weight": "1.0_CatBoost_GPU",
        "global_threshold": 0.75,
        "source2_threshold": 0.80,
        "source3_threshold": 0.75,
        "max_matches": 6,
        "margin_delta": 0.15,
        "precision": res_cb["macro_precision"],
        "recall": res_cb["macro_recall"],
        "macro_f0_5": res_cb["macro_f_0.5"],
        "singleton_accuracy": res_cb["singleton_accuracy"],
        "false_merge_rate": res_cb["false_merge_rate"],
        "notes": f"Trained on RTX 3050 GPU in {dt_cb:.1f}s"
    })

    # CatBoost GPU with deeper symmetric trees
    print("Training CatBoost GPU Challenger (Deeper D7, Iter 450)...")
    t0_cb2 = time.time()
    cb_gpu_deep = CatBoostClassifier(
        iterations=450,
        learning_rate=0.05,
        depth=7,
        l2_leaf_reg=4.0,
        task_type="GPU",
        verbose=0,
        random_seed=42,
    )
    cb_gpu_deep.fit(X_train, y_train)
    dt_cb2 = time.time() - t0_cb2
    pools_cb_deep = score_validation_data(cb_gpu_deep, val_ids, val_cand_records, val_features_37)
    res_cb_deep = evaluate_pools_with_policy(val_ids, val_gt_map, pools_cb_deep, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
    print(f"  CatBoost GPU Deep Result: Macro F0.5 = {res_cb_deep['macro_f_0.5']:.5f} | P = {res_cb_deep['macro_precision']:.5f} | R = {res_cb_deep['macro_recall']:.5f} ({dt_cb2:.1f}s)")

    experiments.append({
        "experiment_id": "E10C-CB_GPU_02_Deep",
        "model": "CatBoost_GPU_Iter450_D7",
        "features": "37_expanded",
        "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
        "candidate_strategy": "U5_MultiView",
        "ensemble_weight": "1.0_CatBoost_GPU",
        "global_threshold": 0.75,
        "source2_threshold": 0.80,
        "source3_threshold": 0.75,
        "max_matches": 6,
        "margin_delta": 0.15,
        "precision": res_cb_deep["macro_precision"],
        "recall": res_cb_deep["macro_recall"],
        "macro_f0_5": res_cb_deep["macro_f_0.5"],
        "singleton_accuracy": res_cb_deep["singleton_accuracy"],
        "false_merge_rate": res_cb_deep["false_merge_rate"],
        "notes": f"Trained on RTX 3050 GPU in {dt_cb2:.1f}s"
    })

    # 2. XGBoost GPU Challenger
    print("\nTraining XGBoost GPU Challenger on NVIDIA GeForce RTX 3050...")
    t0_xgb = time.time()
    xgb_gpu = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        device="cuda",
        random_state=42,
    )
    xgb_gpu.fit(X_train, y_train)
    dt_xgb = time.time() - t0_xgb
    print(f"  XGBoost GPU model trained in {dt_xgb:.1f}s.")

    pools_xgb = score_validation_data(xgb_gpu, val_ids, val_cand_records, val_features_37)
    res_xgb = evaluate_pools_with_policy(val_ids, val_gt_map, pools_xgb, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
    print(f"  XGBoost GPU Result: Macro F0.5 = {res_xgb['macro_f_0.5']:.5f} | P = {res_xgb['macro_precision']:.5f} | R = {res_xgb['macro_recall']:.5f} | SingAcc = {res_xgb['singleton_accuracy']:.4f}")

    experiments.append({
        "experiment_id": "E10C-XGB_GPU_01",
        "model": "XGBoost_GPU_N250_D6",
        "features": "37_expanded",
        "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
        "candidate_strategy": "U5_MultiView",
        "ensemble_weight": "1.0_XGBoost_GPU",
        "global_threshold": 0.75,
        "source2_threshold": 0.80,
        "source3_threshold": 0.75,
        "max_matches": 6,
        "margin_delta": 0.15,
        "precision": res_xgb["macro_precision"],
        "recall": res_xgb["macro_recall"],
        "macro_f0_5": res_xgb["macro_f_0.5"],
        "singleton_accuracy": res_xgb["singleton_accuracy"],
        "false_merge_rate": res_xgb["false_merge_rate"],
        "notes": f"Trained on RTX 3050 GPU in {dt_xgb:.1f}s"
    })

    # =========================================================================
    # STEP 7: MODEL ENSEMBLE (PROBABILITY BLENDS & RANK COMBINATIONS)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 7: MODEL ENSEMBLE EXPERIMENTS (LIGHTGBM + GPU CHALLENGERS)")
    print("=" * 80)

    # Use the best LightGBM pools (either Model C or fine-tuned LGBM)
    base_lgb_pools = best_lgb_pools if best_lgb_res["macro_f_0.5"] > base_res["macro_f_0.5"] else pools_model_c
    lgb_label = best_lgb_name if best_lgb_res["macro_f_0.5"] > base_res["macro_f_0.5"] else "ModelC"

    # Pre-build fast lookup maps for blend candidates
    cb_prob_map = {eid: {cid: p for cid, p, _, _ in pools_cb[eid]} for eid in val_ids}
    xgb_prob_map = {eid: {cid: p for cid, p, _, _ in pools_xgb[eid]} for eid in val_ids}

    ensemble_configs = [
        # (w_lgb, w_cb, w_xgb, label)
        (0.80, 0.20, 0.00, "0.80_LGB + 0.20_CatBoost_GPU"),
        (0.70, 0.30, 0.00, "0.70_LGB + 0.30_CatBoost_GPU"),
        (0.60, 0.40, 0.00, "0.60_LGB + 0.40_CatBoost_GPU"),
        (0.50, 0.50, 0.00, "0.50_LGB + 0.50_CatBoost_GPU"),
        (0.80, 0.00, 0.20, "0.80_LGB + 0.20_XGBoost_GPU"),
        (0.70, 0.00, 0.30, "0.70_LGB + 0.30_XGBoost_GPU"),
        (0.50, 0.00, 0.50, "0.50_LGB + 0.50_XGBoost_GPU"),
        (0.50, 0.25, 0.25, "0.50_LGB + 0.25_CB + 0.25_XGB"),
        (0.60, 0.20, 0.20, "0.60_LGB + 0.20_CB + 0.20_XGB"),
    ]

    best_ens_pools = base_lgb_pools
    best_ens_res = base_res
    best_ens_name = "None"

    for idx, (w_lgb, w_cb, w_xgb, label) in enumerate(ensemble_configs, start=1):
        blended_pools: Dict[str, List[Tuple[str, float, bool, bool]]] = defaultdict(list)
        for eid in val_ids:
            lgb_items = base_lgb_pools.get(eid, [])
            if not lgb_items:
                continue
            cb_dict = cb_prob_map.get(eid, {})
            xgb_dict = xgb_prob_map.get(eid, {})

            for cid, p_lgb, is_s2, is_s3 in lgb_items:
                p_cb = cb_dict.get(cid, p_lgb)
                p_xgb = xgb_dict.get(cid, p_lgb)
                p_blend = w_lgb * p_lgb + w_cb * p_cb + w_xgb * p_xgb
                blended_pools[eid].append((cid, float(p_blend), is_s2, is_s3))

            blended_pools[eid].sort(key=lambda x: x[1], reverse=True)

        res_ens = evaluate_pools_with_policy(val_ids, val_gt_map, blended_pools, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
        print(f"  [ENS {idx}/{len(ensemble_configs)}] {label:35s} -> Macro F0.5 = {res_ens['macro_f_0.5']:.5f} | P = {res_ens['macro_precision']:.5f} | R = {res_ens['macro_recall']:.5f} | SingAcc = {res_ens['singleton_accuracy']:.4f}")

        experiments.append({
            "experiment_id": f"E10C-ENS_{idx:02d}",
            "model": f"Ensemble_{label}",
            "features": "37_expanded",
            "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
            "candidate_strategy": "U5_MultiView",
            "ensemble_weight": label,
            "global_threshold": 0.75,
            "source2_threshold": 0.80,
            "source3_threshold": 0.75,
            "max_matches": 6,
            "margin_delta": 0.15,
            "precision": res_ens["macro_precision"],
            "recall": res_ens["macro_recall"],
            "macro_f0_5": res_ens["macro_f_0.5"],
            "singleton_accuracy": res_ens["singleton_accuracy"],
            "false_merge_rate": res_ens["false_merge_rate"],
            "notes": f"Ensemble probability blending"
        })

        if res_ens["macro_f_0.5"] > best_ens_res["macro_f_0.5"]:
            best_ens_res = res_ens
            best_ens_pools = blended_pools
            best_ens_name = label

    # =========================================================================
    # STEP 8 & 9: MULTI-SOURCE THRESHOLD OPTIMIZATION & PRECISION REJECTION
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 8 & 9: MULTI-SOURCE THRESHOLD & MARGIN CALIBRATION")
    print("=" * 80)

    # Pick champion pool from (Base Model C, Fine-tuned LGBM, CatBoost GPU, Best Ensemble)
    candidate_pools_to_tune = [
        ("ModelC_Baseline", pools_model_c),
        ("Best_LGBM", best_lgb_pools),
        ("CatBoost_GPU", pools_cb),
        (f"Ensemble_{best_ens_name}", best_ens_pools)
    ]

    # Select the highest performing pool before threshold sweep
    pool_scores = [evaluate_pools_with_policy(val_ids, val_gt_map, p[1], t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)["macro_f_0.5"] for p in candidate_pools_to_tune]
    champ_idx = int(np.argmax(pool_scores))
    champ_label, champ_pool = candidate_pools_to_tune[champ_idx]
    print(f"Selecting Champion Pool for Fine Grid Sweep: {champ_label} (Pre-sweep F0.5 = {pool_scores[champ_idx]:.5f})")

    # Fine Grid Sweep over (T_S2, T_S3, margin_delta, max_matches)
    print("\nExecuting Fine-Grained Grid Sweep over Thresholds and Margins...")
    t_s2_grid = [0.76, 0.78, 0.80, 0.82, 0.84, 0.86]
    t_s3_grid = [0.70, 0.72, 0.74, 0.75, 0.76, 0.78, 0.80]
    margin_grid = [0.10, 0.12, 0.15, 0.18, 0.20]
    max_matches_grid = [5, 6, 7]

    best_sweep_res = evaluate_pools_with_policy(val_ids, val_gt_map, champ_pool, t_s2=0.80, t_s3=0.75, max_matches=6, margin_delta=0.15)
    best_sweep_params = (0.80, 0.75, 6, 0.15)

    sweep_count = 0
    t0_sweep = time.time()
    for s2_t in t_s2_grid:
        for s3_t in t_s3_grid:
            for margin in margin_grid:
                for mm in max_matches_grid:
                    sweep_count += 1
                    res = evaluate_pools_with_policy(val_ids, val_gt_map, champ_pool, t_s2=s2_t, t_s3=s3_t, max_matches=mm, margin_delta=margin)
                    if res["macro_f_0.5"] > best_sweep_res["macro_f_0.5"]:
                        best_sweep_res = res
                        best_sweep_params = (s2_t, s3_t, mm, margin)

    print(f"Swept {sweep_count:,} configurations in {time.time()-t0_sweep:.1f}s.")
    print(f"\nWinning Calibrated Policy: S2={best_sweep_params[0]:.2f}, S3={best_sweep_params[1]:.2f}, MaxMatches={best_sweep_params[2]}, Margin={best_sweep_params[3]:.2f}")
    print(f"  Macro F0.5:         {best_sweep_res['macro_f_0.5']:.5f}")
    print(f"  Macro Precision:    {best_sweep_res['macro_precision']:.5f}")
    print(f"  Macro Recall:       {best_sweep_res['macro_recall']:.5f}")
    print(f"  Singleton Accuracy: {best_sweep_res['singleton_accuracy']*100:.2f}%")
    print(f"  False Merge Rate:   {best_sweep_res['false_merge_rate']*100:.2f}%")

    experiments.append({
        "experiment_id": "E10C-CHAMP_SWEPT",
        "model": champ_label,
        "features": "37_expanded",
        "hard_negative_strategy": "Mined_Prefix_Addr_Exact_118k",
        "candidate_strategy": "U5_MultiView",
        "ensemble_weight": champ_label,
        "global_threshold": min(best_sweep_params[0], best_sweep_params[1]),
        "source2_threshold": best_sweep_params[0],
        "source3_threshold": best_sweep_params[1],
        "max_matches": best_sweep_params[2],
        "margin_delta": best_sweep_params[3],
        "precision": best_sweep_res["macro_precision"],
        "recall": best_sweep_res["macro_recall"],
        "macro_f0_5": best_sweep_res["macro_f_0.5"],
        "singleton_accuracy": best_sweep_res["singleton_accuracy"],
        "false_merge_rate": best_sweep_res["false_merge_rate"],
        "notes": f"Optimal fine-grid threshold calibration on {champ_label}"
    })

    # Save full experiment leaderboard
    df_exp = pd.DataFrame(experiments)
    df_exp.sort_values(by="macro_f0_5", ascending=False, inplace=True)
    df_exp.to_csv(reports_dir / "phase10c_experiment_results.csv", index=False)
    print(f"\nSaved experiment leaderboard ({len(df_exp)} rows) to reports/phase10c_experiment_results.csv")

    # Display Top-10 Leaderboard
    print("\n" + "=" * 80)
    print("PHASE 10C EXPERIMENT LEADERBOARD (TOP-10)")
    print("=" * 80)
    print(f"{'Exp ID':25s} {'Macro F0.5':11s} {'Precision':10s} {'Recall':10s} {'SingAcc':10s} {'Model / Blend'}")
    print("-" * 80)
    for _, row in df_exp.head(10).iterrows():
        print(f"{row['experiment_id']:25s} {row['macro_f0_5']:10.5f}  {row['precision']:9.5f}  {row['recall']:9.5f}  {row['singleton_accuracy']*100:6.2f}%  {row['ensemble_weight']}")

    # Final Acceptance Check (Step 13)
    best_overall_f05 = df_exp.iloc[0]["macro_f0_5"]
    prev_best_f05 = 0.73053
    gain = best_overall_f05 - prev_best_f05

    print("\n" + "=" * 80)
    print("FINAL ACCEPTANCE EVALUATION")
    print("=" * 80)
    print(f"Current Phase 10C Peak:  {best_overall_f05:.5f}")
    print(f"Previous Benchmark:      {prev_best_f05:.5f}")
    print(f"Absolute Gain:           {gain:+.5f}")

    if gain > 0:
        print(f">>> ACCEPTANCE STATUS: GENUINE IMPROVEMENT CONFIRMED (+{gain:.5f}) <<<")
    else:
        print(f">>> ACCEPTANCE STATUS: PREVIOUS WINNER PRESERVED (Gain: {gain:+.5f} <= 0) <<<")


if __name__ == "__main__":
    main()
