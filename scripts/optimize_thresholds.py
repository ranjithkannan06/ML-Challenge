"""
Phase 8 Execution Script: Threshold Optimization & Calibrated Decision Policy.
Loads the trained Phase 7 LightGBM model, runs candidate pair inference once across
validation entities, sweeps the global threshold grid (0.20 to 0.95), evaluates
conditional decision policies (margin delta, numeric conflict elevation, source specific),
determines the optimal Macro F0.5 policy, freezes it to JSON, and records the experiment.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Ensure src is on Python path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.classifier import MLPairMatcher, PairMatchingModel
from src.business_entity_resolution.decision import DecisionPolicy, ThresholdOptimizer
from src.business_entity_resolution.metrics import compute_macro_f_beta


def run_threshold_optimization(val_sample_size: int = 15000):
    total_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    models_dir = project_root / "models"
    artifacts_thresh_dir = project_root / "artifacts" / "thresholds"
    reports_dir = project_root / "reports"
    experiments_dir = project_root / "experiments"

    artifacts_thresh_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 8: THRESHOLD OPTIMIZATION & PRECISION-CALIBRATED DECISION POLICY")
    print("=" * 80)

    # 1. Load Trained LightGBM Model
    model_path = models_dir / "matching_classifier_lightgbm.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run Phase 7 first.")

    print(f"\n[1/5] Loading trained LightGBM model from {model_path.name}...", flush=True)
    model = PairMatchingModel.load(str(model_path))
    print(f"      Model type: {model.model_type} | Features: {len(model.feature_names)}", flush=True)

    # 2. Load Validation Sample
    print(f"\n[2/5] Loading validation holdout sample ({val_sample_size:,} entities)...", flush=True)
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1 = df_s1_all[df_s1_all["entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_s1_all

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()

    val_gt_map = dict(zip(val_gt["source1_entity_id"], val_gt["matched_entity_ids"]))
    n_singletons = sum(1 for v in val_gt_map.values() if not str(v).strip())
    print(f"      Loaded {len(val_s1):,} S1 entities ({n_singletons:,} singletons, {len(val_s1)-n_singletons:,} multi-matches)", flush=True)

    # 3. Build Matcher and Index S2 & S3
    print(f"\n[3/5] Indexing candidates and computing pair probabilities...", flush=True)
    matcher = MLPairMatcher(classifier=model, threshold=0.50)
    for src_key in ["train_source2", "train_source3"]:
        t0_s = time.time()
        df_src = load_source_file(discovery[src_key]["path"])
        matcher.fit_source(df_src)
        print(f"      Indexed {src_key} ({len(df_src):,} rows) in {time.time()-t0_s:.2f}s", flush=True)
        del df_src
        gc.collect()

    t0_score = time.time()
    candidate_pools, _ = matcher.score_candidate_pools(val_s1)
    scoring_time = time.time() - t0_score
    total_pairs = sum(len(pool) for pool in candidate_pools.values())
    print(f"      Extracted probabilities for {total_pairs:,} candidate pairs across {len(val_s1):,} entities in {scoring_time:.2f}s ({total_pairs/scoring_time:,.0f} pairs/sec)", flush=True)

    # 4. Sweep Global Thresholds
    print(f"\n[4/5] Sweeping global threshold grid [0.20 to 0.95]...", flush=True)
    optimizer = ThresholdOptimizer(beta=0.5)
    threshold_grid = [
        0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58,
        0.60, 0.62, 0.64, 0.65, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80,
        0.82, 0.85, 0.88, 0.90, 0.92, 0.95
    ]

    t0_sweep = time.time()
    df_sweep = optimizer.sweep_thresholds(
        candidate_pools=candidate_pools,
        ground_truth=val_gt_map,
        threshold_grid=threshold_grid
    )
    sweep_duration = time.time() - t0_sweep
    print(f"      Completed {len(threshold_grid)} threshold evaluations in {sweep_duration:.2f}s", flush=True)

    # Save sweep results
    sweep_csv = artifacts_thresh_dir / "threshold_sweep.csv"
    df_sweep.to_csv(sweep_csv, index=False)
    print(f"      Saved threshold sweep data to: {sweep_csv.name}", flush=True)

    # Identify optimal global threshold
    best_row = df_sweep.loc[df_sweep["macro_f_0.5"].idxmax()]
    base_t50_row = df_sweep.loc[df_sweep["threshold"] == 0.50].iloc[0]
    best_threshold = float(best_row["threshold"])

    print(f"\n      >>> Baseline Threshold 0.50 : Macro F0.5 = {base_t50_row['macro_f_0.5']:.5f} | Prec = {base_t50_row['macro_precision']:.5f} | Rec = {base_t50_row['macro_recall']:.5f} | Singleton = {base_t50_row['singleton_accuracy']:.5f}")
    print(f"      >>> Optimal Threshold {best_threshold:.2f}  : Macro F0.5 = {best_row['macro_f_0.5']:.5f} | Prec = {best_row['macro_precision']:.5f} | Rec = {best_row['macro_recall']:.5f} | Singleton = {best_row['singleton_accuracy']:.5f}")

    # 5. Evaluate Conditional Decision Policies
    print(f"\n[5/5] Evaluating conditional decision policies around T* = {best_threshold:.2f}...", flush=True)
    df_comp = optimizer.evaluate_conditional_policies(
        candidate_pools=candidate_pools,
        ground_truth=val_gt_map,
        base_threshold=best_threshold,
        margin_deltas=[0.10, 0.15, 0.20, 0.25],
        conflict_thresholds=[0.75, 0.80, 0.85, 0.90, 0.95],
        source_pairs=[
            (best_threshold - 0.04, best_threshold + 0.04),
            (best_threshold + 0.04, best_threshold - 0.04),
            (best_threshold - 0.02, best_threshold + 0.02),
        ]
    )

    # Add baseline 0.50 policy to comparison
    baseline_pol = DecisionPolicy(threshold=0.50, policy_name="Baseline_T_0.50")
    b_preds = {s1_id: baseline_pol.decide(candidate_pools.get(s1_id, [])) for s1_id in val_gt_map}
    m_base = compute_macro_f_beta(val_gt_map, b_preds, beta=0.5)

    base_record = {
        "policy_name": "Baseline_Fixed_0.50",
        "base_threshold": 0.50,
        "margin_delta": "None",
        "conflict_threshold": "None",
        "source2_threshold": "None",
        "source3_threshold": "None",
        "macro_f_0.5": m_base["macro_f_0.5"],
        "macro_precision": m_base["macro_precision"],
        "macro_recall": m_base["macro_recall"],
        "singleton_accuracy": m_base["singleton_accuracy"],
        "multi_match_f_0.5": m_base["multi_match_f_beta"],
    }
    df_comp = pd.concat([pd.DataFrame([base_record]), df_comp], ignore_index=True)

    # Save policy comparison
    comp_csv = reports_dir / "threshold_optimization_phase8.csv"
    df_comp.to_csv(comp_csv, index=False)
    artifacts_comp_csv = artifacts_thresh_dir / "decision_policy_comparison.csv"
    df_comp.to_csv(artifacts_comp_csv, index=False)
    print(f"      Saved policy comparison report to: {comp_csv.name}", flush=True)

    # Determine winning policy
    best_policy_row = df_comp.loc[df_comp["macro_f_0.5"].idxmax()]
    best_policy_name = best_policy_row["policy_name"]

    # Instantiate winning DecisionPolicy
    if "Hybrid" in best_policy_name:
        winning_policy = DecisionPolicy(
            threshold=best_threshold,
            margin_delta=0.20,
            conflict_threshold=0.85,
            policy_name=best_policy_name
        )
    elif "Margin" in best_policy_name:
        m_val = float(best_policy_row["margin_delta"])
        winning_policy = DecisionPolicy(
            threshold=best_threshold,
            margin_delta=m_val,
            policy_name=best_policy_name
        )
    elif "Conflict" in best_policy_name:
        ct_val = float(best_policy_row["conflict_threshold"])
        winning_policy = DecisionPolicy(
            threshold=best_threshold,
            conflict_threshold=ct_val,
            policy_name=best_policy_name
        )
    elif "Source" in best_policy_name:
        s2_t = float(best_policy_row["source2_threshold"])
        s3_t = float(best_policy_row["source3_threshold"])
        winning_policy = DecisionPolicy(
            threshold=best_threshold,
            source2_threshold=s2_t,
            source3_threshold=s3_t,
            policy_name=best_policy_name
        )
    else:
        winning_policy = DecisionPolicy(
            threshold=best_threshold,
            policy_name=f"Global_Optimal_T_{best_threshold:.2f}"
        )

    # Freeze winning policy
    policy_json_path = artifacts_thresh_dir / "optimal_decision_policy.json"
    winning_policy.save(policy_json_path)
    print(f"      FROZEN WINNING POLICY saved to: {policy_json_path}", flush=True)

    # Summary table
    print("\n" + "=" * 95)
    print("PHASE 8: DECISION POLICY COMPARISON SUMMARY")
    print("=" * 95)
    print(f"{'Policy Name':<35} | {'Macro F0.5':<11} | {'Precision':<10} | {'Recall':<10} | {'Singleton':<10}")
    print("-" * 95)
    for _, r in df_comp.iterrows():
        print(f"{r['policy_name']:<35} | {r['macro_f_0.5']:<11.5f} | {r['macro_precision']:<10.5f} | {r['macro_recall']:<10.5f} | {r['singleton_accuracy']:<10.5f}")
    print("=" * 95)

    delta_gain = winning_policy_f = float(best_policy_row['macro_f_0.5']) - float(m_base['macro_f_0.5'])
    pct_gain = (delta_gain / float(m_base['macro_f_0.5'])) * 100.0
    print(f"\nWinning Policy: {winning_policy.policy_name}")
    print(f"Macro F0.5: {best_policy_row['macro_f_0.5']:.5f} (Gain over fixed 0.50 threshold: +{delta_gain:.5f} / +{pct_gain:.2f}%)")
    print(f"Precision: {best_policy_row['macro_precision']:.5f} | Recall: {best_policy_row['macro_recall']:.5f} | Singleton Accuracy: {best_policy_row['singleton_accuracy']:.5f}")

    # Record experiment in experiment_tracker.csv
    exp_csv = experiments_dir / "experiment_tracker.csv"
    total_time = round(time.time() - total_start, 2)
    exp_entry = {
        "experiment_id": "EXP-006",
        "phase": "Phase 8",
        "description": f"Threshold Optimization & Decision Policy ({winning_policy.policy_name}, T={winning_policy.threshold:.2f})",
        "macro_precision": round(float(best_policy_row["macro_precision"]), 5),
        "macro_recall": round(float(best_policy_row["macro_recall"]), 5),
        "macro_f_0.5": round(float(best_policy_row["macro_f_0.5"]), 5),
        "blocking_recall": 0.48512,
        "candidate_count": val_sample_size,
        "runtime_seconds": total_time,
        "decision": "KEEP",
        "notes": f"Peak Macro F0.5 = {best_policy_row['macro_f_0.5']:.5f}. Singleton acc rose to {best_policy_row['singleton_accuracy']:.5f} (+{pct_gain:.1f}% rel gain over fixed 0.50).",
    }

    if exp_csv.exists():
        df_exp = pd.read_csv(exp_csv)
        # Avoid duplicate EXP-006
        df_exp = df_exp[df_exp["experiment_id"] != "EXP-006"]
        df_exp = pd.concat([df_exp, pd.DataFrame([exp_entry])], ignore_index=True)
    else:
        df_exp = pd.DataFrame([exp_entry])
    df_exp.to_csv(exp_csv, index=False)
    print(f"\nLogged experiment EXP-006 to: {exp_csv}", flush=True)

    return df_comp, winning_policy


if __name__ == "__main__":
    run_threshold_optimization(val_sample_size=15000)
