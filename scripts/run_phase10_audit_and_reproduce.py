"""
Phase 10: Step 1 & Step 2 - Baseline Reproduction & Critical Audit.
Reproduces Phase 9 baseline and decomposes every ground-truth match into:
- BLOCKED_OUT
- CANDIDATE_BUT_LOW_SCORE
- CANDIDATE_AND_HIGH_SCORE_BUT_REJECTED
- CORRECTLY_RECOVERED
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import joblib
import numpy as np
import pandas as pd

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.decision import DecisionPolicy
from src.business_entity_resolution.metrics import (
    compute_macro_f_beta,
)


def to_set(val) -> Set[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    if isinstance(val, set):
        return val
    if isinstance(val, str):
        s = val.strip()
        return {x.strip() for x in s.split(",") if x.strip()} if s else set()
    if isinstance(val, (list, tuple)):
        return set(val)
    return set()


def main(val_sample_size: int = 15000):
    t_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    reports_dir = project_root / "reports"
    artifacts_dir = project_root / "artifacts" / "phase9"
    phase10_art_dir = project_root / "artifacts" / "phase10"
    candidates_dir = project_root / "artifacts" / "candidates"
    features_dir = project_root / "artifacts" / "features"
    reports_art_dir = project_root / "artifacts" / "reports"

    for d in [reports_dir, phase10_art_dir, candidates_dir, features_dir, reports_art_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 10: STEP 1 - BASELINE REPRODUCTION & VERIFICATION")
    print("=" * 80)

    # 1. Load validation IDs and Ground Truth
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    val_gt_map = dict(zip(val_gt["source1_entity_id"], val_gt["matched_entity_ids"]))
    del df_gt_all
    gc.collect()

    # 2. Load cached candidate pools from Phase 9
    pools_cache = artifacts_dir / f"candidate_pools_val{val_sample_size}.joblib"
    if not pools_cache.exists():
        raise FileNotFoundError(f"Candidate pools cache not found at {pools_cache}!")
    print(f"Loading candidate pools from {pools_cache}...", flush=True)
    candidate_pools = joblib.load(pools_cache)
    print(f"Loaded pools for {len(candidate_pools):,} entities.", flush=True)

    # 3. Load winning Phase 9 decision policy
    policy_path = project_root / "artifacts" / "thresholds" / "optimal_decision_policy.json"
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_dict = json.load(f)
    print(f"Loaded policy: {policy_dict}", flush=True)

    policy = DecisionPolicy(
        threshold=float(policy_dict["threshold"]),
        source2_threshold=float(policy_dict["source2_threshold"]),
        source3_threshold=float(policy_dict["source3_threshold"]),
        max_matches=int(policy_dict["max_matches"]),
        policy_name=policy_dict.get("policy_name", "Phase9_Winner"),
    )

    # 4. Generate predictions
    predictions: Dict[str, List[str]] = {}
    pool_sizes = []
    total_candidates = 0

    for s1_id in val_ids:
        pool = candidate_pools.get(s1_id, [])
        pool_sizes.append(len(pool))
        total_candidates += len(pool)
        selected = policy.decide(pool)
        predictions[s1_id] = selected

    # 5. Evaluate Macro F0.5 & detailed metrics
    pred_map = {s1_id: ",".join(preds) if preds else "" for s1_id, preds in predictions.items()}
    metrics = compute_macro_f_beta(val_gt_map, pred_map, beta=0.5)

    # Additional diagnostic metrics:
    pool_sizes = np.array(pool_sizes)
    mean_cands = float(np.mean(pool_sizes))
    median_cands = float(np.median(pool_sizes))
    p95_cands = float(np.percentile(pool_sizes, 95))
    max_cands = int(np.max(pool_sizes))

    # Singletons vs Multi-match breakdown
    total_singletons = 0
    correct_singletons = 0
    total_true_pairs = 0
    retrieved_true_pairs = 0
    predicted_true_pairs = 0
    predicted_total_pairs = 0

    for s1_id, gt_val in val_gt_map.items():
        gt_set = to_set(gt_val)
        pred_set = set(predictions.get(s1_id, []))
        pool_cand_ids = {cand_id for cand_id, _, _ in candidate_pools.get(s1_id, [])}

        if len(gt_set) == 0:
            total_singletons += 1
            if len(pred_set) == 0:
                correct_singletons += 1
        else:
            total_true_pairs += len(gt_set)
            retrieved_true_pairs += len(gt_set.intersection(pool_cand_ids))
            predicted_true_pairs += len(gt_set.intersection(pred_set))

        predicted_total_pairs += len(pred_set)

    blocking_candidate_recall = retrieved_true_pairs / total_true_pairs if total_true_pairs > 0 else 0.0
    pair_level_recall = predicted_true_pairs / total_true_pairs if total_true_pairs > 0 else 0.0
    pair_level_precision = predicted_true_pairs / predicted_total_pairs if predicted_total_pairs > 0 else 0.0
    singleton_accuracy = correct_singletons / total_singletons if total_singletons > 0 else 0.0
    false_merge_rate = 1.0 - singleton_accuracy

    baseline_repro = {
        "phase": "Phase 9 Reproduction",
        "macro_f_0.5": metrics["macro_f_0.5"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "singleton_accuracy": singleton_accuracy,
        "multi_match_f_beta": metrics["multi_match_f_beta"],
        "false_merge_rate": false_merge_rate,
        "pair_level_recall": pair_level_recall,
        "pair_level_precision": pair_level_precision,
        "blocking_candidate_recall": blocking_candidate_recall,
        "total_true_pairs": total_true_pairs,
        "retrieved_true_pairs_by_blocking": retrieved_true_pairs,
        "predicted_true_pairs": predicted_true_pairs,
        "mean_candidates_per_entity": mean_cands,
        "median_candidates_per_entity": median_cands,
        "p95_candidates_per_entity": p95_cands,
        "max_candidates_per_entity": max_cands,
        "total_evaluated_entities": len(val_ids),
        "total_singletons": total_singletons,
        "total_multi_match": len(val_ids) - total_singletons,
        "policy": policy_dict,
        "runtime_seconds": round(time.time() - t_start, 2),
    }

    print("\n--- BASELINE REPRODUCTION RESULTS ---")
    print(f"Validation Macro F0.5    : {metrics['macro_f_0.5']:.5f} (Target: 0.59098)")
    print(f"Macro Precision          : {metrics['macro_precision']:.5f}")
    print(f"Macro Recall             : {metrics['macro_recall']:.5f}")
    print(f"Singleton Accuracy       : {singleton_accuracy:.5f} ({correct_singletons}/{total_singletons})")
    print(f"False Merge Rate         : {false_merge_rate:.5f}")
    print(f"Multi-Match F0.5         : {metrics['multi_match_f_beta']:.5f}")
    print(f"Blocking Candidate Recall: {blocking_candidate_recall:.5f} ({retrieved_true_pairs:,}/{total_true_pairs:,})")
    print(f"Pair-Level Recall        : {pair_level_recall:.5f} ({predicted_true_pairs:,}/{total_true_pairs:,})")
    print(f"Candidate Pool Stats     : mean={mean_cands:.2f}, median={median_cands:.0f}, p95={p95_cands:.0f}, max={max_cands}")

    with open(reports_dir / "phase10_baseline_reproduction.json", "w", encoding="utf-8") as f:
        json.dump(baseline_repro, f, indent=2)

    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 10: STEP 2 - CRITICAL AUDIT: TRACE EVERY TRUE MATCH")
    print("=" * 80)

    # Classify every ground-truth true match into exactly one of:
    # A. BLOCKED_OUT
    # B. CANDIDATE_BUT_LOW_SCORE
    # C. CANDIDATE_AND_HIGH_SCORE_BUT_REJECTED
    # D. CORRECTLY_RECOVERED

    s2_thresh = policy.source2_threshold if policy.source2_threshold is not None else policy.threshold
    s3_thresh = policy.source3_threshold if policy.source3_threshold is not None else policy.threshold

    stage_records = []
    audit_counts = {
        "BLOCKED_OUT": 0,
        "CANDIDATE_BUT_LOW_SCORE": 0,
        "CANDIDATE_AND_HIGH_SCORE_BUT_REJECTED": 0,
        "CORRECTLY_RECOVERED": 0,
    }

    for s1_id, gt_val in val_gt_map.items():
        gt_set = to_set(gt_val)
        if not gt_set:
            continue

        pool = candidate_pools.get(s1_id, [])
        # pool is list of (cand_id, prob, extra_dict)
        cand_prob_map = {item[0]: float(item[1]) for item in pool}
        predicted_set = set(predictions.get(s1_id, []))

        for true_id in gt_set:
            is_s2 = "source2" in true_id.lower() or "s2" in true_id.lower() or "_2_" in true_id
            target_thresh = s2_thresh if is_s2 else s3_thresh

            if true_id not in cand_prob_map:
                classification = "BLOCKED_OUT"
                score = None
            else:
                score = cand_prob_map[true_id]
                if true_id in predicted_set:
                    classification = "CORRECTLY_RECOVERED"
                elif score < target_thresh:
                    classification = "CANDIDATE_BUT_LOW_SCORE"
                else:
                    # Score was high enough, but rejected by policy (e.g. rank > max_matches or margin)
                    classification = "CANDIDATE_AND_HIGH_SCORE_BUT_REJECTED"

            audit_counts[classification] += 1
            stage_records.append({
                "source1_id": s1_id,
                "true_match_id": true_id,
                "classification": classification,
                "score": score,
                "threshold_required": target_thresh,
                "pool_size": len(pool),
            })

    df_stages = pd.DataFrame(stage_records)
    df_stages.to_csv(reports_dir / "phase10_error_stage_distribution.csv", index=False)

    print("\n--- CRITICAL AUDIT: TRUE MATCH STAGE DECOMPOSITION ---")
    total_true_matches = len(df_stages)
    print(f"Total Ground-Truth True Matches: {total_true_matches:,}")
    for stage, count in audit_counts.items():
        pct = (count / total_true_matches) * 100
        print(f"  {stage:<38}: {count:>6,} ({pct:>5.2f}%)")

    # Summary table
    stage_summary = []
    for stage, count in audit_counts.items():
        stage_summary.append({
            "stage": stage,
            "count": count,
            "percentage": round((count / total_true_matches) * 100, 2),
            "description": {
                "BLOCKED_OUT": "True match never entered candidate pool during blocking",
                "CANDIDATE_BUT_LOW_SCORE": "Candidate retrieved but model score < threshold",
                "CANDIDATE_AND_HIGH_SCORE_BUT_REJECTED": "Score >= threshold but rejected by rank/policy limit",
                "CORRECTLY_RECOVERED": "True match correctly predicted in final output",
            }[stage]
        })
    df_stage_sum = pd.DataFrame(stage_summary)
    df_stage_sum.to_csv(reports_dir / "phase10_stage_summary.csv", index=False)

    print("\nArtifacts generated:")
    print(f"  - {reports_dir / 'phase10_baseline_reproduction.json'}")
    print(f"  - {reports_dir / 'phase10_error_stage_distribution.csv'}")
    print(f"  - {reports_dir / 'phase10_stage_summary.csv'}")


if __name__ == "__main__":
    main()
