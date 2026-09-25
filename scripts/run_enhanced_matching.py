"""
Phase 4/5 Execution Script: Enhanced Normalized & Fuzzy Matching Solution.
Evaluates multi-key blocking, legal suffix stripping, Unicode/Devanagari transliteration,
and address numeric verification on the standardized 180,658 validation S1 entities.
Computes official Macro F_0.5 and saves benchmark comparison to artifacts/matching/.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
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
from src.business_entity_resolution.matcher import NormalizedFuzzyMatcher
from src.business_entity_resolution.metrics import compute_macro_f_beta


def run_enhanced_evaluation(
    enable_sorted_key: bool = True,
    enable_collapsed_key: bool = True,
    enable_prefix_key: bool = False,
    sample_size: Optional[int] = None,
    save_tsv_samples: bool = True
):
    total_start = time.time()
    print("=" * 70, flush=True)
    print("PHASE 4/5: RUNNING ENHANCED NORMALIZED FUZZY MATCHER EVALUATION", flush=True)
    print("=" * 70, flush=True)

    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    matching_dir = project_root / "artifacts" / "matching"
    matching_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = project_root / "artifacts" / "splits"

    val_ids_file = splits_dir / "val_s1_ids.txt"
    if not val_ids_file.exists():
        raise FileNotFoundError(
            f"Validation split IDs not found at {val_ids_file}. "
            "Please run scripts/create_validation_split.py first."
        )

    with open(val_ids_file, "r", encoding="utf-8") as f:
        val_s1_ids_list = [line.strip() for line in f if line.strip()]

    if sample_size and sample_size < len(val_s1_ids_list):
        val_s1_ids = set(val_s1_ids_list[:sample_size])
        print(f"\n[1/5] Using sample of {len(val_s1_ids):,} validation S1 IDs (out of {len(val_s1_ids_list):,})", flush=True)
    else:
        val_s1_ids = set(val_s1_ids_list)
        print(f"\n[1/5] Loaded all {len(val_s1_ids):,} validation S1 IDs from {val_ids_file.name}", flush=True)

    # Load S1 and Ground Truth
    print("\n[2/5] Loading and filtering validation S1 entities & ground truth...", flush=True)
    t0 = time.time()
    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1_df = df_s1_all[df_s1_all["entity_id"].isin(val_s1_ids)].copy().reset_index(drop=True)
    del df_s1_all
    gc.collect()

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt_df = df_gt_all[df_gt_all["source1_entity_id"].isin(val_s1_ids)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()
    print(f"      Filtered {len(val_s1_df):,} val S1 records & {len(val_gt_df):,} ground truth rows in {time.time() - t0:.2f}s", flush=True)

    # Initialize Matcher
    print("\n[3/5] Sequentially indexing Source 2 and Source 3 to optimize RAM...", flush=True)
    t0_idx = time.time()
    matcher = NormalizedFuzzyMatcher(
        enable_sorted_key=enable_sorted_key,
        enable_collapsed_key=enable_collapsed_key,
        enable_prefix_key=enable_prefix_key
    )

    # Index Source 2
    t0_s2 = time.time()
    df_s2 = load_source_file(discovery["train_source2"]["path"])
    matcher.fit_source(df_s2)
    s2_time = time.time() - t0_s2
    print(f"      Source 2 ({len(df_s2):,} records) indexed in {s2_time:.2f}s", flush=True)
    del df_s2
    gc.collect()

    # Index Source 3
    t0_s3 = time.time()
    df_s3 = load_source_file(discovery["train_source3"]["path"])
    matcher.fit_source(df_s3)
    s3_time = time.time() - t0_s3
    print(f"      Source 3 ({len(df_s3):,} records) indexed in {s3_time:.2f}s", flush=True)
    del df_s3
    gc.collect()

    fit_time = round(time.time() - t0_idx, 2)
    print(f"      Total index built in {fit_time}s across {len(matcher.index):,} multi-key entries", flush=True)

    # Predict on validation S1
    print(f"\n[4/5] Predicting on validation set ({len(val_s1_df):,} entities)...", flush=True)
    t0_pred = time.time()
    val_preds, val_cands = matcher.predict(val_s1_df, return_candidates=save_tsv_samples)
    pred_time = round(time.time() - t0_pred, 2)
    print(f"      Inference completed for {len(val_preds):,} entities in {pred_time}s", flush=True)

    # Evaluate official metric
    print("\n[5/5] Computing official Macro F_0.5 and sub-metrics...", flush=True)
    gt_map = dict(zip(val_gt_df["source1_entity_id"], val_gt_df["matched_entity_ids"]))
    metrics = compute_macro_f_beta(gt_map, val_preds, beta=0.5)

    total_time = round(time.time() - total_start, 2)

    # Save scores
    results_payload = {
        "model": "NormalizedFuzzyMatcher",
        "parameters": {
            "enable_sorted_key": enable_sorted_key,
            "enable_collapsed_key": enable_collapsed_key,
            "enable_prefix_key": enable_prefix_key,
            "sample_size": sample_size or len(val_s1_df)
        },
        "validation_entities": len(val_s1_df),
        "metrics": metrics,
        "runtime_seconds": {
            "total_time": total_time,
            "index_fit_time": fit_time,
            "inference_time": pred_time
        }
    }

    scores_path = matching_dir / "enhanced_scores.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"Saved enhanced evaluation scores to: {scores_path}", flush=True)

    # Generate and validate sample TSV files if requested
    if save_tsv_samples:
        tsv_sample_df = val_s1_df.head(1000)
        matching_tsv_path = matching_dir / "val_sample_matching_results.tsv"
        candidate_tsv_path = matching_dir / "val_sample_candidate_pairs.tsv"

        matching_rows = []
        candidate_rows = []
        for s1_id in tsv_sample_df["entity_id"]:
            m_list = val_preds.get(s1_id, [])
            c_list = val_cands.get(s1_id, []) if val_cands else []
            combined_c = list(dict.fromkeys(c_list + m_list))

            matching_rows.append({
                "source1_entity_id": s1_id,
                "matched_entity_ids": ",".join(m_list) if m_list else ""
            })
            candidate_rows.append({
                "source1_entity_id": s1_id,
                "candidate_entity_ids": ",".join(combined_c) if combined_c else ""
            })

        pd.DataFrame(matching_rows).to_csv(matching_tsv_path, sep="\t", index=False)
        pd.DataFrame(candidate_rows).to_csv(candidate_tsv_path, sep="\t", index=False)
        print(f"Saved sample TSV artifacts (1,000 entities) to {matching_tsv_path.name} and {candidate_tsv_path.name}", flush=True)

    # Print summary comparison
    print("\n" + "=" * 70, flush=True)
    print("ENHANCED MODEL VALIDATION RESULTS SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"Evaluated Entities   : {metrics['total_evaluated_entities']:,}", flush=True)
    print(f"Official Macro F_0.5 : {metrics['macro_f_0.5']:.5f}", flush=True)
    print(f"Macro Precision      : {metrics['macro_precision']:.5f}", flush=True)
    print(f"Macro Recall         : {metrics['macro_recall']:.5f}", flush=True)
    print(f"Singleton Accuracy   : {metrics['singleton_accuracy']:.5f}", flush=True)
    print(f"Multi-Match F_0.5    : {metrics['multi_match_f_beta']:.5f}", flush=True)
    print(f"Total Runtime        : {total_time:.2f}s (Fit: {fit_time:.2f}s, Inference: {pred_time:.2f}s)", flush=True)
    print("=" * 70, flush=True)

    return results_payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Enhanced Entity Resolution Matching")
    parser.add_argument("--sample", type=int, default=None, help="Sample size for fast validation (optional)")
    args = parser.parse_args()

    run_enhanced_evaluation(sample_size=args.sample)
