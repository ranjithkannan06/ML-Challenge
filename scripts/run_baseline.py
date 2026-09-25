"""
Phase 3 Execution Script: Baseline Solution Execution & Evaluation.
Fits the Exact Match baseline on Source 2 and Source 3,
evaluates on the standardized 180,658-entity validation split,
computes official Macro F_0.5, and saves benchmark metrics to artifacts/baseline/.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
import pandas as pd

# Ensure src is on Python path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.baseline import ExactMatchBaseline
from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.metrics import compute_macro_f_beta


def run_baseline_evaluation(match_address: bool = False, lowercase: bool = True):
    total_start = time.time()
    print("=" * 70)
    print("PHASE 3: RUNNING BASELINE (EXACT LEXICAL MATCH) EVALUATION")
    print("=" * 70)

    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    baseline_dir = project_root / "artifacts" / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = project_root / "artifacts" / "splits"

    val_ids_file = splits_dir / "val_s1_ids.txt"
    if not val_ids_file.exists():
        raise FileNotFoundError(
            f"Validation split IDs not found at {val_ids_file}. "
            "Please run scripts/create_validation_split.py first."
        )

    with open(val_ids_file, "r", encoding="utf-8") as f:
        val_s1_ids = {line.strip() for line in f if line.strip()}
    print(f"\n[1/5] Loaded {len(val_s1_ids):,} validation S1 IDs from {val_ids_file.name}")

    # Load S1 and Ground Truth
    print("\n[2/5] Loading and filtering validation S1 entities & ground truth...")
    t0 = time.time()
    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1_df = df_s1_all[df_s1_all["entity_id"].isin(val_s1_ids)].copy()
    del df_s1_all
    gc.collect()

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt_df = df_gt_all[df_gt_all["source1_entity_id"].isin(val_s1_ids)].copy()
    del df_gt_all
    gc.collect()
    print(f"      Filtered {len(val_s1_df):,} val S1 records & {len(val_gt_df):,} ground truth rows in {time.time() - t0:.2f}s")

    # Load S2 and S3 for indexing
    print("\n[3/5] Loading Source 2 & Source 3 for index building...")
    t0_fit = time.time()
    df_s2 = load_source_file(discovery["train_source2"]["path"])
    df_s3 = load_source_file(discovery["train_source3"]["path"])
    print(f"      Loaded S2 ({len(df_s2):,} rows) and S3 ({len(df_s3):,} rows) in {time.time() - t0_fit:.2f}s")

    # Fit baseline index
    print(f"\n[4/5] Fitting ExactMatchBaseline (match_address={match_address}, lowercase={lowercase})...")
    t0_idx = time.time()
    model = ExactMatchBaseline(match_address=match_address, lowercase=lowercase)
    model.fit(df_s2, df_s3)
    fit_time = round(time.time() - t0_idx, 2)
    print(f"      Index built in {fit_time}s across {len(model.index):,} unique keys")

    # Predict on validation S1
    print("\n[5/5] Predicting and scoring on validation set...")
    t0_pred = time.time()
    val_preds = model.predict(val_s1_df)
    pred_time = round(time.time() - t0_pred, 2)
    print(f"      Inference completed for {len(val_preds):,} entities in {pred_time}s")

    # Evaluate official metric
    gt_map = dict(zip(val_gt_df["source1_entity_id"], val_gt_df["matched_entity_ids"]))
    metrics = compute_macro_f_beta(gt_map, val_preds, beta=0.5)

    total_time = round(time.time() - total_start, 2)

    # Save benchmark metrics
    benchmark_results = {
        "model": "ExactMatchBaseline",
        "parameters": {
            "match_address": match_address,
            "lowercase": lowercase
        },
        "validation_entities": len(val_s1_ids),
        "metrics": metrics,
        "runtime_seconds": {
            "total_time": total_time,
            "index_fit_time": fit_time,
            "inference_time": pred_time
        }
    }

    out_file = baseline_dir / "baseline_scores.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    print(f"\nArtifact saved -> {out_file}")

    # Generate sample validation predictions
    val_matching, val_candidates = model.generate_submission_dataframes(val_s1_df.head(1000))
    val_matching.to_csv(baseline_dir / "val_sample_matching_results.tsv", sep="\t", index=False)
    val_candidates.to_csv(baseline_dir / "val_sample_candidate_pairs.tsv", sep="\t", index=False)
    print(f"Sample predictions saved -> {baseline_dir / 'val_sample_matching_results.tsv'}")

    print("\n" + "=" * 70)
    print("PHASE 3: BASELINE VALIDATION RESULTS")
    print("=" * 70)
    print(f"  Macro F_0.5 Score:      {metrics['macro_f_0.5']:.5f}")
    print(f"  Macro Precision:        {metrics['macro_precision']:.5f}")
    print(f"  Macro Recall:           {metrics['macro_recall']:.5f}")
    print(f"  Singleton Accuracy:     {metrics['singleton_accuracy']:.5f} ({metrics['singleton_entities_count']:,} singletons)")
    print(f"  Multi-Match F_0.5:      {metrics['multi_match_f_beta']:.5f} ({metrics['multi_match_entities_count']:,} entities)")
    print(f"  Total Val Entities:     {metrics['total_evaluated_entities']:,}")
    print(f"  Total Runtime:          {total_time}s (Inference: {pred_time}s)")
    print("=" * 70)

    return benchmark_results


if __name__ == "__main__":
    run_baseline_evaluation()
