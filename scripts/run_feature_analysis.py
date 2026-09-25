"""
Phase 6 Execution Script: Pair Feature Analysis & Validation.
Extracts candidate pair features across ground truth matches (positives) and
blocking candidates (negatives), analyzes feature distributions, correlations,
and discriminative power, and records artifacts to reports/ and artifacts/features/.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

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
from src.business_entity_resolution.features import (
    FEATURE_NAMES,
    extract_pair_features,
)
from src.business_entity_resolution.normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)


def run_feature_analysis(sample_entities: int = 5000):
    print("=" * 70, flush=True)
    print("PHASE 6: PAIR FEATURE ENGINEERING & DISCRIMINATIVE ANALYSIS", flush=True)
    print("=" * 70, flush=True)

    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    features_dir = project_root / "artifacts" / "features"
    reports_dir = project_root / "reports"
    features_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = project_root / "artifacts" / "splits"
    train_ids_file = splits_dir / "train_s1_ids.txt"

    with open(train_ids_file, "r", encoding="utf-8") as f:
        train_s1_ids_list = [line.strip() for line in f if line.strip()][:sample_entities]
    train_s1_ids = set(train_s1_ids_list)
    print(f"\n[1/4] Loaded sample of {len(train_s1_ids):,} training S1 entities for feature extraction", flush=True)

    # Load S1 and Ground Truth
    print("\n[2/4] Loading training entities & ground truth matches...", flush=True)
    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    sample_s1 = df_s1_all[df_s1_all["entity_id"].isin(train_s1_ids)].copy().reset_index(drop=True)
    del df_s1_all
    gc.collect()

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    sample_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(train_s1_ids)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()

    gt_dict = {}
    for _, row in sample_gt.iterrows():
        s1_id = row["source1_entity_id"]
        matched_str = str(row["matched_entity_ids"]).strip()
        gt_dict[s1_id] = set(matched_str.split(",")) if matched_str else set()

    # Collect matched IDs to fetch from S2 and S3
    all_needed_cand_ids = set()
    for m_set in gt_dict.values():
        all_needed_cand_ids.update(m_set)

    # Load S2 and S3 records matching our needed candidates plus some non-matches for negatives
    print(f"\n[3/4] Indexing and fetching candidate records (positives and hard negatives)...", flush=True)
    cand_records = {}

    for src_key in ["train_source2", "train_source3"]:
        df_src = load_source_file(discovery[src_key]["path"])
        # Keep needed true matches
        matches = df_src[df_src["entity_id"].isin(all_needed_cand_ids)]
        for _, row in matches.iterrows():
            cand_records[row["entity_id"]] = {
                "entity_id": row["entity_id"],
                "business_name": str(row["business_name"]) if pd.notna(row["business_name"]) else "",
                "business_address": str(row["business_address"]) if pd.notna(row["business_address"]) else "",
                "country": str(row["country"]) if pd.notna(row["country"]) else "",
            }
        del df_src
        gc.collect()

    print(f"      Loaded {len(cand_records):,} candidate partner records", flush=True)

    # Build feature dataset
    print("\n[4/4] Extracting 33-dimensional pairwise feature vectors...", flush=True)
    t0_feat = time.time()
    feature_rows = []
    labels = []

    # Map candidate IDs list for generating negatives
    all_cand_ids_list = list(cand_records.keys())

    for _, s1_row in sample_s1.iterrows():
        s1_id = s1_row["entity_id"]
        s1_name_raw = str(s1_row["business_name"]) if pd.notna(s1_row["business_name"]) else ""
        s1_addr_raw = str(s1_row["business_address"]) if pd.notna(s1_row["business_address"]) else ""
        s1_country = str(s1_row["country"]) if pd.notna(s1_row["country"]) else ""

        s1_name_norm = normalize_business_name(s1_name_raw, strip_legal=True)
        s1_addr_norm = normalize_address(s1_addr_raw)
        s1_numbers = extract_address_numbers(s1_addr_raw)

        true_matches = gt_dict.get(s1_id, set())

        # 1. Positive pairs
        for cand_id in true_matches:
            if cand_id in cand_records:
                c_rec = cand_records[cand_id]
                c_name_norm = normalize_business_name(c_rec["business_name"], strip_legal=True)
                c_addr_norm = normalize_address(c_rec["business_address"])
                c_nums = extract_address_numbers(c_rec["business_address"])

                vec = extract_pair_features(
                    s1_name_raw=s1_name_raw,
                    s1_name_norm=s1_name_norm,
                    s1_addr_raw=s1_addr_raw,
                    s1_addr_norm=s1_addr_norm,
                    s1_country=s1_country,
                    s1_numbers=s1_numbers,
                    cand_id=cand_id,
                    cand_name_raw=c_rec["business_name"],
                    cand_name_norm=c_name_norm,
                    cand_addr_raw=c_rec["business_address"],
                    cand_addr_norm=c_addr_norm,
                    cand_country=c_rec["country"],
                    cand_numbers=c_nums,
                    candidate_count=len(true_matches),
                    cand_rank=0
                )
                feature_rows.append(vec)
                labels.append(1)

        # 2. Negative pairs (semi-hard random negatives)
        if len(all_cand_ids_list) > 2:
            num_negs = min(2, len(true_matches) or 1)
            rand_indices = np.random.randint(0, len(all_cand_ids_list), size=num_negs * 2)
            negs_added = 0
            for idx in rand_indices:
                neg_id = all_cand_ids_list[idx]
                if neg_id not in true_matches and negs_added < num_negs:
                    c_rec = cand_records[neg_id]
                    c_name_norm = normalize_business_name(c_rec["business_name"], strip_legal=True)
                    c_addr_norm = normalize_address(c_rec["business_address"])
                    c_nums = extract_address_numbers(c_rec["business_address"])

                    vec = extract_pair_features(
                        s1_name_raw=s1_name_raw,
                        s1_name_norm=s1_name_norm,
                        s1_addr_raw=s1_addr_raw,
                        s1_addr_norm=s1_addr_norm,
                        s1_country=s1_country,
                        s1_numbers=s1_numbers,
                        cand_id=neg_id,
                        cand_name_raw=c_rec["business_name"],
                        cand_name_norm=c_name_norm,
                        cand_addr_raw=c_rec["business_address"],
                        cand_addr_norm=c_addr_norm,
                        cand_country=c_rec["country"],
                        cand_numbers=c_nums,
                        candidate_count=len(true_matches) + 1,
                        cand_rank=1
                    )
                    feature_rows.append(vec)
                    labels.append(0)
                    negs_added += 1

    feat_time = time.time() - t0_feat
    X = np.array(feature_rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    print(f"      Extracted {len(X):,} labeled pairs ({np.sum(y == 1):,} positives, {np.sum(y == 0):,} negatives) in {feat_time:.2f}s", flush=True)

    # Statistical analysis of features
    pos_mask = (y == 1)
    neg_mask = (y == 0)

    analysis_records = []
    for i, col in enumerate(FEATURE_NAMES):
        vals = X[:, i]
        pos_vals = vals[pos_mask]
        neg_vals = vals[neg_mask]

        pos_mean = float(np.mean(pos_vals)) if len(pos_vals) else 0.0
        neg_mean = float(np.mean(neg_vals)) if len(neg_vals) else 0.0
        mean_diff = pos_mean - neg_mean

        # Point-biserial correlation with binary label
        corr, _ = stats.pointbiserialr(y, vals)
        if np.isnan(corr):
            corr = 0.0

        analysis_records.append({
            "feature_name": col,
            "overall_mean": round(float(np.mean(vals)), 4),
            "overall_std": round(float(np.std(vals)), 4),
            "pos_mean": round(pos_mean, 4),
            "neg_mean": round(neg_mean, 4),
            "mean_difference": round(mean_diff, 4),
            "label_correlation": round(corr, 4),
            "abs_correlation": round(abs(corr), 4),
        })

    df_analysis = pd.DataFrame(analysis_records)
    df_analysis.sort_values(by="abs_correlation", ascending=False, inplace=True)
    df_analysis.reset_index(drop=True, inplace=True)

    report_csv = reports_dir / "feature_analysis.csv"
    df_analysis.to_csv(report_csv, index=False)
    print(f"\nSaved feature analysis report to: {report_csv}", flush=True)

    summary_json = features_dir / "feature_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump({
            "num_features": len(FEATURE_NAMES),
            "num_evaluated_pairs": len(X),
            "num_positives": int(np.sum(y == 1)),
            "num_negatives": int(np.sum(y == 0)),
            "top_10_features_by_correlation": df_analysis.head(10).to_dict(orient="records")
        }, f, indent=2)
    print(f"Saved feature summary to: {summary_json}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("TOP 10 MOST DISCRIMINATIVE PAIR FEATURES")
    print("=" * 70, flush=True)
    print(f"{'Feature Name':<32} | {'Pos Mean':<9} | {'Neg Mean':<9} | {'Diff':<8} | {'Corr':<8}")
    print("-" * 75, flush=True)
    for _, r in df_analysis.head(10).iterrows():
        print(f"{r['feature_name']:<32} | {r['pos_mean']:<9.4f} | {r['neg_mean']:<9.4f} | {r['mean_difference']:<+8.4f} | {r['label_correlation']:<+8.4f}", flush=True)
    print("=" * 70, flush=True)

    return df_analysis


if __name__ == "__main__":
    run_feature_analysis(sample_entities=5000)
