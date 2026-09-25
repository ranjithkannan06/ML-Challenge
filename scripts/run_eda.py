"""
Phase 1 Execution Script: End-to-End Dataset Discovery, Inspection & Data Audit.
Executes complete Phase 1 audit on the Amazon ML Challenge dataset,
saves all required artifacts to artifacts/eda/, and prints the final report.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure src is in Python path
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
from src.business_entity_resolution.eda import (
    analyze_country_distribution,
    analyze_duplicates,
    analyze_entity_ids,
    analyze_ground_truth,
    analyze_missing_data,
    analyze_text_column,
    audit_dataset_schema,
    validate_ground_truth,
)


def run_phase1_audit():
    total_start_time = time.time()
    print("=" * 70)
    print("STARTING PHASE 1 — DATASET DISCOVERY, INSPECTION & DATA AUDIT")
    print("=" * 70)

    # 1. Config & File Discovery
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    artifacts_dir = project_root / config.get("artifacts_dir", "artifacts/eda")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/6] Discovered Dataset Root: {dataset_root}")
    print(f"      Artifacts Directory: {artifacts_dir}")

    discovery = discover_files(dataset_root)
    file_discovery_records = []
    total_disk_bytes = 0

    print("\n--- FILE DISCOVERY ---")
    for key, info in discovery.items():
        total_disk_bytes += info["size_bytes"]
        file_discovery_records.append(info)
        status = "EXISTS" if info["exists"] else "MISSING"
        print(f"  {key:20s} | {status:7s} | {info['size_mb']:8.2f} MB | {info['filename']}")

    # Containers for aggregated reports
    schema_records = []
    missing_records = []
    duplicate_records = []
    country_records = []
    name_records = []
    address_records = []
    id_records = []

    dataset_performance = {}

    # Sets to hold IDs for ground-truth validation
    s1_train_ids = set()
    s2_train_ids = set()
    s3_train_ids = set()

    # Dataframes needed for validation
    df_gt = None
    df_s1_train_sample = None

    # Load and audit datasets one-by-one to optimize memory
    files_order = [
        "train_source1", "train_source2", "train_source3",
        "test_source1", "test_source2", "test_source3",
        "train_ground_truth"
    ]

    print("\n[2/6] Loading datasets and performing column/text/duplicate audits...")
    for key in files_order:
        info = discovery[key]
        if not info["exists"]:
            raise FileNotFoundError(f"Missing required file: {info['path']}")

        t0_load = time.time()
        is_gt = (key == "train_ground_truth")
        
        print(f"  --> Loading {info['filename']} ({info['size_mb']} MB)...")
        if is_gt:
            df = load_ground_truth(info["path"], keep_default_na=False)
        else:
            df = load_source_file(info["path"], keep_default_na=False)
        
        load_time = round(time.time() - t0_load, 2)
        mem_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
        print(f"      Loaded {len(df):,} rows, {len(df.columns)} cols in {load_time}s (RAM: {mem_mb} MB)")

        t0_audit = time.time()
        
        # Schema audit
        schema_records.extend(audit_dataset_schema(key, df, is_ground_truth=is_gt))

        # Missing data audit
        missing_records.extend(analyze_missing_data(key, df))

        # Duplicate audit
        duplicate_records.append(analyze_duplicates(key, df, is_ground_truth=is_gt))

        # ID audit
        id_records.append(analyze_entity_ids(key, df, is_ground_truth=is_gt))

        if not is_gt:
            # Country distribution
            country_records.extend(analyze_country_distribution(key, df, split=info["split"]))

            # Business Name analysis
            if "business_name" in df.columns:
                name_records.append(analyze_text_column(key, df["business_name"], is_name=True))

            # Business Address analysis
            if "business_address" in df.columns:
                address_records.append(analyze_text_column(key, df["business_address"], is_name=False))

            # Retain ID sets for ground truth cross-validation
            if key == "train_source1":
                s1_train_ids = set(df["entity_id"].dropna())
                df_s1_train_sample = df[["entity_id"]]
            elif key == "train_source2":
                s2_train_ids = set(df["entity_id"].dropna())
            elif key == "train_source3":
                s3_train_ids = set(df["entity_id"].dropna())
        else:
            df_gt = df

        audit_time = round(time.time() - t0_audit, 2)
        dataset_performance[key] = {
            "filename": info["filename"],
            "rows": len(df),
            "columns": len(df.columns),
            "disk_mb": info["size_mb"],
            "memory_ram_mb": mem_mb,
            "load_time_seconds": load_time,
            "audit_time_seconds": audit_time,
        }

        # Clean up non-GT dataframes from RAM
        if not is_gt and key != "train_source1":
            del df
            gc.collect()

    print("\n[3/6] Analyzing Ground Truth distribution and match characteristics...")
    gt_summary_df, alignment_stats = analyze_ground_truth(df_gt, df_s1_train=df_s1_train_sample)

    print("\n[4/6] Validating Ground Truth consistency against Source 1, 2, and 3...")
    t0_val = time.time()
    # Create lightweight mock or pass actual sets
    # We can validate using the sets collected
    validation_records = []
    
    dup_s1_rows = int(df_gt["source1_entity_id"].duplicated().sum())
    validation_records.append({
        "check": "duplicate_s1_rows_in_gt",
        "status": "PASS" if dup_s1_rows == 0 else "FAIL",
        "issue_count": dup_s1_rows,
        "details": f"Found {dup_s1_rows} duplicate source1_entity_id rows in train_ground_truth.tsv"
    })

    gt_s1_ids = set(df_gt["source1_entity_id"].dropna())
    missing_in_gt = len(s1_train_ids - gt_s1_ids)
    validation_records.append({
        "check": "train_s1_ids_missing_from_gt",
        "status": "PASS" if missing_in_gt == 0 else "FAIL",
        "issue_count": missing_in_gt,
        "details": f"{missing_in_gt} IDs from train_source1.tsv are missing from ground truth"
    })

    extra_in_gt = len(gt_s1_ids - s1_train_ids)
    validation_records.append({
        "check": "gt_s1_ids_not_in_train_s1",
        "status": "WARN" if extra_in_gt > 0 else "PASS",
        "issue_count": extra_in_gt,
        "details": f"{extra_in_gt} IDs in train_ground_truth.tsv do not exist in train_source1.tsv"
    })

    clean_matches = df_gt["matched_entity_ids"].fillna("").astype(str).str.strip()
    invalid_s2_count = 0
    invalid_s3_count = 0
    invalid_s1_count = 0
    unknown_prefix_count = 0
    duplicate_within_row_count = 0
    malformed_id_count = 0

    import re
    valid_id_regex = re.compile(r"^S[1-3]-\d+$")

    for m_str in clean_matches:
        if not m_str:
            continue
        items = [x.strip() for x in m_str.split(",")]
        if len(items) != len(set(items)):
            duplicate_within_row_count += (len(items) - len(set(items)))
        for item in items:
            if not item:
                malformed_id_count += 1
                continue
            if not valid_id_regex.match(item):
                malformed_id_count += 1
            if item.startswith("S1-"):
                invalid_s1_count += 1
            elif item.startswith("S2-"):
                if item not in s2_train_ids:
                    invalid_s2_count += 1
            elif item.startswith("S3-"):
                if item not in s3_train_ids:
                    invalid_s3_count += 1
            else:
                unknown_prefix_count += 1

    validation_records.extend([
        {
            "check": "invalid_s2_matched_ids",
            "status": "PASS" if invalid_s2_count == 0 else "FAIL",
            "issue_count": invalid_s2_count,
            "details": f"{invalid_s2_count} matched IDs with prefix S2- do not exist in train_source2.tsv"
        },
        {
            "check": "invalid_s3_matched_ids",
            "status": "PASS" if invalid_s3_count == 0 else "FAIL",
            "issue_count": invalid_s3_count,
            "details": f"{invalid_s3_count} matched IDs with prefix S3- do not exist in train_source3.tsv"
        },
        {
            "check": "s1_ids_in_matched_lists",
            "status": "PASS" if invalid_s1_count == 0 else "FAIL",
            "issue_count": invalid_s1_count,
            "details": f"{invalid_s1_count} matched IDs have S1- prefix (ground truth must only contain S2/S3)"
        },
        {
            "check": "unknown_prefix_matched_ids",
            "status": "PASS" if unknown_prefix_count == 0 else "FAIL",
            "issue_count": unknown_prefix_count,
            "details": f"{unknown_prefix_count} matched IDs have unexpected prefixes"
        },
        {
            "check": "duplicate_ids_within_row",
            "status": "PASS" if duplicate_within_row_count == 0 else "FAIL",
            "issue_count": duplicate_within_row_count,
            "details": f"{duplicate_within_row_count} duplicate matched IDs found within the same ground-truth row"
        },
        {
            "check": "malformed_match_list_entries",
            "status": "PASS" if malformed_id_count == 0 else "FAIL",
            "issue_count": malformed_id_count,
            "details": f"{malformed_id_count} malformed or invalid ID strings in match lists"
        },
    ])
    gt_validation_df = pd.DataFrame(validation_records)
    print(f"      Validation completed in {round(time.time() - t0_val, 2)}s")

    print("\n[5/6] Saving all Phase 1 EDA Artifacts...")
    # Convert lists to DataFrames and save
    schema_df = pd.DataFrame(schema_records)
    schema_df.to_csv(artifacts_dir / "schema_report.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'schema_report.csv'}")

    missing_df = pd.DataFrame(missing_records)
    missing_df.to_csv(artifacts_dir / "missing_values.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'missing_values.csv'}")

    duplicate_df = pd.DataFrame(duplicate_records)
    duplicate_df.to_csv(artifacts_dir / "duplicate_report.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'duplicate_report.csv'}")

    country_df = pd.DataFrame(country_records)
    country_df.to_csv(artifacts_dir / "country_distribution.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'country_distribution.csv'}")

    name_df = pd.DataFrame(name_records)
    name_df.to_csv(artifacts_dir / "name_statistics.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'name_statistics.csv'}")

    address_df = pd.DataFrame(address_records)
    address_df.to_csv(artifacts_dir / "address_statistics.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'address_statistics.csv'}")

    gt_summary_df.to_csv(artifacts_dir / "ground_truth_summary.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'ground_truth_summary.csv'}")

    gt_validation_df.to_csv(artifacts_dir / "ground_truth_validation.csv", index=False)
    print(f"  Saved -> {artifacts_dir / 'ground_truth_validation.csv'}")

    # Dataset Summary JSON
    total_execution_time = round(time.time() - total_start_time, 2)
    summary_json = {
        "dataset_root": str(dataset_root),
        "total_disk_mb": round(total_disk_bytes / (1024 * 1024), 2),
        "total_records_all_files": sum(perf["rows"] for perf in dataset_performance.values()),
        "total_execution_time_seconds": total_execution_time,
        "datasets": dataset_performance,
        "alignment_summary": alignment_stats,
        "entity_id_summary": id_records,
    }
    def json_serializer(o):
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(artifacts_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, default=json_serializer)
    print(f"  Saved -> {artifacts_dir / 'dataset_summary.json'}")

    print("\n[6/6] Generating Final Summary Report...")
    print("=" * 70)
    print("PHASE 1 — DATA AUDIT COMPLETE")
    print("=" * 70)

    # Print summary tables
    print("\nA. DATASET DISCOVERY")
    for key, info in discovery.items():
        print(f"  - {info['filename']}: exists={info['exists']}, size={info['size_mb']} MB, role={info['role']}")

    print("\nB. DATASET SIZE & PERFORMANCE")
    for key, perf in dataset_performance.items():
        print(f"  - {perf['filename']}: {perf['rows']:,} rows, {perf['columns']} cols, RAM: {perf['memory_ram_mb']} MB, Load: {perf['load_time_seconds']}s, Audit: {perf['audit_time_seconds']}s")
    print(f"  Total disk: {round(total_disk_bytes / (1024*1024), 2)} MB | Total execution time: {total_execution_time}s")

    print("\nC. SCHEMA")
    for item in schema_records:
        if item["column_name"] in ["business_name", "business_address", "country", "source1_entity_id", "matched_entity_ids"]:
            print(f"  - {item['dataset']}.{item['column_name']}: dtype={item['dtype']}, unique={item['unique_values']:,}, missing={item['missing_total']:,} ({item['missing_percentage']}%)")

    print("\nD. MISSING DATA HIGHLIGHTS")
    for m in missing_records:
        if m["total_effectively_missing"] > 0:
            print(f"  - {m['dataset']}.{m['column_name']}: {m['total_effectively_missing']:,} missing ({m['total_effectively_missing_percentage']}%) [empty={m['empty_string_count']:,}, ws={m['whitespace_only_count']:,}, nan={m['null_or_nan_count']:,}]")

    print("\nE. DUPLICATES HIGHLIGHTS")
    for d in duplicate_records:
        print(f"  - {d['dataset']}: dup_ids={d['duplicate_entity_ids']}, dup_rows={d['duplicate_complete_rows']}, unique_names={d['unique_business_names']:,}, rep_names={d['unique_repeated_names']:,}")

    print("\nF. COUNTRY DISTRIBUTION")
    for c in country_records:
        print(f"  - [{c['split']}] {c['dataset']}: {c['country']} -> {c['count']:,} ({c['percentage']}%)")

    print("\nG. BUSINESS NAME CHARACTERISTICS")
    for n in name_records:
        print(f"  - {n['dataset']}: len(min={n['min_length']}, max={n['max_length']}, mean={n['mean_length']}), digits={n['containing_digits']:,} ({n['containing_digits_pct']}%), punct={n['containing_punctuation']:,} ({n['containing_punctuation_pct']}%), unicode={n['containing_non_ascii_unicode']:,} ({n['containing_non_ascii_unicode_pct']}%), legal={n['containing_legal_suffix']:,} ({n['containing_legal_suffix_pct']}%)")

    print("\nH. ADDRESS CHARACTERISTICS")
    for a in address_records:
        print(f"  - {a['dataset']}: len(min={a['min_length']}, max={a['max_length']}, mean={a['mean_length']}), empty={a['empty_records']:,}, digits={a['containing_digits']:,} ({a['containing_digits_pct']}%), punct={a['containing_punctuation']:,} ({a['containing_punctuation_pct']}%), unicode={a['containing_non_ascii_unicode']:,} ({a['containing_non_ascii_unicode_pct']}%)")

    print("\nI. GROUND TRUTH SUMMARY")
    for idx, row in gt_summary_df.iterrows():
        pct_str = f" ({row['percentage']}%)" if pd.notna(row['percentage']) else ""
        print(f"  - {row['metric']}: {row['value']:,}{pct_str} -- {row['description']}")

    print("\nJ. GROUND TRUTH VALIDATION")
    for idx, row in gt_validation_df.iterrows():
        print(f"  - [{row['status']}] {row['check']}: issues={row['issue_count']:,} -- {row['details']}")

    print("\n" + "=" * 70)
    print("PHASE 1 AUDIT SUCCESSFULLY COMPLETED")
    print("=" * 70)

    return summary_json


if __name__ == "__main__":
    run_phase1_audit()
