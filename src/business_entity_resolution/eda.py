"""
Exploratory Data Analysis (EDA) and Data Audit module.
Provides comprehensive, reusable audit functions for schemas, missing data,
duplicates, business names, addresses, countries, entity IDs, and ground truth.
"""

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import re
import string
import time
import pandas as pd
import numpy as np

from .data_loader import (
    discover_files,
    get_project_root,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)


# Compiled regular expressions for text statistics
RE_DIGITS = re.compile(r"\d")
RE_PUNCT = re.compile(r"[" + re.escape(string.punctuation) + r"]")
RE_SYMBOLS = re.compile(r"[$€£¥%#@*+=\\~<>|^_`]")
RE_NON_ASCII = re.compile(r"[^\x00-\x7F]")
RE_LEGAL_SUFFIX = re.compile(
    r"\b(?:inc|incorporated|corp|corporation|llc|ltd|limited|pvt|private\s+limited|co|company|sarl|gmbh|sa|bv|nv|plc|llp|lp)\b",
    re.IGNORECASE
)


def audit_dataset_schema(dataset_name: str, df: pd.DataFrame, is_ground_truth: bool = False) -> List[dict]:
    """
    Audit schema, memory, missingness, and uniqueness for every column in a dataset.
    """
    total_rows = len(df)
    total_cols = len(df.columns)
    
    # Dataset-level duplicate checks
    dup_complete_rows = int(df.duplicated().sum())
    id_col = "source1_entity_id" if is_ground_truth else "entity_id"
    dup_entity_ids = int(df[id_col].duplicated().sum()) if id_col in df.columns else 0

    records = []
    for col in df.columns:
        series = df[col]
        mem_mb = round(series.memory_usage(deep=True) / (1024 * 1024), 3)
        unique_vals = int(series.nunique())
        
        # Raw missingness breakdown
        null_count = int(series.isna().sum())
        clean_series = series.fillna("").astype(str)
        empty_str_count = int((clean_series == "").sum())
        ws_only_count = int(((clean_series != "") & (clean_series.str.strip() == "")).sum())
        
        missing_count = null_count + empty_str_count
        missing_pct = round((missing_count / total_rows * 100), 4) if total_rows > 0 else 0.0

        records.append({
            "dataset": dataset_name,
            "total_rows": total_rows,
            "total_columns": total_cols,
            "column_name": col,
            "dtype": str(series.dtype),
            "memory_usage_mb": mem_mb,
            "unique_values": unique_vals,
            "null_values": null_count,
            "empty_strings": empty_str_count,
            "whitespace_only": ws_only_count,
            "missing_total": missing_count,
            "missing_percentage": missing_pct,
            "duplicate_complete_rows": dup_complete_rows,
            "duplicate_entity_ids": dup_entity_ids,
        })
    return records


def analyze_missing_data(dataset_name: str, df: pd.DataFrame) -> List[dict]:
    """
    Detailed missing data analysis separating NaN/None, empty string, and whitespace-only string.
    """
    total_rows = len(df)
    records = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        clean_series = series.fillna("").astype(str)
        empty_count = int((clean_series == "").sum())
        ws_count = int(((clean_series != "") & (clean_series.str.strip() == "")).sum())
        total_effectively_missing = null_count + empty_count + ws_count

        records.append({
            "dataset": dataset_name,
            "column_name": col,
            "total_rows": total_rows,
            "null_or_nan_count": null_count,
            "null_or_nan_percentage": round(null_count / total_rows * 100, 4) if total_rows > 0 else 0.0,
            "empty_string_count": empty_count,
            "empty_string_percentage": round(empty_count / total_rows * 100, 4) if total_rows > 0 else 0.0,
            "whitespace_only_count": ws_count,
            "whitespace_only_percentage": round(ws_count / total_rows * 100, 4) if total_rows > 0 else 0.0,
            "total_effectively_missing": total_effectively_missing,
            "total_effectively_missing_percentage": round(total_effectively_missing / total_rows * 100, 4) if total_rows > 0 else 0.0,
        })
    return records


def analyze_duplicates(dataset_name: str, df: pd.DataFrame, is_ground_truth: bool = False) -> dict:
    """
    Duplicate analysis for entity IDs, rows, business names, and addresses.
    """
    total_rows = len(df)
    id_col = "source1_entity_id" if is_ground_truth else "entity_id"

    unique_entity_ids = int(df[id_col].nunique()) if id_col in df.columns else 0
    duplicate_entity_ids = int(df[id_col].duplicated().sum()) if id_col in df.columns else 0
    duplicate_rows = int(df.duplicated().sum())

    res = {
        "dataset": dataset_name,
        "total_rows": total_rows,
        "unique_entity_ids": unique_entity_ids,
        "duplicate_entity_ids": duplicate_entity_ids,
        "duplicate_complete_rows": duplicate_rows,
        "exact_duplicate_records": duplicate_rows,
    }

    if "business_name" in df.columns:
        names = df["business_name"].fillna("").astype(str)
        unique_names = int(names.nunique())
        repeated_name_rows = int(names.duplicated().sum())
        name_counts = names.value_counts()
        unique_repeated_names = int((name_counts > 1).sum())
        res.update({
            "unique_business_names": unique_names,
            "repeated_business_name_rows": repeated_name_rows,
            "unique_repeated_names": unique_repeated_names,
        })
    else:
        res.update({
            "unique_business_names": 0,
            "repeated_business_name_rows": 0,
            "unique_repeated_names": 0,
        })

    if "business_address" in df.columns:
        addresses = df["business_address"].fillna("").astype(str)
        unique_addresses = int(addresses.nunique())
        repeated_address_rows = int(addresses.duplicated().sum())
        addr_counts = addresses.value_counts()
        unique_repeated_addresses = int((addr_counts > 1).sum())
        res.update({
            "unique_addresses": unique_addresses,
            "repeated_address_rows": repeated_address_rows,
            "unique_repeated_addresses": unique_repeated_addresses,
        })
    else:
        res.update({
            "unique_addresses": 0,
            "repeated_address_rows": 0,
            "unique_repeated_addresses": 0,
        })

    return res


def analyze_country_distribution(dataset_name: str, df: pd.DataFrame, split: str) -> List[dict]:
    """
    Analyze country distribution dynamically without hardcoding countries.
    """
    total_rows = len(df)
    records = []
    if "country" not in df.columns:
        return records

    series = df["country"].fillna("").astype(str)
    missing_count = int(((series == "") | (series.isna())).sum())
    non_missing = series[series != ""]
    counts = non_missing.value_counts()

    for country, count in counts.items():
        records.append({
            "dataset": dataset_name,
            "split": split,
            "country": country,
            "count": int(count),
            "percentage": round(count / total_rows * 100, 4) if total_rows > 0 else 0.0,
            "missing_country_count": missing_count,
        })

    if missing_count > 0:
        records.append({
            "dataset": dataset_name,
            "split": split,
            "country": "<MISSING>",
            "count": missing_count,
            "percentage": round(missing_count / total_rows * 100, 4) if total_rows > 0 else 0.0,
            "missing_country_count": missing_count,
        })

    return records


def analyze_text_column(
    dataset_name: str,
    series: pd.Series,
    is_name: bool = True
) -> dict:
    """
    Analyze text length, character composition, symbols, Unicode, and patterns without normalizing.
    """
    total_records = len(series)
    null_count = int(series.isna().sum())
    clean_series = series.fillna("").astype(str)
    empty_count = int((clean_series == "").sum())

    non_empty = clean_series[clean_series != ""]
    unique_count = int(non_empty.nunique())
    repeated_count = int(non_empty.duplicated().sum())

    if len(non_empty) > 0:
        lengths = non_empty.str.len()
        min_len = int(lengths.min())
        max_len = int(lengths.max())
        mean_len = round(float(lengths.mean()), 2)
        median_len = round(float(lengths.median()), 2)
        std_len = round(float(lengths.std()), 2) if len(non_empty) > 1 else 0.0

        digits_count = int(non_empty.str.contains(r"\d", regex=True).sum())
        punct_count = int(non_empty.str.contains(r"[" + re.escape(string.punctuation) + r"]", regex=True).sum())
        symbols_count = int(non_empty.str.contains(r"[$€£¥%#@*+=\\~<>|^_`]", regex=True).sum())
        unicode_count = int(non_empty.str.contains(r"[^\x00-\x7F]", regex=True).sum())
        
        # Specific threshold lengths
        if is_name:
            very_short_count = int((lengths <= 3).sum())
            very_long_count = int((lengths >= 50).sum())
            amp_count = int(non_empty.str.contains("&", regex=False).sum())
            legal_count = int(non_empty.str.contains(RE_LEGAL_SUFFIX, regex=True).sum())
        else:
            very_short_count = int((lengths <= 10).sum())
            very_long_count = int((lengths >= 100).sum())
            amp_count = int(non_empty.str.contains("&", regex=False).sum())
            legal_count = 0
    else:
        min_len = max_len = mean_len = median_len = std_len = 0
        digits_count = punct_count = symbols_count = unicode_count = 0
        very_short_count = very_long_count = amp_count = legal_count = 0

    res = {
        "dataset": dataset_name,
        "total_records": total_records,
        "missing_records": null_count,
        "empty_records": empty_count,
        "unique_records": unique_count,
        "repeated_records": repeated_count,
        "min_length": min_len,
        "max_length": max_len,
        "mean_length": mean_len,
        "median_length": median_len,
        "std_length": std_len,
        "containing_digits": digits_count,
        "containing_digits_pct": round(digits_count / total_records * 100, 3) if total_records > 0 else 0.0,
        "containing_punctuation": punct_count,
        "containing_punctuation_pct": round(punct_count / total_records * 100, 3) if total_records > 0 else 0.0,
        "containing_symbols": symbols_count,
        "containing_symbols_pct": round(symbols_count / total_records * 100, 3) if total_records > 0 else 0.0,
        "containing_non_ascii_unicode": unicode_count,
        "containing_non_ascii_unicode_pct": round(unicode_count / total_records * 100, 3) if total_records > 0 else 0.0,
        "very_short_records": very_short_count,
        "very_short_records_pct": round(very_short_count / total_records * 100, 3) if total_records > 0 else 0.0,
        "very_long_records": very_long_count,
        "very_long_records_pct": round(very_long_count / total_records * 100, 3) if total_records > 0 else 0.0,
    }

    if is_name:
        res["containing_ampersand"] = amp_count
        res["containing_ampersand_pct"] = round(amp_count / total_records * 100, 3) if total_records > 0 else 0.0
        res["containing_legal_suffix"] = legal_count
        res["containing_legal_suffix_pct"] = round(legal_count / total_records * 100, 3) if total_records > 0 else 0.0

    return res


def analyze_entity_ids(dataset_name: str, df: pd.DataFrame, is_ground_truth: bool = False) -> dict:
    """
    Analyze entity ID characteristics, prefixes, unexpected formats, and missing values.
    """
    total = len(df)
    id_col = "source1_entity_id" if is_ground_truth else "entity_id"
    if id_col not in df.columns:
        return {"dataset": dataset_name, "error": f"{id_col} column missing"}

    series = df[id_col].fillna("").astype(str)
    missing_count = int((series == "").sum())
    non_empty = series[series != ""]
    unique_count = int(non_empty.nunique())
    dup_count = int(non_empty.duplicated().sum())

    # Prefix analysis
    prefixes = non_empty.apply(lambda x: x.split("-")[0] if "-" in x else "NO_HYPHEN")
    prefix_counts = dict(prefixes.value_counts())

    # Format verification (e.g. S[1-3]-\d+)
    valid_format_regex = re.compile(r"^S[1-3]-\d+$")
    valid_format_count = int(non_empty.str.match(valid_format_regex).sum())
    unexpected_format_count = len(non_empty) - valid_format_count

    return {
        "dataset": dataset_name,
        "id_column": id_col,
        "total_ids": total,
        "unique_ids": unique_count,
        "duplicate_ids": dup_count,
        "missing_ids": missing_count,
        "prefix_counts": prefix_counts,
        "valid_format_count": valid_format_count,
        "unexpected_format_count": unexpected_format_count,
    }


def analyze_ground_truth(
    df_gt: pd.DataFrame,
    df_s1_train: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Comprehensive analysis of train_ground_truth.tsv:
    - Match counts (0, 1, 2+)
    - Match distribution per S1 entity
    - S2 vs S3 contributions
    - Comparison against train_source1.tsv entities
    """
    total_gt_rows = len(df_gt)
    clean_gt = df_gt.copy()
    clean_gt["matched_entity_ids"] = clean_gt["matched_entity_ids"].fillna("").astype(str).str.strip()

    # Function to parse matches
    def parse_matches(m_str: str) -> List[str]:
        if not m_str:
            return []
        return [m.strip() for m in m_str.split(",") if m.strip()]

    # Vectorized match parsing
    clean_gt["match_list"] = clean_gt["matched_entity_ids"].apply(parse_matches)
    clean_gt["match_count"] = clean_gt["match_list"].apply(len)
    clean_gt["s2_count"] = clean_gt["match_list"].apply(lambda lst: sum(1 for x in lst if x.startswith("S2-")))
    clean_gt["s3_count"] = clean_gt["match_list"].apply(lambda lst: sum(1 for x in lst if x.startswith("S3-")))
    clean_gt["other_count"] = clean_gt["match_count"] - (clean_gt["s2_count"] + clean_gt["s3_count"])

    total_s1_in_gt = int(clean_gt["source1_entity_id"].nunique())
    zero_matches = int((clean_gt["match_count"] == 0).sum())
    one_match = int((clean_gt["match_count"] == 1).sum())
    multi_matches = int((clean_gt["match_count"] >= 2).sum())

    total_s2_matches = int(clean_gt["s2_count"].sum())
    total_s3_matches = int(clean_gt["s3_count"].sum())
    total_all_matches = int(clean_gt["match_count"].sum())

    avg_matches = round(float(clean_gt["match_count"].mean()), 3)
    median_matches = round(float(clean_gt["match_count"].median()), 1)
    max_matches = int(clean_gt["match_count"].max())

    # Categorize match distribution
    dist_0 = zero_matches
    dist_1 = one_match
    dist_2 = int((clean_gt["match_count"] == 2).sum())
    dist_3 = int((clean_gt["match_count"] == 3).sum())
    dist_4 = int((clean_gt["match_count"] == 4).sum())
    dist_5 = int((clean_gt["match_count"] == 5).sum())
    dist_6_10 = int(((clean_gt["match_count"] >= 6) & (clean_gt["match_count"] <= 10)).sum())
    dist_11_plus = int((clean_gt["match_count"] >= 11).sum())

    summary_rows = [
        {"metric": "total_ground_truth_rows", "value": total_gt_rows, "percentage": 100.0, "description": "Total rows in train_ground_truth.tsv"},
        {"metric": "unique_source1_entities_in_gt", "value": total_s1_in_gt, "percentage": round(total_s1_in_gt / total_gt_rows * 100, 2), "description": "Unique source1_entity_id in GT"},
        {"metric": "zero_match_entities", "value": zero_matches, "percentage": round(zero_matches / total_gt_rows * 100, 3), "description": "S1 entities with 0 matches (singletons)"},
        {"metric": "one_match_entities", "value": one_match, "percentage": round(one_match / total_gt_rows * 100, 3), "description": "S1 entities with exactly 1 match (1-to-1)"},
        {"metric": "multi_match_entities", "value": multi_matches, "percentage": round(multi_matches / total_gt_rows * 100, 3), "description": "S1 entities with 2+ matches (1-to-many)"},
        {"metric": "total_s2_matches", "value": total_s2_matches, "percentage": round(total_s2_matches / total_all_matches * 100, 3) if total_all_matches > 0 else 0, "description": "Total matches pointing to Source 2"},
        {"metric": "total_s3_matches", "value": total_s3_matches, "percentage": round(total_s3_matches / total_all_matches * 100, 3) if total_all_matches > 0 else 0, "description": "Total matches pointing to Source 3"},
        {"metric": "total_matches_overall", "value": total_all_matches, "percentage": 100.0, "description": "Sum of all matched S2 + S3 entities"},
        {"metric": "average_matches_per_s1", "value": avg_matches, "percentage": None, "description": "Mean matches per Source 1 entity"},
        {"metric": "median_matches_per_s1", "value": median_matches, "percentage": None, "description": "Median matches per Source 1 entity"},
        {"metric": "maximum_matches_single_s1", "value": max_matches, "percentage": None, "description": "Maximum matches assigned to a single Source 1 entity"},
        {"metric": "distribution_count_0", "value": dist_0, "percentage": round(dist_0 / total_gt_rows * 100, 3), "description": "Entities with 0 matches"},
        {"metric": "distribution_count_1", "value": dist_1, "percentage": round(dist_1 / total_gt_rows * 100, 3), "description": "Entities with 1 match"},
        {"metric": "distribution_count_2", "value": dist_2, "percentage": round(dist_2 / total_gt_rows * 100, 3), "description": "Entities with 2 matches"},
        {"metric": "distribution_count_3", "value": dist_3, "percentage": round(dist_3 / total_gt_rows * 100, 3), "description": "Entities with 3 matches"},
        {"metric": "distribution_count_4", "value": dist_4, "percentage": round(dist_4 / total_gt_rows * 100, 3), "description": "Entities with 4 matches"},
        {"metric": "distribution_count_5", "value": dist_5, "percentage": round(dist_5 / total_gt_rows * 100, 3), "description": "Entities with 5 matches"},
        {"metric": "distribution_count_6_to_10", "value": dist_6_10, "percentage": round(dist_6_10 / total_gt_rows * 100, 3), "description": "Entities with 6 to 10 matches"},
        {"metric": "distribution_count_11_plus", "value": dist_11_plus, "percentage": round(dist_11_plus / total_gt_rows * 100, 3), "description": "Entities with 11 or more matches"},
    ]

    # If train_source1 provided, calculate alignment
    alignment_stats = {}
    if df_s1_train is not None:
        s1_ids = set(df_s1_train["entity_id"].dropna())
        gt_ids = set(clean_gt["source1_entity_id"].dropna())
        s1_in_gt = len(s1_ids.intersection(gt_ids))
        gt_not_in_s1 = len(gt_ids - s1_ids)
        s1_not_in_gt = len(s1_ids - gt_ids)

        alignment_stats = {
            "total_s1_train_records": len(df_s1_train),
            "train_s1_entities_in_gt": s1_in_gt,
            "gt_entities_not_in_train_s1": gt_not_in_s1,
            "train_s1_entities_not_in_gt": s1_not_in_gt,
        }

        summary_rows.extend([
            {"metric": "train_s1_records", "value": len(df_s1_train), "percentage": None, "description": "Total records in train_source1.tsv"},
            {"metric": "train_s1_in_gt", "value": s1_in_gt, "percentage": round(s1_in_gt / len(df_s1_train) * 100, 3) if len(df_s1_train) > 0 else 0, "description": "Train S1 records present in GT"},
            {"metric": "gt_records_not_in_train_s1", "value": gt_not_in_s1, "percentage": round(gt_not_in_s1 / total_gt_rows * 100, 3), "description": "GT records NOT present in train_source1.tsv"},
            {"metric": "train_s1_not_in_gt", "value": s1_not_in_gt, "percentage": 0.0, "description": "Train S1 records missing from GT"},
        ])

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, alignment_stats


def validate_ground_truth(
    df_gt: pd.DataFrame,
    df_s1_train: pd.DataFrame,
    df_s2_train: pd.DataFrame,
    df_s3_train: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate training ground truth consistency against actual source files:
    - Invalid S2 IDs
    - Invalid S3 IDs
    - Invalid S1 IDs
    - Duplicate matched IDs within one row
    - Malformed match lists
    - Missing S1 IDs
    - Duplicate S1 rows
    """
    validation_records = []
    
    # 1. Duplicate S1 rows in ground truth
    dup_s1_rows = int(df_gt["source1_entity_id"].duplicated().sum())
    validation_records.append({
        "check": "duplicate_s1_rows_in_gt",
        "status": "PASS" if dup_s1_rows == 0 else "FAIL",
        "issue_count": dup_s1_rows,
        "details": f"Found {dup_s1_rows} duplicate source1_entity_id rows in train_ground_truth.tsv"
    })

    # 2. Check S1 IDs against train_source1.tsv
    s1_valid_ids = set(df_s1_train["entity_id"].dropna())
    gt_s1_ids = set(df_gt["source1_entity_id"].dropna())
    
    missing_in_gt = len(s1_valid_ids - gt_s1_ids)
    validation_records.append({
        "check": "train_s1_ids_missing_from_gt",
        "status": "PASS" if missing_in_gt == 0 else "FAIL",
        "issue_count": missing_in_gt,
        "details": f"{missing_in_gt} IDs from train_source1.tsv are missing from ground truth"
    })

    extra_in_gt = len(gt_s1_ids - s1_valid_ids)
    validation_records.append({
        "check": "gt_s1_ids_not_in_train_s1",
        "status": "WARN" if extra_in_gt > 0 else "PASS",
        "issue_count": extra_in_gt,
        "details": f"{extra_in_gt} IDs in train_ground_truth.tsv do not exist in train_source1.tsv"
    })

    # 3. Parse and check all matched entity IDs
    s2_valid_ids = set(df_s2_train["entity_id"].dropna())
    s3_valid_ids = set(df_s3_train["entity_id"].dropna())

    clean_matches = df_gt["matched_entity_ids"].fillna("").astype(str).str.strip()
    
    invalid_s2_count = 0
    invalid_s3_count = 0
    invalid_s1_count = 0
    unknown_prefix_count = 0
    duplicate_within_row_count = 0
    malformed_id_count = 0

    valid_id_regex = re.compile(r"^S[1-3]-\d+$")

    for m_str in clean_matches:
        if not m_str:
            continue
        items = [x.strip() for x in m_str.split(",")]
        # Check duplicate within row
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
                if item not in s2_valid_ids:
                    invalid_s2_count += 1
            elif item.startswith("S3-"):
                if item not in s3_valid_ids:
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

    return pd.DataFrame(validation_records)
