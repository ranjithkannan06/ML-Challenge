"""
Phase 10: Step 3 - Blocking Failure Forensic Analysis.
Analyzes the 28,851 BLOCKED_OUT true matches to categorize root causes
and produce reports/phase10_blocking_failure_analysis.csv.
"""

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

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
from src.business_entity_resolution.normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)


def categorize_failure(
    s1_name_raw: str,
    cand_name_raw: str,
    s1_addr_raw: str,
    cand_addr_raw: str,
    s1_country: str,
    cand_country: str,
) -> Tuple[str, str]:
    """
    Categorize why the existing blocking rules failed on this true match pair.
    Returns: (failure_category, diagnostic_notes)
    """
    # Check country mismatch
    if s1_country.strip().upper() != cand_country.strip().upper():
        return "country_mismatch", f"Countries differ: '{s1_country}' vs '{cand_country}'"

    # Normalized versions
    s1_norm = normalize_business_name(s1_name_raw, strip_legal=True, sort_tokens=False)
    cand_norm = normalize_business_name(cand_name_raw, strip_legal=True, sort_tokens=False)

    if not s1_norm or not cand_norm:
        return "empty_name_after_norm", "One of the business names normalized to empty string"

    # Exact normalized match? (Should not happen if blocked out, but check)
    if s1_norm == cand_norm:
        return "blocking_bug", "Normalized names match exactly but were not retrieved"

    s1_tokens = set(s1_norm.split())
    cand_tokens = set(cand_norm.split())

    # 1. Token Superset / Subset (One name contains all tokens of the other plus extra branch/type/location tokens)
    if s1_tokens.issubset(cand_tokens) or cand_tokens.issubset(s1_tokens):
        extra = cand_tokens - s1_tokens if s1_tokens.issubset(cand_tokens) else s1_tokens - cand_tokens
        return "token_subset_superset", f"One name contains extra tokens: {sorted(list(extra))[:4]}"

    # 2. Token overlap >= 50%
    inter = s1_tokens.intersection(cand_tokens)
    union = s1_tokens.union(cand_tokens)
    jaccard = len(inter) / len(union) if union else 0.0

    if jaccard >= 0.50:
        return "high_token_overlap", f"Shared tokens {sorted(list(inter))[:3]} with Jaccard={jaccard:.2f}"

    # 3. Spelling variation / typo (Levenshtein distance <= 3 or RapidFuzz ratio >= 80)
    lev_dist = Levenshtein.distance(s1_norm, cand_norm)
    if lev_dist <= 3 or fuzz.ratio(s1_norm, cand_norm) >= 80:
        return "spelling_variation_typo", f"Levenshtein distance={lev_dist}, ratio={fuzz.ratio(s1_norm, cand_norm):.1f}"

    # 4. Word Order / Token Permutation with minor variation
    if sorted(s1_norm.split()) == sorted(cand_norm.split()):
        return "word_order_variation", "Tokens are exact anagrams"

    # 5. Shared First Significant Token (Prefix match)
    s1_words = s1_norm.split()
    cand_words = cand_norm.split()
    if s1_words and cand_words and s1_words[0] == cand_words[0]:
        return "shared_prefix_token", f"Common first token: '{s1_words[0]}'"

    # 6. Check Address Agreement while Names differ
    s1_addr_norm = normalize_address(s1_addr_raw)
    cand_addr_norm = normalize_address(cand_addr_raw)
    s1_nums = extract_address_numbers(s1_addr_raw)
    cand_nums = extract_address_numbers(cand_addr_raw)

    s1_addr_toks = set(s1_addr_norm.split())
    cand_addr_toks = set(cand_addr_norm.split())
    addr_jaccard = len(s1_addr_toks.intersection(cand_addr_toks)) / len(s1_addr_toks.union(cand_addr_toks)) if s1_addr_toks.union(cand_addr_toks) else 0.0
    common_nums = s1_nums.intersection(cand_nums)

    if (len(common_nums) > 0 and addr_jaccard >= 0.40) or addr_jaccard >= 0.60:
        return "address_match_name_divergence", f"Address overlap={addr_jaccard:.2f}, shared numbers={common_nums}"

    # 7. Acronym or Abbreviation
    if len(s1_words) > 1 and len(cand_norm) <= 5:
        acronym = "".join(w[0] for w in s1_words)
        if acronym == cand_norm.replace(" ", ""):
            return "acronym_abbreviation", f"Acronym match: '{s1_norm}' -> '{cand_norm}'"
    if len(cand_words) > 1 and len(s1_norm) <= 5:
        acronym = "".join(w[0] for w in cand_words)
        if acronym == s1_norm.replace(" ", ""):
            return "acronym_abbreviation", f"Acronym match: '{cand_norm}' -> '{s1_norm}'"

    # 8. Shared Significant Rare Token
    if len(inter) >= 1:
        # Check if shared token is non-generic (len >= 4)
        sig_tokens = [t for t in inter if len(t) >= 4]
        if sig_tokens:
            return "shared_significant_token", f"Shared core token(s): {sig_tokens[:3]}"

    # 9. Severe divergence / Both fields noisy
    return "severe_name_divergence", f"No token overlap, name ratio={fuzz.ratio(s1_norm, cand_norm):.1f}"


def main():
    t_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    reports_dir = project_root / "reports"
    stages_path = reports_dir / "phase10_error_stage_distribution.csv"
    if not stages_path.exists():
        raise FileNotFoundError(f"{stages_path} does not exist. Run run_phase10_audit_and_reproduce.py first.")

    print("=" * 80)
    print("PHASE 10: STEP 3 - FORENSIC FAILURE ANALYSIS ON BLOCKED_OUT TRUE MATCHES")
    print("=" * 80)

    # 1. Load BLOCKED_OUT pairs
    df_stages = pd.read_csv(stages_path)
    blocked_df = df_stages[df_stages["classification"] == "BLOCKED_OUT"].copy()
    print(f"Total BLOCKED_OUT true matches to analyze: {len(blocked_df):,}", flush=True)

    # 2. Load validation S1 records
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = set([line.strip() for line in f if line.strip()][:15000])

    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    df_s1 = df_s1_all[df_s1_all["entity_id"].isin(val_ids)].copy().set_index("entity_id")
    del df_s1_all
    gc.collect()

    # 3. Identify needed S2 and S3 entity IDs
    needed_s2_ids = set()
    needed_s3_ids = set()
    for true_id in blocked_df["true_match_id"].values:
        if "source2" in true_id.lower() or "s2" in true_id.lower() or "_2_" in true_id:
            needed_s2_ids.add(true_id)
        else:
            needed_s3_ids.add(true_id)

    print(f"Needed candidate records: S2={len(needed_s2_ids):,}, S3={len(needed_s3_ids):,}", flush=True)

    # Load matching records from S2
    print("Loading target records from Source 2...", flush=True)
    df_s2_all = load_source_file(discovery["train_source2"]["path"])
    df_s2_targets = df_s2_all[df_s2_all["entity_id"].isin(needed_s2_ids)].copy().set_index("entity_id")
    del df_s2_all
    gc.collect()

    # Load matching records from S3
    print("Loading target records from Source 3...", flush=True)
    df_s3_all = load_source_file(discovery["train_source3"]["path"])
    df_s3_targets = df_s3_all[df_s3_all["entity_id"].isin(needed_s3_ids)].copy().set_index("entity_id")
    del df_s3_all
    gc.collect()

    # 4. Perform forensic categorization on every blocked pair
    print("Categorizing blocking failures...", flush=True)
    records = []
    category_counts = {}

    for idx, row in blocked_df.iterrows():
        s1_id = row["source1_id"]
        true_id = row["true_match_id"]

        if s1_id not in df_s1.index:
            continue

        s1_row = df_s1.loc[s1_id]
        s1_name = str(s1_row["business_name"]) if pd.notna(s1_row["business_name"]) else ""
        s1_addr = str(s1_row["business_address"]) if pd.notna(s1_row["business_address"]) else ""
        s1_country = str(s1_row["country"]) if pd.notna(s1_row["country"]) else ""

        # Find target in S2 or S3
        if true_id in df_s2_targets.index:
            cand_row = df_s2_targets.loc[true_id]
            source_pair = "S1_S2"
        elif true_id in df_s3_targets.index:
            cand_row = df_s3_targets.loc[true_id]
            source_pair = "S1_S3"
        else:
            continue

        cand_name = str(cand_row["business_name"]) if pd.notna(cand_row["business_name"]) else ""
        cand_addr = str(cand_row["business_address"]) if pd.notna(cand_row["business_address"]) else ""
        cand_country = str(cand_row["country"]) if pd.notna(cand_row["country"]) else ""

        cat, diag = categorize_failure(
            s1_name_raw=s1_name,
            cand_name_raw=cand_name,
            s1_addr_raw=s1_addr,
            cand_addr_raw=cand_addr,
            s1_country=s1_country,
            cand_country=cand_country,
        )

        category_counts[cat] = category_counts.get(cat, 0) + 1

        records.append({
            "source1_id": s1_id,
            "true_match_id": true_id,
            "source_pair": source_pair,
            "failure_stage": "BLOCKED_OUT",
            "failure_category": cat,
            "diagnostic_notes": diag,
            "business_name_s1": s1_name,
            "business_name_s2_or_s3": cand_name,
            "address_s1": s1_addr,
            "address_s2_or_s3": cand_addr,
            "country_s1": s1_country,
            "country_s2_or_s3": cand_country,
            "blocking_rules_attempted": "exact_normalized_name, token_sorted_name, phonetic_collapsed_name",
        })

    df_out = pd.DataFrame(records)
    out_csv = reports_dir / "phase10_blocking_failure_analysis.csv"
    df_out.to_csv(out_csv, index=False)

    print("\n--- FORENSIC CATEGORIZATION OF BLOCKED-OUT TRUE MATCHES ---")
    total_analyzed = len(df_out)
    print(f"Total Blocked-Out Pairs Analyzed: {total_analyzed:,}")
    sorted_cats = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
    for cat, count in sorted_cats:
        pct = (count / total_analyzed) * 100
        print(f"  {cat:<35}: {count:>6,} ({pct:>5.2f}%)")

    # Save summary category distribution
    df_cat_sum = pd.DataFrame([
        {"category": cat, "count": count, "percentage": round((count / total_analyzed) * 100, 2)}
        for cat, count in sorted_cats
    ])
    df_cat_sum.to_csv(reports_dir / "phase10_blocking_failure_summary.csv", index=False)

    print(f"\nArtifacts generated:")
    print(f"  - {out_csv} ({len(df_out):,} rows)")
    print(f"  - {reports_dir / 'phase10_blocking_failure_summary.csv'}")
    print(f"Total forensic analysis runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
