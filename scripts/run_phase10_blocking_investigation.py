"""
Phase 10: Step 4 - Blocking Strategy Evaluation & Union Curve (Memory-Safe Optimized).
Evaluates individual blocking strategies and their cumulative union
on the 15,000 validation entities against ground truth.
Produces reports/phase10_candidate_recall_analysis.csv.
"""

import gc
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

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

GENERIC_DESCRIPTORS = {
    "store", "shop", "restaurant", "cafe", "coffee", "hotel", "supermarket",
    "mart", "center", "centre", "services", "solutions", "enterprises",
    "trading", "group", "holdings", "company", "limited", "pvt", "ltd",
    "inc", "corp", "corporation", "industries", "agency", "food", "foods",
    "bar", "grill", "bakery", "kitchen", "market", "bazaar", "outlet",
    "station", "salon", "spa", "pharmacy", "medical", "clinic", "hospital",
    "school", "academy", "international", "global", "express", "logistics"
}


def get_core_name(norm_name: str) -> str:
    """Extract distinctive core tokens by removing generic retail/business descriptors."""
    tokens = norm_name.split()
    if len(tokens) <= 1:
        return norm_name
    core = [t for t in tokens if t not in GENERIC_DESCRIPTORS and len(t) > 1]
    if len(core) >= 1:
        return " ".join(core)
    return norm_name


def extract_blocking_keys_from_record(
    name_raw: str,
    addr_raw: str,
    c: str,
    target_name_prefixes: Set[str] = None,
) -> Dict[str, List[Tuple]]:
    """
    Extract multi-view blocking keys for a record:
    Returns dict mapping strategy_name -> list of index keys
    """
    norm_name = normalize_business_name(name_raw, strip_legal=True, sort_tokens=False)
    if not norm_name:
        return {}

    tokens = norm_name.split()
    sorted_name = " ".join(sorted(tokens)) if len(tokens) > 1 else ""
    collapsed_name = collapse_repeated_characters(norm_name)
    core_name = get_core_name(norm_name)

    keys = defaultdict(list)

    # B1: Baseline keys
    keys["B1_exact_name"].append((c, norm_name))
    if sorted_name and sorted_name != norm_name:
        keys["B1_sorted_name"].append((c, sorted_name))
    if collapsed_name and collapsed_name != norm_name:
        keys["B1_collapsed_name"].append((c, collapsed_name))

    # B2: Core Distinctive Name (without generic store/restaurant/ltd descriptors)
    if core_name and core_name != norm_name:
        keys["B2_core_name"].append((c, core_name))
        core_tokens = core_name.split()
        if len(core_tokens) > 1:
            keys["B2_core_sorted"].append((c, " ".join(sorted(core_tokens))))

    # B3: Two-Token Prefix (captures branch names, "Starbucks Coffee #124" -> "starbucks coffee")
    if len(tokens) >= 2:
        prefix_2 = f"{tokens[0]} {tokens[1]}"
        keys["B3_prefix_2tokens"].append((c, prefix_2))

    # Address-based keys (only extract if needed)
    addr_numbers = sorted(list(extract_address_numbers(addr_raw)))

    # B4: First Token + Address Number (captures "address_match_name_divergence" & branches)
    if tokens and addr_numbers:
        first_token = tokens[0]
        if len(first_token) >= 3 and first_token not in GENERIC_DESCRIPTORS:
            for num in addr_numbers[:2]:
                keys["B4_first_token_num"].append((c, first_token, num))

    # B5: Core Name Prefix (first 4 characters of core name + first address number)
    if len(core_name) >= 4 and addr_numbers:
        prefix_4char = core_name[:4]
        for num in addr_numbers[:2]:
            keys["B5_prefix4_num"].append((c, prefix_4char, num))

    return keys


def main(val_sample_size: int = 15000):
    t_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 10: STEP 4 - BLOCKING STRATEGY EVALUATION & UNION CURVE")
    print("=" * 80)

    # 1. Load validation S1 entities and ground truth
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1 = df_s1_all[df_s1_all["entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_s1_all
    gc.collect()

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()

    # Build ground truth mapping for evaluation
    val_gt_map: Dict[str, Set[str]] = {}
    total_true_pairs = 0
    for _, row in val_gt.iterrows():
        s1_id = row["source1_entity_id"]
        matches_str = row["matched_entity_ids"]
        if pd.notna(matches_str) and str(matches_str).strip():
            matches = {x.strip() for x in str(matches_str).split(",") if x.strip()}
            val_gt_map[s1_id] = matches
            total_true_pairs += len(matches)
        else:
            val_gt_map[s1_id] = set()

    print(f"Validation Set: {len(val_s1):,} S1 entities | Total True Matches: {total_true_pairs:,}", flush=True)

    # Validation countries
    val_countries = set(val_s1["country"].fillna("").astype(str).str.strip().str.upper().unique())
    print(f"Validation countries: {val_countries}", flush=True)

    strategy_names = [
        "B1_exact_name",
        "B1_sorted_name",
        "B1_collapsed_name",
        "B2_core_name",
        "B2_core_sorted",
        "B3_prefix_2tokens",
        "B4_first_token_num",
        "B5_prefix4_num",
    ]

    # 2. Extract keys for validation S1 entities
    print("Extracting multi-view keys for validation S1 entities...", flush=True)
    val_s1_keys: Dict[str, Dict[str, List[Tuple]]] = {}
    target_keys_by_strat: Dict[str, Set[Tuple]] = {s: set() for s in strategy_names}

    for _, row in val_s1.iterrows():
        eid = row["entity_id"]
        c = str(row["country"]).strip().upper()
        s_keys = extract_blocking_keys_from_record(
            name_raw=row["business_name"],
            addr_raw=row["business_address"],
            c=c
        )
        val_s1_keys[eid] = s_keys
        for strat, k_list in s_keys.items():
            if strat in target_keys_by_strat:
                target_keys_by_strat[strat].update(k_list)

    for strat, k_set in target_keys_by_strat.items():
        print(f"  {strat:<22}: {len(k_set):,} distinct target keys to match", flush=True)

    # 3. Build target-focused inverted index from Source 2 and Source 3
    # Memory-safe: ONLY store entries for keys that actually match validation queries!
    indices: Dict[str, Dict[Tuple, List[str]]] = {s: defaultdict(list) for s in strategy_names}

    for src_name in ["train_source2", "train_source3"]:
        t0_src = time.time()
        print(f"\nIndexing {src_name} (target-filtered, high-efficiency)...", flush=True)
        df_src = load_source_file(discovery[src_name]["path"])
        names = df_src["business_name"].values
        addrs = df_src["business_address"].values
        countries = df_src["country"].values
        eids = df_src["entity_id"].values
        n_rows = len(df_src)

        matched_count = 0
        for i in range(n_rows):
            raw_c = str(countries[i]).strip().upper()
            if raw_c not in val_countries:
                continue

            rec_keys = extract_blocking_keys_from_record(names[i], addrs[i], raw_c)
            eid = eids[i]

            for strat, key_list in rec_keys.items():
                if strat in indices:
                    t_set = target_keys_by_strat[strat]
                    for k in key_list:
                        if k in t_set:
                            indices[strat][k].append(eid)
                            matched_count += 1

        print(f"  Indexed {src_name} ({n_rows:,} rows, {matched_count:,} index entries) in {time.time()-t0_src:.1f}s", flush=True)
        del df_src
        gc.collect()

    # Cap excessively large buckets (bucket size > 200) on non-exact strategies to prevent candidate explosion
    max_bucket_cap = 200
    for strat in ["B2_core_name", "B2_core_sorted", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]:
        pruned = 0
        for k in list(indices[strat].keys()):
            if len(indices[strat][k]) > max_bucket_cap:
                del indices[strat][k]
                pruned += 1
        if pruned > 0:
            print(f"  Pruned {pruned:,} high-frequency explosive buckets (> {max_bucket_cap}) in {strat}")

    # 4. Measure candidate generation and recall per individual strategy
    print("\n--- INDIVIDUAL BLOCKING STRATEGY EVALUATION ---", flush=True)
    strat_results = []
    candidates_by_strat: Dict[str, Dict[str, Set[str]]] = {}

    for strat in strategy_names:
        idx = indices[strat]
        cand_dict: Dict[str, Set[str]] = defaultdict(set)
        total_cands = 0
        true_recovered = 0

        t0_eval = time.time()
        for eid in val_ids:
            s_keys = val_s1_keys[eid].get(strat, [])
            for k in s_keys:
                cands = idx.get(k, [])
                cand_dict[eid].update(cands)

            total_cands += len(cand_dict[eid])
            gt_set = val_gt_map.get(eid, set())
            if gt_set:
                true_recovered += len(gt_set.intersection(cand_dict[eid]))

        candidates_by_strat[strat] = cand_dict
        recall = true_recovered / total_true_pairs if total_true_pairs > 0 else 0.0
        mean_cands = total_cands / len(val_ids)

        sizes = [len(cand_dict[eid]) for eid in val_ids]
        p95 = np.percentile(sizes, 95)
        med = np.median(sizes)

        eval_time = round(time.time() - t0_eval, 2)
        print(f"  {strat:<22}: Recall={recall*100:>5.2f}% ({true_recovered:>6,}/{total_true_pairs:,}) | "
              f"Mean Cands={mean_cands:>6.1f} | Med={med:.0f} | P95={p95:>4.0f} | Time={eval_time}s")

        strat_results.append({
            "strategy": strat,
            "true_matches_retrieved": true_recovered,
            "blocking_recall": round(recall, 5),
            "total_candidate_pairs": total_cands,
            "mean_candidates_per_entity": round(mean_cands, 2),
            "median_candidates": round(med, 1),
            "p95_candidates": round(p95, 1),
            "runtime_seconds": eval_time,
        })

    # 5. Measure CUMULATIVE UNION BLOCKING
    print("\n--- CUMULATIVE UNION BLOCKING CURVE ---", flush=True)

    union_order = [
        ("U1 (Baseline: Exact + Sorted + Collapsed)", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name"]),
        ("U2 (U1 + Core Name)", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B2_core_sorted"]),
        ("U3 (U2 + Two-Token Prefix)", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B2_core_sorted", "B3_prefix_2tokens"]),
        ("U4 (U3 + Token + Address Num)", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B2_core_sorted", "B3_prefix_2tokens", "B4_first_token_num"]),
        ("U5 (U4 + Prefix4 + Address Num)", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B2_core_sorted", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]),
    ]

    cumulative_results = []
    prev_true_recovered = 0
    prev_cands = 0

    for union_name, strats_in_union in union_order:
        t0_u = time.time()
        merged_cands: Dict[str, Set[str]] = defaultdict(set)
        for s in strats_in_union:
            for eid, s_cands in candidates_by_strat[s].items():
                merged_cands[eid].update(s_cands)

        total_u_cands = 0
        u_true_recovered = 0
        sizes = []

        for eid in val_ids:
            pool = merged_cands[eid]
            sizes.append(len(pool))
            total_u_cands += len(pool)
            gt_set = val_gt_map.get(eid, set())
            if gt_set:
                u_true_recovered += len(gt_set.intersection(pool))

        u_recall = u_true_recovered / total_true_pairs if total_true_pairs > 0 else 0.0
        mean_u = total_u_cands / len(val_ids)
        med_u = np.median(sizes)
        p95_u = np.percentile(sizes, 95)
        max_u = np.max(sizes)

        marginal_matches = u_true_recovered - prev_true_recovered
        marginal_cands = total_u_cands - prev_cands
        runtime_u = round(time.time() - t0_u, 2)

        print(f"  {union_name:<38}: Recall={u_recall*100:>5.2f}% ({u_true_recovered:>6,}/{total_true_pairs:,}) "
              f"[+{marginal_matches:>5,} matches] | Mean={mean_u:>5.1f} | Med={med_u:.0f} | P95={p95_u:>4.0f} | Max={max_u}")

        cumulative_results.append({
            "union_stage": union_name,
            "strategies_included": ", ".join(strats_in_union),
            "true_matches_retrieved": u_true_recovered,
            "blocking_recall": round(u_recall, 5),
            "marginal_true_matches": marginal_matches,
            "total_candidate_pairs": total_u_cands,
            "marginal_candidates": marginal_cands,
            "mean_candidates_per_entity": round(mean_u, 2),
            "median_candidates": round(med_u, 1),
            "p95_candidates": round(p95_u, 1),
            "max_candidates": int(max_u),
            "runtime_seconds": runtime_u,
        })

        prev_true_recovered = u_true_recovered
        prev_cands = total_u_cands

    # Save output artifacts
    df_cum = pd.DataFrame(cumulative_results)
    out_csv = reports_dir / "phase10_candidate_recall_analysis.csv"
    df_cum.to_csv(out_csv, index=False)

    df_ind = pd.DataFrame(strat_results)
    df_ind.to_csv(reports_dir / "phase10_individual_blocker_results.csv", index=False)

    print(f"\nArtifacts generated:")
    print(f"  - {out_csv}")
    print(f"  - {reports_dir / 'phase10_individual_blocker_results.csv'}")
    print(f"Total blocking evaluation runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
