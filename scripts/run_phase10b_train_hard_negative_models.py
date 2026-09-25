"""
Phase 10B Step 2 & 8: Hard-Negative Mining, Model B & Model C Training, and Validation Cache Generation.

Strict Leakage-Free Design:
- Hard negatives and models are trained EXCLUSIVELY on the TRAIN SPLIT (train_s1_ids.txt).
- The 15,000-entity validation split (val_s1_ids.txt) is completely untouched and used ONLY for final evaluation.
- Target-filtered indexing is used to keep peak RAM under 2.5 GB.
"""

import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
import joblib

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
from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.features import (
    FEATURE_NAMES,
    EXPANDED_FEATURE_NAMES,
    PairFeatureExtractor,
    extract_pair_features,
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
    tokens = norm_name.split()
    if len(tokens) <= 1:
        return norm_name
    core = [t for t in tokens if t not in GENERIC_DESCRIPTORS and len(t) > 1]
    return " ".join(core) if core else norm_name


def extract_blocking_keys(name_raw: str, addr_raw: str, c: str) -> Dict[str, List[Tuple]]:
    norm_name = normalize_business_name(name_raw, strip_legal=True, sort_tokens=False)
    if not norm_name:
        return {}

    tokens = norm_name.split()
    sorted_name = " ".join(sorted(tokens)) if len(tokens) > 1 else ""
    collapsed_name = collapse_repeated_characters(norm_name)
    core_name = get_core_name(norm_name)

    keys = defaultdict(list)
    keys["B1_exact_name"].append((c, norm_name))
    if sorted_name and sorted_name != norm_name:
        keys["B1_sorted_name"].append((c, sorted_name))
    if collapsed_name and collapsed_name != norm_name:
        keys["B1_collapsed_name"].append((c, collapsed_name))

    if core_name and core_name != norm_name:
        keys["B2_core_name"].append((c, core_name))

    if len(tokens) >= 2:
        keys["B3_prefix_2tokens"].append((c, f"{tokens[0]} {tokens[1]}"))

    addr_numbers = sorted(list(extract_address_numbers(addr_raw)))
    if tokens and addr_numbers:
        first_token = tokens[0]
        if len(first_token) >= 3 and first_token not in GENERIC_DESCRIPTORS:
            for num in addr_numbers[:2]:
                keys["B4_first_token_num"].append((c, first_token, num))

    if len(core_name) >= 4 and addr_numbers:
        prefix_4char = core_name[:4]
        for num in addr_numbers[:2]:
            keys["B5_prefix4_num"].append((c, prefix_4char, num))

    return keys


def main(num_train_entities: int = 15000, val_sample_size: int = 15000):
    t_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    artifacts_dir = project_root / "artifacts"
    models_dir = project_root / "models"
    candidates_dir = artifacts_dir / "candidates"
    reports_dir = project_root / "reports"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 10B: HARD-NEGATIVE MINING, MODEL B & C TRAINING, VALIDATION CACHING")
    print("=" * 80)

    # 1. Load Train Split and Validation Split
    splits_dir = artifacts_dir / "splits"
    with open(splits_dir / "train_s1_ids.txt", "r", encoding="utf-8") as f:
        train_s1_ids = [line.strip() for line in f if line.strip()][:num_train_entities]
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_s1_ids = [line.strip() for line in f if line.strip()][:val_sample_size]

    train_set = set(train_s1_ids)
    val_set = set(val_s1_ids)
    print(f"Loaded {len(train_set):,} TRAIN S1 entities and {len(val_set):,} VALIDATION S1 entities.")
    assert len(train_set.intersection(val_set)) == 0, "FATAL: Train and Val sets overlap!"

    # 2. Load Ground Truth for Train and Val
    print("\n[1/6] Loading Ground Truth...", flush=True)
    df_gt = load_ground_truth(discovery["train_ground_truth"]["path"])
    
    train_gt_df = df_gt[df_gt["source1_entity_id"].isin(train_set)]
    val_gt_df = df_gt[df_gt["source1_entity_id"].isin(val_set)]
    del df_gt
    gc.collect()

    train_gt_map: Dict[str, Set[str]] = {}
    for _, row in train_gt_df.iterrows():
        s1 = row["source1_entity_id"]
        m = str(row["matched_entity_ids"]).strip()
        train_gt_map[s1] = set(m.split(",")) if m else set()

    val_gt_map: Dict[str, Set[str]] = {}
    for _, row in val_gt_df.iterrows():
        s1 = row["source1_entity_id"]
        m = str(row["matched_entity_ids"]).strip()
        val_gt_map[s1] = set(m.split(",")) if m else set()

    train_all_true_cands = set().union(*train_gt_map.values())
    val_all_true_cands = set().union(*val_gt_map.values())
    print(f"  Train: {sum(len(v) for v in train_gt_map.values()):,} true matches ({len(train_all_true_cands):,} unique candidates)")
    print(f"  Val  : {sum(len(v) for v in val_gt_map.values()):,} true matches ({len(val_all_true_cands):,} unique candidates)")

    # 3. Load S1 records for Train and Val
    print("\n[2/6] Loading Source 1 records...", flush=True)
    df_s1 = load_source_file(discovery["train_source1"]["path"])
    all_needed_s1 = train_set.union(val_set)
    df_s1_needed = df_s1[df_s1["entity_id"].isin(all_needed_s1)].copy()
    del df_s1
    gc.collect()

    train_s1_records: Dict[str, dict] = {}
    val_s1_records: Dict[str, dict] = {}

    train_target_keys: Dict[str, Set[Tuple]] = defaultdict(set)
    val_target_keys: Dict[str, Set[Tuple]] = defaultdict(set)

    for _, row in df_s1_needed.iterrows():
        eid = row["entity_id"]
        n_raw = str(row["business_name"]) if pd.notna(row["business_name"]) else ""
        a_raw = str(row["business_address"]) if pd.notna(row["business_address"]) else ""
        c_raw = str(row["country"]) if pd.notna(row["country"]) else ""

        rec = {
            "entity_id": eid,
            "business_name": n_raw,
            "norm_name": normalize_business_name(n_raw, strip_legal=True),
            "business_address": a_raw,
            "norm_addr": normalize_address(a_raw),
            "country": c_raw,
            "numbers": extract_address_numbers(a_raw),
        }
        bkeys = extract_blocking_keys(n_raw, a_raw, c_raw)

        if eid in train_set:
            train_s1_records[eid] = rec
            for strat, klist in bkeys.items():
                train_target_keys[strat].update(klist)
        else:
            val_s1_records[eid] = rec
            for strat, klist in bkeys.items():
                val_target_keys[strat].update(klist)

    del df_s1_needed
    gc.collect()

    print(f"  Cached {len(train_s1_records):,} Train S1 records and {len(val_s1_records):,} Val S1 records.")

    # 4. Target-Filtered Indexing of Candidates from S2 and S3
    print("\n[3/6] Target-filtered indexing candidates from Source 2 and Source 3...", flush=True)
    all_target_cands = train_all_true_cands.union(val_all_true_cands)

    train_indices: Dict[str, Dict[Tuple, List[str]]] = defaultdict(lambda: defaultdict(list))
    val_indices: Dict[str, Dict[Tuple, List[str]]] = defaultdict(lambda: defaultdict(list))
    all_cand_records: Dict[str, dict] = {}

    for src_key in ["train_source2", "train_source3"]:
        t0_src = time.time()
        df_src = load_source_file(discovery[src_key]["path"])
        names = df_src["business_name"].values
        addrs = df_src["business_address"].values
        countries = df_src["country"].fillna("").astype(str).values
        eids = df_src["entity_id"].values
        n_rows = len(df_src)

        matched_records = 0
        for i in range(n_rows):
            eid = eids[i]
            c_raw = countries[i].strip()
            n_raw = str(names[i]) if pd.notna(names[i]) else ""
            a_raw = str(addrs[i]) if pd.notna(addrs[i]) else ""

            is_needed_true = (eid in all_target_cands)
            bkeys = extract_blocking_keys(n_raw, a_raw, c_raw)

            matched_train = False
            for strat, klist in bkeys.items():
                tset = train_target_keys[strat]
                for k in klist:
                    if k in tset:
                        train_indices[strat][k].append(eid)
                        matched_train = True

            matched_val = False
            for strat, klist in bkeys.items():
                tset = val_target_keys[strat]
                for k in klist:
                    if k in tset:
                        val_indices[strat][k].append(eid)
                        matched_val = True

            if is_needed_true or matched_train or matched_val:
                matched_records += 1
                all_cand_records[eid] = {
                    "entity_id": eid,
                    "business_name": n_raw,
                    "norm_name": normalize_business_name(n_raw, strip_legal=True),
                    "business_address": a_raw,
                    "norm_addr": normalize_address(a_raw),
                    "country": c_raw,
                    "numbers": extract_address_numbers(a_raw),
                }

        print(f"  Indexed {src_key} ({n_rows:,} rows, {matched_records:,} relevant candidates cached) in {time.time()-t0_src:.1f}s", flush=True)
        del df_src
        gc.collect()

    # Cap explosive buckets (> 200) for fuzzy/prefix strategies
    for strat in ["B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]:
        for k in list(train_indices[strat].keys()):
            if len(train_indices[strat][k]) > 200:
                del train_indices[strat][k]
        for k in list(val_indices[strat].keys()):
            if len(val_indices[strat][k]) > 200:
                del val_indices[strat][k]

    # 5. Build Hard-Negative Training Dataset
    print("\n[4/6] Mining Hard Negatives & Extracting Training Features...", flush=True)
    # Load Model A for score-based hard negative mining
    model_a_path = models_dir / "matching_classifier_lightgbm.joblib"
    model_a = PairMatchingModel.load(str(model_a_path)) if model_a_path.exists() else None

    multi_view_strats = ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]

    train_X_31 = []
    train_X_37 = []
    train_y = []

    neg_counts_by_type = defaultdict(int)
    total_pos = 0

    t0_mine = time.time()
    for eid in train_s1_ids:
        s1 = train_s1_records[eid]
        true_cands = train_gt_map.get(eid, set())

        # 1. Add all True Positives
        for cid in true_cands:
            if cid in all_cand_records:
                cand = all_cand_records[cid]
                f31 = extract_pair_features(
                    s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                    s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                    s1_country=s1["country"], s1_numbers=s1["numbers"],
                    cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                    cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                    cand_country=cand["country"], cand_numbers=cand["numbers"],
                    include_expanded=False
                )
                f37 = extract_pair_features(
                    s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                    s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                    s1_country=s1["country"], s1_numbers=s1["numbers"],
                    cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                    cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                    cand_country=cand["country"], cand_numbers=cand["numbers"],
                    include_expanded=True
                )
                train_X_31.append(f31)
                train_X_37.append(f37)
                train_y.append(1)
                total_pos += 1

        # 2. Collect retrieved candidates by strategy
        bkeys = extract_blocking_keys(s1["business_name"], s1["business_address"], s1["country"])
        cands_by_strat: Dict[str, Set[str]] = defaultdict(set)
        for strat in multi_view_strats:
            for k in bkeys.get(strat, []):
                for cid in train_indices[strat].get(k, []):
                    if cid not in true_cands and cid in all_cand_records:
                        cands_by_strat[strat].add(cid)

        # 3. Mine hard negatives:
        # A. Prefix2 collisions (the primary source of precision collapse)
        prefix_negs = list(cands_by_strat.get("B3_prefix_2tokens", set()))
        for cid in prefix_negs[:3]:
            cand = all_cand_records[cid]
            f31 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=False
            )
            f37 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=True
            )
            train_X_31.append(f31)
            train_X_37.append(f37)
            train_y.append(0)
            neg_counts_by_type["prefix2_collision"] += 1

        # B. Address / Numeric blocking collisions (B4, B5)
        addr_negs = list(cands_by_strat.get("B4_first_token_num", set()).union(cands_by_strat.get("B5_prefix4_num", set())))
        for cid in addr_negs[:2]:
            cand = all_cand_records[cid]
            f31 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=False
            )
            f37 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=True
            )
            train_X_31.append(f31)
            train_X_37.append(f37)
            train_y.append(0)
            neg_counts_by_type["addr_numeric_collision"] += 1

        # C. Exact / Core Name Negatives (B1, B2)
        exact_negs = list(cands_by_strat.get("B1_exact_name", set()).union(cands_by_strat.get("B1_sorted_name", set())).union(cands_by_strat.get("B2_core_name", set())))
        for cid in exact_negs[:3]:
            cand = all_cand_records[cid]
            f31 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=False
            )
            f37 = extract_pair_features(
                s1_name_raw=s1["business_name"], s1_name_norm=s1["norm_name"],
                s1_addr_raw=s1["business_address"], s1_addr_norm=s1["norm_addr"],
                s1_country=s1["country"], s1_numbers=s1["numbers"],
                cand_id=cid, cand_name_raw=cand["business_name"], cand_name_norm=cand["norm_name"],
                cand_addr_raw=cand["business_address"], cand_addr_norm=cand["norm_addr"],
                cand_country=cand["country"], cand_numbers=cand["numbers"],
                include_expanded=True
            )
            train_X_31.append(f31)
            train_X_37.append(f37)
            train_y.append(0)
            neg_counts_by_type["exact_core_collision"] += 1

    train_X_31_arr = np.array(train_X_31, dtype=np.float32)
    train_X_37_arr = np.array(train_X_37, dtype=np.float32)
    train_y_arr = np.array(train_y, dtype=np.int32)

    print(f"  Mined {len(train_y_arr):,} labeled pairs in {time.time()-t0_mine:.1f}s:")
    print(f"    Positives: {total_pos:,}")
    print(f"    Negatives: {sum(neg_counts_by_type.values()):,}")
    for k, v in neg_counts_by_type.items():
        print(f"      - {k}: {v:,}")

    # Save training dataset to artifacts/models
    cache_dir = artifacts_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / f"train_pairs_X_hardneg_31_{num_train_entities}.npy", train_X_31_arr)
    np.save(cache_dir / f"train_pairs_X_hardneg_37_{num_train_entities}.npy", train_X_37_arr)
    np.save(cache_dir / f"train_pairs_y_hardneg_{num_train_entities}.npy", train_y_arr)
    print(f"  Saved training datasets to {cache_dir.name}/")

    # 6. Train Model B (31 features) and Model C (37 features)
    print("\n[5/6] Training Model B (31 features) and Model C (37 features)...", flush=True)

    # Model B
    print("  Training Model B (Hard-Negative LightGBM, 31 baseline features)...", flush=True)
    t0_b = time.time()
    model_b = PairMatchingModel(
        model_type="lightgbm",
        n_estimators=140,
        learning_rate=0.07,
        num_leaves=35,
        max_depth=6,
        min_child_samples=30,
        random_state=42
    )
    model_b.feature_names = FEATURE_NAMES
    model_b.fit(train_X_31_arr, train_y_arr)
    model_b_path = models_dir / "matching_classifier_model_b.joblib"
    model_b.save(str(model_b_path))
    print(f"    Model B trained in {time.time()-t0_b:.1f}s and saved to {model_b_path.name}")

    # Model C
    print("  Training Model C (Hard-Negative LightGBM + 6 Expanded Features, 37 features)...", flush=True)
    t0_c = time.time()
    model_c = PairMatchingModel(
        model_type="lightgbm",
        n_estimators=140,
        learning_rate=0.07,
        num_leaves=35,
        max_depth=6,
        min_child_samples=30,
        random_state=42
    )
    model_c.feature_names = EXPANDED_FEATURE_NAMES
    model_c.fit(train_X_37_arr, train_y_arr)
    model_c_path = models_dir / "matching_classifier_model_c.joblib"
    model_c.save(str(model_c_path))
    print(f"    Model C trained in {time.time()-t0_c:.1f}s and saved to {model_c_path.name}")

    # Feature Importance Comparison
    imp_c = model_c.get_feature_importances()
    print("\n  Top-15 Feature Importances in Model C:")
    sorted_imp = sorted(imp_c.items(), key=lambda x: x[1], reverse=True)
    for feat, val in sorted_imp[:15]:
        print(f"    {feat:30s}: {val:.4f}")

    # 7. Generate and Cache Validation Candidate Pools & Features
    print("\n[6/6] Generating and Caching Validation Candidate Pools & Feature Matrices...", flush=True)
    t0_val = time.time()
    val_cand_records: Dict[str, List[dict]] = {}
    val_features_31_dict: Dict[str, np.ndarray] = {}
    val_features_37_dict: Dict[str, np.ndarray] = {}

    total_val_pairs = 0
    val_matches_retrieved = 0
    total_val_gt = sum(len(v) for v in val_gt_map.values())

    feat_ext_31 = PairFeatureExtractor(include_expanded=False)
    feat_ext_37 = PairFeatureExtractor(include_expanded=True)

    for eid in val_s1_ids:
        s1 = val_s1_records[eid]
        bkeys = extract_blocking_keys(s1["business_name"], s1["business_address"], s1["country"])

        cand_id_set = set()
        for strat in multi_view_strats:
            for k in bkeys.get(strat, []):
                cand_id_set.update(val_indices[strat].get(k, []))

        # Cap candidate pool at 80 to protect inference memory
        cand_id_list = list(cand_id_set)[:80]
        c_objs = [all_cand_records[cid] for cid in cand_id_list if cid in all_cand_records]
        val_cand_records[eid] = c_objs
        total_val_pairs += len(c_objs)

        gt_set = val_gt_map.get(eid, set())
        if gt_set:
            val_matches_retrieved += len(gt_set.intersection({c["entity_id"] for c in c_objs}))

        # Extract features
        if c_objs:
            val_features_31_dict[eid] = feat_ext_31.extract_from_records(s1, c_objs)
            val_features_37_dict[eid] = feat_ext_37.extract_from_records(s1, c_objs)
        else:
            val_features_31_dict[eid] = np.empty((0, 31), dtype=np.float32)
            val_features_37_dict[eid] = np.empty((0, 37), dtype=np.float32)

    val_recall = val_matches_retrieved / total_val_gt if total_val_gt > 0 else 0.0
    print(f"  Validation Retrieval: {total_val_pairs:,} candidate pairs across {len(val_s1_ids):,} entities.")
    print(f"  Blocking Recall on Validation: {val_recall*100:.2f}% ({val_matches_retrieved:,}/{total_val_gt:,})")

    # Serialize validation cache
    val_cache_bundle = {
        "val_s1_ids": val_s1_ids,
        "val_gt_map": val_gt_map,
        "val_s1_records": val_s1_records,
        "val_cand_records": val_cand_records,
        "val_features_31": val_features_31_dict,
        "val_features_37": val_features_37_dict,
        "blocking_recall": val_recall,
        "total_pairs": total_val_pairs,
    }

    val_cache_path = candidates_dir / f"val_candidates_u5_bundle_{val_sample_size}.joblib"
    joblib.dump(val_cache_bundle, val_cache_path, compress=3)
    print(f"  Serialized validation cache bundle to {val_cache_path} in {time.time()-t0_val:.1f}s")

    print("\n" + "=" * 80)
    print(f"PHASE 10B STEP 2 & 8 COMPLETE in {time.time()-t_start:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
