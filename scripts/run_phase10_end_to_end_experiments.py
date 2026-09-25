"""
Phase 10: Step 5 & 6 - End-to-End Ablation Experiments & Hard Negative Forensic Analysis.
Executes complete pipeline:
Blocking -> Feature Generation -> Model Scoring -> Decision Policy -> Error Analysis.
Evaluates:
  E10.0: Baseline Blocking (U1) + Phase 9 Policy
  E10.1: Name Prefix Blocking (U3) + Phase 9 Policy
  E10.2: Name + Address Number Blocking (U4) + Phase 9 Policy
  E10.3: Full Multi-View Union (U5) + Phase 9 Policy
  E10.4: Full Multi-View Union (U5) + Threshold Re-Calibration
Produces:
  reports/phase10_experiment_results.csv
  reports/phase10_hard_negative_analysis.csv
"""

import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.data_loader import (
    discover_files,
    load_config,
    load_ground_truth,
    load_source_file,
    resolve_dataset_root,
)
from src.business_entity_resolution.decision import DecisionPolicy
from src.business_entity_resolution.features import PairFeatureExtractor
from src.business_entity_resolution.metrics import compute_macro_f_beta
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
    artifacts_dir = project_root / "artifacts"
    candidates_dir = artifacts_dir / "candidates"
    reports_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 10: STEP 5 & 6 - END-TO-END ABLATION EXPERIMENTS & HARD NEGATIVE FORENSICS")
    print("=" * 80)

    # 1. Load trained LightGBM model & Phase 9 optimal policy
    model_path = project_root / "models" / "matching_classifier_lightgbm.joblib"
    policy_path = artifacts_dir / "thresholds" / "optimal_decision_policy.json"

    print(f"Loading classifier from {model_path}...", flush=True)
    model = PairMatchingModel.load(str(model_path))
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_dict = json.load(f)
    print(f"Base Phase 9 policy: {policy_dict}", flush=True)

    base_policy = DecisionPolicy(
        threshold=float(policy_dict["threshold"]),
        source2_threshold=float(policy_dict["source2_threshold"]),
        source3_threshold=float(policy_dict["source3_threshold"]),
        max_matches=int(policy_dict["max_matches"]),
        policy_name=policy_dict.get("policy_name", "Phase9_Winner"),
    )

    # 2. Load validation data
    splits_dir = artifacts_dir / "splits"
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

    val_gt_map: Dict[str, Set[str]] = {}
    total_true_pairs = 0
    total_singletons = 0
    for _, row in val_gt.iterrows():
        s1_id = row["source1_entity_id"]
        matches_str = row["matched_entity_ids"]
        if pd.notna(matches_str) and str(matches_str).strip():
            matches = {x.strip() for x in str(matches_str).split(",") if x.strip()}
            val_gt_map[s1_id] = matches
            total_true_pairs += len(matches)
        else:
            val_gt_map[s1_id] = set()
            total_singletons += 1

    print(f"Validation: {len(val_s1):,} S1 entities ({total_singletons:,} singletons, {total_true_pairs:,} true matches)", flush=True)

    val_countries = set(val_s1["country"].fillna("").astype(str).str.strip().str.upper().unique())

    # Pre-extract validation S1 record dicts & keys
    val_s1_dicts: Dict[str, dict] = {}
    val_s1_keys: Dict[str, Dict[str, List[Tuple]]] = {}
    target_keys_by_strat: Dict[str, Set[Tuple]] = defaultdict(set)

    for _, row in val_s1.iterrows():
        eid = row["entity_id"]
        raw_name = str(row["business_name"]) if pd.notna(row["business_name"]) else ""
        raw_addr = str(row["business_address"]) if pd.notna(row["business_address"]) else ""
        c = str(row["country"]).strip().upper() if pd.notna(row["country"]) else ""

        norm_name = normalize_business_name(raw_name, strip_legal=True)
        norm_addr = normalize_address(raw_addr)
        nums = extract_address_numbers(raw_addr)

        val_s1_dicts[eid] = {
            "entity_id": eid,
            "business_name": raw_name,
            "norm_name": norm_name,
            "business_address": raw_addr,
            "norm_addr": norm_addr,
            "country": c,
            "numbers": nums,
        }

        s_keys = extract_blocking_keys(raw_name, raw_addr, c)
        val_s1_keys[eid] = s_keys
        for strat, k_list in s_keys.items():
            target_keys_by_strat[strat].update(k_list)

    strategy_names = list(target_keys_by_strat.keys())
    print(f"Target keys extracted across {len(strategy_names)} strategies.", flush=True)

    # 3. Build target-filtered index and record store from Source 2 and Source 3
    indices: Dict[str, Dict[Tuple, List[str]]] = {s: defaultdict(list) for s in strategy_names}
    cand_records: Dict[str, dict] = {}

    for src_name in ["train_source2", "train_source3"]:
        t0_src = time.time()
        print(f"\nIndexing and caching {src_name} candidates...", flush=True)
        df_src = load_source_file(discovery[src_name]["path"])
        names = df_src["business_name"].values
        addrs = df_src["business_address"].values
        countries = df_src["country"].values
        eids = df_src["entity_id"].values
        n_rows = len(df_src)

        matched_cands = 0
        for i in range(n_rows):
            raw_c = str(countries[i]).strip().upper()
            if raw_c not in val_countries:
                continue

            rec_keys = extract_blocking_keys(names[i], addrs[i], raw_c)
            eid = eids[i]
            matched_any = False

            for strat, key_list in rec_keys.items():
                if strat in indices:
                    t_set = target_keys_by_strat[strat]
                    for k in key_list:
                        if k in t_set:
                            indices[strat][k].append(eid)
                            matched_any = True

            if matched_any:
                matched_cands += 1
                raw_n = str(names[i]) if pd.notna(names[i]) else ""
                raw_a = str(addrs[i]) if pd.notna(addrs[i]) else ""
                cand_records[eid] = {
                    "entity_id": eid,
                    "business_name": raw_n,
                    "norm_name": normalize_business_name(raw_n, strip_legal=True),
                    "business_address": raw_a,
                    "norm_addr": normalize_address(raw_a),
                    "country": raw_c,
                    "numbers": extract_address_numbers(raw_a),
                }

        print(f"  Indexed {src_name} ({n_rows:,} rows, {matched_cands:,} relevant candidate records cached) in {time.time()-t0_src:.1f}s", flush=True)
        del df_src
        gc.collect()

    # Cap explosive buckets (> 200)
    for strat in ["B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]:
        for k in list(indices[strat].keys()):
            if len(indices[strat][k]) > 200:
                del indices[strat][k]

    # 4. Define Ablation Sets
    ablation_specs = [
        ("E10.0_Baseline_U1", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name"]),
        ("E10.1_Name_Prefix_U3", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B3_prefix_2tokens"]),
        ("E10.2_Name_AddrNum_U4", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num"]),
        ("E10.3_Full_MultiView_U5", ["B1_exact_name", "B1_sorted_name", "B1_collapsed_name", "B2_core_name", "B3_prefix_2tokens", "B4_first_token_num", "B5_prefix4_num"]),
    ]

    feature_extractor = PairFeatureExtractor()
    experiments_log = []

    # Cache for scored candidate pools to avoid re-extracting features
    scored_pools_by_ablation: Dict[str, Dict[str, List[Tuple[str, float, Dict[str, Any]]]]] = {}

    print("\n" + "=" * 80)
    print("RUNNING END-TO-END ABLATIONS (Feature Extraction + Model Scoring + Decision)")
    print("=" * 80)

    for exp_id, strat_list in ablation_specs:
        t0_exp = time.time()
        print(f"\n--- Evaluating {exp_id} ---", flush=True)

        # 1. Retrieve candidates
        raw_candidates_per_entity: Dict[str, List[dict]] = {}
        total_cand_pairs = 0
        true_matches_in_blocking = 0

        for eid in val_ids:
            cand_id_set = set()
            for s in strat_list:
                for k in val_s1_keys[eid].get(s, []):
                    cand_id_set.update(indices[s].get(k, []))

            # Limit candidate pool per entity to 80 to protect precision & inference time
            cand_id_list = list(cand_id_set)[:80]
            c_objs = [cand_records[cid] for cid in cand_id_list if cid in cand_records]
            raw_candidates_per_entity[eid] = c_objs
            total_cand_pairs += len(c_objs)

            gt_set = val_gt_map.get(eid, set())
            if gt_set:
                true_matches_in_blocking += len(gt_set.intersection({c["entity_id"] for c in c_objs}))

        blocking_recall = true_matches_in_blocking / total_true_pairs if total_true_pairs > 0 else 0.0
        mean_cands = total_cand_pairs / len(val_ids)
        print(f"  Candidate Retrieval: {total_cand_pairs:,} pairs (mean={mean_cands:.1f}/entity) | Blocking Recall={blocking_recall*100:.2f}% ({true_matches_in_blocking:,}/{total_true_pairs:,})", flush=True)

        # 2. Extract features & score with classifier
        print("  Extracting 31 pair features and running LightGBM scoring...", flush=True)
        scored_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]] = {}

        for eid in val_ids:
            cands = raw_candidates_per_entity[eid]
            if not cands:
                scored_pools[eid] = []
                continue

            s1_dict = val_s1_dicts[eid]
            X = feature_extractor.extract_from_records(s1_dict, cands)
            probs = model.predict_proba(X)

            pool_items = []
            for idx, cand in enumerate(cands):
                cid = cand["entity_id"]
                p = float(probs[idx])
                pool_items.append((cid, p, {"is_source2": "source2" in cid.lower() or "s2" in cid.lower() or "_2_" in cid}))

            # Sort descending by probability
            pool_items.sort(key=lambda x: x[1], reverse=True)
            scored_pools[eid] = pool_items

        scored_pools_by_ablation[exp_id] = scored_pools

        # 3. Apply Base Decision Policy
        preds: Dict[str, List[str]] = {}
        for eid in val_ids:
            preds[eid] = base_policy.decide(scored_pools[eid])

        pred_map = {eid: ",".join(p) if p else "" for eid, p in preds.items()}
        metrics = compute_macro_f_beta(val_gt_map, pred_map, beta=0.5)

        # Compute singleton accuracy and false merge rate
        correct_singletons = sum(1 for eid, gt in val_gt_map.items() if len(gt) == 0 and len(preds.get(eid, [])) == 0)
        singleton_acc = correct_singletons / total_singletons if total_singletons > 0 else 0.0
        false_merge_rate = 1.0 - singleton_acc

        exp_time = round(time.time() - t0_exp, 2)
        print(f"  RESULT {exp_id}:")
        print(f"    Macro F0.5    = {metrics['macro_f_0.5']:.5f}")
        print(f"    Precision     = {metrics['macro_precision']:.5f}")
        print(f"    Recall        = {metrics['macro_recall']:.5f}")
        print(f"    Singleton Acc = {singleton_acc:.5f} (False merge rate={false_merge_rate:.4f})")
        print(f"    Multi-Match F = {metrics['multi_match_f_beta']:.5f}")
        print(f"    Runtime       = {exp_time}s")

        experiments_log.append({
            "experiment_id": exp_id,
            "blocking_strategies": ", ".join(strat_list),
            "policy_name": base_policy.policy_name,
            "threshold": base_policy.threshold,
            "source2_threshold": base_policy.source2_threshold,
            "source3_threshold": base_policy.source3_threshold,
            "blocking_recall": round(blocking_recall, 5),
            "macro_f_0.5": round(metrics["macro_f_0.5"], 5),
            "macro_precision": round(metrics["macro_precision"], 5),
            "macro_recall": round(metrics["macro_recall"], 5),
            "singleton_accuracy": round(singleton_acc, 5),
            "multi_match_f_beta": round(metrics["multi_match_f_beta"], 5),
            "false_merge_rate": round(false_merge_rate, 5),
            "mean_candidates_per_entity": round(mean_cands, 2),
            "total_candidate_pairs": total_cand_pairs,
            "runtime_seconds": exp_time,
        })

    # Cache U5 scored pools
    u5_cache_path = candidates_dir / f"candidate_pools_phase10_u5_val{val_sample_size}.joblib"
    joblib.dump(scored_pools_by_ablation["E10.3_Full_MultiView_U5"], u5_cache_path)
    print(f"\nCached U5 scored pools to {u5_cache_path}", flush=True)

    # 5. STEP 5B: Threshold Re-Calibration on the High-Recall Candidate Pools (E10.4)
    print("\n" + "=" * 80)
    print("E10.4: THRESHOLD & DECISION CALIBRATION ON HIGH-RECALL CANDIDATES")
    print("=" * 80)

    u5_pools = scored_pools_by_ablation["E10.3_Full_MultiView_U5"]
    best_recal_f05 = 0.0
    best_recal_policy = None
    best_recal_metrics = None
    best_recal_singl = 0.0

    # Fine grid around high thresholds to protect precision with 75% recall candidates
    for base_t in [0.84, 0.86, 0.88, 0.90, 0.92, 0.94]:
        for s2_t in [0.80, 0.82, 0.84, 0.86, 0.88, 0.90]:
            for s3_t in [0.88, 0.90, 0.92, 0.94]:
                cal_policy = DecisionPolicy(
                    threshold=base_t,
                    source2_threshold=s2_t,
                    source3_threshold=s3_t,
                    max_matches=6,
                    policy_name=f"Recal_T{base_t:.2f}_S2{s2_t:.2f}_S3{s3_t:.2f}"
                )

                cal_preds = {eid: cal_policy.decide(u5_pools[eid]) for eid in val_ids}
                cal_pred_map = {eid: ",".join(p) if p else "" for eid, p in cal_preds.items()}
                cal_m = compute_macro_f_beta(val_gt_map, cal_pred_map, beta=0.5)

                correct_s = sum(1 for eid, gt in val_gt_map.items() if len(gt) == 0 and len(cal_preds.get(eid, [])) == 0)
                singl_acc = correct_s / total_singletons if total_singletons > 0 else 0.0

                if cal_m["macro_f_0.5"] > best_recal_f05:
                    best_recal_f05 = cal_m["macro_f_0.5"]
                    best_recal_policy = cal_policy
                    best_recal_metrics = cal_m
                    best_recal_singl = singl_acc

    print(f"\n[WINNER] Best Calibrated Policy on High-Recall Candidates:")
    print(f"  Policy        : {best_recal_policy.policy_name}")
    print(f"  Macro F0.5    : {best_recal_f05:.5f}")
    print(f"  Precision     : {best_recal_metrics['macro_precision']:.5f}")
    print(f"  Recall        : {best_recal_metrics['macro_recall']:.5f}")
    print(f"  Singleton Acc : {best_recal_singl:.5f} (False merge rate={1.0-best_recal_singl:.4f})")
    print(f"  Multi-Match F : {best_recal_metrics['multi_match_f_beta']:.5f}")

    experiments_log.append({
        "experiment_id": "E10.4_Calibrated_MultiView",
        "blocking_strategies": "U5 (All multi-view keys)",
        "policy_name": best_recal_policy.policy_name,
        "threshold": best_recal_policy.threshold,
        "source2_threshold": best_recal_policy.source2_threshold,
        "source3_threshold": best_recal_policy.source3_threshold,
        "blocking_recall": round(blocking_recall, 5),
        "macro_f_0.5": round(best_recal_f05, 5),
        "macro_precision": round(best_recal_metrics["macro_precision"], 5),
        "macro_recall": round(best_recal_metrics["macro_recall"], 5),
        "singleton_accuracy": round(best_recal_singl, 5),
        "multi_match_f_beta": round(best_recal_metrics["multi_match_f_beta"], 5),
        "false_merge_rate": round(1.0 - best_recal_singl, 5),
        "mean_candidates_per_entity": round(mean_cands, 2),
        "total_candidate_pairs": total_cand_pairs,
        "runtime_seconds": round(time.time() - t_start, 2),
    })

    # Save experiments results table
    df_exp_results = pd.DataFrame(experiments_log)
    exp_csv = reports_dir / "phase10_experiment_results.csv"
    df_exp_results.to_csv(exp_csv, index=False)
    print(f"\nSaved experiment results to {exp_csv}", flush=True)

    # 6. STEP 6: Hard Negative Forensic Analysis
    print("\n" + "=" * 80)
    print("STEP 6: HARD NEGATIVE FORENSIC ANALYSIS")
    print("=" * 80)

    # Inspect high-scoring false candidates under the winning policy
    winning_preds = {eid: best_recal_policy.decide(u5_pools[eid]) for eid in val_ids}
    hard_negatives = []

    for eid in val_ids:
        gt_set = val_gt_map.get(eid, set())
        pool = u5_pools.get(eid, [])
        s1_obj = val_s1_dicts[eid]

        for cand_id, score, meta in pool:
            # Candidate is false positive if not in ground truth
            if cand_id not in gt_set and score >= 0.70:
                cand_obj = cand_records.get(cand_id, {})
                c_name = cand_obj.get("business_name", "")
                c_addr = cand_obj.get("business_address", "")

                is_false_merge = len(gt_set) == 0
                error_type = "singleton_false_merge" if is_false_merge else "multi_wrong_match"

                hard_negatives.append({
                    "source1_id": eid,
                    "cand_id": cand_id,
                    "model_score": round(score, 4),
                    "error_type": error_type,
                    "predicted": cand_id in winning_preds.get(eid, []),
                    "s1_name": s1_obj["business_name"],
                    "cand_name": c_name,
                    "s1_address": s1_obj["business_address"],
                    "cand_address": c_addr,
                    "s1_country": s1_obj["country"],
                    "cand_country": cand_obj.get("country", ""),
                })

    df_hn = pd.DataFrame(hard_negatives).sort_values("model_score", ascending=False)
    hn_csv = reports_dir / "phase10_hard_negative_analysis.csv"
    df_hn.to_csv(hn_csv, index=False)
    print(f"Identified {len(df_hn):,} hard negative candidates (score >= 0.70). Saved to {hn_csv}")

    # Top hard negative summary
    print("\nTop 5 Hard Negatives by Model Score:")
    for _, hn in df_hn.head(5).iterrows():
        print(f"  Score: {hn['model_score']:.4f} | Type: {hn['error_type']} | Pred: {hn['predicted']}")
        print(f"    S1:   {hn['s1_name']} | {hn['s1_address']}")
        print(f"    Cand: {hn['cand_name']} | {hn['cand_address']}\n")

    # If E10.4 beats baseline, update optimal_decision_policy.json
    baseline_f05 = experiments_log[0]["macro_f_0.5"]
    winner_f05 = best_recal_f05
    winner_delta = winner_f05 - baseline_f05
    print(f"\n--- PHASE 10 VERDICT ---")
    print(f"Baseline Phase 9 F0.5 : {baseline_f05:.5f}")
    print(f"Phase 10 Winner F0.5  : {winner_f05:.5f} (Delta = {winner_delta:+.5f})")

    if winner_delta > 0:
        opt_policy_dict = {
            "threshold": best_recal_policy.threshold,
            "max_matches": 6,
            "margin_delta": None,
            "conflict_threshold": None,
            "source2_threshold": best_recal_policy.source2_threshold,
            "source3_threshold": best_recal_policy.source3_threshold,
            "policy_name": best_recal_policy.policy_name,
        }
        with open(artifacts_dir / "thresholds" / "optimal_decision_policy_phase10.json", "w", encoding="utf-8") as f:
            json.dump(opt_policy_dict, f, indent=2)
        with open(artifacts_dir / "thresholds" / "optimal_decision_policy.json", "w", encoding="utf-8") as f:
            json.dump(opt_policy_dict, f, indent=2)
        print(f"[SAVED] Updated optimal decision policy to {artifacts_dir / 'thresholds' / 'optimal_decision_policy.json'}")

    total_time = round(time.time() - t_start, 2)
    # Log EXP-008 to experiment_tracker.csv
    exp_csv_tracker = project_root / "experiments" / "experiment_tracker.csv"
    exp_entry = {
        "experiment_id": "EXP-008",
        "phase": "Phase 10",
        "description": f"Blocking Recall Recovery & Hard Negative Analysis ({best_recal_policy.policy_name})",
        "macro_precision": round(float(best_recal_metrics["macro_precision"]), 5),
        "macro_recall": round(float(best_recal_metrics["macro_recall"]), 5),
        "macro_f_0.5": round(float(winner_f05), 5),
        "blocking_recall": round(blocking_recall, 5),
        "candidate_count": val_sample_size,
        "runtime_seconds": total_time,
        "decision": "KEEP" if winner_delta > 0 else "NEUTRAL",
        "notes": f"Multi-view union blocking raised blocking recall from 45.69% to {blocking_recall*100:.2f}%. "
                 f"Calibrated policy: {best_recal_policy.policy_name}. Delta={winner_delta:+.5f} over Phase 9.",
    }

    if exp_csv_tracker.exists():
        df_track = pd.read_csv(exp_csv_tracker)
        df_track = df_track[df_track["experiment_id"] != "EXP-008"]
        df_track = pd.concat([df_track, pd.DataFrame([exp_entry])], ignore_index=True)
    else:
        df_track = pd.DataFrame([exp_entry])
    df_track.to_csv(exp_csv_tracker, index=False)
    print(f"Logged EXP-008 to {exp_csv_tracker}")

    print(f"\n================================================================================")
    print(f"PHASE 10 PIPELINE COMPLETED IN {total_time:.1f}s")
    print(f"================================================================================")


if __name__ == "__main__":
    main()
