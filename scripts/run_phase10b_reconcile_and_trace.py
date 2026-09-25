"""
Phase 10B: Step 0, Step 1, Step 13, Step 14.
- Reconciles blocking recall definitions and establishes canonical metric.
- Generates score, rank, and margin analysis for recovered true matches.
- Audits One-to-One mapping assumption in Ground Truth.
- Audits open-set country distribution and behavior.
Outputs:
  reports/phase10b_score_rank_analysis.csv
  reports/phase10b_audit_reconciliation.json
"""

import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib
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
from src.business_entity_resolution.decision import DecisionPolicy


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

    print("=" * 80)
    print("PHASE 10B: STEP 0 & 1 - RECONCILIATION, ONE-TO-ONE AUDIT & RANK ANALYSIS")
    print("=" * 80)

    # 1. Audit One-to-One assumption in full Ground Truth
    print("\n[Step 13] Auditing One-to-One assumption in training ground truth...", flush=True)
    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    target_counts = Counter()
    for val in df_gt_all["matched_entity_ids"].dropna():
        s = str(val).strip()
        if s:
            for tid in s.split(","):
                tid = tid.strip()
                if tid:
                    target_counts[tid] += 1

    multi_mapped = {k: v for k, v in target_counts.items() if v > 1}
    print(f"  Total unique S2/S3 entities in GT: {len(target_counts):,}")
    print(f"  Target entities mapped to >1 S1: {len(multi_mapped):,} ({len(multi_mapped)/len(target_counts)*100:.2f}%)")
    is_strictly_one_to_one = (len(multi_mapped) == 0)

    # 2. Audit Country Open-Set distribution
    print("\n[Step 14] Auditing Country distribution...", flush=True)
    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    all_countries = Counter(df_s1_all["country"].fillna("UNKNOWN").astype(str).str.strip().str.upper())
    print(f"  Train Source 1 country distribution: {dict(all_countries)}")

    # 3. Load validation IDs and ground truth
    splits_dir = artifacts_dir / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    val_gt_map = {row["source1_entity_id"]: to_set(row["matched_entity_ids"]) for _, row in val_gt.iterrows()}
    del df_gt_all, df_s1_all
    gc.collect()

    total_true_matches = sum(len(s) for s in val_gt_map.values())
    total_singletons = sum(1 for s in val_gt_map.values() if len(s) == 0)

    # 4. Reconcile blocking recall definitions on baseline U1 candidate pool
    print("\n[Step 0] Reconciling Blocking Recall Definitions...", flush=True)
    baseline_pools = joblib.load(artifacts_dir / "phase9" / f"candidate_pools_val{val_sample_size}.joblib")
    u5_pools = joblib.load(candidates_dir / f"candidate_pools_phase10_u5_val{val_sample_size}.joblib")

    # Formula comparison
    def compute_all_recalls(pools_dict, label="Pool"):
        pair_recalls = []
        entity_any = []
        tot_true = 0
        tot_ret = 0
        for eid in val_ids:
            gt_set = val_gt_map.get(eid, set())
            if not gt_set:
                continue
            cand_set = {item[0] for item in pools_dict.get(eid, [])}
            inter = gt_set.intersection(cand_set)
            tot_true += len(gt_set)
            tot_ret += len(inter)
            pair_recalls.append(len(inter) / len(gt_set))
            entity_any.append(1 if len(inter) > 0 else 0)

        micro_recall = tot_ret / tot_true if tot_true > 0 else 0.0
        macro_recall = float(np.mean(pair_recalls))
        any_match_recall = float(np.mean(entity_any))
        print(f"  {label:<25}: Pair-Micro={micro_recall*100:.2f}% ({tot_ret:,}/{tot_true:,}) | "
              f"Entity-Macro={macro_recall*100:.2f}% | Entity-AnyMatch={any_match_recall*100:.2f}%")
        return {
            "pair_micro_recall": round(micro_recall, 5),
            "entity_macro_recall": round(macro_recall, 5),
            "entity_any_match_recall": round(any_match_recall, 5),
            "retrieved_matches": tot_ret,
            "total_matches": tot_true,
        }

    repro_baseline = compute_all_recalls(baseline_pools, "Baseline U1 Blocker")
    repro_u5 = compute_all_recalls(u5_pools, "High-Recall U5 Blocker")

    canonical_explanation = {
        "canonical_metric": "Pair-Level Micro Blocking Recall: sum(|G_i ∩ C_i|) / sum(|G_i|)",
        "explanation": "Measures the exact proportion of all ground-truth match pairs retrieved into the candidate pool.",
        "historical_reconciliation": {
            "0.48512": "Entity any-match / pair recall measured on full 180,658 validation dataset in Phase 4/5.",
            "0.44525": "Pair-Level Micro Recall on 15,000 validation subset with exact baseline blocker.",
            "0.79918": "Entity Any-Match Recall (at least 1 true match retrieved for 79.9% of multi-match entities).",
            "0.66224": "Pair-Level Micro Recall under U5 blocker on 15,000 validation subset (capped at 80 cands/entity).",
            "0.75340": "Uncapped Pair-Level Micro Recall under U5 blocker in blocking investigation.",
        }
    }

    # 5. Score, Rank, and Margin Analysis for U5 pool
    print("\n[Step 1] Computing Score, Rank, and Margin Analysis for U5 candidates...", flush=True)
    policy_path = artifacts_dir / "thresholds" / "optimal_decision_policy.json"
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_dict = json.load(f)

    policy = DecisionPolicy(
        threshold=float(policy_dict["threshold"]),
        source2_threshold=float(policy_dict["source2_threshold"]),
        source3_threshold=float(policy_dict["source3_threshold"]),
        max_matches=int(policy_dict["max_matches"]),
        policy_name=policy_dict.get("policy_name", "Phase9_Winner"),
    )

    s2_t = policy.source2_threshold
    s3_t = policy.source3_threshold

    match_records = []
    topk_hits = {1: 0, 3: 0, 5: 0, 10: 0, 20: 0}
    stage_counts = defaultdict(int)
    retrieved_true_count = 0

    for eid in val_ids:
        gt_set = val_gt_map.get(eid, set())
        if not gt_set:
            continue

        pool = u5_pools.get(eid, [])
        cand_ids = [item[0] for item in pool]
        cand_probs = {item[0]: float(item[1]) for item in pool}

        false_scores = [prob for cid, prob in cand_probs.items() if cid not in gt_set]
        best_false_score = max(false_scores) if false_scores else 0.0
        predicted_matches = set(policy.decide(pool))

        for true_id in gt_set:
            is_s2 = "source2" in true_id.lower() or "s2" in true_id.lower() or "_2_" in true_id
            target_t = s2_t if is_s2 else s3_t

            if true_id not in cand_probs:
                stage = "BLOCKED_OUT"
                rank = None
                score = None
                margin = None
            else:
                retrieved_true_count += 1
                rank = cand_ids.index(true_id) + 1
                score = cand_probs[true_id]
                margin = score - best_false_score

                for k in topk_hits:
                    if rank <= k:
                        topk_hits[k] += 1

                if true_id in predicted_matches:
                    stage = "CORRECTLY_RETRIEVED"
                elif score < target_t:
                    stage = "RETRIEVED_LOW_SCORE"
                else:
                    stage = "RETRIEVED_HIGH_SCORE_REJECTED"

            stage_counts[stage] += 1
            match_records.append({
                "source1_id": eid,
                "true_match_id": true_id,
                "classification_stage": stage,
                "true_match_score": round(score, 5) if score is not None else None,
                "best_false_candidate_score": round(best_false_score, 5) if score is not None else None,
                "score_margin": round(margin, 5) if margin is not None else None,
                "true_match_rank": rank,
                "pool_size": len(pool),
            })

    df_matches = pd.DataFrame(match_records)
    out_csv = reports_dir / "phase10b_score_rank_analysis.csv"
    df_matches.to_csv(out_csv, index=False)

    topk_summary = {}
    for k in sorted(topk_hits.keys()):
        topk_summary[f"top_{k}"] = {
            "hits": topk_hits[k],
            "pct_of_retrieved": round((topk_hits[k] / retrieved_true_count) * 100, 2),
            "pct_of_total": round((topk_hits[k] / total_true_matches) * 100, 2),
        }

    audit_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "canonical_recall_definition": canonical_explanation,
        "is_strictly_one_to_one_s2_s3": is_strictly_one_to_one,
        "baseline_reproduction": repro_baseline,
        "high_recall_u5_blocking": repro_u5,
        "stage_decomposition": dict(stage_counts),
        "top_k_recall_analysis": topk_summary,
        "retrieved_true_score_median": float(df_matches[df_matches["true_match_score"].notna()]["true_match_score"].median()),
        "pct_true_match_outranked_by_false": float((df_matches[df_matches["score_margin"].notna()]["score_margin"] <= 0).mean() * 100),
    }

    with open(reports_dir / "phase10b_audit_reconciliation.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"\nSaved audit reconciliation to {reports_dir / 'phase10b_audit_reconciliation.json'}")
    print(f"Saved score rank analysis to {out_csv} ({len(df_matches):,} rows)")
    print(f"Runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
