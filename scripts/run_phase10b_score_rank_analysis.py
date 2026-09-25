"""
Phase 10B: Step 1 - Score & Rank Analysis of Recovered True Matches.
Analyzes the high-recall candidate pool (U5) to compute:
- Stage classification (BLOCKED_OUT, RETRIEVED_LOW_SCORE, RETRIEVED_HIGH_SCORE_REJECTED, CORRECTLY_RETRIEVED)
- True match rank distribution
- True match score vs Best false candidate score
- Score margin
- Top-1, Top-3, Top-5, Top-10, Top-20 recall
Produces:
  reports/phase10b_score_rank_analysis.csv
"""

import gc
import json
import sys
import time
from collections import defaultdict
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
    print("PHASE 10B: STEP 1 - TRACING RECOVERED TRUE MATCHES & SCORE/RANK ANALYSIS")
    print("=" * 80)

    # 1. Load validation ground truth
    splits_dir = artifacts_dir / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    val_gt_map = {row["source1_entity_id"]: to_set(row["matched_entity_ids"]) for _, row in val_gt.iterrows()}
    del df_gt_all
    gc.collect()

    total_true_matches = sum(len(s) for s in val_gt_map.values())
    total_singletons = sum(1 for s in val_gt_map.values() if len(s) == 0)
    print(f"Validation Entities: {len(val_ids):,} ({total_singletons:,} singletons, {total_true_matches:,} true match pairs)", flush=True)

    # 2. Load U5 scored candidate pools
    u5_cache = candidates_dir / f"candidate_pools_phase10_u5_val{val_sample_size}.joblib"
    if not u5_cache.exists():
        raise FileNotFoundError(f"U5 scored candidate pools not found at {u5_cache}")
    print(f"Loading U5 scored candidate pools from {u5_cache}...", flush=True)
    u5_pools = joblib.load(u5_cache)

    # Load baseline Phase 9 policy for classification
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

    # 3. Analyze each true match
    match_records = []
    topk_hits = {1: 0, 3: 0, 5: 0, 10: 0, 20: 0}
    stage_counts = defaultdict(int)
    retrieved_true_count = 0

    for eid in val_ids:
        gt_set = val_gt_map.get(eid, set())
        if not gt_set:
            continue

        pool = u5_pools.get(eid, [])
        # pool is list of (cid, prob, meta) sorted descending by prob
        cand_ids = [item[0] for item in pool]
        cand_probs = {item[0]: float(item[1]) for item in pool}

        # Best false candidate score
        false_scores = [prob for cid, prob in cand_probs.items() if cid not in gt_set]
        best_false_score = max(false_scores) if false_scores else 0.0

        # Decisions made by policy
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
                rank = cand_ids.index(true_id) + 1  # 1-indexed
                score = cand_probs[true_id]
                margin = score - best_false_score

                # Top-K hits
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

    print("\n--- STAGE CLASSIFICATION SUMMARY (HIGH-RECALL U5 BLOCKER) ---")
    for stage, count in sorted(stage_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / total_true_matches) * 100
        print(f"  {stage:<32}: {count:>6,} ({pct:>5.2f}%)")

    print("\n--- TOP-K RECALL AMONG RETRIEVED TRUE MATCHES ---")
    print(f"Total True Matches Retrieved: {retrieved_true_count:,} (Canonical Blocking Recall = {retrieved_true_count/total_true_matches*100:.2f}%)")
    for k in sorted(topk_hits.keys()):
        k_hits = topk_hits[k]
        k_pct_retrieved = (k_hits / retrieved_true_count) * 100 if retrieved_true_count > 0 else 0
        k_pct_total = (k_hits / total_true_matches) * 100
        print(f"  Top-{k:<2} Recall: {k_hits:>6,} ({k_pct_retrieved:>5.2f}% of retrieved | {k_pct_total:>5.2f}% of all true matches)")

    # Score and margin distribution for retrieved true matches
    retrieved_df = df_matches[df_matches["true_match_score"].notna()]
    print("\n--- RETRIEVED TRUE MATCH SCORE & MARGIN DISTRIBUTION ---")
    print(f"  True Match Score Mean   : {retrieved_df['true_match_score'].mean():.4f}")
    print(f"  True Match Score Median : {retrieved_df['true_match_score'].median():.4f}")
    print(f"  Score Margin Mean       : {retrieved_df['score_margin'].mean():.4f}")
    print(f"  Score Margin Median     : {retrieved_df['score_margin'].median():.4f}")
    pct_positive_margin = (retrieved_df['score_margin'] > 0).mean() * 100
    print(f"  Percentage with Margin > 0 (True Match > Best False): {pct_positive_margin:.2f}%")

    print(f"\nArtifact saved to: {out_csv} ({len(df_matches):,} rows)")
    print(f"Runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
