"""
Phase 9: Singleton & Multi-Match Post-Processing.

This script implements and evaluates post-processing strategies that operate
AFTER the classifier + DecisionPolicy produce raw predictions. The goal is to
reduce residual false merges on singletons and improve multi-match recall by
leveraging pool-level statistics (e.g., gap between top-1 and top-2 probs,
pool size distribution, confidence calibration).

Strategy Space:
  A. Confidence-gated singleton rejection
  B. Adaptive margin filtering per pool
  C. Top-K fallback for high-confidence multi-match pools
  D. Pool-level cardinality estimation guard
  E. Combined composite policies

Controlled experiment protocol:
  - Baseline: Phase 8 frozen policy (Source_S2_0.86_S3_0.90)
  - Each strategy evaluated independently
  - Best composite assembled and verified
  - All metrics recorded with full audit trail
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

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
from src.business_entity_resolution.classifier import MLPairMatcher, PairMatchingModel
from src.business_entity_resolution.decision import DecisionPolicy
from src.business_entity_resolution.metrics import (
    compute_entity_f_beta,
    compute_macro_f_beta,
)


# ============================================================================
# HELPER: Pool-level statistics
# ============================================================================

def compute_pool_stats(
    pool: List[Tuple[str, float, Dict[str, Any]]]
) -> Dict[str, float]:
    """
    Compute statistical features of a candidate pool for post-processing decisions.
    """
    if not pool:
        return {
            "pool_size": 0,
            "max_prob": 0.0,
            "mean_prob": 0.0,
            "std_prob": 0.0,
            "top1_prob": 0.0,
            "top2_prob": 0.0,
            "gap_top1_top2": 0.0,
            "n_above_50": 0,
            "n_above_80": 0,
            "n_above_90": 0,
            "entropy": 0.0,
        }
    
    probs = sorted([float(item[1]) for item in pool], reverse=True)
    n = len(probs)
    
    top1 = probs[0]
    top2 = probs[1] if n > 1 else 0.0
    
    p_arr = np.array(probs)
    mean_p = float(np.mean(p_arr))
    std_p = float(np.std(p_arr)) if n > 1 else 0.0
    
    # Entropy of probability distribution (normalized)
    p_norm = p_arr / p_arr.sum() if p_arr.sum() > 0 else p_arr
    entropy = float(-np.sum(p_norm * np.log(p_norm + 1e-12)))
    
    return {
        "pool_size": n,
        "max_prob": top1,
        "mean_prob": mean_p,
        "std_prob": std_p,
        "top1_prob": top1,
        "top2_prob": top2,
        "gap_top1_top2": top1 - top2,
        "n_above_50": int(np.sum(p_arr >= 0.50)),
        "n_above_80": int(np.sum(p_arr >= 0.80)),
        "n_above_90": int(np.sum(p_arr >= 0.90)),
        "entropy": entropy,
    }


# ============================================================================
# POST-PROCESSING STRATEGIES
# ============================================================================

class PostProcessor:
    """
    Base post-processor that applies a DecisionPolicy and then post-processes.
    """
    def __init__(self, decision_policy: DecisionPolicy):
        self.policy = decision_policy
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        """Apply decision policy only (baseline behavior)."""
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            predictions[s1_id] = selected
        return predictions


class ConfidenceGatedSingletonRejector(PostProcessor):
    """
    Strategy A: If the top candidate's probability is below a singleton gate,
    reject ALL matches (predict empty) to preserve singleton accuracy.
    
    Rationale: When max P(match) is moderate (e.g., 0.85-0.92), the entity is
    likely a singleton that got noisy blocking candidates. Rejecting prevents
    false merges that devastate F0.5.
    """
    def __init__(
        self,
        decision_policy: DecisionPolicy,
        singleton_gate: float = 0.92,
        min_gap: float = 0.0,
    ):
        super().__init__(decision_policy)
        self.singleton_gate = singleton_gate
        self.min_gap = min_gap
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            
            if not selected or not pool:
                predictions[s1_id] = selected
                continue
            
            stats = compute_pool_stats(pool)
            
            # If the top probability is below the gate, reject all
            if stats["top1_prob"] < self.singleton_gate:
                predictions[s1_id] = []
                continue
            
            # Optional gap filter: require sufficient separation from noise
            if self.min_gap > 0 and stats["gap_top1_top2"] < self.min_gap:
                # Ambiguous pool; keep only top-1 if it passes gate
                predictions[s1_id] = selected[:1]
                continue
            
            predictions[s1_id] = selected
        
        return predictions


class AdaptiveMarginFilter(PostProcessor):
    """
    Strategy B: Apply pool-adaptive margin filtering.
    Instead of a fixed margin delta, scale it based on pool size and entropy.
    Small pools (2-3 candidates) use tighter margins; large pools use wider.
    """
    def __init__(
        self,
        decision_policy: DecisionPolicy,
        tight_margin: float = 0.05,
        wide_margin: float = 0.15,
        pool_size_cutoff: int = 5,
    ):
        super().__init__(decision_policy)
        self.tight_margin = tight_margin
        self.wide_margin = wide_margin
        self.pool_size_cutoff = pool_size_cutoff
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            
            if len(selected) <= 1:
                predictions[s1_id] = selected
                continue
            
            stats = compute_pool_stats(pool)
            
            # Choose margin based on pool size
            margin = self.tight_margin if stats["pool_size"] <= self.pool_size_cutoff else self.wide_margin
            
            # Re-filter: keep only candidates within margin of top
            prob_map = {item[0]: float(item[1]) for item in pool}
            top_prob = max(prob_map[sid] for sid in selected)
            
            refined = [sid for sid in selected if (top_prob - prob_map[sid]) <= margin]
            predictions[s1_id] = refined if refined else selected[:1]
        
        return predictions


class TopKFallback(PostProcessor):
    """
    Strategy C: For entities with high-confidence pools (top1 > 0.95 AND
    pool has multiple high-confidence candidates), allow up to K matches.
    This targets multi-match entities where the model is very confident.
    """
    def __init__(
        self,
        decision_policy: DecisionPolicy,
        high_conf_threshold: float = 0.95,
        max_fallback_k: int = 3,
    ):
        super().__init__(decision_policy)
        self.high_conf_threshold = high_conf_threshold
        self.max_fallback_k = max_fallback_k
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            
            if not pool:
                predictions[s1_id] = selected
                continue
            
            stats = compute_pool_stats(pool)
            
            # If very high confidence and multiple candidates above threshold,
            # ensure we include top-K even if margin would have excluded them
            if stats["top1_prob"] >= self.high_conf_threshold and stats["n_above_80"] > 1:
                sorted_pool = sorted(pool, key=lambda x: float(x[1]), reverse=True)
                high_conf = [
                    item[0] for item in sorted_pool
                    if float(item[1]) >= self.policy.threshold
                ][:self.max_fallback_k]
                
                # Union with existing selection
                combined = list(dict.fromkeys(selected + high_conf))
                predictions[s1_id] = combined[:self.policy.max_matches]
            else:
                predictions[s1_id] = selected
        
        return predictions


class CardinalityGuard(PostProcessor):
    """
    Strategy D: Pool-level cardinality estimation.
    Uses the distribution of probabilities in the pool to estimate whether
    the entity is a singleton, 1-to-1, or 1-to-many.
    
    If estimated cardinality is 0 (singleton), reject all matches.
    If estimated cardinality is 1, keep only top-1.
    If estimated cardinality >= 2, allow normal multi-match.
    """
    def __init__(
        self,
        decision_policy: DecisionPolicy,
        singleton_prob_ceiling: float = 0.88,
        single_match_gap_threshold: float = 0.10,
    ):
        super().__init__(decision_policy)
        self.singleton_prob_ceiling = singleton_prob_ceiling
        self.single_match_gap_threshold = single_match_gap_threshold
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            
            if not selected or not pool:
                predictions[s1_id] = selected
                continue
            
            stats = compute_pool_stats(pool)
            
            # Estimate cardinality
            if stats["top1_prob"] < self.singleton_prob_ceiling:
                # Low confidence -> likely singleton
                predictions[s1_id] = []
            elif (stats["gap_top1_top2"] > self.single_match_gap_threshold
                  and stats["n_above_80"] == 1):
                # Exactly one dominant candidate -> 1-to-1
                predictions[s1_id] = selected[:1]
            else:
                # Multiple candidates, normal multi-match
                predictions[s1_id] = selected
        
        return predictions


class CompositePostProcessor(PostProcessor):
    """
    Strategy E: Combines the best elements of strategies A-D.
    Applied in sequential order:
    1. Singleton gate (high precision)
    2. Cardinality estimation (cap matches)
    3. Adaptive margin (tighten multi-match)
    """
    def __init__(
        self,
        decision_policy: DecisionPolicy,
        singleton_gate: float = 0.92,
        singleton_prob_ceiling: float = 0.88,
        single_match_gap: float = 0.10,
        tight_margin: float = 0.05,
    ):
        super().__init__(decision_policy)
        self.singleton_gate = singleton_gate
        self.singleton_prob_ceiling = singleton_prob_ceiling
        self.single_match_gap = single_match_gap
        self.tight_margin = tight_margin
    
    def process(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ) -> Dict[str, List[str]]:
        predictions = {}
        for s1_id, pool in candidate_pools.items():
            selected = self.policy.decide(pool)
            
            if not pool:
                predictions[s1_id] = selected
                continue
            
            stats = compute_pool_stats(pool)
            
            # Stage 1: Singleton rejection
            if not selected:
                predictions[s1_id] = []
                continue
            
            if stats["top1_prob"] < self.singleton_prob_ceiling:
                predictions[s1_id] = []
                continue
            
            # Stage 2: Single-match guard
            if (stats["gap_top1_top2"] > self.single_match_gap
                    and stats["n_above_80"] <= 1
                    and stats["top1_prob"] >= self.singleton_gate):
                predictions[s1_id] = selected[:1]
                continue
            
            # Stage 3: If top1 is below singleton_gate but above ceiling,
            # it's ambiguous -- be conservative
            if stats["top1_prob"] < self.singleton_gate:
                predictions[s1_id] = []
                continue
            
            # Stage 4: Adaptive margin on remaining multi-match
            if len(selected) > 1:
                prob_map = {item[0]: float(item[1]) for item in pool}
                top_prob = max(prob_map[sid] for sid in selected if sid in prob_map)
                refined = [
                    sid for sid in selected
                    if sid in prob_map and (top_prob - prob_map[sid]) <= self.tight_margin
                ]
                predictions[s1_id] = refined if refined else selected[:1]
            else:
                predictions[s1_id] = selected
        
        return predictions


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_predictions(
    predictions: Dict[str, List[str]],
    ground_truth: Dict[str, Union[Set[str], List[str], str]],
    beta: float = 0.5,
) -> Dict[str, float]:
    """Evaluate predictions against ground truth using official metric."""
    # Convert predictions to the format expected by compute_macro_f_beta
    pred_map = {}
    for s1_id, preds in predictions.items():
        pred_map[s1_id] = ",".join(preds) if preds else ""
    
    return compute_macro_f_beta(ground_truth, pred_map, beta=beta)


def detailed_error_analysis(
    predictions: Dict[str, List[str]],
    candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]],
    ground_truth: Dict[str, Union[Set[str], List[str], str]],
) -> pd.DataFrame:
    """Per-entity error analysis for understanding failure modes."""
    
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
    
    records = []
    for s1_id in ground_truth:
        gt_set = to_set(ground_truth[s1_id])
        pred_set = set(predictions.get(s1_id, []))
        pool = candidate_pools.get(s1_id, [])
        stats = compute_pool_stats(pool)
        
        p, r, f = compute_entity_f_beta(gt_set, pred_set, beta=0.5)
        
        is_singleton = len(gt_set) == 0
        entity_type = "singleton" if is_singleton else f"multi_{len(gt_set)}"
        
        # Error classification
        if f == 1.0:
            error_type = "correct"
        elif is_singleton and len(pred_set) > 0:
            error_type = "false_merge"
        elif not is_singleton and len(pred_set) == 0:
            error_type = "missed_match"
        elif not is_singleton and len(pred_set) > 0 and len(gt_set.intersection(pred_set)) == 0:
            error_type = "wrong_match"
        elif not is_singleton and len(pred_set) > 0 and len(gt_set.intersection(pred_set)) > 0:
            error_type = "partial_match"
        else:
            error_type = "other"
        
        records.append({
            "s1_id": s1_id,
            "entity_type": entity_type,
            "error_type": error_type,
            "f_score": f,
            "precision": p,
            "recall": r,
            "n_true": len(gt_set),
            "n_pred": len(pred_set),
            "pool_size": stats["pool_size"],
            "top1_prob": stats["top1_prob"],
            "top2_prob": stats["top2_prob"],
            "gap": stats["gap_top1_top2"],
            "n_above_80": stats["n_above_80"],
            "n_above_90": stats["n_above_90"],
        })
    
    return pd.DataFrame(records)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_phase9(val_sample_size: int = 15000):
    total_start = time.time()
    config = load_config()
    dataset_root = resolve_dataset_root(config=config)
    discovery = discover_files(dataset_root)

    models_dir = project_root / "models"
    artifacts_dir = project_root / "artifacts" / "phase9"
    reports_dir = project_root / "reports"
    experiments_dir = project_root / "experiments"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("PHASE 9: SINGLETON & MULTI-MATCH POST-PROCESSING")
    print("=" * 90)

    # ========================================================================
    # STEP 1: Load Phase 7 model & Phase 8 frozen policy
    # ========================================================================
    model_path = models_dir / "matching_classifier_lightgbm.joblib"
    policy_path = project_root / "artifacts" / "thresholds" / "optimal_decision_policy.json"

    print(f"\n[1/7] Loading model and frozen Phase 8 decision policy...", flush=True)
    model = PairMatchingModel.load(str(model_path))
    frozen_policy = DecisionPolicy.load(policy_path)
    print(f"      Model: {model.model_type} | Features: {len(model.feature_names)}")
    print(f"      Policy: {frozen_policy.policy_name} (T={frozen_policy.threshold:.2f}, "
          f"S2_T={frozen_policy.source2_threshold}, S3_T={frozen_policy.source3_threshold})")

    # ========================================================================
    # STEP 2: Load validation data
    # ========================================================================
    print(f"\n[2/7] Loading validation data ({val_sample_size:,} entities)...", flush=True)
    splits_dir = project_root / "artifacts" / "splits"
    with open(splits_dir / "val_s1_ids.txt", "r", encoding="utf-8") as f:
        val_ids = [line.strip() for line in f if line.strip()][:val_sample_size]
    val_set = set(val_ids)

    df_s1_all = load_source_file(discovery["train_source1"]["path"])
    val_s1 = df_s1_all[df_s1_all["entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_s1_all

    df_gt_all = load_ground_truth(discovery["train_ground_truth"]["path"])
    val_gt = df_gt_all[df_gt_all["source1_entity_id"].isin(val_set)].copy().reset_index(drop=True)
    del df_gt_all
    gc.collect()

    val_gt_map = dict(zip(val_gt["source1_entity_id"], val_gt["matched_entity_ids"]))
    n_singletons = sum(
        1 for v in val_gt_map.values()
        if not str(v).strip() or (isinstance(v, float) and np.isnan(v))
    )
    n_multi = len(val_gt_map) - n_singletons
    print(f"      {len(val_s1):,} S1 entities ({n_singletons:,} singletons, {n_multi:,} multi-match)")

    # ========================================================================
    # STEP 3: Build index and score candidate pools (ONCE)
    # ========================================================================
    print(f"\n[3/7] Indexing candidates and scoring pairs (one-time inference)...", flush=True)
    pools_cache = artifacts_dir / f"candidate_pools_val{val_sample_size}.joblib"
    if pools_cache.exists():
        import joblib
        print(f"      Loading cached candidate pools from {pools_cache}...", flush=True)
        candidate_pools = joblib.load(pools_cache)
        total_pairs = sum(len(pool) for pool in candidate_pools.values())
        print(f"      Loaded {total_pairs:,} pairs across {len(candidate_pools):,} entities", flush=True)
    else:
        matcher = MLPairMatcher(classifier=model, threshold=0.50, decision_policy=frozen_policy)
        for src_key in ["train_source2", "train_source3"]:
            t0 = time.time()
            df_src = load_source_file(discovery[src_key]["path"])
            matcher.fit_source(df_src)
            print(f"      Indexed {src_key} ({len(df_src):,} rows) in {time.time()-t0:.2f}s", flush=True)
            del df_src
            gc.collect()

        t0_score = time.time()
        candidate_pools, _ = matcher.score_candidate_pools(val_s1)
        scoring_time = time.time() - t0_score
        total_pairs = sum(len(pool) for pool in candidate_pools.values())
        print(f"      Scored {total_pairs:,} pairs across {len(val_s1):,} entities in {scoring_time:.2f}s")
        import joblib
        joblib.dump(candidate_pools, pools_cache)
        print(f"      Cached candidate pools to {pools_cache}")

    # ========================================================================
    # STEP 4: Pool-level statistics analysis
    # ========================================================================
    print(f"\n[4/7] Computing pool-level statistics...", flush=True)
    pool_stats_list = []
    for s1_id, pool in candidate_pools.items():
        stats = compute_pool_stats(pool)
        stats["s1_id"] = s1_id
        pool_stats_list.append(stats)
    
    df_pool_stats = pd.DataFrame(pool_stats_list)
    print(f"      Pool size distribution:")
    print(f"        Empty pools:    {(df_pool_stats['pool_size'] == 0).sum():,}")
    print(f"        1 candidate:    {(df_pool_stats['pool_size'] == 1).sum():,}")
    print(f"        2-5 candidates: {((df_pool_stats['pool_size'] >= 2) & (df_pool_stats['pool_size'] <= 5)).sum():,}")
    print(f"        6+ candidates:  {(df_pool_stats['pool_size'] >= 6).sum():,}")
    print(f"      Top1 prob distribution: mean={df_pool_stats['top1_prob'].mean():.4f}, "
          f"median={df_pool_stats['top1_prob'].median():.4f}, "
          f"std={df_pool_stats['top1_prob'].std():.4f}")
    
    df_pool_stats.to_csv(artifacts_dir / "pool_statistics.csv", index=False)

    # ========================================================================
    # STEP 5: Phase 8 baseline verification
    # ========================================================================
    print(f"\n[5/7] Verifying Phase 8 baseline...", flush=True)
    baseline_processor = PostProcessor(frozen_policy)
    baseline_preds = baseline_processor.process(candidate_pools)
    baseline_metrics = evaluate_predictions(baseline_preds, val_gt_map)
    
    print(f"      Phase 8 Baseline:")
    print(f"        Macro F0.5     = {baseline_metrics['macro_f_0.5']:.5f}")
    print(f"        Precision      = {baseline_metrics['macro_precision']:.5f}")
    print(f"        Recall         = {baseline_metrics['macro_recall']:.5f}")
    print(f"        Singleton Acc  = {baseline_metrics['singleton_accuracy']:.5f}")
    print(f"        Multi-Match F  = {baseline_metrics['multi_match_f_beta']:.5f}")

    # ========================================================================
    # STEP 6: Experiment sweep -- all strategies with parameter grid
    # ========================================================================
    print(f"\n[6/7] Running post-processing experiment sweep...", flush=True)
    
    experiments = []
    
    # --- Strategy A: Confidence-Gated Singleton Rejection ---
    print(f"\n  Strategy A: Confidence-Gated Singleton Rejection")
    for gate in [0.86, 0.88, 0.90, 0.92, 0.94, 0.96]:
        for min_gap in [0.0, 0.05, 0.10]:
            name = f"SinglGate_g{gate:.2f}_mg{min_gap:.2f}"
            proc = ConfidenceGatedSingletonRejector(
                frozen_policy, singleton_gate=gate, min_gap=min_gap
            )
            preds = proc.process(candidate_pools)
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "A_singleton_gate",
                "name": name,
                "singleton_gate": gate,
                "min_gap": min_gap,
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} (+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f})")
    
    # --- Strategy B: Adaptive Margin Filter ---
    print(f"\n  Strategy B: Adaptive Margin Filter")
    for tight in [0.03, 0.05, 0.08, 0.10]:
        for wide in [0.12, 0.15, 0.20, 0.25]:
            for cutoff in [3, 5, 8]:
                name = f"AdaptMargin_t{tight:.2f}_w{wide:.2f}_c{cutoff}"
                proc = AdaptiveMarginFilter(
                    frozen_policy, tight_margin=tight, wide_margin=wide, pool_size_cutoff=cutoff
                )
                preds = proc.process(candidate_pools)
                metrics = evaluate_predictions(preds, val_gt_map)
                experiments.append({
                    "strategy": "B_adaptive_margin",
                    "name": name,
                    "tight_margin": tight,
                    "wide_margin": wide,
                    "pool_size_cutoff": cutoff,
                    **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                })
                if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                    print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} (+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f})")
    
    # --- Strategy C: Top-K Fallback ---
    print(f"\n  Strategy C: Top-K Fallback")
    for conf in [0.92, 0.95, 0.97]:
        for k in [2, 3, 4]:
            name = f"TopKFallback_c{conf:.2f}_k{k}"
            proc = TopKFallback(
                frozen_policy, high_conf_threshold=conf, max_fallback_k=k
            )
            preds = proc.process(candidate_pools)
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "C_topk_fallback",
                "name": name,
                "high_conf_threshold": conf,
                "max_fallback_k": k,
                **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} (+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f})")
    
    # --- Strategy D: Cardinality Guard ---
    print(f"\n  Strategy D: Cardinality Guard")
    for ceiling in [0.84, 0.86, 0.88, 0.90, 0.92]:
        for gap_thresh in [0.05, 0.08, 0.10, 0.15]:
            name = f"CardGuard_c{ceiling:.2f}_g{gap_thresh:.2f}"
            proc = CardinalityGuard(
                frozen_policy,
                singleton_prob_ceiling=ceiling,
                single_match_gap_threshold=gap_thresh,
            )
            preds = proc.process(candidate_pools)
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "D_cardinality_guard",
                "name": name,
                "singleton_prob_ceiling": ceiling,
                "single_match_gap_threshold": gap_thresh,
                **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} (+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f})")
    
    # --- Strategy E: Composite Policies ---
    print(f"\n  Strategy E: Composite Policies")
    for gate in [0.90, 0.92, 0.94]:
        for ceiling in [0.86, 0.88, 0.90]:
            for gap in [0.08, 0.10, 0.15]:
                for margin in [0.03, 0.05, 0.08]:
                    if ceiling >= gate:
                        continue  # ceiling must be below gate
                    name = f"Composite_g{gate:.2f}_c{ceiling:.2f}_gap{gap:.2f}_m{margin:.2f}"
                    proc = CompositePostProcessor(
                        frozen_policy,
                        singleton_gate=gate,
                        singleton_prob_ceiling=ceiling,
                        single_match_gap=gap,
                        tight_margin=margin,
                    )
                    preds = proc.process(candidate_pools)
                    metrics = evaluate_predictions(preds, val_gt_map)
                    experiments.append({
                        "strategy": "E_composite",
                        "name": name,
                        "singleton_gate": gate,
                        "singleton_prob_ceiling": ceiling,
                        "single_match_gap": gap,
                        "tight_margin": margin,
                        **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
                    })
                    if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                        print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} (+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f})")
    
    # --- Strategy F: Lower Threshold + Pool-Intelligent Post-Processing ---
    # Key insight: Phase 8's thresholds (0.86/0.90) already do what strategies A-E
    # tried to do. The only way to beat Phase 8 is to LOWER the threshold to recover
    # recall, then use pool-level intelligence to reject false merges.
    print(f"\n  Strategy F: Lower-Threshold + Pool-Intelligent Rejection")
    
    for base_t in [0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.82, 0.85]:
        for singleton_gate_f in [0.88, 0.90, 0.92, 0.94, 0.96]:
            # Create a lower-threshold policy
            lower_policy = DecisionPolicy(
                threshold=base_t,
                max_matches=6,
                policy_name=f"LowerT_{base_t:.2f}"
            )
            
            # Apply the policy, then post-process with singleton gate
            preds = {}
            for s1_id, pool in candidate_pools.items():
                selected = lower_policy.decide(pool)
                
                if not selected or not pool:
                    preds[s1_id] = selected if selected else []
                    continue
                
                stats = compute_pool_stats(pool)
                
                # Pool-level singleton rejection:
                # If top candidate is below gate, likely a false merge
                if stats["top1_prob"] < singleton_gate_f:
                    preds[s1_id] = []
                    continue
                
                # Only keep candidates above the singleton gate
                refined = []
                for item in pool:
                    if float(item[1]) >= singleton_gate_f:
                        refined.append(item[0])
                
                if refined:
                    preds[s1_id] = refined[:lower_policy.max_matches]
                else:
                    preds[s1_id] = []
            
            name = f"LowerT{base_t:.2f}_Gate{singleton_gate_f:.2f}"
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "F_lower_threshold_gate",
                "name": name,
                "base_threshold": base_t,
                "singleton_gate": singleton_gate_f,
                **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} "
                      f"(+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f}) "
                      f"P={metrics['macro_precision']:.5f} R={metrics['macro_recall']:.5f} "
                      f"S={metrics['singleton_accuracy']:.5f}")
    
    # --- Strategy G: Source-specific lower thresholds with gates ---
    print(f"\n  Strategy G: Source-Specific Lower Thresholds + Gates")
    
    for s2_t in [0.70, 0.78, 0.82, 0.86]:
        for s3_t in [0.80, 0.85, 0.88, 0.90]:
            for gate in [0.90, 0.92, 0.94]:
                src_policy = DecisionPolicy(
                    threshold=0.80,  # base global
                    source2_threshold=s2_t,
                    source3_threshold=s3_t,
                    max_matches=6,
                    policy_name=f"SrcLower_S2_{s2_t}_S3_{s3_t}"
                )
                
                preds = {}
                for s1_id, pool in candidate_pools.items():
                    selected = src_policy.decide(pool)
                    
                    if not selected or not pool:
                        preds[s1_id] = selected if selected else []
                        continue
                    
                    stats = compute_pool_stats(pool)
                    
                    # Singleton rejection gate
                    if stats["top1_prob"] < gate:
                        preds[s1_id] = []
                        continue
                    
                    # Only keep candidates above gate
                    refined = [item[0] for item in pool if float(item[1]) >= gate]
                    preds[s1_id] = refined[:src_policy.max_matches] if refined else []
                
                name = f"SrcT_S2{s2_t:.2f}_S3{s3_t:.2f}_G{gate:.2f}"
                metrics = evaluate_predictions(preds, val_gt_map)
                experiments.append({
                    "strategy": "G_source_lower_gate",
                    "name": name,
                    "source2_threshold": s2_t,
                    "source3_threshold": s3_t,
                    "singleton_gate": gate,
                    **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
                })
                if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                    print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} "
                          f"(+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f}) "
                          f"P={metrics['macro_precision']:.5f} R={metrics['macro_recall']:.5f} "
                          f"S={metrics['singleton_accuracy']:.5f}")
    
    # --- Strategy H: Pure re-threshold with no post-processing ---
    # Verify: does the Phase 8 threshold sweep fully cover the space?
    # Test fine-grained thresholds around the Phase 8 peak
    print(f"\n  Strategy H: Fine-Grained Threshold Re-Sweep")
    
    for t in np.arange(0.84, 0.96, 0.01):
        for s2_off in [-0.04, -0.02, 0.0, 0.02]:
            for s3_off in [-0.02, 0.0, 0.02, 0.04]:
                s2_t_val = round(t + s2_off, 2)
                s3_t_val = round(t + s3_off, 2)
                if s2_t_val < 0.50 or s3_t_val < 0.50:
                    continue
                
                fine_policy = DecisionPolicy(
                    threshold=round(t, 2),
                    source2_threshold=s2_t_val,
                    source3_threshold=s3_t_val,
                    max_matches=6,
                )
                
                preds = {}
                for s1_id, pool in candidate_pools.items():
                    preds[s1_id] = fine_policy.decide(pool)
                
                name = f"FineT{t:.2f}_S2{s2_t_val:.2f}_S3{s3_t_val:.2f}"
                metrics = evaluate_predictions(preds, val_gt_map)
                experiments.append({
                    "strategy": "H_fine_threshold",
                    "name": name,
                    "threshold": round(t, 2),
                    "source2_threshold": s2_t_val,
                    "source3_threshold": s3_t_val,
                    **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
                })
                if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                    print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} "
                          f"(+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f}) "
                          f"P={metrics['macro_precision']:.5f} R={metrics['macro_recall']:.5f} "
                          f"S={metrics['singleton_accuracy']:.5f}")
    
    # --- Strategy I: Post-Processing on Top of Winning Fine-Tuned Threshold ---
    print(f"\n  Strategy I: Post-Processing on Top of Fine Policy (T=0.86, S2=0.82, S3=0.90)")
    fine_base_policy = DecisionPolicy(
        threshold=0.86,
        source2_threshold=0.82,
        source3_threshold=0.90,
        max_matches=6,
        policy_name="Fine_S2_0.82_S3_0.90",
    )
    # A) Singleton gate on fine policy
    for gate in [0.86, 0.88, 0.90, 0.92, 0.94]:
        for min_g in [0.0, 0.05, 0.10]:
            proc = ConfidenceGatedSingletonRejector(fine_base_policy, singleton_gate=gate, min_gap=min_g)
            preds = proc.process(candidate_pools)
            name = f"FineGate_g{gate:.2f}_mg{min_g:.2f}"
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "I_fine_plus_postproc",
                "name": name,
                "singleton_gate": gate,
                "min_gap": min_g,
                "threshold": 0.86,
                "source2_threshold": 0.82,
                "source3_threshold": 0.90,
                **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} "
                      f"(+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f}) "
                      f"P={metrics['macro_precision']:.5f} R={metrics['macro_recall']:.5f} "
                      f"S={metrics['singleton_accuracy']:.5f}")

    # B) Cardinality guard on fine policy
    for ceiling in [0.80, 0.82, 0.84, 0.86]:
        for gap_thresh in [0.05, 0.08, 0.10]:
            proc = CardinalityGuard(fine_base_policy, singleton_prob_ceiling=ceiling, single_match_gap_threshold=gap_thresh)
            preds = proc.process(candidate_pools)
            name = f"FineCardGuard_c{ceiling:.2f}_g{gap_thresh:.2f}"
            metrics = evaluate_predictions(preds, val_gt_map)
            experiments.append({
                "strategy": "I_fine_plus_postproc",
                "name": name,
                "singleton_prob_ceiling": ceiling,
                "single_match_gap_threshold": gap_thresh,
                "threshold": 0.86,
                "source2_threshold": 0.82,
                "source3_threshold": 0.90,
                **{k2: v for k2, v in metrics.items() if isinstance(v, (int, float))},
            })
            if metrics["macro_f_0.5"] > baseline_metrics["macro_f_0.5"]:
                print(f"    * {name}: F0.5={metrics['macro_f_0.5']:.5f} "
                      f"(+{metrics['macro_f_0.5']-baseline_metrics['macro_f_0.5']:.5f}) "
                      f"P={metrics['macro_precision']:.5f} R={metrics['macro_recall']:.5f} "
                      f"S={metrics['singleton_accuracy']:.5f}")
    
    # ========================================================================
    # STEP 7: Analyze results and select winner
    # ========================================================================
    print(f"\n[7/7] Analyzing results...", flush=True)
    
    df_exp = pd.DataFrame(experiments)
    
    # Add baseline row
    baseline_row = {
        "strategy": "baseline",
        "name": "Phase8_Frozen_Policy",
        **{k: v for k, v in baseline_metrics.items() if isinstance(v, (int, float))},
    }
    df_exp = pd.concat([pd.DataFrame([baseline_row]), df_exp], ignore_index=True)
    
    # Sort by macro F0.5 descending
    df_exp = df_exp.sort_values("macro_f_0.5", ascending=False).reset_index(drop=True)
    
    # Save full experiment results
    df_exp.to_csv(artifacts_dir / "postprocessing_experiment_sweep.csv", index=False)
    
    # Top 10 summary
    print(f"\n{'='*100}")
    print(f"PHASE 9: TOP 10 POST-PROCESSING STRATEGIES")
    print(f"{'='*100}")
    print(f"{'Rank':<5} {'Name':<55} {'F0.5':<10} {'Prec':<10} {'Rec':<10} {'Singl':<10} {'Multi':<10}")
    print(f"-" * 100)
    
    for idx, row in df_exp.head(10).iterrows():
        marker = " *" if row["name"] != "Phase8_Frozen_Policy" and row.get("macro_f_0.5", 0) > baseline_metrics["macro_f_0.5"] else ""
        print(
            f"{idx+1:<5} {row['name']:<55} "
            f"{row.get('macro_f_0.5', 0):<10.5f} "
            f"{row.get('macro_precision', 0):<10.5f} "
            f"{row.get('macro_recall', 0):<10.5f} "
            f"{row.get('singleton_accuracy', 0):<10.5f} "
            f"{row.get('multi_match_f_beta', 0):<10.5f}"
            f"{marker}"
        )
    print(f"{'='*100}")
    
    # Determine winner
    best_row = df_exp.iloc[0]
    best_name = best_row["name"]
    best_f05 = best_row["macro_f_0.5"]
    
    if best_name == "Phase8_Frozen_Policy":
        print(f"\n[WARNING] No post-processing strategy beat Phase 8 baseline.")
        print(f"    Phase 8 remains the best: Macro F0.5 = {baseline_metrics['macro_f_0.5']:.5f}")
        winning_name = "Phase8_Frozen_Policy"
        winning_metrics = baseline_metrics
        delta = 0.0
    else:
        delta = best_f05 - baseline_metrics["macro_f_0.5"]
        pct = (delta / baseline_metrics["macro_f_0.5"]) * 100
        print(f"\n[WINNER] Best Post-Processing: {best_name}")
        print(f"    Macro F0.5 = {best_f05:.5f} (Delta = +{delta:.5f}, +{pct:.2f}% relative)")
        print(f"    Precision  = {best_row.get('macro_precision', 0):.5f}")
        print(f"    Recall     = {best_row.get('macro_recall', 0):.5f}")
        print(f"    Singleton  = {best_row.get('singleton_accuracy', 0):.5f}")
        print(f"    Multi-F0.5 = {best_row.get('multi_match_f_beta', 0):.5f}")
        winning_name = best_name
        winning_metrics = dict(best_row)
    
    # ========================================================================
    # Error analysis on the best strategy
    # ========================================================================
    print(f"\n  Running detailed error analysis on winning strategy...", flush=True)
    
    if best_name != "Phase8_Frozen_Policy":
        # Re-run the best strategy
        best_strategy_row = df_exp[df_exp["name"] == best_name].iloc[0]
        strategy_type = best_strategy_row.get("strategy", "")
        
        # Build the active decision policy
        if pd.notna(best_strategy_row.get("threshold")) and pd.notna(best_strategy_row.get("source2_threshold")):
            active_policy = DecisionPolicy(
                threshold=float(best_strategy_row["threshold"]),
                source2_threshold=float(best_strategy_row["source2_threshold"]),
                source3_threshold=float(best_strategy_row.get("source3_threshold", 0.90)),
                max_matches=6,
                policy_name=best_name,
            )
        else:
            active_policy = frozen_policy

        # Reconstruct the best processor
        if strategy_type == "A_singleton_gate" or (strategy_type == "I_fine_plus_postproc" and "FineGate" in best_name):
            best_proc = ConfidenceGatedSingletonRejector(
                active_policy,
                singleton_gate=float(best_strategy_row.get("singleton_gate", 0.92)),
                min_gap=float(best_strategy_row.get("min_gap", 0.0)),
            )
        elif strategy_type == "E_composite":
            best_proc = CompositePostProcessor(
                active_policy,
                singleton_gate=float(best_strategy_row.get("singleton_gate", 0.92)),
                singleton_prob_ceiling=float(best_strategy_row.get("singleton_prob_ceiling", 0.88)),
                single_match_gap=float(best_strategy_row.get("single_match_gap", 0.10)),
                tight_margin=float(best_strategy_row.get("tight_margin", 0.05)),
            )
        elif strategy_type == "D_cardinality_guard" or (strategy_type == "I_fine_plus_postproc" and "FineCardGuard" in best_name):
            best_proc = CardinalityGuard(
                active_policy,
                singleton_prob_ceiling=float(best_strategy_row.get("singleton_prob_ceiling", 0.88)),
                single_match_gap_threshold=float(best_strategy_row.get("single_match_gap_threshold", 0.10)),
            )
        elif strategy_type in ["H_fine_threshold", "F_lower_threshold_gate", "G_source_lower_thresh"]:
            best_proc = PostProcessor(active_policy)
        else:
            best_proc = PostProcessor(active_policy)
        
        best_preds = best_proc.process(candidate_pools)
    else:
        best_preds = baseline_preds
    
    df_errors = detailed_error_analysis(best_preds, candidate_pools, val_gt_map)
    df_errors.to_csv(artifacts_dir / "error_analysis.csv", index=False)
    
    # Error distribution
    error_dist = df_errors["error_type"].value_counts()
    print(f"\n  Error Distribution (winning strategy):")
    for err_type, count in error_dist.items():
        pct = count / len(df_errors) * 100
        print(f"    {err_type:<20}: {count:>6,} ({pct:.1f}%)")
    
    # By entity type
    type_analysis = df_errors.groupby("entity_type").agg(
        count=("f_score", "count"),
        mean_f=("f_score", "mean"),
        correct_pct=("error_type", lambda x: (x == "correct").mean()),
    ).round(4)
    print(f"\n  Per-Entity-Type Analysis:")
    print(type_analysis.to_string())
    
    # ========================================================================
    # Save Phase 9 artifacts
    # ========================================================================
    
    # Save winning post-processing config
    phase9_config = {
        "phase": "Phase 9",
        "winning_strategy": winning_name,
        "base_policy_path": str(policy_path),
        "macro_f_0.5": float(best_f05),
        "delta_over_phase8": float(delta),
        "total_experiments": len(df_exp),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    # Add winning params
    if best_name != "Phase8_Frozen_Policy":
        for col in best_strategy_row.index:
            if col not in ["name", "strategy", "macro_f_0.5", "macro_precision", "macro_recall",
                           "singleton_accuracy", "multi_match_f_beta"]:
                val = best_strategy_row[col]
                if pd.notna(val):
                    phase9_config[f"param_{col}"] = val
    
    with open(artifacts_dir / "phase9_config.json", "w", encoding="utf-8") as f:
        json.dump(phase9_config, f, indent=2, default=str)
    
    # Save optimal decision policy if threshold was improved
    if delta > 0 and best_name != "Phase8_Frozen_Policy":
        if pd.notna(best_strategy_row.get("threshold")) and pd.notna(best_strategy_row.get("source2_threshold")):
            opt_policy_dict = {
                "threshold": float(best_strategy_row["threshold"]),
                "max_matches": 6,
                "margin_delta": None,
                "conflict_threshold": None,
                "source2_threshold": float(best_strategy_row["source2_threshold"]),
                "source3_threshold": float(best_strategy_row.get("source3_threshold", 0.90)),
                "policy_name": best_name,
            }
            opt_policy_path = project_root / "artifacts" / "thresholds" / "optimal_decision_policy.json"
            opt_policy_p9_path = project_root / "artifacts" / "thresholds" / "optimal_decision_policy_phase9.json"
            with open(opt_policy_p9_path, "w", encoding="utf-8") as f:
                json.dump(opt_policy_dict, f, indent=2)
            with open(opt_policy_path, "w", encoding="utf-8") as f:
                json.dump(opt_policy_dict, f, indent=2)
            print(f"  [SAVED] Updated optimal decision policy to {opt_policy_path}")

    # Save per-strategy summary report
    strategy_summary = df_exp.groupby("strategy").agg(
        n_configs=("name", "count"),
        best_f05=("macro_f_0.5", "max"),
        worst_f05=("macro_f_0.5", "min"),
        mean_f05=("macro_f_0.5", "mean"),
    ).round(5).sort_values("best_f05", ascending=False)
    strategy_summary.to_csv(artifacts_dir / "strategy_summary.csv")
    
    # ========================================================================
    # Record experiment
    # ========================================================================
    total_time = round(time.time() - total_start, 2)
    exp_csv = experiments_dir / "experiment_tracker.csv"
    exp_entry = {
        "experiment_id": "EXP-007",
        "phase": "Phase 9",
        "description": f"Singleton & Multi-Match Post-Processing ({winning_name})",
        "macro_precision": round(float(best_row.get("macro_precision", 0)), 5),
        "macro_recall": round(float(best_row.get("macro_recall", 0)), 5),
        "macro_f_0.5": round(float(best_f05), 5),
        "blocking_recall": 0.48512,
        "candidate_count": val_sample_size,
        "runtime_seconds": total_time,
        "decision": "KEEP" if delta > 0 else "NEUTRAL",
        "notes": f"Best post-proc: {winning_name}. Delta={delta:+.5f} over Phase 8. "
                 f"Swept {len(df_exp)-1} configurations across 5 strategies.",
    }

    if exp_csv.exists():
        df_tracker = pd.read_csv(exp_csv)
        df_tracker = df_tracker[df_tracker["experiment_id"] != "EXP-007"]
        df_tracker = pd.concat([df_tracker, pd.DataFrame([exp_entry])], ignore_index=True)
    else:
        df_tracker = pd.DataFrame([exp_entry])
    df_tracker.to_csv(exp_csv, index=False)
    print(f"\n  Logged EXP-007 to {exp_csv}", flush=True)

    print(f"\n{'='*90}")
    print(f"PHASE 9 COMPLETE | Total runtime: {total_time:.1f}s")
    print(f"{'='*90}")
    
    return df_exp, phase9_config


if __name__ == "__main__":
    run_phase9(val_sample_size=15000)
