"""
Phase A Verification on Validation Set:
Tests:
1. Baseline Policy (Reproduces 0.73053)
2. Per-Country Threshold Recalibration (US vs India)
3. Global 1-to-1 Target De-duplication (Bipartite Maximum Confidence Assignment)
4. S2 <-> S3 Cross-Agreement Filter
5. Combined Phase A Pipeline
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple
import joblib
import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.business_entity_resolution.classifier import PairMatchingModel
from src.business_entity_resolution.metrics import compute_macro_f_beta

def evaluate_predictions(preds: Dict[str, List[str]], gt_map: Dict[str, List[str]], val_ids: List[str], label: str):
    res = compute_macro_f_beta(predictions=preds, ground_truth=gt_map, beta=0.5)
    f05 = res.get("macro_f_0.5", res.get("macro_f_beta", 0.0))
    prec = res["macro_precision"]
    rec = res["macro_recall"]
    
    # Calculate singleton accuracy
    sing_correct = 0
    sing_total = 0
    for eid in val_ids:
        gt_matches = gt_map.get(eid, [])
        pred_matches = preds.get(eid, [])
        if len(gt_matches) == 0:
            sing_total += 1
            if len(pred_matches) == 0:
                sing_correct += 1
                
    sing_acc = sing_correct / sing_total if sing_total > 0 else 0.0
    print(f"[{label:35s}] Macro F0.5: {f05:.5f} | Prec: {prec:.5f} | Rec: {rec:.5f} | SingAcc: {sing_acc*100:.2f}%")
    return f05, prec, rec, sing_acc

def main():
    print("=" * 80)
    print("TESTING PHASE A STRATEGIES ON 15,000-ENTITY VALIDATION SET")
    print("=" * 80)

    bundle_path = project_root / "artifacts" / "candidates" / "val_candidates_u5_bundle_15000.joblib"
    model_c_path = project_root / "models" / "matching_classifier_model_c.joblib"
    
    t0 = time.time()
    bundle = joblib.load(bundle_path)
    val_ids = bundle["val_s1_ids"]
    val_gt_map = bundle["val_gt_map"]
    val_s1_records = bundle["val_s1_records"]
    val_cand_records = bundle["val_cand_records"]
    val_features_37 = bundle["val_features_37"]
    
    # Entity country mapping
    country_by_id = {eid: rec.get("country", "").strip() for eid, rec in val_s1_records.items()}

    # Load Model C
    model_c = PairMatchingModel.load(str(model_c_path))
    
    # Score all pairs
    scored_candidates = defaultdict(list)
    for eid in val_ids:
        cands = val_cand_records.get(eid, [])
        if not cands or eid not in val_features_37:
            continue
        X = val_features_37[eid]
        probs = model_c.predict_proba(X)
        for cand, p in zip(cands, probs):
            cid = cand["entity_id"]
            is_s2 = "source2" in cid.lower() or "s2" in cid.lower() or "_2_" in cid
            scored_candidates[eid].append((cid, float(p), is_s2))

    print(f"Scored validation pools in {time.time()-t0:.2f}s.\n")

    # ---------------------------------------------------------
    # Baseline: Phase 10B Winner (T_S2=0.80, T_S3=0.75, Margin=0.15, Max=6)
    # ---------------------------------------------------------
    preds_baseline = {}
    for eid in val_ids:
        items = [(cid, p) for cid, p, is_s2 in scored_candidates.get(eid, []) if (p >= 0.80 if is_s2 else p >= 0.75)]
        items.sort(key=lambda x: x[1], reverse=True)
        if not items:
            preds_baseline[eid] = []
        else:
            top_p = items[0][1]
            sel = [items[0][0]]
            for cid, p in items[1:6]:
                if (top_p - p) <= 0.15 or p >= 0.98:
                    sel.append(cid)
            preds_baseline[eid] = sel
            
    f_base, _, _, _ = evaluate_predictions(preds_baseline, val_gt_map, val_ids, "1. Baseline (Phase 10B Winner)")

    # ---------------------------------------------------------
    # Experiment 2: Global 1-to-1 Target De-duplication on Baseline
    # ---------------------------------------------------------
    # For every candidate claimed by multiple S1 entities, keep ONLY for the S1 with highest score
    target_claims = defaultdict(list)
    for eid, items in preds_baseline.items():
        # Look up score
        cand_dict = {cid: p for cid, p, _ in scored_candidates.get(eid, [])}
        for cid in items:
            p = cand_dict.get(cid, 0.5)
            target_claims[cid].append((eid, p))
            
    preds_dedup = {eid: list(items) for eid, items in preds_baseline.items()}
    dropped_dups = 0
    for cid, claims in target_claims.items():
        if len(claims) > 1:
            # Sort claims by probability descending
            claims.sort(key=lambda x: x[1], reverse=True)
            winner_eid = claims[0][0]
            # Remove from all loser eids
            for loser_eid, _ in claims[1:]:
                if cid in preds_dedup[loser_eid]:
                    preds_dedup[loser_eid].remove(cid)
                    dropped_dups += 1
                    
    print(f"  [De-dup] Resolved {len([c for c in target_claims.values() if len(c) > 1]):,} conflicting target IDs (dropped {dropped_dups:,} duplicate links)")
    f_dedup, _, _, _ = evaluate_predictions(preds_dedup, val_gt_map, val_ids, "2. Baseline + Global Target De-dup")

    # ---------------------------------------------------------
    # Experiment 3: Country-Specific Threshold Recalibration
    # US is formal & high precision -> T_S2=0.80, T_S3=0.76
    # India is informal & transliterated -> T_S2=0.68, T_S3=0.64 to recover false singletons
    # ---------------------------------------------------------
    for t_ind_s2, t_ind_s3 in [(0.72, 0.68), (0.70, 0.66), (0.68, 0.64), (0.65, 0.62)]:
        preds_country = {}
        for eid in val_ids:
            country = country_by_id.get(eid, "US")
            if country == "India":
                t2, t3, margin, max_m = t_ind_s2, t_ind_s3, 0.18, 7
            else:
                t2, t3, margin, max_m = 0.80, 0.76, 0.15, 6
                
            items = [(cid, p) for cid, p, is_s2 in scored_candidates.get(eid, []) if (p >= t2 if is_s2 else p >= t3)]
            items.sort(key=lambda x: x[1], reverse=True)
            if not items:
                preds_country[eid] = []
            else:
                top_p = items[0][1]
                sel = [items[0][0]]
                for cid, p in items[1:max_m]:
                    if (top_p - p) <= margin or p >= 0.98:
                        sel.append(cid)
                preds_country[eid] = sel
                
        label = f"3. Country Tuned (India: {t_ind_s2}/{t_ind_s3})"
        evaluate_predictions(preds_country, val_gt_map, val_ids, label)

    # ---------------------------------------------------------
    # Experiment 4: Combined Country-Tuned + Global Target De-duplication
    # ---------------------------------------------------------
    for t_ind_s2, t_ind_s3 in [(0.70, 0.66), (0.68, 0.64)]:
        preds_combined = {}
        for eid in val_ids:
            country = country_by_id.get(eid, "US")
            if country == "India":
                t2, t3, margin, max_m = t_ind_s2, t_ind_s3, 0.18, 7
            else:
                t2, t3, margin, max_m = 0.80, 0.76, 0.15, 6
                
            items = [(cid, p) for cid, p, is_s2 in scored_candidates.get(eid, []) if (p >= t2 if is_s2 else p >= t3)]
            items.sort(key=lambda x: x[1], reverse=True)
            if not items:
                preds_combined[eid] = []
            else:
                top_p = items[0][1]
                sel = [items[0][0]]
                for cid, p in items[1:max_m]:
                    if (top_p - p) <= margin or p >= 0.98:
                        sel.append(cid)
                preds_combined[eid] = sel

        # Apply Global De-duplication
        target_claims = defaultdict(list)
        for eid, items in preds_combined.items():
            cand_dict = {cid: p for cid, p, _ in scored_candidates.get(eid, [])}
            for cid in items:
                p = cand_dict.get(cid, 0.5)
                target_claims[cid].append((eid, p))
                
        for cid, claims in target_claims.items():
            if len(claims) > 1:
                claims.sort(key=lambda x: x[1], reverse=True)
                for loser_eid, _ in claims[1:]:
                    if cid in preds_combined[loser_eid]:
                        preds_combined[loser_eid].remove(cid)
                        
        label = f"4. Country ({t_ind_s2}/{t_ind_s3}) + De-dup"
        evaluate_predictions(preds_combined, val_gt_map, val_ids, label)

if __name__ == "__main__":
    main()
