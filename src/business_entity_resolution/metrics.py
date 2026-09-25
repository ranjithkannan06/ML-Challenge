"""
Evaluation metrics module for Amazon ML Challenge 2026 Business Entity Resolution.
Implements the official Macro-Averaged F_0.5 score per Source 1 entity,
including exact singleton handling and precision/recall diagnostics.
"""

from typing import Dict, Iterable, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd


def compute_entity_f_beta(
    y_true: Set[str],
    y_pred: Set[str],
    beta: float = 0.5
) -> Tuple[float, float, float]:
    """
    Compute Precision, Recall, and F_beta score for a single Source 1 entity.
    
    Singleton Edge Cases (per competition specification):
    - True = empty, Pred = empty: Correct singleton -> F_beta = 1.0, Precision = 1.0, Recall = 1.0
    - True = empty, Pred = non-empty: False merge on singleton -> F_beta = 0.0, Precision = 0.0, Recall = 1.0 (or 0.0)
    - True = non-empty, Pred = empty: Completely missed match -> F_beta = 0.0, Precision = 0.0, Recall = 0.0
    
    Formula:
    F_beta = (1 + beta^2) * Precision * Recall / (beta^2 * Precision + Recall)
    For beta = 0.5:
    F_0.5 = (1.25 * P * R) / (0.25 * P + R)
    """
    n_true = len(y_true)
    n_pred = len(y_pred)

    # Both empty: correctly identified singleton
    if n_true == 0 and n_pred == 0:
        return 1.0, 1.0, 1.0

    # True is empty but predicted matches (false merge on singleton)
    if n_true == 0 and n_pred > 0:
        return 0.0, 0.0, 0.0

    # True has matches but prediction is empty (missed match)
    if n_true > 0 and n_pred == 0:
        return 0.0, 0.0, 0.0

    # Both non-empty: compute true positives
    true_positives = len(y_true.intersection(y_pred))
    if true_positives == 0:
        return 0.0, 0.0, 0.0

    precision = true_positives / n_pred
    recall = true_positives / n_true

    beta_sq = beta ** 2
    denominator = (beta_sq * precision) + recall
    if denominator == 0:
        f_beta = 0.0
    else:
        f_beta = ((1 + beta_sq) * precision * recall) / denominator

    return precision, recall, f_beta


def compute_macro_f_beta(
    ground_truth: Dict[str, Union[Set[str], List[str], str]],
    predictions: Dict[str, Union[Set[str], List[str], str]],
    beta: float = 0.5
) -> Dict[str, float]:
    """
    Compute Macro-Averaged F_beta, Precision, and Recall across all Source 1 entities.
    
    Parameters:
    -----------
    ground_truth: Dict mapping source1_entity_id to set/list/comma-separated string of matched IDs.
    predictions: Dict mapping source1_entity_id to set/list/comma-separated string of predicted IDs.
    beta: F-beta weight parameter (default 0.5 per challenge criteria).
    
    Returns:
    --------
    Dict containing:
    - macro_f_beta: Average F_beta across all entities
    - macro_precision: Average precision across all entities
    - macro_recall: Average recall across all entities
    - singleton_accuracy: Accuracy on zero-match entities
    - multi_match_f_beta: Macro F_beta specifically on entities with 1+ matches
    - total_evaluated_entities: Total count of evaluated S1 entities
    """
    def to_set(val: Union[Set[str], List[str], str, None]) -> Set[str]:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return set()
        if isinstance(val, set):
            return val
        if isinstance(val, (list, tuple)):
            return set(val)
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return set()
            return {x.strip() for x in s.split(",") if x.strip()}
        return set()

    # All entities in ground truth must be evaluated
    all_s1_ids = list(ground_truth.keys())
    if not all_s1_ids:
        return {
            "macro_f_beta": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "singleton_accuracy": 0.0,
            "multi_match_f_beta": 0.0,
            "total_evaluated_entities": 0
        }

    precisions = []
    recalls = []
    f_scores = []
    singleton_scores = []
    multi_match_f_scores = []

    for s1_id in all_s1_ids:
        y_true = to_set(ground_truth[s1_id])
        y_pred = to_set(predictions.get(s1_id, set()))

        p, r, f = compute_entity_f_beta(y_true, y_pred, beta=beta)
        precisions.append(p)
        recalls.append(r)
        f_scores.append(f)

        if len(y_true) == 0:
            singleton_scores.append(f)
        else:
            multi_match_f_scores.append(f)

    return {
        f"macro_f_{beta}": round(float(np.mean(f_scores)), 5),
        "macro_precision": round(float(np.mean(precisions)), 5),
        "macro_recall": round(float(np.mean(recalls)), 5),
        "singleton_accuracy": round(float(np.mean(singleton_scores)), 5) if singleton_scores else 1.0,
        "multi_match_f_beta": round(float(np.mean(multi_match_f_scores)), 5) if multi_match_f_scores else 0.0,
        "total_evaluated_entities": len(all_s1_ids),
        "singleton_entities_count": len(singleton_scores),
        "multi_match_entities_count": len(multi_match_f_scores),
    }


def evaluate_dataframe_predictions(
    df_gt: pd.DataFrame,
    df_pred: pd.DataFrame,
    beta: float = 0.5
) -> Dict[str, float]:
    """
    Convenience wrapper to evaluate two DataFrames with columns:
    - Ground truth: 'source1_entity_id', 'matched_entity_ids'
    - Predictions: 'source1_entity_id', 'matched_entity_ids'
    """
    gt_map = dict(zip(df_gt["source1_entity_id"], df_gt["matched_entity_ids"]))
    pred_map = dict(zip(df_pred["source1_entity_id"], df_pred["matched_entity_ids"]))
    return compute_macro_f_beta(gt_map, pred_map, beta=beta)
