"""
Phase 8: Threshold Optimization & Decision Policy Module.
Implements precision-calibrated decision policies, grid sweeps, margin filtering,
numeric conflict handling, and frozen policy serialization for the Amazon ML Challenge.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd

from .metrics import compute_entity_f_beta, compute_macro_f_beta


@dataclass
class DecisionPolicy:
    """
    Precision-calibrated decision policy for candidate pair acceptance.
    Encapsulates global thresholding, relative probability margin filtering,
    numeric conflict veto/elevation, and source-specific thresholds to maximize Macro F0.5.
    """
    threshold: float = 0.50
    max_matches: int = 6
    margin_delta: Optional[float] = None
    conflict_threshold: Optional[float] = None
    source2_threshold: Optional[float] = None
    source3_threshold: Optional[float] = None
    policy_name: str = "global_threshold"

    def decide(
        self,
        candidates: List[Tuple[str, float, Optional[Dict[str, Any]]]]
    ) -> List[str]:
        """
        Given candidate tuples (cand_id, probability, metadata_dict),
        apply the calibrated decision policy and return accepted candidate IDs.
        """
        if not candidates:
            return []

        surviving = []
        for item in candidates:
            cand_id = item[0]
            prob = float(item[1])
            meta = item[2] if len(item) > 2 and item[2] is not None else {}

            # 1. Determine base threshold (source-specific or global)
            t = self.threshold
            if meta.get("is_source2", 0.0) == 1.0 and self.source2_threshold is not None:
                t = self.source2_threshold
            elif meta.get("is_source3", 0.0) == 1.0 and self.source3_threshold is not None:
                t = self.source3_threshold

            # 2. Elevate threshold if numeric conflict is detected
            if meta.get("addr_num_conflict", 0.0) == 1.0 and self.conflict_threshold is not None:
                t = max(t, self.conflict_threshold)

            # 3. Filter by threshold
            if prob >= t:
                surviving.append((cand_id, prob))

        if not surviving:
            return []

        # 4. Rank descending by probability
        surviving.sort(key=lambda x: x[1], reverse=True)

        # 5. Relative margin filtering: require p >= p_top - margin_delta
        if self.margin_delta is not None and len(surviving) > 1:
            p_top = surviving[0][1]
            surviving = [x for x in surviving if (p_top - x[1]) <= self.margin_delta]

        # 6. Cap at maximum matches
        selected_ids = [x[0] for x in surviving[:self.max_matches]]
        return selected_ids

    def to_dict(self) -> Dict[str, Any]:
        """Convert policy to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecisionPolicy":
        """Instantiate policy from dictionary."""
        return cls(**data)

    def save(self, filepath: Union[str, Path]) -> None:
        """Serialize policy to JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "DecisionPolicy":
        """Deserialize policy from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


class ThresholdOptimizer:
    """
    Optimizer for evaluating candidate prediction pools across threshold ranges
    and selecting the optimal precision-calibrated decision policy.
    """

    def __init__(self, beta: float = 0.5):
        self.beta = beta

    def sweep_thresholds(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Optional[Dict[str, Any]]]]],
        ground_truth: Dict[str, Union[Set[str], List[str], str]],
        threshold_grid: Optional[List[float]] = None
    ) -> pd.DataFrame:
        """
        Evaluate candidate pools across a grid of global thresholds.
        Returns a DataFrame summarizing Precision, Recall, Macro F0.5, Singleton Acc, etc.
        """
        if threshold_grid is None:
            threshold_grid = [
                0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55,
                0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80,
                0.82, 0.85, 0.88, 0.90, 0.92, 0.95
            ]

        def to_set(val) -> Set[str]:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return set()
            if isinstance(val, set):
                return val
            if isinstance(val, (list, tuple)):
                return set(val)
            if isinstance(val, str):
                s = val.strip()
                return {x.strip() for x in s.split(",") if x.strip()} if s else set()
            return set()

        all_s1_ids = list(ground_truth.keys())
        gt_sets = {s1_id: to_set(ground_truth[s1_id]) for s1_id in all_s1_ids}

        records = []

        for t in threshold_grid:
            policy = DecisionPolicy(threshold=t, max_matches=6)
            precisions = []
            recalls = []
            f_scores = []
            singleton_scores = []
            multi_match_scores = []
            total_pred_pairs = 0
            total_tp_pairs = 0
            total_fp_pairs = 0

            for s1_id in all_s1_ids:
                pool = candidate_pools.get(s1_id, [])
                preds = policy.decide(pool)
                pred_set = set(preds)
                y_true = gt_sets[s1_id]

                p, r, f = compute_entity_f_beta(y_true, pred_set, beta=self.beta)
                precisions.append(p)
                recalls.append(r)
                f_scores.append(f)

                if len(y_true) == 0:
                    singleton_scores.append(f)
                else:
                    multi_match_scores.append(f)

                tp = len(y_true.intersection(pred_set))
                fp = len(pred_set - y_true)
                total_tp_pairs += tp
                total_fp_pairs += fp
                total_pred_pairs += len(pred_set)

            records.append({
                "threshold": round(float(t), 3),
                "macro_f_0.5": round(float(np.mean(f_scores)), 5),
                "macro_precision": round(float(np.mean(precisions)), 5),
                "macro_recall": round(float(np.mean(recalls)), 5),
                "singleton_accuracy": round(float(np.mean(singleton_scores)), 5) if singleton_scores else 1.0,
                "multi_match_f_0.5": round(float(np.mean(multi_match_scores)), 5) if multi_match_scores else 0.0,
                "total_pred_pairs": total_pred_pairs,
                "total_tp_pairs": total_tp_pairs,
                "total_fp_pairs": total_fp_pairs,
                "pair_precision": round(total_tp_pairs / total_pred_pairs, 4) if total_pred_pairs > 0 else 0.0,
            })

        df_sweep = pd.DataFrame(records)
        return df_sweep

    def evaluate_conditional_policies(
        self,
        candidate_pools: Dict[str, List[Tuple[str, float, Optional[Dict[str, Any]]]]],
        ground_truth: Dict[str, Union[Set[str], List[str], str]],
        base_threshold: float,
        margin_deltas: Optional[List[float]] = None,
        conflict_thresholds: Optional[List[float]] = None,
        source_pairs: Optional[List[Tuple[float, float]]] = None
    ) -> pd.DataFrame:
        """
        Evaluate conditional policy variants against the baseline global threshold.
        """
        if margin_deltas is None:
            margin_deltas = [0.10, 0.15, 0.20, 0.25, 0.30]
        if conflict_thresholds is None:
            conflict_thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        if source_pairs is None:
            source_pairs = [
                (base_threshold - 0.05, base_threshold + 0.05),
                (base_threshold + 0.05, base_threshold - 0.05),
                (base_threshold - 0.02, base_threshold + 0.02),
            ]

        def to_set(val) -> Set[str]:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return set()
            if isinstance(val, set):
                return val
            if isinstance(val, (list, tuple)):
                return set(val)
            if isinstance(val, str):
                s = val.strip()
                return {x.strip() for x in s.split(",") if x.strip()} if s else set()
            return set()

        all_s1_ids = list(ground_truth.keys())
        gt_sets = {s1_id: to_set(ground_truth[s1_id]) for s1_id in all_s1_ids}

        policies_to_test: List[DecisionPolicy] = []

        # 1. Base Global Policy
        policies_to_test.append(
            DecisionPolicy(threshold=base_threshold, policy_name=f"Global_T_{base_threshold:.2f}")
        )

        # 2. Margin Delta Policies
        for m in margin_deltas:
            policies_to_test.append(
                DecisionPolicy(
                    threshold=base_threshold,
                    margin_delta=m,
                    policy_name=f"Margin_delta_{m:.2f}"
                )
            )

        # 3. Numeric Conflict Elevation Policies
        for ct in conflict_thresholds:
            if ct > base_threshold:
                policies_to_test.append(
                    DecisionPolicy(
                        threshold=base_threshold,
                        conflict_threshold=ct,
                        policy_name=f"Conflict_elevated_{ct:.2f}"
                    )
                )

        # 4. Source-Specific Policies
        for s2_t, s3_t in source_pairs:
            policies_to_test.append(
                DecisionPolicy(
                    threshold=base_threshold,
                    source2_threshold=s2_t,
                    source3_threshold=s3_t,
                    policy_name=f"Source_S2_{s2_t:.2f}_S3_{s3_t:.2f}"
                )
            )

        # 5. Composite Best Hybrid
        policies_to_test.append(
            DecisionPolicy(
                threshold=base_threshold,
                margin_delta=0.20,
                conflict_threshold=0.85,
                policy_name=f"Hybrid_Margin_0.20_Conflict_0.85"
            )
        )

        comparison_records = []

        for pol in policies_to_test:
            precisions = []
            recalls = []
            f_scores = []
            singleton_scores = []
            multi_match_scores = []

            for s1_id in all_s1_ids:
                pool = candidate_pools.get(s1_id, [])
                preds = pol.decide(pool)
                pred_set = set(preds)
                y_true = gt_sets[s1_id]

                p, r, f = compute_entity_f_beta(y_true, pred_set, beta=self.beta)
                precisions.append(p)
                recalls.append(r)
                f_scores.append(f)

                if len(y_true) == 0:
                    singleton_scores.append(f)
                else:
                    multi_match_scores.append(f)

            comparison_records.append({
                "policy_name": pol.policy_name,
                "base_threshold": pol.threshold,
                "margin_delta": pol.margin_delta if pol.margin_delta is not None else "None",
                "conflict_threshold": pol.conflict_threshold if pol.conflict_threshold is not None else "None",
                "source2_threshold": pol.source2_threshold if pol.source2_threshold is not None else "None",
                "source3_threshold": pol.source3_threshold if pol.source3_threshold is not None else "None",
                "macro_f_0.5": round(float(np.mean(f_scores)), 5),
                "macro_precision": round(float(np.mean(precisions)), 5),
                "macro_recall": round(float(np.mean(recalls)), 5),
                "singleton_accuracy": round(float(np.mean(singleton_scores)), 5) if singleton_scores else 1.0,
                "multi_match_f_0.5": round(float(np.mean(multi_match_scores)), 5) if multi_match_scores else 0.0,
            })

        df_comp = pd.DataFrame(comparison_records)
        return df_comp
