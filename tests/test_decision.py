"""
Unit tests for Phase 8: Decision Policy & Threshold Optimization.
Tests DecisionPolicy filtering, relative margins, numeric conflict elevation,
source-specific thresholds, serialization, and ThresholdOptimizer metrics.
"""

import json
import os
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.business_entity_resolution.decision import (
    DecisionPolicy,
    ThresholdOptimizer,
)
from src.business_entity_resolution.classifier import (
    MLPairMatcher,
    PairMatchingModel,
)


class TestDecisionPolicy(unittest.TestCase):

    def test_default_policy(self):
        policy = DecisionPolicy(threshold=0.50, max_matches=3)
        cands = [
            ("S2-001", 0.85, {}),
            ("S3-002", 0.40, {}),
            ("S2-003", 0.65, {}),
        ]
        selected = policy.decide(cands)
        # S2-001 and S2-003 pass >= 0.50, ordered descending
        self.assertEqual(selected, ["S2-001", "S2-003"])

    def test_empty_candidates_returns_empty(self):
        policy = DecisionPolicy(threshold=0.50)
        self.assertEqual(policy.decide([]), [])

    def test_all_below_threshold_returns_singleton(self):
        policy = DecisionPolicy(threshold=0.70)
        cands = [
            ("S2-001", 0.65, {}),
            ("S3-002", 0.55, {}),
        ]
        self.assertEqual(policy.decide(cands), [])

    def test_margin_delta_filtering(self):
        # Top candidate has prob 0.85; margin_delta = 0.15 allows down to 0.70
        policy = DecisionPolicy(threshold=0.50, margin_delta=0.15)
        cands = [
            ("S2-001", 0.85, {}),
            ("S2-002", 0.75, {}),  # 0.85 - 0.75 = 0.10 <= 0.15 -> KEEP
            ("S3-003", 0.60, {}),  # 0.85 - 0.60 = 0.25 > 0.15 -> REJECT
        ]
        selected = policy.decide(cands)
        self.assertEqual(selected, ["S2-001", "S2-002"])

    def test_conflict_threshold_elevation(self):
        # Base threshold 0.55; conflict_threshold 0.80
        policy = DecisionPolicy(threshold=0.55, conflict_threshold=0.80)
        cands = [
            ("S2-001", 0.70, {"addr_num_conflict": 1.0}),  # Rejected: 0.70 < 0.80
            ("S2-002", 0.85, {"addr_num_conflict": 1.0}),  # Kept: 0.85 >= 0.80
            ("S3-003", 0.60, {"addr_num_conflict": 0.0}),  # Kept: 0.60 >= 0.55
        ]
        selected = policy.decide(cands)
        self.assertEqual(selected, ["S2-002", "S3-003"])

    def test_source_specific_thresholds(self):
        policy = DecisionPolicy(
            threshold=0.50,
            source2_threshold=0.60,
            source3_threshold=0.45
        )
        cands = [
            ("S2-001", 0.55, {"is_source2": 1.0, "is_source3": 0.0}),  # 0.55 < 0.60 -> Reject
            ("S3-002", 0.48, {"is_source2": 0.0, "is_source3": 1.0}),  # 0.48 >= 0.45 -> Keep
        ]
        selected = policy.decide(cands)
        self.assertEqual(selected, ["S3-002"])

    def test_policy_serialization(self):
        policy = DecisionPolicy(
            threshold=0.62,
            max_matches=5,
            margin_delta=0.20,
            conflict_threshold=0.85,
            policy_name="test_calibrated_policy"
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            policy.save(tmp_path)
            loaded = DecisionPolicy.load(tmp_path)
            self.assertEqual(loaded.threshold, 0.62)
            self.assertEqual(loaded.max_matches, 5)
            self.assertEqual(loaded.margin_delta, 0.20)
            self.assertEqual(loaded.conflict_threshold, 0.85)
            self.assertEqual(loaded.policy_name, "test_calibrated_policy")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestThresholdOptimizer(unittest.TestCase):

    def setUp(self):
        # Synthetic candidate pools for 3 entities:
        # S1-1: multi-match, true = {S2-A, S3-B}
        # S1-2: singleton, true = {}
        # S1-3: 1-to-1 match, true = {S2-C}
        self.candidate_pools = {
            "S1-1": [
                ("S2-A", 0.90, {"addr_num_conflict": 0.0, "is_source2": 1.0}),
                ("S3-B", 0.75, {"addr_num_conflict": 0.0, "is_source3": 1.0}),
                ("S2-X", 0.55, {"addr_num_conflict": 1.0, "is_source2": 1.0}),  # false candidate
            ],
            "S1-2": [
                ("S2-Y", 0.52, {"addr_num_conflict": 1.0, "is_source2": 1.0}),  # weak candidate on singleton
            ],
            "S1-3": [
                ("S2-C", 0.82, {"addr_num_conflict": 0.0, "is_source2": 1.0}),
            ]
        }
        self.ground_truth = {
            "S1-1": {"S2-A", "S3-B"},
            "S1-2": set(),
            "S1-3": {"S2-C"}
        }

    def test_sweep_thresholds(self):
        optimizer = ThresholdOptimizer(beta=0.5)
        grid = [0.40, 0.50, 0.60, 0.70, 0.80]
        df_sweep = optimizer.sweep_thresholds(
            candidate_pools=self.candidate_pools,
            ground_truth=self.ground_truth,
            threshold_grid=grid
        )
        self.assertEqual(len(df_sweep), len(grid))
        self.assertIn("macro_f_0.5", df_sweep.columns)
        self.assertIn("singleton_accuracy", df_sweep.columns)

        # At threshold 0.60:
        # S1-1 predicts {S2-A, S3-B} (P=1.0, R=1.0, F=1.0)
        # S1-2 has max prob 0.52 < 0.60 -> empty prediction -> Singleton Acc = 1.0!
        # S1-3 predicts {S2-C} (P=1.0, R=1.0, F=1.0)
        # Macro F0.5 should be 1.0 at threshold 0.60
        r_60 = df_sweep[df_sweep["threshold"] == 0.60].iloc[0]
        self.assertAlmostEqual(r_60["macro_f_0.5"], 1.0, places=4)
        self.assertAlmostEqual(r_60["singleton_accuracy"], 1.0, places=4)

        # At threshold 0.50:
        # S1-2 falsely predicts S2-Y (prob 0.52 >= 0.50) -> Singleton Acc = 0.0
        r_50 = df_sweep[df_sweep["threshold"] == 0.50].iloc[0]
        self.assertAlmostEqual(r_50["singleton_accuracy"], 0.0, places=4)
        self.assertLess(r_50["macro_f_0.5"], r_60["macro_f_0.5"])

    def test_evaluate_conditional_policies(self):
        optimizer = ThresholdOptimizer(beta=0.5)
        df_comp = optimizer.evaluate_conditional_policies(
            candidate_pools=self.candidate_pools,
            ground_truth=self.ground_truth,
            base_threshold=0.50,
            margin_deltas=[0.15, 0.25],
            conflict_thresholds=[0.75, 0.85]
        )
        self.assertGreater(len(df_comp), 1)
        self.assertIn("policy_name", df_comp.columns)
        self.assertIn("macro_f_0.5", df_comp.columns)

    def test_ml_pair_matcher_with_decision_policy(self):
        # Create dummy model
        class DummyModel:
            def predict_proba(self, X):
                return np.array([0.72] * len(X), dtype=np.float32)

        policy = DecisionPolicy(threshold=0.80)  # Threshold above 0.72
        matcher = MLPairMatcher(classifier=DummyModel(), decision_policy=policy)

        df_s2 = pd.DataFrame([
            {"entity_id": "S2-001", "business_name": "Acme Corp", "business_address": "1 Main St", "country": "US"}
        ])
        matcher.fit_source(df_s2)

        df_s1 = pd.DataFrame([
            {"entity_id": "S1-001", "business_name": "Acme Corp", "business_address": "1 Main St", "country": "US"}
        ])
        preds, _ = matcher.predict(df_s1)
        # Should be empty because prob 0.72 < threshold 0.80
        self.assertEqual(preds["S1-001"], [])


if __name__ == "__main__":
    unittest.main()
