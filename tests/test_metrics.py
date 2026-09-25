"""
Unit tests for evaluation metrics module.
Verifies exact official competition F_0.5 calculations, edge cases, and singleton scoring.
"""

import unittest
import numpy as np
import pandas as pd

from src.business_entity_resolution.metrics import (
    compute_entity_f_beta,
    compute_macro_f_beta,
    evaluate_dataframe_predictions,
)


class TestMetrics(unittest.TestCase):

    def test_official_readme_example(self):
        """
        Verify the exact example from the challenge README:
        Pred: S1-00001 matches [S2-00047, S2-00193, S3-00812]
        Truth: S1-00001 matches [S2-00047, S3-00812]
        P = 2/3 = 0.667, R = 2/2 = 1.0 -> F_0.5 = 0.714
        """
        y_true = {"S2-00047", "S3-00812"}
        y_pred = {"S2-00047", "S2-00193", "S3-00812"}

        p, r, f = compute_entity_f_beta(y_true, y_pred, beta=0.5)
        self.assertAlmostEqual(p, 2.0 / 3.0, places=3)
        self.assertAlmostEqual(r, 1.0, places=3)
        self.assertAlmostEqual(f, 0.714, places=3)

    def test_singleton_correct(self):
        """Correctly predicted empty match on singleton entity must score 1.0."""
        y_true = set()
        y_pred = set()
        p, r, f = compute_entity_f_beta(y_true, y_pred, beta=0.5)
        self.assertEqual(f, 1.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(r, 1.0)

    def test_singleton_false_merge(self):
        """Predicting a match for an entity with zero true matches must score 0.0."""
        y_true = set()
        y_pred = {"S2-001"}
        p, r, f = compute_entity_f_beta(y_true, y_pred, beta=0.5)
        self.assertEqual(f, 0.0)

    def test_missed_match(self):
        """Predicting empty for an entity that has true matches must score 0.0."""
        y_true = {"S2-001"}
        y_pred = set()
        p, r, f = compute_entity_f_beta(y_true, y_pred, beta=0.5)
        self.assertEqual(f, 0.0)

    def test_macro_f_beta(self):
        """Verify macro averaging across singletons and multi-match entities."""
        gt = {
            "S1-1": {"S2-10", "S3-20"},
            "S1-2": set(),  # singleton
            "S1-3": {"S2-30"},
        }
        preds = {
            "S1-1": {"S2-10", "S3-20"},  # perfect: 1.0
            "S1-2": set(),               # correct singleton: 1.0
            "S1-3": {"S2-99"},           # complete mismatch: 0.0
        }
        res = compute_macro_f_beta(gt, preds, beta=0.5)
        # Average F_0.5 = (1.0 + 1.0 + 0.0) / 3 = 0.66667
        self.assertAlmostEqual(res["macro_f_0.5"], 0.66667, places=4)
        self.assertEqual(res["singleton_accuracy"], 1.0)
        self.assertEqual(res["total_evaluated_entities"], 3)

    def test_dataframe_evaluation(self):
        df_gt = pd.DataFrame([
            {"source1_entity_id": "S1-1", "matched_entity_ids": "S2-1,S3-1"},
            {"source1_entity_id": "S1-2", "matched_entity_ids": ""},
        ])
        df_pred = pd.DataFrame([
            {"source1_entity_id": "S1-1", "matched_entity_ids": "S2-1"},
            {"source1_entity_id": "S1-2", "matched_entity_ids": ""},
        ])
        res = evaluate_dataframe_predictions(df_gt, df_pred, beta=0.5)
        self.assertIn("macro_f_0.5", res)
        self.assertEqual(res["total_evaluated_entities"], 2)


if __name__ == "__main__":
    unittest.main()
