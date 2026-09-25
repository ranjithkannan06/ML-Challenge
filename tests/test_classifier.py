"""
Unit tests for Matching Classifier module (Phase 7).
Tests model initialization, training, probability calibration, serialization,
and end-to-end MLPairMatcher prediction.
"""

import os
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.business_entity_resolution.classifier import (
    MLPairMatcher,
    PairMatchingModel,
)


class TestClassifier(unittest.TestCase):

    def setUp(self):
        # Create synthetic feature matrix
        np.random.seed(42)
        self.X_train = np.random.randn(100, 31).astype(np.float32)
        # Create separable labels: if feature 0 + feature 1 > 0 then 1 else 0
        self.y_train = ((self.X_train[:, 0] + self.X_train[:, 1]) > 0).astype(np.int32)

    def test_logistic_regression_fit_and_predict(self):
        model = PairMatchingModel(model_type="logistic_regression")
        model.fit(self.X_train, self.y_train)
        probs = model.predict_proba(self.X_train[:10])

        self.assertEqual(len(probs), 10)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_gradient_boosting_fit_and_predict(self):
        model = PairMatchingModel(model_type="hist_gradient_boosting", max_iter=20)
        model.fit(self.X_train, self.y_train)
        probs = model.predict_proba(self.X_train[:10])

        self.assertEqual(len(probs), 10)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_lightgbm_fit_and_predict(self):
        model = PairMatchingModel(model_type="lightgbm", n_estimators=20)
        model.fit(self.X_train, self.y_train)
        probs = model.predict_proba(self.X_train[:10])

        self.assertEqual(len(probs), 10)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_model_serialization(self):
        model = PairMatchingModel(model_type="logistic_regression")
        model.fit(self.X_train, self.y_train)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            model.save(tmp_path)
            loaded_model = PairMatchingModel.load(tmp_path)

            orig_probs = model.predict_proba(self.X_train[:5])
            loaded_probs = loaded_model.predict_proba(self.X_train[:5])
            np.testing.assert_allclose(orig_probs, loaded_probs, rtol=1e-5)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_ml_pair_matcher_end_to_end(self):
        model = PairMatchingModel(model_type="logistic_regression")
        model.fit(self.X_train, self.y_train)

        matcher = MLPairMatcher(classifier=model, threshold=0.50)

        df_s2 = pd.DataFrame([
            {"entity_id": "S2-001", "business_name": "Apex Solutions Inc", "business_address": "100 Main St", "country": "US"},
            {"entity_id": "S2-002", "business_name": "Omega Tech", "business_address": "200 Elm Rd", "country": "US"}
        ])
        matcher.fit_source(df_s2)

        df_s1 = pd.DataFrame([
            {"entity_id": "S1-001", "business_name": "Apex Solutions", "business_address": "100 Main St", "country": "US"},
            {"entity_id": "S1-002", "business_name": "Unmatched Mystery Co", "business_address": "Unknown", "country": "US"}
        ])

        preds, candidates = matcher.predict(df_s1, return_candidates=True)

        self.assertIn("S1-001", preds)
        self.assertIn("S1-002", preds)
        self.assertEqual(preds["S1-002"], [])  # Singleton should have empty predictions
        self.assertIn("S1-001", candidates)


if __name__ == "__main__":
    unittest.main()
