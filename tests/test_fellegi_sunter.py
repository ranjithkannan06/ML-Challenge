"""
Unit tests for Fellegi-Sunter Probabilistic Record Linkage Module.
"""

import unittest
import numpy as np
from src.business_entity_resolution.fellegi_sunter import FellegiSunterModel
from src.business_entity_resolution.features import EXPANDED_FEATURE_NAMES


class TestFellegiSunter(unittest.TestCase):
    def setUp(self):
        self.feature_names = EXPANDED_FEATURE_NAMES
        self.n_feat = len(self.feature_names)
        self.feat_idx = {name: i for i, name in enumerate(self.feature_names)}

    def test_gamma_discretization(self):
        # Create dummy feature vector
        X = np.zeros((3, self.n_feat), dtype=np.float32)
        # Row 0: high similarity
        X[0, self.feat_idx["name_jw_sim"]] = 0.98
        X[0, self.feat_idx["name_exact_match"]] = 1.0
        X[0, self.feat_idx["addr_jw_sim"]] = 0.95
        X[0, self.feat_idx["addr_num_match"]] = 1.0
        X[0, self.feat_idx["country_match"]] = 1.0

        # Row 1: moderate similarity
        X[1, self.feat_idx["name_jw_sim"]] = 0.85
        X[1, self.feat_idx["addr_jw_sim"]] = 0.70
        X[1, self.feat_idx["country_match"]] = 1.0

        # Row 2: severe conflict
        X[2, self.feat_idx["name_jw_sim"]] = 0.40
        X[2, self.feat_idx["addr_jw_sim"]] = 0.10
        X[2, self.feat_idx["addr_num_conflict"]] = 1.0
        X[2, self.feat_idx["addr_postal_conflict"]] = 1.0
        X[2, self.feat_idx["country_match"]] = 0.0

        gammas = FellegiSunterModel._discretize_features(X, self.feature_names)
        self.assertEqual(gammas["name"][0][0], 3)  # Row 0 exact
        self.assertEqual(gammas["name"][0][1], 2)  # Row 1 high
        self.assertEqual(gammas["name"][0][2], 0)  # Row 2 low
        self.assertEqual(gammas["numeric"][0][0], 2) # match
        self.assertEqual(gammas["numeric"][0][2], 0) # conflict
        self.assertEqual(gammas["region"][0][2], 0)  # postal conflict

    def test_fit_and_predict(self):
        # Generate synthetic dataset: 100 positive pairs, 300 negative pairs
        np.random.seed(42)
        n_pos, n_neg = 100, 300
        X_pos = np.zeros((n_pos, self.n_feat), dtype=np.float32)
        X_neg = np.zeros((n_neg, self.n_feat), dtype=np.float32)

        # Positives have high similarity
        X_pos[:, self.feat_idx["name_jw_sim"]] = np.random.uniform(0.85, 1.0, n_pos)
        X_pos[:, self.feat_idx["addr_jw_sim"]] = np.random.uniform(0.70, 1.0, n_pos)
        X_pos[:, self.feat_idx["addr_num_match"]] = 1.0
        X_pos[:, self.feat_idx["country_match"]] = 1.0

        # Negatives have low similarity / conflicts
        X_neg[:, self.feat_idx["name_jw_sim"]] = np.random.uniform(0.10, 0.70, n_neg)
        X_neg[:, self.feat_idx["addr_jw_sim"]] = np.random.uniform(0.05, 0.40, n_neg)
        X_neg[:, self.feat_idx["addr_num_conflict"]] = 1.0
        X_neg[:, self.feat_idx["country_match"]] = 1.0

        X = np.vstack([X_pos, X_neg])
        y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)

        model = FellegiSunterModel()
        model.fit(X, y, self.feature_names)

        weights = model.compute_match_weights(X, self.feature_names)
        probs = model.predict_proba(X, self.feature_names)

        # Positive weights should be significantly greater than negative weights
        self.assertGreater(np.mean(weights[:n_pos]), np.mean(weights[n_pos:]))
        # Positive probabilities should be high (> 0.5), negative probabilities low (< 0.5)
        self.assertGreater(np.mean(probs[:n_pos]), 0.8)
        self.assertLess(np.mean(probs[n_pos:]), 0.2)


if __name__ == "__main__":
    unittest.main()
