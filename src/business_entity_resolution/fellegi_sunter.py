"""
Phase 10B Step 10: Fellegi-Sunter Probabilistic Record Linkage Module.
Implements classical Fellegi-Sunter (1969) / Splink log-likelihood ratio match weights
directly in pure NumPy/Scipy without requiring external heavy dependencies.

Computes discrete comparison gamma levels for:
1. Business name similarity (exact, high JW, moderate JW, low JW)
2. Address similarity (exact, high JW, moderate JW, low JW)
3. Numeric address overlap (match, neutral/absent, conflict)
4. Postal / region conflict (agreement, neutral, conflict)
5. Country match (match, mismatch)

Estimates m-probabilities P(gamma | Match) and u-probabilities P(gamma | Non-Match)
from training pairs with Laplace smoothing, yielding exact log-likelihood ratio weights:
    w_k(gamma) = log2( m_k(gamma) / u_k(gamma) )
Total weight:
    W = sum_k w_k(gamma)
Posterior probability via Bayes' rule:
    P(Match | gamma) = 1 / (1 + (1 - prior)/prior * 2^(-W))
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class FellegiSunterModel:
    """
    Probabilistic Record Linkage Classifier using Fellegi-Sunter log-likelihood weights.
    """

    def __init__(self, prior: float = 0.05, smoothing: float = 1.0):
        self.prior = prior
        self.smoothing = smoothing
        self.log_weights: Dict[str, np.ndarray] = {}
        self.m_probs: Dict[str, np.ndarray] = {}
        self.u_probs: Dict[str, np.ndarray] = {}
        self.is_fitted = False

    @staticmethod
    def _discretize_features(X: np.ndarray, feature_names: List[str]) -> Dict[str, np.ndarray]:
        """
        Discretize continuous pair features into discrete gamma levels.
        """
        feat_idx = {name: i for i, name in enumerate(feature_names)}
        gammas = {}

        # 1. Name Similarity: 4 levels (0: low <0.6, 1: mod [0.6, 0.8), 2: high [0.8, 0.95), 3: exact >=0.95)
        name_jw = X[:, feat_idx["name_jw_sim"]] if "name_jw_sim" in feat_idx else np.zeros(len(X))
        name_exact = X[:, feat_idx["name_exact_match"]] if "name_exact_match" in feat_idx else np.zeros(len(X))
        
        name_gamma = np.zeros(len(X), dtype=np.int32)
        name_gamma[name_jw >= 0.60] = 1
        name_gamma[name_jw >= 0.82] = 2
        name_gamma[(name_jw >= 0.95) | (name_exact == 1.0)] = 3
        gammas["name"] = (name_gamma, 4)

        # 2. Address Similarity: 4 levels
        addr_jw = X[:, feat_idx["addr_jw_sim"]] if "addr_jw_sim" in feat_idx else X[:, feat_idx["addr_token_jaccard"]]
        addr_exact = X[:, feat_idx["addr_exact_match"]] if "addr_exact_match" in feat_idx else np.zeros(len(X))
        
        addr_gamma = np.zeros(len(X), dtype=np.int32)
        addr_gamma[addr_jw >= 0.30] = 1
        addr_gamma[addr_jw >= 0.65] = 2
        addr_gamma[(addr_jw >= 0.90) | (addr_exact == 1.0)] = 3
        gammas["address"] = (addr_gamma, 4)

        # 3. Numeric Component: 3 levels (0: conflict, 1: neutral/missing, 2: match)
        num_match = X[:, feat_idx["addr_num_match"]] if "addr_num_match" in feat_idx else np.zeros(len(X))
        num_conflict = X[:, feat_idx["addr_num_conflict"]] if "addr_num_conflict" in feat_idx else np.zeros(len(X))
        
        num_gamma = np.ones(len(X), dtype=np.int32) # default neutral
        num_gamma[num_conflict == 1.0] = 0
        num_gamma[num_match == 1.0] = 2
        gammas["numeric"] = (num_gamma, 3)

        # 4. Postal / State Conflict: 2 levels (0: conflict, 1: no conflict)
        post_conflict = X[:, feat_idx["addr_postal_conflict"]] if "addr_postal_conflict" in feat_idx else np.zeros(len(X))
        state_conflict = X[:, feat_idx["addr_state_conflict"]] if "addr_state_conflict" in feat_idx else np.zeros(len(X))
        region_conflict = (post_conflict == 1.0) | (state_conflict == 1.0)
        
        region_gamma = np.ones(len(X), dtype=np.int32)
        region_gamma[region_conflict] = 0
        gammas["region"] = (region_gamma, 2)

        # 5. Country: 2 levels (0: mismatch, 1: match)
        country_match = X[:, feat_idx["country_match"]] if "country_match" in feat_idx else np.ones(len(X))
        c_gamma = np.zeros(len(X), dtype=np.int32)
        c_gamma[country_match == 1.0] = 1
        gammas["country"] = (c_gamma, 2)

        return gammas

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> "FellegiSunterModel":
        """
        Estimate m and u conditional probabilities from labeled pairs.
        """
        gammas = self._discretize_features(X, feature_names)
        pos_mask = (y == 1)
        neg_mask = (y == 0)

        n_pos = np.sum(pos_mask)
        n_neg = np.sum(neg_mask)

        # Update empirical prior if sufficient samples
        if n_pos + n_neg > 0:
            self.prior = float(n_pos / (n_pos + n_neg))

        for field, (levels, n_levels) in gammas.items():
            pos_levels = levels[pos_mask]
            neg_levels = levels[neg_mask]

            m_counts = np.bincount(pos_levels, minlength=n_levels) + self.smoothing
            u_counts = np.bincount(neg_levels, minlength=n_levels) + self.smoothing

            m_p = m_counts / np.sum(m_counts)
            u_p = u_counts / np.sum(u_counts)

            self.m_probs[field] = m_p
            self.u_probs[field] = u_p
            self.log_weights[field] = np.log2(m_p / u_p)

        self.is_fitted = True
        return self

    def compute_match_weights(self, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """
        Compute total Fellegi-Sunter log2 match weight W for each pair.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before computing weights.")

        gammas = self._discretize_features(X, feature_names)
        n_samples = len(X)
        total_weights = np.zeros(n_samples, dtype=np.float32)

        for field, (levels, _) in gammas.items():
            field_weights = self.log_weights[field]
            total_weights += field_weights[levels]

        return total_weights

    def predict_proba(self, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """
        Convert Fellegi-Sunter log weights to posterior probabilities P(Match | gamma).
        """
        if len(X) == 0:
            return np.empty((0,), dtype=np.float32)

        W = self.compute_match_weights(X, feature_names)
        # Log-odds conversion:
        # log2( P / (1 - P) ) = log2( prior / (1 - prior) ) + W
        prior_odds_log2 = np.log2(self.prior / (1.0 - self.prior))
        posterior_log_odds = prior_odds_log2 + W
        
        # Sigmoid on base 2: P = 1 / (1 + 2^(-odds))
        # Clip to prevent overflow
        posterior_log_odds = np.clip(posterior_log_odds, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp2(-posterior_log_odds))
        return probs.astype(np.float32)
