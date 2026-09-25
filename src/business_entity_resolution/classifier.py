"""
Phase 7: Matching Classifier Model Module.
Implements supervised pairwise classification for entity resolution.
Supports LightGBM, HistGradientBoosting, and LogisticRegression with
probability calibration, feature attribution, and full pipeline integration.
"""

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from .features import FEATURE_NAMES, PairFeatureExtractor, extract_pair_features
from .normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)


class PairMatchingModel:
    """
    Supervised classifier for candidate pair verification.
    Predicts probability P(match=1 | pair_features).
    """

    def __init__(self, model_type: str = "lightgbm", **model_params):
        self.model_type = model_type.lower()
        self.feature_names = FEATURE_NAMES
        self.model_params = model_params
        self.pipeline: Optional[Any] = None
        self._init_model()

    def _init_model(self):
        if self.model_type == "logistic_regression":
            lr_params = {
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": 42,
                "solver": "lbfgs",
            }
            lr_params.update(self.model_params)
            self.pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**lr_params))
            ])
        elif self.model_type == "hist_gradient_boosting":
            hgb_params = {
                "max_iter": 120,
                "learning_rate": 0.08,
                "max_depth": 6,
                "min_samples_leaf": 20,
                "random_state": 42,
            }
            hgb_params.update(self.model_params)
            self.pipeline = HistGradientBoostingClassifier(**hgb_params)
        elif self.model_type == "lightgbm":
            if not HAS_LIGHTGBM:
                # Fallback to HistGradientBoosting if lightgbm not installed
                self.pipeline = HistGradientBoostingClassifier(
                    max_iter=120, learning_rate=0.08, max_depth=6, random_state=42
                )
            else:
                lgb_params = {
                    "n_estimators": 120,
                    "learning_rate": 0.08,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "random_state": 42,
                    "n_jobs": -1,
                    "verbose": -1,
                }
                lgb_params.update(self.model_params)
                self.pipeline = LGBMClassifier(**lgb_params)
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PairMatchingModel":
        """Fit classifier on pair feature matrix X and binary labels y."""
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return positive class probability P(y=1 | X).
        Shape: (n_samples,)
        """
        if len(X) == 0:
            return np.empty((0,), dtype=np.float32)
        probs = self.pipeline.predict_proba(X)
        return probs[:, 1]

    def get_feature_importances(self) -> Optional[Dict[str, float]]:
        """Return feature importance dictionary if supported by the model."""
        if hasattr(self.pipeline, "feature_importances_"):
            importances = self.pipeline.feature_importances_
            return dict(zip(self.feature_names, [float(x) for x in importances]))
        elif hasattr(self.pipeline, "named_steps") and hasattr(self.pipeline.named_steps["clf"], "coef_"):
            coefs = np.abs(self.pipeline.named_steps["clf"].coef_[0])
            return dict(zip(self.feature_names, [float(x) for x in coefs]))
        return None

    def save(self, filepath: str) -> None:
        """Serialize model to file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "pipeline": self.pipeline
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> "PairMatchingModel":
        """Deserialize model from file."""
        data = joblib.load(filepath)
        instance = cls(model_type=data["model_type"])
        instance.feature_names = data["feature_names"]
        instance.pipeline = data["pipeline"]
        return instance


class MLPairMatcher:
    """
    End-to-end two-stage Machine Learning Matcher:
    Stage 1: Multi-Key Blocking (High Recall Candidate Retrieval)
    Stage 2: Pairwise Feature Extraction (33 features)
    Stage 3: Classifier Scoring P(match | pair)
    Stage 4: F_0.5 Calibrated Thresholding & Multi-Match Selection
    """

    def __init__(
        self,
        classifier: PairMatchingModel,
        threshold: float = 0.50,
        max_matches_per_entity: int = 6,
        decision_policy: Optional[Any] = None
    ):
        self.classifier = classifier
        self.threshold = threshold
        self.max_matches = max_matches_per_entity
        if decision_policy is not None:
            self.decision_policy = decision_policy
            self.threshold = decision_policy.threshold
            self.max_matches = decision_policy.max_matches
        else:
            from .decision import DecisionPolicy
            self.decision_policy = DecisionPolicy(threshold=threshold, max_matches=max_matches_per_entity)
        self.feature_extractor = PairFeatureExtractor()
        # Inverted index: key -> list of (id, raw_name, raw_addr)
        self.index: Dict[Tuple, List[Tuple[str, str, str]]] = {}
        self.total_candidates_indexed = 0

    def fit_source(self, df: pd.DataFrame) -> "MLPairMatcher":
        """Sequentially index a candidate source (S2 or S3) to preserve low RAM."""
        countries = df["country"].fillna("").astype(str).values
        names = df["business_name"].fillna("").astype(str).values
        addresses = df["business_address"].fillna("").astype(str).values
        ids = df["entity_id"].values
        n_rows = len(df)
        self.total_candidates_indexed += n_rows

        for i in range(n_rows):
            raw_name = names[i]
            norm_name = normalize_business_name(raw_name, strip_legal=True, sort_tokens=False)
            if not norm_name:
                continue

            c = countries[i].strip()
            cand_id = ids[i]
            raw_addr = addresses[i] if pd.notna(addresses[i]) else ""
            item = (cand_id, raw_name, raw_addr)

            # 1. Exact normalized key
            self.index.setdefault((c, norm_name), []).append(item)

            tokens = norm_name.split()

            # 2. Token-sorted key
            if len(tokens) > 1:
                sorted_name = " ".join(sorted(tokens))
                if sorted_name != norm_name:
                    self.index.setdefault((c, sorted_name), []).append(item)

            # 3. Transliterated / collapsed key
            col = collapse_repeated_characters(norm_name)
            if col != norm_name:
                self.index.setdefault((c, col), []).append(item)

        return self

    def score_candidate_pools(
        self,
        df_s1: pd.DataFrame,
        return_candidates: bool = False
    ) -> Tuple[Dict[str, List[Tuple[str, float, Dict[str, Any]]]], Optional[Dict[str, List[str]]]]:
        """
        Extract features and compute model probabilities for all candidate pairs across df_s1.
        Returns raw candidate pools (cand_id, probability, metadata_dict) for rapid threshold evaluation.
        """
        candidate_pools: Dict[str, List[Tuple[str, float, Dict[str, Any]]]] = {}
        all_candidates: Dict[str, List[str]] = {} if return_candidates else None

        countries = df_s1["country"].fillna("").astype(str).values
        names = df_s1["business_name"].fillna("").astype(str).values
        addresses = df_s1["business_address"].fillna("").astype(str).values
        s1_ids = df_s1["entity_id"].values
        n_rows = len(df_s1)

        for i in range(n_rows):
            s1_id = s1_ids[i]
            c = countries[i].strip()
            raw_name = names[i]
            raw_addr = addresses[i] if pd.notna(addresses[i]) else ""

            norm_name = normalize_business_name(raw_name, strip_legal=True, sort_tokens=False)
            if not norm_name:
                candidate_pools[s1_id] = []
                if return_candidates:
                    all_candidates[s1_id] = []
                continue

            tokens = norm_name.split()
            sorted_name = " ".join(sorted(tokens)) if len(tokens) > 1 else ""
            col_name = collapse_repeated_characters(norm_name)

            # Retrieve candidates via multi-key index
            cand_dict: Dict[str, Tuple[str, str]] = {}

            # Primary exact normalized key
            for eid, c_name, c_addr in self.index.get((c, norm_name), []):
                if eid not in cand_dict:
                    cand_dict[eid] = (c_name, c_addr)

            # Secondary token-sorted key
            if not cand_dict and sorted_name and sorted_name != norm_name:
                for eid, c_name, c_addr in self.index.get((c, sorted_name), []):
                    if eid not in cand_dict:
                        cand_dict[eid] = (c_name, c_addr)

            # Tertiary transliterated key
            if not cand_dict and col_name and col_name != norm_name:
                for eid, c_name, c_addr in self.index.get((c, col_name), []):
                    if eid not in cand_dict:
                        cand_dict[eid] = (c_name, c_addr)

            cand_items = list(cand_dict.items())
            if return_candidates:
                all_candidates[s1_id] = [eid for eid, _ in cand_items]

            if not cand_items:
                candidate_pools[s1_id] = []
                continue

            # Extract features for all candidates
            s1_addr_norm = normalize_address(raw_addr)
            s1_numbers = extract_address_numbers(raw_addr)
            addr_has_num_s1 = len(s1_numbers) > 0
            n_cands = len(cand_items)

            feature_vectors = []
            metadatas = []
            for rank, (cand_id, (c_name, c_addr)) in enumerate(cand_items):
                c_name_norm = normalize_business_name(c_name, strip_legal=True)
                c_addr_norm = normalize_address(c_addr)
                c_numbers = extract_address_numbers(c_addr)
                addr_has_num_cand = len(c_numbers) > 0
                num_inter = s1_numbers.intersection(c_numbers)
                addr_num_conflict = 1.0 if (addr_has_num_s1 and addr_has_num_cand and len(num_inter) == 0) else 0.0

                vec = extract_pair_features(
                    s1_name_raw=raw_name,
                    s1_name_norm=norm_name,
                    s1_addr_raw=raw_addr,
                    s1_addr_norm=s1_addr_norm,
                    s1_country=c,
                    s1_numbers=s1_numbers,
                    cand_id=cand_id,
                    cand_name_raw=c_name,
                    cand_name_norm=c_name_norm,
                    cand_addr_raw=c_addr,
                    cand_addr_norm=c_addr_norm,
                    cand_country=c,
                    cand_numbers=c_numbers,
                    candidate_count=n_cands,
                    cand_rank=rank
                )
                feature_vectors.append(vec)
                metadatas.append({
                    "addr_num_conflict": addr_num_conflict,
                    "is_source2": 1.0 if cand_id.startswith("S2") else 0.0,
                    "is_source3": 1.0 if cand_id.startswith("S3") else 0.0,
                })

            X_pairs = np.array(feature_vectors, dtype=np.float32)
            probs = self.classifier.predict_proba(X_pairs)

            pool_items = []
            for idx, prob in enumerate(probs):
                pool_items.append((cand_items[idx][0], float(prob), metadatas[idx]))

            candidate_pools[s1_id] = pool_items

        return candidate_pools, all_candidates

    def predict(
        self,
        df_s1: pd.DataFrame,
        return_candidates: bool = False
    ) -> Tuple[Dict[str, List[str]], Optional[Dict[str, List[str]]]]:
        """
        Run two-stage matching: blocking -> feature extraction -> model inference -> decision policy.
        """
        candidate_pools, all_candidates = self.score_candidate_pools(df_s1, return_candidates=return_candidates)

        predictions: Dict[str, List[str]] = {}
        for s1_id, pool in candidate_pools.items():
            selected_ids = self.decision_policy.decide(pool)
            predictions[s1_id] = selected_ids

        return predictions, all_candidates

    def generate_submission_dataframes(
        self,
        df_s1: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate matching_results and candidate_pairs DataFrames satisfying all competition rules.
        """
        preds, candidates = self.predict(df_s1, return_candidates=True)

        matching_rows = []
        candidate_rows = []

        for s1_id in df_s1["entity_id"].values:
            m_list = preds.get(s1_id, [])
            c_list = candidates.get(s1_id, [])

            combined_c = list(dict.fromkeys(c_list + m_list))

            matching_rows.append({
                "source1_entity_id": s1_id,
                "matched_entity_ids": ",".join(m_list) if m_list else ""
            })
            candidate_rows.append({
                "source1_entity_id": s1_id,
                "candidate_entity_ids": ",".join(combined_c) if combined_c else ""
            })

        return pd.DataFrame(matching_rows), pd.DataFrame(candidate_rows)
