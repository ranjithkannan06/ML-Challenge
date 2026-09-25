"""
Baseline matching module for Amazon ML Challenge 2026.
Implements fast, exact lexical matching across Source 2 and Source 3
to establish a benchmark validation score before advanced normalization and blocking.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd


def clean_basic_text(text: Optional[str], lowercase: bool = True) -> str:
    """Basic whitespace strip and optional lowercasing."""
    if text is None or not isinstance(text, str):
        return ""
    s = text.strip()
    return s.lower() if lowercase else s


class ExactMatchBaseline:
    """
    Exact Match Entity Resolution Baseline.
    Indexes Source 2 and Source 3 records by (country, business_name) or
    (country, business_name, business_address) to retrieve exact multi-source matches.
    """

    def __init__(self, match_address: bool = False, lowercase: bool = True):
        self.match_address = match_address
        self.lowercase = lowercase
        # Maps (country, name) or (country, name, address) -> list of entity_ids
        self.index: Dict[Tuple, List[str]] = defaultdict(list)

    def fit(self, df_s2: pd.DataFrame, df_s3: pd.DataFrame) -> "ExactMatchBaseline":
        """
        Build exact match inverted index over candidate sources (S2 and S3).
        """
        self.index.clear()

        for df, src_label in [(df_s2, "S2"), (df_s3, "S3")]:
            countries = df["country"].fillna("").astype(str).values
            names = df["business_name"].fillna("").astype(str).values
            addresses = df["business_address"].fillna("").astype(str).values if self.match_address else None
            ids = df["entity_id"].values

            for i in range(len(df)):
                c = countries[i].strip()
                name = clean_basic_text(names[i], lowercase=self.lowercase)
                if not name:
                    continue

                if self.match_address:
                    addr = clean_basic_text(addresses[i], lowercase=self.lowercase)
                    key = (c, name, addr)
                else:
                    key = (c, name)

                self.index[key].append(ids[i])

        return self

    def predict(self, df_s1: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Predict matching entity IDs from S2/S3 for each record in df_s1.
        Returns dict: {source1_entity_id: [matched_entity_ids]}
        """
        predictions: Dict[str, List[str]] = {}

        countries = df_s1["country"].fillna("").astype(str).values
        names = df_s1["business_name"].fillna("").astype(str).values
        addresses = df_s1["business_address"].fillna("").astype(str).values if self.match_address else None
        s1_ids = df_s1["entity_id"].values

        for i in range(len(df_s1)):
            c = countries[i].strip()
            name = clean_basic_text(names[i], lowercase=self.lowercase)
            s1_id = s1_ids[i]

            if not name:
                predictions[s1_id] = []
                continue

            if self.match_address:
                addr = clean_basic_text(addresses[i], lowercase=self.lowercase)
                key = (c, name, addr)
            else:
                key = (c, name)

            # Retrieve matches from index (deduplicating while preserving order)
            matched = self.index.get(key, [])
            if matched:
                # Deduplicate any redundant IDs
                seen = set()
                deduped = []
                for m in matched:
                    if m not in seen:
                        seen.add(m)
                        deduped.append(m)
                predictions[s1_id] = deduped
            else:
                predictions[s1_id] = []

        return predictions

    def generate_submission_dataframes(
        self,
        df_s1: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate matching_results and candidate_pairs DataFrames.
        Both conform to official submission requirements:
        - matching_results: ['source1_entity_id', 'matched_entity_ids']
        - candidate_pairs: ['source1_entity_id', 'candidate_entity_ids']
        """
        preds = self.predict(df_s1)

        records_matching = []
        records_candidates = []

        for s1_id in df_s1["entity_id"].values:
            matches = preds.get(s1_id, [])
            match_str = ",".join(matches) if matches else ""

            records_matching.append({
                "source1_entity_id": s1_id,
                "matched_entity_ids": match_str
            })
            records_candidates.append({
                "source1_entity_id": s1_id,
                "candidate_entity_ids": match_str
            })

        df_matching = pd.DataFrame(records_matching)
        df_candidate = pd.DataFrame(records_candidates)

        return df_matching, df_candidate
