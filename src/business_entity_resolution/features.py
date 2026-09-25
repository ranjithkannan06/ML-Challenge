"""
Phase 6: Pair Feature Engineering Module.
Extracts rich, discriminative pairwise features across business name, address,
numeric components, multilingual transliterations, and metadata.
Engineered for ultra-fast C-accelerated evaluation via RapidFuzz.
Pure intrinsic pair similarity features (no synthetic rank leakage).
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

from .normalization import (
    collapse_repeated_characters,
    extract_address_numbers,
    normalize_address,
    normalize_business_name,
)

FEATURE_NAMES = [
    # 1. Name Similarity Features
    "name_exact_match",
    "name_norm_match",
    "name_collapsed_match",
    "name_jw_sim",
    "name_jw_collapsed",
    "name_levenshtein_sim",
    "name_token_sort_ratio",
    "name_token_set_ratio",
    "name_token_jaccard",
    "name_common_tokens",
    "name_char_len_diff",
    "name_char_len_ratio",
    "name_first_token_match",
    "name_num_overlap",
    # 2. Address Similarity Features
    "addr_exact_match",
    "addr_norm_match",
    "addr_token_sort_ratio",
    "addr_token_jaccard",
    "addr_common_tokens",
    "addr_len_diff",
    "addr_has_num_s1",
    "addr_has_num_cand",
    "addr_num_match",
    "addr_num_conflict",
    "addr_num_jaccard",
    # 3. Source & Contextual Metadata
    "country_match",
    "is_source2",
    "is_source3",
    # 4. Composite & Cross Interaction Signals
    "name_jw_x_addr_jaccard",
    "name_match_x_addr_num_match",
    "name_match_x_addr_conflict",
]

EXPANDED_FEATURE_NAMES = FEATURE_NAMES + [
    # 5. Phase 10B Hard Negative Discriminators
    "addr_jw_sim",
    "addr_postal_conflict",
    "addr_state_conflict",
    "name_tail_jaccard",
    "name_token_containment",
    "name_high_addr_low_conflict",
]


def extract_pair_features(
    s1_name_raw: str,
    s1_name_norm: str,
    s1_addr_raw: str,
    s1_addr_norm: str,
    s1_country: str,
    s1_numbers: Set[str],
    cand_id: str,
    cand_name_raw: str,
    cand_name_norm: str,
    cand_addr_raw: str,
    cand_addr_norm: str,
    cand_country: str,
    cand_numbers: Set[str],
    include_expanded: bool = False,
    **kwargs
) -> List[float]:
    """
    Extract feature vector for a candidate pair (S1, Candidate).
    31 features (baseline) or 37 features (expanded).
    """
    # 1. Name Features
    s1_raw_lower = s1_name_raw.strip().lower()
    cand_raw_lower = cand_name_raw.strip().lower()

    name_exact_match = 1.0 if s1_raw_lower == cand_raw_lower else 0.0
    name_norm_match = 1.0 if (s1_name_norm and s1_name_norm == cand_name_norm) else 0.0

    s1_col = collapse_repeated_characters(s1_name_norm)
    cand_col = collapse_repeated_characters(cand_name_norm)
    name_collapsed_match = 1.0 if (s1_col and s1_col == cand_col) else 0.0

    name_jw_sim = JaroWinkler.similarity(s1_name_norm, cand_name_norm) if (s1_name_norm and cand_name_norm) else 0.0
    name_jw_collapsed = JaroWinkler.similarity(s1_col, cand_col) if (s1_col and cand_col) else 0.0
    name_levenshtein_sim = Levenshtein.normalized_similarity(s1_name_norm, cand_name_norm) if (s1_name_norm and cand_name_norm) else 0.0

    name_token_sort_ratio = (fuzz.token_sort_ratio(s1_name_norm, cand_name_norm) / 100.0) if (s1_name_norm and cand_name_norm) else 0.0
    name_token_set_ratio = (fuzz.token_set_ratio(s1_name_norm, cand_name_norm) / 100.0) if (s1_name_norm and cand_name_norm) else 0.0

    s1_tokens = set(s1_name_norm.split()) if s1_name_norm else set()
    cand_tokens = set(cand_name_norm.split()) if cand_name_norm else set()
    token_union = s1_tokens.union(cand_tokens)
    token_inter = s1_tokens.intersection(cand_tokens)

    name_token_jaccard = (len(token_inter) / len(token_union)) if token_union else 0.0
    name_common_tokens = float(len(token_inter))

    l1, l2 = len(s1_name_norm), len(cand_name_norm)
    name_char_len_diff = float(abs(l1 - l2))
    name_char_len_ratio = (min(l1, l2) / max(l1, l2)) if max(l1, l2) > 0 else 0.0

    t1_first = s1_name_norm.split()[0] if s1_name_norm else ""
    t2_first = cand_name_norm.split()[0] if cand_name_norm else ""
    name_first_token_match = 1.0 if (t1_first and t1_first == t2_first) else 0.0

    s1_name_nums = extract_address_numbers(s1_name_raw)
    c_name_nums = extract_address_numbers(cand_name_raw)
    name_num_union = s1_name_nums.union(c_name_nums)
    name_num_overlap = (len(s1_name_nums.intersection(c_name_nums)) / len(name_num_union)) if name_num_union else 0.0

    # 2. Address Features
    addr_exact_match = 1.0 if (s1_addr_raw and s1_addr_raw.strip().lower() == cand_addr_raw.strip().lower()) else 0.0
    addr_norm_match = 1.0 if (s1_addr_norm and s1_addr_norm == cand_addr_norm) else 0.0

    addr_token_sort_ratio = (fuzz.token_sort_ratio(s1_addr_norm, cand_addr_norm) / 100.0) if (s1_addr_norm and cand_addr_norm) else 0.0

    s1_a_tokens = set(s1_addr_norm.split()) if s1_addr_norm else set()
    cand_a_tokens = set(cand_addr_norm.split()) if cand_addr_norm else set()
    a_union = s1_a_tokens.union(cand_a_tokens)
    a_inter = s1_a_tokens.intersection(cand_a_tokens)

    addr_token_jaccard = (len(a_inter) / len(a_union)) if a_union else 0.0
    addr_common_tokens = float(len(a_inter))
    addr_len_diff = float(abs(len(s1_addr_norm) - len(cand_addr_norm)))

    addr_has_num_s1 = 1.0 if len(s1_numbers) > 0 else 0.0
    addr_has_num_cand = 1.0 if len(cand_numbers) > 0 else 0.0

    num_inter = s1_numbers.intersection(cand_numbers)
    num_union = s1_numbers.union(cand_numbers)

    addr_num_match = 1.0 if len(num_inter) > 0 else 0.0
    addr_num_conflict = 1.0 if (addr_has_num_s1 and addr_has_num_cand and len(num_inter) == 0) else 0.0
    addr_num_jaccard = (len(num_inter) / len(num_union)) if num_union else 0.0

    # 3. Source & Contextual Features
    country_match = 1.0 if s1_country.strip().lower() == cand_country.strip().lower() else 0.0
    cid_lower = str(cand_id).lower()
    is_source2 = 1.0 if ("source2" in cid_lower or cid_lower.startswith("s2") or "_2_" in cid_lower) else 0.0
    is_source3 = 1.0 if ("source3" in cid_lower or cid_lower.startswith("s3") or "_3_" in cid_lower) else 0.0

    # 4. Composite & Cross Interaction Signals
    name_jw_x_addr_jaccard = name_jw_sim * addr_token_jaccard
    name_match_x_addr_num_match = name_norm_match * addr_num_match
    name_match_x_addr_conflict = name_norm_match * addr_num_conflict

    base_vec = [
        name_exact_match,
        name_norm_match,
        name_collapsed_match,
        name_jw_sim,
        name_jw_collapsed,
        name_levenshtein_sim,
        name_token_sort_ratio,
        name_token_set_ratio,
        name_token_jaccard,
        name_common_tokens,
        name_char_len_diff,
        name_char_len_ratio,
        name_first_token_match,
        name_num_overlap,
        addr_exact_match,
        addr_norm_match,
        addr_token_sort_ratio,
        addr_token_jaccard,
        addr_common_tokens,
        addr_len_diff,
        addr_has_num_s1,
        addr_has_num_cand,
        addr_num_match,
        addr_num_conflict,
        addr_num_jaccard,
        country_match,
        is_source2,
        is_source3,
        name_jw_x_addr_jaccard,
        name_match_x_addr_num_match,
        name_match_x_addr_conflict,
    ]

    if not include_expanded:
        return base_vec

    # 5. Phase 10B Expanded Discriminators
    addr_jw_sim = JaroWinkler.similarity(s1_addr_norm, cand_addr_norm) if (s1_addr_norm and cand_addr_norm) else 0.0

    # Postal code conflict (5 or 6 digit codes)
    s1_postals = set(re.findall(r'\b\d{5,6}\b', s1_addr_raw))
    c_postals = set(re.findall(r'\b\d{5,6}\b', cand_addr_raw))
    addr_postal_conflict = 1.0 if (s1_postals and c_postals and len(s1_postals.intersection(c_postals)) == 0) else 0.0

    # State / Region conflict (2-letter uppercase tokens)
    s1_states = set(re.findall(r'\b[A-Z]{2}\b', s1_addr_raw))
    c_states = set(re.findall(r'\b[A-Z]{2}\b', cand_addr_raw))
    addr_state_conflict = 1.0 if (s1_states and c_states and len(s1_states.intersection(c_states)) == 0) else 0.0

    # Tail token Jaccard (tokens after the first token)
    s1_tail = set(s1_name_norm.split()[1:]) if len(s1_name_norm.split()) > 1 else set()
    c_tail = set(cand_name_norm.split()[1:]) if len(cand_name_norm.split()) > 1 else set()
    tail_union = s1_tail.union(c_tail)
    name_tail_jaccard = (len(s1_tail.intersection(c_tail)) / len(tail_union)) if tail_union else 0.0

    # Token containment (subset or superset)
    name_token_containment = 1.0 if (s1_tokens and cand_tokens and (s1_tokens.issubset(cand_tokens) or cand_tokens.issubset(s1_tokens))) else 0.0

    # High name similarity but zero/near-zero address overlap flag
    name_high_addr_low_conflict = 1.0 if (name_jw_sim >= 0.85 and addr_token_jaccard <= 0.10 and len(s1_addr_norm) > 3 and len(cand_addr_norm) > 3) else 0.0

    expanded_vec = base_vec + [
        addr_jw_sim,
        addr_postal_conflict,
        addr_state_conflict,
        name_tail_jaccard,
        name_token_containment,
        name_high_addr_low_conflict,
    ]
    return expanded_vec


class PairFeatureExtractor:
    """
    High-performance feature extractor for pairs generated by the blocking index.
    Supports baseline 31 features or expanded 37 features.
    """

    def __init__(self, include_expanded: bool = False):
        self.include_expanded = include_expanded
        self.feature_names = EXPANDED_FEATURE_NAMES if include_expanded else FEATURE_NAMES

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names)

    def extract_from_records(
        self,
        s1_entity: dict,
        candidates: List[dict]
    ) -> np.ndarray:
        """
        Extract feature matrix X of shape (num_candidates, num_features) for one S1 entity.
        """
        if not candidates:
            return np.empty((0, len(self.feature_names)), dtype=np.float32)

        s1_name_raw = s1_entity.get("business_name", "")
        s1_name_norm = s1_entity.get("norm_name", normalize_business_name(s1_name_raw, strip_legal=True))
        s1_addr_raw = s1_entity.get("business_address", "")
        s1_addr_norm = s1_entity.get("norm_addr", normalize_address(s1_addr_raw))
        s1_country = s1_entity.get("country", "")
        s1_numbers = s1_entity.get("numbers", extract_address_numbers(s1_addr_raw))

        features_list = []

        for cand in candidates:
            c_name_raw = cand.get("business_name", "")
            c_name_norm = cand.get("norm_name", normalize_business_name(c_name_raw, strip_legal=True))
            c_addr_raw = cand.get("business_address", "")
            c_addr_norm = cand.get("norm_addr", normalize_address(c_addr_raw))
            c_country = cand.get("country", "")
            c_numbers = cand.get("numbers", extract_address_numbers(c_addr_raw))
            cand_id = cand.get("entity_id", "")

            vec = extract_pair_features(
                s1_name_raw=s1_name_raw,
                s1_name_norm=s1_name_norm,
                s1_addr_raw=s1_addr_raw,
                s1_addr_norm=s1_addr_norm,
                s1_country=s1_country,
                s1_numbers=s1_numbers,
                cand_id=cand_id,
                cand_name_raw=c_name_raw,
                cand_name_norm=c_name_norm,
                cand_addr_raw=c_addr_raw,
                cand_addr_norm=c_addr_norm,
                cand_country=c_country,
                cand_numbers=c_numbers,
                include_expanded=self.include_expanded
            )
            features_list.append(vec)

        return np.array(features_list, dtype=np.float32)
