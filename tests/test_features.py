"""
Unit tests for Pair Feature Engineering module (Phase 6).
Tests feature vector dimensions, string similarity metrics, address numeric conflict logic,
multilingual transliteration features, and extractor matrix output.
"""

import unittest
import numpy as np

from src.business_entity_resolution.features import (
    FEATURE_NAMES,
    PairFeatureExtractor,
    extract_pair_features,
)


class TestPairFeatures(unittest.TestCase):

    def setUp(self):
        self.extractor = PairFeatureExtractor()

    def test_feature_vector_dimension(self):
        self.assertEqual(len(FEATURE_NAMES), 31)
        vec = extract_pair_features(
            s1_name_raw="Apex Solutions Inc",
            s1_name_norm="apex solutions",
            s1_addr_raw="100 Main St, Austin TX 78701",
            s1_addr_norm="100 main street austin tx 78701",
            s1_country="US",
            s1_numbers={"100", "78701"},
            cand_id="S2-001",
            cand_name_raw="Apex Solutions LLC",
            cand_name_norm="apex solutions",
            cand_addr_raw="100 Main St, Austin TX 78701",
            cand_addr_norm="100 main street austin tx 78701",
            cand_country="US",
            cand_numbers={"100", "78701"}
        )
        self.assertEqual(len(vec), 31)
        self.assertTrue(all(isinstance(v, (int, float)) for v in vec))

    def test_exact_and_normalized_match(self):
        vec = extract_pair_features(
            s1_name_raw="Apex Solutions Inc",
            s1_name_norm="apex solutions",
            s1_addr_raw="100 Main St",
            s1_addr_norm="100 main street",
            s1_country="US",
            s1_numbers={"100"},
            cand_id="S2-001",
            cand_name_raw="Apex Solutions Inc",
            cand_name_norm="apex solutions",
            cand_addr_raw="100 Main St",
            cand_addr_norm="100 main street",
            cand_country="US",
            cand_numbers={"100"}
        )
        # Name exact match flag
        self.assertEqual(vec[0], 1.0)  # name_exact_match
        self.assertEqual(vec[1], 1.0)  # name_norm_match
        self.assertEqual(vec[3], 1.0)  # name_jw_sim
        self.assertEqual(vec[22], 1.0) # addr_num_match
        self.assertEqual(vec[23], 0.0) # addr_num_conflict

    def test_multilingual_collapsed_similarity(self):
        # S1 in Latin, Candidate in transliterated Devanagari
        vec = extract_pair_features(
            s1_name_raw="Ram Marketing",
            s1_name_norm="ram marketing",
            s1_addr_raw="570 Delhi",
            s1_addr_norm="570 delhi",
            s1_country="India",
            s1_numbers={"570"},
            cand_id="S2-100",
            cand_name_raw="राम मार्केटिंग",
            cand_name_norm="raam maarketting",
            cand_addr_raw="KH 570 Delhi",
            cand_addr_norm="kh 570 delhi",
            cand_country="India",
            cand_numbers={"570"}
        )
        # name_collapsed_match should be 1.0 because 'ram marketing' == collapse('raam maarketting')
        self.assertEqual(vec[2], 1.0)  # name_collapsed_match
        self.assertEqual(vec[4], 1.0)  # name_jw_collapsed
        self.assertEqual(vec[22], 1.0) # addr_num_match (570)

    def test_address_number_conflict(self):
        # Same business name, different store address numbers (different locations of a chain)
        vec = extract_pair_features(
            s1_name_raw="Subway Store #12",
            s1_name_norm="subway 12",
            s1_addr_raw="100 Main St",
            s1_addr_norm="100 main street",
            s1_country="US",
            s1_numbers={"100"},
            cand_id="S2-555",
            cand_name_raw="Subway",
            cand_name_norm="subway",
            cand_addr_raw="999 Oak Ave",
            cand_addr_norm="999 oak avenue",
            cand_country="US",
            cand_numbers={"999"}
        )
        self.assertEqual(vec[20], 1.0)  # addr_has_num_s1
        self.assertEqual(vec[21], 1.0)  # addr_has_num_cand
        self.assertEqual(vec[22], 0.0)  # addr_num_match (100 != 999)
        self.assertEqual(vec[23], 1.0)  # addr_num_conflict should be 1.0!

    def test_extractor_matrix_shape(self):
        s1 = {
            "entity_id": "S1-001",
            "business_name": "Vision Partners Inc",
            "business_address": "400 Pine Rd",
            "country": "US",
        }
        cands = [
            {"entity_id": "S2-001", "business_name": "Vision Partners LLC", "business_address": "400 Pine Road", "country": "US"},
            {"entity_id": "S3-002", "business_name": "Vision Group", "business_address": "900 Elm St", "country": "US"},
        ]
        X = self.extractor.extract_from_records(s1, cands)
        self.assertEqual(X.shape, (2, 31))
        self.assertEqual(X.dtype, np.float32)

    def test_extractor_empty_candidates(self):
        s1 = {"entity_id": "S1-001", "business_name": "Solo Co", "business_address": "123 St", "country": "US"}
        X = self.extractor.extract_from_records(s1, [])
        self.assertEqual(X.shape, (0, 31))


if __name__ == "__main__":
    unittest.main()
