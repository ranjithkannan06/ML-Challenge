"""
Unit tests for NormalizedFuzzyMatcher module.
Tests multi-key retrieval, fuzzy scoring, address verification, and singleton output.
"""

import unittest
import pandas as pd

from src.business_entity_resolution.matcher import NormalizedFuzzyMatcher


class TestMatcher(unittest.TestCase):

    def setUp(self):
        # Create test records
        self.df_s2 = pd.DataFrame([
            {"entity_id": "S2-001", "business_name": "Apex Solutions, Inc.", "business_address": "100 Main St, Ste 4", "country": "US"},
            {"entity_id": "S2-002", "business_name": "राम मार्केटिंग प्राइवेट लिमिटेड", "business_address": "KH NO. 570, Delhi", "country": "India"},
            {"entity_id": "S2-003", "business_name": "Holloway Peak Seafood Inc", "business_address": "105 Elm St", "country": "US"},
            {"entity_id": "S2-004", "business_name": "Different Company", "business_address": "999 Oak Rd", "country": "US"},
        ])
        self.df_s3 = pd.DataFrame([
            {"entity_id": "S3-001", "business_name": "Apex Solutions LLC", "business_address": "100 Main Street", "country": "US"},
            {"entity_id": "S3-002", "business_name": "Peak Holloway Seafood Corp", "business_address": "105 Elm Street", "country": "US"},
        ])
        self.df_s1 = pd.DataFrame([
            {"entity_id": "S1-001", "business_name": "Apex Solutions", "business_address": "100 Main St", "country": "US"},
            {"entity_id": "S1-002", "business_name": "Ram Marketing Pvt Ltd", "business_address": "570 Delhi", "country": "India"},
            {"entity_id": "S1-003", "business_name": "Seafood Peak Holloway", "business_address": "105 Elm St", "country": "US"},
            {"entity_id": "S1-004", "business_name": "Completely Unmatched Co", "business_address": "No address", "country": "US"},
        ])

    def test_multilingual_matching(self):
        matcher = NormalizedFuzzyMatcher(name_threshold=0.75)
        matcher.fit(self.df_s2, self.df_s3)
        preds, _ = matcher.predict(self.df_s1)

        # S1-002 (Latin: Ram Marketing) should match S2-002 (Hindi: राम मार्केटिंग)
        self.assertIn("S2-002", preds["S1-002"])

    def test_legal_suffix_and_multi_match(self):
        matcher = NormalizedFuzzyMatcher(name_threshold=0.75)
        matcher.fit(self.df_s2, self.df_s3)
        preds, _ = matcher.predict(self.df_s1)

        # S1-001 (Apex Solutions) should match S2-001 (Apex Solutions, Inc.) and S3-001 (Apex Solutions LLC)
        self.assertIn("S2-001", preds["S1-001"])
        self.assertIn("S3-001", preds["S1-001"])

    def test_token_reordering(self):
        matcher = NormalizedFuzzyMatcher(name_threshold=0.75, enable_sorted_key=True)
        matcher.fit(self.df_s2, self.df_s3)
        preds, _ = matcher.predict(self.df_s1)

        # S1-003 (Seafood Peak Holloway) should match S2-003 and S3-002 despite word order differences
        self.assertIn("S2-003", preds["S1-003"])
        self.assertIn("S3-002", preds["S1-003"])

    def test_singleton_handling(self):
        matcher = NormalizedFuzzyMatcher(name_threshold=0.75)
        matcher.fit(self.df_s2, self.df_s3)
        preds, _ = matcher.predict(self.df_s1)

        # S1-004 has no matches -> empty list
        self.assertEqual(preds["S1-004"], [])

    def test_submission_subset_guarantee(self):
        matcher = NormalizedFuzzyMatcher(name_threshold=0.75)
        matcher.fit(self.df_s2, self.df_s3)
        df_matching, df_candidate = matcher.generate_submission_dataframes(self.df_s1)

        # Ensure for every row, matching is a subset of candidates
        for i in range(len(df_matching)):
            m_set = set(df_matching.iloc[i]["matched_entity_ids"].split(",")) if df_matching.iloc[i]["matched_entity_ids"] else set()
            c_set = set(df_candidate.iloc[i]["candidate_entity_ids"].split(",")) if df_candidate.iloc[i]["candidate_entity_ids"] else set()
            self.assertTrue(m_set.issubset(c_set))


if __name__ == "__main__":
    unittest.main()
