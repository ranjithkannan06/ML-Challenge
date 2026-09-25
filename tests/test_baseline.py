"""
Unit tests for baseline matching module.
Tests exact name matching, cross-country isolation, singletons, and submission formatting.
"""

import unittest
import pandas as pd

from src.business_entity_resolution.baseline import ExactMatchBaseline, clean_basic_text


class TestBaseline(unittest.TestCase):

    def setUp(self):
        # Create small test dataframes
        self.df_s2 = pd.DataFrame([
            {"entity_id": "S2-001", "business_name": "Apex Solutions Inc", "business_address": "100 Main St", "country": "US"},
            {"entity_id": "S2-002", "business_name": "Brahma Infotech", "business_address": "MG Road", "country": "India"},
        ])
        self.df_s3 = pd.DataFrame([
            {"entity_id": "S3-001", "business_name": "Apex Solutions Inc", "business_address": "100 Main St, Suite 2", "country": "US"},
            {"entity_id": "S3-002", "business_name": "Apex Solutions Inc", "business_address": "Other St", "country": "India"},  # different country!
        ])
        self.df_s1 = pd.DataFrame([
            {"entity_id": "S1-001", "business_name": "apex solutions inc", "business_address": "100 Main St", "country": "US"},
            {"entity_id": "S1-002", "business_name": "Nonexistent Business", "business_address": "Unknown", "country": "US"},  # singleton
            {"entity_id": "S1-003", "business_name": "Brahma Infotech", "business_address": "MG Road", "country": "India"},
        ])

    def test_exact_name_matching(self):
        baseline = ExactMatchBaseline(match_address=False, lowercase=True)
        baseline.fit(self.df_s2, self.df_s3)
        preds = baseline.predict(self.df_s1)

        # S1-001 in US should match S2-001 and S3-001 (both US), but NOT S3-002 (India)
        self.assertEqual(preds["S1-001"], ["S2-001", "S3-001"])

        # S1-002 is singleton -> empty list
        self.assertEqual(preds["S1-002"], [])

        # S1-003 in India should match S2-002
        self.assertEqual(preds["S1-003"], ["S2-002"])

    def test_submission_dataframes(self):
        baseline = ExactMatchBaseline()
        baseline.fit(self.df_s2, self.df_s3)
        df_matching, df_candidate = baseline.generate_submission_dataframes(self.df_s1)

        self.assertEqual(len(df_matching), 3)
        self.assertEqual(list(df_matching.columns), ["source1_entity_id", "matched_entity_ids"])
        self.assertEqual(list(df_candidate.columns), ["source1_entity_id", "candidate_entity_ids"])

        # Row 1 has matches
        self.assertEqual(df_matching.iloc[0]["matched_entity_ids"], "S2-001,S3-001")
        # Row 2 is singleton (empty)
        self.assertEqual(df_matching.iloc[1]["matched_entity_ids"], "")


if __name__ == "__main__":
    unittest.main()
