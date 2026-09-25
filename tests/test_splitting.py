"""
Unit tests for validation splitting module.
Verifies leak-free entity separation and stratified representation.
"""

import tempfile
import unittest
from pathlib import Path
import pandas as pd

from src.business_entity_resolution.splitting import (
    bucket_match_count,
    create_entity_stratified_split,
    save_split_ids,
)


class TestSplitting(unittest.TestCase):

    def setUp(self):
        # Create synthetic dataset with varying countries and match counts
        self.s1_data = []
        self.gt_data = []
        for i in range(100):
            s1_id = f"S1-{i:04d}"
            country = "US" if i < 60 else "India"
            # 10% zero match, 20% 1 match, 70% multi match
            if i < 10:
                matches = ""
            elif i < 30:
                matches = f"S2-{i*10}"
            else:
                matches = f"S2-{i*10},S3-{i*10+1}"

            self.s1_data.append({"entity_id": s1_id, "country": country})
            self.gt_data.append({"source1_entity_id": s1_id, "matched_entity_ids": matches})

        self.df_s1 = pd.DataFrame(self.s1_data)
        self.df_gt = pd.DataFrame(self.gt_data)

    def test_bucket_match_count(self):
        self.assertEqual(bucket_match_count(0), "0")
        self.assertEqual(bucket_match_count(1), "1")
        self.assertEqual(bucket_match_count(2), "2")
        self.assertEqual(bucket_match_count(3), "3-4")
        self.assertEqual(bucket_match_count(4), "3-4")
        self.assertEqual(bucket_match_count(5), "5+")
        self.assertEqual(bucket_match_count(10), "5+")

    def test_leak_free_split(self):
        train_ids, val_ids, summary_df = create_entity_stratified_split(
            self.df_s1, self.df_gt, val_ratio=0.2, random_state=42
        )
        # Check no overlap
        self.assertEqual(len(train_ids.intersection(val_ids)), 0)
        # Check all accounted for
        self.assertEqual(len(train_ids) + len(val_ids), 100)
        # Check size roughly 20%
        self.assertEqual(len(val_ids), 20)

    def test_save_split_ids(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            train_ids = {"S1-1", "S1-2"}
            val_ids = {"S1-3"}
            paths = save_split_ids(train_ids, val_ids, tmp_dir)

            self.assertTrue(Path(paths["train_ids_path"]).exists())
            self.assertTrue(Path(paths["val_ids_path"]).exists())

            with open(paths["train_ids_path"]) as f:
                lines = [line.strip() for line in f if line.strip()]
            self.assertEqual(lines, ["S1-1", "S1-2"])


if __name__ == "__main__":
    unittest.main()
