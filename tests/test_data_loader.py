"""
Unit tests for data_loader module.
Tests path resolution, TSV loading, schema validation, missing file handling,
and tab-separation enforcement.
"""

import os
import tempfile
import unittest
from pathlib import Path
import pandas as pd

from src.business_entity_resolution.data_loader import (
    EXPECTED_SOURCE_COLUMNS,
    EXPECTED_GROUND_TRUTH_COLUMNS,
    discover_files,
    get_project_root,
    load_config,
    load_ground_truth,
    load_source_file,
    load_tsv_file,
    resolve_dataset_root,
)


class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_project_root_detection(self):
        root = get_project_root()
        self.assertTrue(root.exists())
        self.assertTrue((root / "src" / "business_entity_resolution").exists())

    def test_config_loading(self):
        config = load_config()
        self.assertIn("dataset_root", config)
        self.assertIn("artifacts_dir", config)

    def test_resolve_dataset_root(self):
        root = resolve_dataset_root()
        self.assertTrue(root.exists())
        self.assertTrue((root / "train").exists())
        self.assertTrue((root / "test").exists())

    def test_discover_files(self):
        files = discover_files()
        expected_keys = [
            "train_source1", "train_source2", "train_source3", "train_ground_truth",
            "test_source1", "test_source2", "test_source3"
        ]
        for key in expected_keys:
            self.assertIn(key, files)
            self.assertTrue(files[key]["exists"], f"File for {key} should exist: {files[key]['path']}")
            self.assertGreater(files[key]["size_bytes"], 0)
            self.assertEqual(files[key]["extension"], ".tsv")

    def test_load_tsv_tab_separated(self):
        # Create a valid tab-separated sample file
        tsv_path = self.test_dir / "valid_sample.tsv"
        content = "entity_id\tbusiness_name\tbusiness_address\tcountry\nS1-1\tAcme, Inc.\t123 Main St, Suite 4\tUS\n"
        tsv_path.write_text(content, encoding="utf-8")

        df = load_source_file(tsv_path)
        self.assertEqual(len(df), 1)
        self.assertEqual(list(df.columns), EXPECTED_SOURCE_COLUMNS)
        # Verify comma inside business_name and business_address was preserved, not split
        self.assertEqual(df.iloc[0]["business_name"], "Acme, Inc.")
        self.assertEqual(df.iloc[0]["business_address"], "123 Main St, Suite 4")

    def test_detect_accidental_comma_separated_parsing(self):
        # Create a comma-separated file that lacks tab separation
        csv_path = self.test_dir / "accidental_csv.tsv"
        csv_content = "entity_id,business_name,business_address,country\nS1-1,Acme Inc,123 Main,US\n"
        csv_path.write_text(csv_content, encoding="utf-8")

        with self.assertRaises(ValueError) as ctx:
            load_source_file(csv_path)
        self.assertIn("parsed into a single column", str(ctx.exception))

    def test_missing_required_column_raises_error(self):
        # Missing 'country' column
        tsv_path = self.test_dir / "missing_col.tsv"
        content = "entity_id\tbusiness_name\tbusiness_address\nS1-1\tAcme\t123 Main\n"
        tsv_path.write_text(content, encoding="utf-8")

        with self.assertRaises(ValueError) as ctx:
            load_source_file(tsv_path)
        self.assertIn("Missing expected column(s)", str(ctx.exception))

    def test_missing_file_raises_filenotfound(self):
        non_existent = self.test_dir / "non_existent_file.tsv"
        with self.assertRaises(FileNotFoundError):
            load_tsv_file(non_existent)

    def test_load_ground_truth_schema(self):
        gt_path = self.test_dir / "gt_sample.tsv"
        content = "source1_entity_id\tmatched_entity_ids\nS1-100\tS2-200,S3-300\nS1-101\t\n"
        gt_path.write_text(content, encoding="utf-8")

        df = load_ground_truth(gt_path, keep_default_na=False)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), EXPECTED_GROUND_TRUTH_COLUMNS)
        self.assertEqual(df.iloc[0]["matched_entity_ids"], "S2-200,S3-300")
        self.assertEqual(df.iloc[1]["matched_entity_ids"], "")

    def test_load_real_dataset_sample(self):
        files = discover_files()
        # Test loading top 10 rows from actual challenge dataset
        df_s1 = load_source_file(files["train_source1"]["path"], nrows=10)
        self.assertEqual(len(df_s1), 10)
        self.assertEqual(list(df_s1.columns), EXPECTED_SOURCE_COLUMNS)

        df_gt = load_ground_truth(files["train_ground_truth"]["path"], nrows=10)
        self.assertEqual(len(df_gt), 10)
        self.assertEqual(list(df_gt.columns), EXPECTED_GROUND_TRUTH_COLUMNS)


if __name__ == "__main__":
    unittest.main()
