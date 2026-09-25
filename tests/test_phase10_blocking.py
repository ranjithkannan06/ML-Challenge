"""
Unit tests for Phase 10 multi-view blocking and key extraction logic.
"""

import unittest
from scripts.run_phase10_end_to_end_experiments import (
    extract_blocking_keys,
    get_core_name,
)


class TestPhase10Blocking(unittest.TestCase):

    def test_core_name_extraction(self):
        # Generic descriptor stripping
        self.assertEqual(get_core_name("dominos pizza store"), "dominos pizza")
        self.assertEqual(get_core_name("subway sandwiches restaurant"), "subway sandwiches")
        self.assertEqual(get_core_name("starbucks coffee cafe"), "starbucks")
        # Single token preserved
        self.assertEqual(get_core_name("starbucks"), "starbucks")

    def test_extract_blocking_keys_multiview(self):
        name = "Dominos Pizza Store #104"
        addr = "123 Main Street, Suite 400"
        country = "US"

        keys = extract_blocking_keys(name, addr, country)

        # Must contain exact normalized name
        self.assertIn("B1_exact_name", keys)
        self.assertIn(("US", "dominos pizza store 104"), keys["B1_exact_name"])

        # Must contain two-token prefix
        self.assertIn("B3_prefix_2tokens", keys)
        self.assertIn(("US", "dominos pizza"), keys["B3_prefix_2tokens"])

        # Must contain first token + address number
        self.assertIn("B4_first_token_num", keys)
        self.assertIn(("US", "dominos", "123"), keys["B4_first_token_num"])

        # Must contain core name
        self.assertIn("B2_core_name", keys)

    def test_empty_record_handling(self):
        keys = extract_blocking_keys("", "", "US")
        self.assertEqual(keys, {})

        keys_whitespace = extract_blocking_keys("   ", "   ", "US")
        self.assertEqual(keys_whitespace, {})

    def test_address_number_blocking_key(self):
        name = "Walmart Supercenter"
        addr = "8500 North Central Expressway"
        country = "US"

        keys = extract_blocking_keys(name, addr, country)
        self.assertIn(("US", "walmart", "8500"), keys["B4_first_token_num"])


if __name__ == "__main__":
    unittest.main()
