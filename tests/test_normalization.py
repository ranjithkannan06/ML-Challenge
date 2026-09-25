"""
Unit tests for text and entity normalization module.
Tests legal suffix stripping, multilingual transliteration, address expansion,
number extraction, and blocking key generation.
"""

import unittest
from src.business_entity_resolution.normalization import (
    extract_address_numbers,
    extract_blocking_keys,
    normalize_address,
    normalize_business_name,
)


class TestNormalization(unittest.TestCase):

    def test_legal_suffix_stripping(self):
        cases = [
            ("Apex Solutions, Inc.", "apex solutions"),
            ("Zephay Labs LLC", "zephay labs"),
            ("Vision Partners Corp", "vision partners"),
            ("Tata Motors Private Limited", "tata motors"),
            ("Tata Motors Pvt. Ltd.", "tata motors"),
            ("Marina Ecole France SARL", "marina ecole france"),
            ("Global Services GmbH", "global"),
        ]
        for raw, expected in cases:
            self.assertEqual(normalize_business_name(raw), expected)

    def test_multilingual_transliteration(self):
        # Hindi / Devanagari
        hindi_name = "राम मार्केटिंग प्राइवेट लिमिटेड"
        norm = normalize_business_name(hindi_name)
        # Should transliterate to latin and strip private limited
        self.assertIn("raam", norm)
        self.assertIn("maarketti", norm)
        # Should NOT contain non-ASCII characters
        self.assertTrue(all(ord(c) < 128 for c in norm))

        # French accents
        french_name = "Électricité de France SA"
        norm_fr = normalize_business_name(french_name)
        self.assertEqual(norm_fr, "electricite de france")

    def test_ampersand_and_punctuation(self):
        raw = "Barnes & Noble, Booksellers -- #1"
        norm = normalize_business_name(raw)
        self.assertEqual(norm, "barnes and noble booksellers 1")

    def test_token_sorting(self):
        name1 = "Holloway Peak Seafood Inc"
        name2 = "Seafood Peak Holloway Corp"
        self.assertEqual(
            normalize_business_name(name1, sort_tokens=True),
            normalize_business_name(name2, sort_tokens=True)
        )

    def test_address_normalization(self):
        addr = "100 Main St., Ste. 4, Tyler, TX"
        norm = normalize_address(addr)
        self.assertEqual(norm, "100 main street suite 4 tyler tx")

    def test_extract_address_numbers(self):
        addr = "2621 Cotten Road, Apt 11, Tyler, TX 75701"
        numbers = extract_address_numbers(addr)
        self.assertIn("2621", numbers)
        self.assertIn("11", numbers)
        self.assertIn("75701", numbers)

    def test_extract_blocking_keys(self):
        keys = extract_blocking_keys("Apex Solutions Inc", "100 Main St", "US")
        self.assertEqual(len(keys), 5)
        self.assertTrue(keys[0].startswith("US|"))
        self.assertIn("apex solutions", keys[0])


if __name__ == "__main__":
    unittest.main()
