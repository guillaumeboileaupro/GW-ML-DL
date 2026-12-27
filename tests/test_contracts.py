# SPDX-License-Identifier: GPL-3.0-only
import unittest

from gw_ml_dl.contracts import DatasetSplit

class ContractTests(unittest.TestCase):
    def test_independent_groups(self):
        split = DatasetSplit(("a",), ("b",), ("c",))
        self.assertEqual(split.test, ("c",))

    def test_overlapping_groups(self):
        with self.assertRaises(ValueError):
            DatasetSplit(("a",), ("b",), ("a",))

    def test_empty_split(self):
        with self.assertRaises(ValueError):
            DatasetSplit(("a",), (), ("c",))
