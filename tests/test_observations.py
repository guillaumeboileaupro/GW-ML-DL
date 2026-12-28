# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.observations import Observation, admit_observations


class TestObservationAdmission(unittest.TestCase):
    def setUp(self):
        self.items = [
            Observation(char*64, "f"*64, char, "strain", "periodogram", "strain-cal",
                        "ET-D", "triangle", "ET1-ET2-ET3", 256., 16384, (3., 100.),
                        "boxcar", 16384, 0)
            for char in "abc"
        ]
        self.split = DatasetSplit(("a",), ("b",), ("c",))
        self.evidence = {v.data_sha256: v.evidence_sha256 for v in self.items}

    def test_explicit_approval(self):
        admit_observations(self.items, self.split, expected_observable="strain",
                           approved_evidence=self.evidence)
        with self.assertRaises(ValueError):
            admit_observations(self.items, self.split, expected_observable="strain",
                               approved_evidence={})
        with self.assertRaises(ValueError):
            admit_observations(self.items, self.split, expected_observable="fractional_frequency",
                               approved_evidence=self.evidence)
    
    def test_invalid_spectral_inputs(self):
        for changes in ({"spectral_kind": "theoretical_psd"}, {"observable": "seismic_velocity"},
                        {"frequency_band_hz": (3., 129.)}, {"segment_samples": 8192}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.items[0], **changes)
    
    def test_duplicate_and_missing_groups(self):
        for items in (self.items + [self.items[0]], self.items[:-1]):
            with self.assertRaises(ValueError):
                admit_observations(items, self.split, expected_observable="strain",
                                   approved_evidence=self.evidence)
