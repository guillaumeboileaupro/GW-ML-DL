# SPDX-License-Identifier: GPL-3.0-only
import math
import unittest

from gw_ml_dl.metrics import detection_counts, interval_coverage, psd_log10_metrics, regression_metrics


class MetricTests(unittest.TestCase):
    def test_threshold_tie_and_class_counts(self):
        c = detection_counts([True,False,True,False],[0.8,0.5,0.2,0.1],0.5)
        self.assertEqual((c.true_positive,c.false_positive,c.true_negative,c.false_negative),
                         (1,1,1,1))
        self.assertEqual(c.efficiency, 0.5)
        self.assertEqual(c.false_positive_fraction, 0.5)

    def test_missing_classes_not_zero(self):
        self.assertIsNone(detection_counts([False],[0.1],0.5).efficiency)
        self.assertIsNone(detection_counts([True],[0.9],0.5).false_positive_fraction)

    def test_regression(self):
        m = regression_metrics([1,3],[2,1])
        self.assertEqual(m.count, 2)
        self.assertAlmostEqual(m.bias, -0.5)
        self.assertAlmostEqual(m.rmse, math.sqrt(2.5))

    def test_large_values(self):
        m = regression_metrics([0,0],[1e300,-1e300])
        self.assertEqual(m.bias, 0)
        self.assertAlmostEqual(m.rmse/1e300, 1)
        m = regression_metrics([0,0],[1e-300,1e-300])
        self.assertAlmostEqual(m.rmse/1e-300, 1)

    def test_log_psd(self):
        m = psd_log10_metrics([1e-45,1e-40],[1e-44,1e-41])
        self.assertAlmostEqual(m.bias, 0)
        self.assertAlmostEqual(m.rmse, 1)

    def test_interval_coverage(self):
        c = interval_coverage([1,2,5],[1,1,2],[1,3,4])
        self.assertEqual(c.covered, 2)
        self.assertEqual(c.count,3)
        self.assertAlmostEqual(c.fraction, 2/3)

    def test_invalid(self):
        for test in (
            lambda: detection_counts([],[],0),
            lambda: detection_counts([True],[math.nan],0),
            lambda: detection_counts([True],[1,2],0),
            lambda: regression_metrics([],[]),
            lambda: regression_metrics([math.inf],[0]),
            lambda: regression_metrics([1],[1,2]),
            lambda: psd_log10_metrics([0],[1]),
            lambda: interval_coverage([1],[2],[1]),
            lambda: interval_coverage([],[],[]),
        ):
            with self.subTest(test=test), self.assertRaises(ValueError):
                test()
