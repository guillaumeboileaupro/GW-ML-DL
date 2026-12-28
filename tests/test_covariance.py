# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from gw_ml_dl.covariance import (
    Mixture, averaged_csd, calibration_radius, hermitian_features, simulate_mixtures,
)
from gw_ml_dl.sklearn_covariance import evaluate_mixtures


def example():
    axis = FrequencyAxis((1., 2.))
    a = SpectralMatrix(axis, ("a", "b"), "strain", np.stack((np.eye(2), np.eye(2))))
    b = SpectralMatrix(axis, ("a", "b"), "strain",
                       np.array([[[1, 1j], [-1j, 1]], [[2, -1j], [1j, 2]]]))
    return Mixture(("noise", "signal"), (a, b))


class CovarianceTests(unittest.TestCase):
    def test_features_preserve_frobenius_norm_and_phase(self):
        basis = example().normalized_basis(example())
        features = hermitian_features(basis)
        np.testing.assert_allclose(np.sum(features**2, axis=1),
                                   np.sum(np.abs(basis)**2, axis=(1, 2, 3)))
        self.assertFalse(np.array_equal(hermitian_features(basis),
                                       hermitian_features(basis.conj())))
        np.testing.assert_array_equal(hermitian_features(basis, diagonal_only=True),
                                      hermitian_features(basis.conj(), diagonal_only=True))

    def test_wishart_expectation_and_psd(self):
        basis = example().normalized_basis(example())
        c = basis.sum(axis=0)
        estimate = averaged_csd(c, 12000, np.random.default_rng(2026))
        np.testing.assert_allclose(estimate, c, atol=0.025, rtol=0)
        self.assertGreaterEqual(np.linalg.eigvalsh(estimate).min(), 0.)
        with self.assertRaises(ValueError):
            averaged_csd(-c, 5, np.random.default_rng(1))

    def test_split_streams_and_calibration(self):
        m = example()
        a, b = np.random.SeedSequence(8).spawn(2)
        first = simulate_mixtures(m, m, 3, a, 16, (0.25, 2.5))
        again = simulate_mixtures(m, m, 3, a, 16, (0.25, 2.5))
        other = simulate_mixtures(m, m, 3, b, 16, (0.25, 2.5))
        np.testing.assert_array_equal(first.measured, again.measured)
        self.assertFalse(set(first.identifiers) & set(other.identifiers))
        self.assertFalse(np.array_equal(first.measured, other.measured))
        errors = np.arange(10.)[:, None]
        np.testing.assert_array_equal(calibration_radius(errors, errors * 0, 0.8), [8.])
        with self.assertRaises(ValueError):
            calibration_radius(errors[:4], errors[:4] * 0, 0.9)

    def test_fit_and_independent_transfer(self):
        m = example()
        original = m.components[1]
        shifted = Mixture(m.names, (m.components[0], SpectralMatrix(
            original.frequencies, original.channels, original.amplitude_unit,
            original.values.conj())))
        score = evaluate_mixtures(m, shifted, ("signal",), seed=12,
                                  counts=(64, 24, 24, 24), averages=64)
        self.assertEqual(score["features"]["full"]["rank"], 2)
        for feature in score["features"].values():
            for case in feature["cases"].values():
                for model in case.values():
                    self.assertTrue(np.isfinite(model["noise_csd_rmse"]))
                    for p in model["components"].values():
                        self.assertTrue(0 <= p["coverage_90"] <= 1)
