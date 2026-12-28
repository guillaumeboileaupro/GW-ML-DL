# SPDX-License-Identifier: GPL-3.0-only
"""Shared scikit-learn benchmark protocol for detector-owned CSD mixtures."""

import warnings

import numpy as np
from scipy.optimize import lsq_linear
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .contracts import DatasetSplit
from .covariance import Mixture, calibration_radius, hermitian_features, simulate_mixtures
from .metrics import interval_coverage, regression_metrics


def evaluate_mixtures(nominal: Mixture, shifted: Mixture, signal_names: tuple[str, ...],
                      seed: int = 2026, counts: tuple[int, ...] = (512, 128, 128, 128),
                      averages: int = 48, bounds: tuple[float, float] = (0.25, 2.5)) -> dict:
    """Fit nominal full/diagonal CSD estimators and score independent transfers.

    Validation is used exclusively for split-conformal marginal calibration.
    The shift has a different transfer function and its own random stream.
    Both ML models and bounded least squares see the same nominal whitening,
    features and prior bounds. The LS objective is Frobenius, not the
    exact complex-Wishart likelihood.
    """
    if len(counts) != 4 or counts[1] < 9:
        raise ValueError("train/calibration/test/shift counts; calibration >= 9")
    signal = np.array([name in signal_names for name in nominal.names])
    if not signal.any() or signal.all() or set(signal_names) != set(np.array(nominal.names)[signal]):
        raise ValueError("declare a nonempty proper subset of signal components")
    streams = np.random.SeedSequence(seed).spawn(4)
    train, calibration, test, shift = [
        simulate_mixtures(m, nominal, n, s, averages, bounds)
        for m, n, s in zip((nominal, nominal, nominal, shifted), counts, streams, strict=True)
    ]
    DatasetSplit(train.identifiers, calibration.identifiers,
                 test.identifiers + shift.identifiers)
    result = {"seed": seed, "counts": counts, "averages": averages,
              "bounds": bounds, "features": {}}
    nominal_basis = train.basis
    for name, diagonal in (("full", False), ("diagonal", True)):
        def features(data):
            return hermitian_features(data.measured, diagonal_only=diagonal)

        design = hermitian_features(nominal_basis, diagonal_only=diagonal).T
        singular = np.linalg.svd(design, compute_uv=False)
        rank = int(np.linalg.matrix_rank(design))
        condition = float(singular[0] / singular[-1]) if rank == design.shape[1] else None
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=2.)),
            "mlp": make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(32, 16), solver="lbfgs", alpha=0.1,
                max_iter=500, tol=1e-4, random_state=seed)),
        }
        convergence = {}
        for key, model in models.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(features(train), train.coefficients)
            convergence[key] = not any(issubclass(w.category, ConvergenceWarning)
                                       for w in caught)
            for warning in caught:
                if not issubclass(warning.category, ConvergenceWarning):
                    warnings.warn(str(warning.message), warning.category, stacklevel=2)

        def predict(data):
            inputs = features(data)
            fitted = [lsq_linear(design, row, bounds=bounds) for row in inputs]
            if not all(item.success for item in fitted):
                raise RuntimeError("bounded least squares failed")
            raw = {"bounded_ls": np.stack([item.x for item in fitted]),
                   **{key: model.predict(inputs) for key, model in models.items()}}
            return {key: (np.clip(value, *bounds),
                          float(np.mean((value < bounds[0]) | (value > bounds[1]))))
                    for key, value in raw.items()}

        radii = {key: calibration_radius(calibration.coefficients, x)
                 for key, (x, _) in predict(calibration).items()}
        cases = {}
        for case, data in (("test", test), ("transfer_shift", shift)):
            scores = {}
            n = ~signal
            truth_noise = np.einsum("nk,kfij->nfij", data.coefficients[:, n], data.basis[n])
            truth_signal = np.einsum("nk,kfij->nfij", data.coefficients[:, signal], data.basis[signal])
            for key, (x, clipped) in predict(data).items():
                lower = np.maximum(bounds[0], x - radii[key])
                upper = np.minimum(bounds[1], x + radii[key])
                noise = np.einsum("nk,kfij->nfij", x[:, n], nominal_basis[n])
                signal_csd = np.einsum("nk,kfij->nfij", x[:, signal], nominal_basis[signal])
                delta = noise - truth_noise
                scores[key] = {
                    "components": {p: {
                        **vars(regression_metrics(data.coefficients[:, j], x[:, j])),
                        "coverage_90": interval_coverage(data.coefficients[:, j],
                                                         lower[:, j], upper[:, j]).fraction,
                        "mean_interval_width": float(np.mean(upper[:, j] - lower[:, j])),
                    } for j, p in enumerate(nominal.names)},
                    "noise_csd_rmse": float(np.sqrt(np.mean(np.abs(delta)**2))),
                    "signal_csd_rmse": float(np.sqrt(np.mean(np.abs(signal_csd - truth_signal)**2))),
                    "last_channel_noise_psd_rmse": float(np.sqrt(np.mean(delta[..., -1, -1].real**2))),
                    "raw_outside_bounds_fraction": clipped,
                }
            cases[case] = scores
        result["features"][name] = {
            "rank": rank, "condition_number": condition, "convergence": convergence,
            "cases": cases,
        }
    return result
