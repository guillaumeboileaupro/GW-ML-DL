# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic learning-evaluation fixture with machine-readable evidence.

    python -m gw_ml_dl.evaluation_evidence OUTPUT_DIRECTORY [--seed SEED]

A synthetic numerical fixture for notebooks. Two spectral shapes are mixed in
three abstract channels. It contains no detector, source or trained
deep-learning model, and its scores say nothing about a real analysis.
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix

from .covariance import Mixture, calibration_radius, hermitian_features, simulate_mixtures
from .metrics import interval_coverage, psd_log10_metrics, regression_metrics
from .posterior_metrics import draw_rank, rank_histogram
from .splits import SplitManifest, SplitSample, fit_on_train

SCHEMA = "gw-ml-dl/evaluation-evidence/1"
AXIS = FrequencyAxis(tuple(float(f) for f in range(1, 9)))
CHANNELS, COMPONENTS = ("a", "b", "c"), ("flat", "red")
COUNTS = {"train": 256, "validation": 200, "test": 200, "shift": 200}
AVERAGES, BOUNDS, COVERAGE, RIDGE = 128, (.5, 2.), .9, 1e-3
RANK_CASES, RANK_DRAWS, RANK_GROUP = 2000, 19, 4  # 20 ranks in 5 groups
# Acceptance limits, chosen before evaluation: binary64 identities, and five
# standard errors for sampled statistics. The chi-square limit is the 1e-6
# upper quantile for 4 degrees of freedom.
ROUNDOFF, STANDARD_ERRORS, CHI_SQUARE_4 = 1e-10, 5., 33.38


def mixture(*, shifted: bool = False) -> Mixture:
    """Independent flat noise and one coherent red mode; the shift changes its phase."""
    f = np.array(AXIS.frequencies_hz)
    flat = np.broadcast_to(np.diag([1., 1.5, .7]), (len(f), 3, 3))
    phase = np.array([0., .1, -.2]) if not shifted else np.array([0., -.15, .1])
    mode = (2/f[:, None])*np.array([1., .8, -.6])*np.exp(-2j*np.pi*f[:, None]*phase)
    return Mixture(COMPONENTS, tuple(SpectralMatrix(AXIS, CHANNELS, "arbitrary", c) for c in (
        flat, mode[:, :, None]*mode[:, None, :].conj())))


def _fit(rows):
    """Train-only standardization and closed-form ridge regression."""
    x, y = (np.stack(v) for v in zip(*rows))
    center, scale, target = x.mean(axis=0), x.std(axis=0), y.mean(axis=0)
    z = (x-center)/scale
    weight = np.linalg.solve(z.T @ z+RIDGE*len(z)*np.eye(z.shape[1]), z.T @ (y-target))
    return lambda features: (features-center)/scale @ weight+target


def _rejected(action):
    try:
        action()
    except ValueError:
        return 0.
    return 1.


def _rank_chi_square(rng, width):
    """Rank uniformity of a Gaussian posterior whose width is scaled."""
    ranks = []
    for _ in range(RANK_CASES):
        truth = rng.standard_normal()
        data = truth+rng.standard_normal()
        draws = data/2+width*sqrt(.5)*rng.standard_normal(RANK_DRAWS)
        ranks.append(draw_rank(float(truth), draws.tolist()).randomized_rank(0))
    histogram = np.array(rank_histogram(ranks, RANK_DRAWS))
    grouped = histogram.reshape(-1, RANK_GROUP).sum(axis=1)
    expected = RANK_CASES/len(grouped)
    return histogram, float(np.sum((grouped-expected)**2/expected))


def build(seed: int):
    """Return (content by file name, evidence dictionary)."""
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("nonnegative integer seed below 2^53 required")
    nominal = mixture()
    *streams, rank_stream = np.random.SeedSequence(seed).spawn(len(COUNTS)+1)
    draws = {name: simulate_mixtures(mixture(shifted=name == "shift"), nominal, count, stream,
                                     AVERAGES, BOUNDS)
             for (name, count), stream in zip(COUNTS.items(), streams, strict=True)}
    partition = {"shift": "test"}
    samples = tuple(SplitSample(f"{name}-{i:04d}", f"universe-{name}-{i//4}", None, group,
                                partition.get(name, name))
                    for name, d in draws.items() for i, group in enumerate(d.identifiers))
    manifest = SplitManifest(samples)
    identifiers = [f"train-{i:04d}" for i in range(COUNTS["train"])]
    leaking = samples[:-1]+(SplitSample(samples[-1].sample_id, samples[0].universe, None,
                                        samples[-1].realization, "test"),)

    truth = {k: np.einsum("nk,kfij->nfij", d.coefficients, d.basis) for k, d in draws.items()}
    residual = draws["test"].measured-truth["test"]
    auto = np.einsum("nfii->nfi", truth["test"]).real
    # Var |C_ij| = S_ii S_jj / averages for a complex Wishart mean.
    scaled = residual/np.sqrt(auto[..., :, None]*auto[..., None, :]/AVERAGES)
    bias = float(np.max(np.abs(scaled.mean(axis=(0, 1))))
                 * sqrt(scaled.shape[0]*scaled.shape[1]))
    vector = hermitian_features(draws["test"].measured)
    norm = np.sum(np.abs(draws["test"].measured)**2, axis=(1, 2, 3))

    checks = {
        "feature_norm_error": (float(np.max(np.abs(np.sum(vector**2, axis=1)/norm-1))), ROUNDOFF),
        "measured_csd_bias_max_standard_errors": (bias, STANDARD_ERRORS),
        "shared_universe_accepted": (_rejected(lambda: SplitManifest(leaking)), 0.),
        "fit_outside_training_accepted": (_rejected(lambda: fit_on_train(
            manifest, ["test-0000"], [0.], lambda rows: rows)), 0.),
    }
    spread = sqrt(COVERAGE*(1-COVERAGE)*(1/COUNTS["validation"]+1/COUNTS["test"]))
    metrics, arrays = {}, {f"{k}_coefficients": d.coefficients for k, d in draws.items()}
    for name, diagonal in (("full", False), ("diagonal", True)):
        x = {k: hermitian_features(d.measured, diagonal_only=diagonal) for k, d in draws.items()}
        # Per-feature standardization is fitted on training rows only.
        predict = fit_on_train(manifest, identifiers,
                               list(zip(x["train"], draws["train"].coefficients)), _fit)
        estimate = {k: predict(v) for k, v in x.items()}
        radius = calibration_radius(draws["validation"].coefficients, estimate["validation"], COVERAGE)
        metrics[name] = {}
        for case in ("test", "shift"):
            y, p = draws[case].coefficients, estimate[case]
            arrays[f"{name}_{case}_estimates"] = p
            metrics[name][case] = {c: {
                **vars(regression_metrics(y[:, j].tolist(), p[:, j].tolist())),
                "coverage_90": interval_coverage(y[:, j].tolist(), (p[:, j]-radius[j]).tolist(),
                                                 (p[:, j]+radius[j]).tolist()).fraction}
                for j, c in enumerate(COMPONENTS)}
        checks[f"{name}_coverage_max_standard_errors"] = (max(
            abs(m["coverage_90"]-COVERAGE)/spread for m in metrics[name]["test"].values()),
            STANDARD_ERRORS)
    mean = draws["train"].coefficients.mean(axis=0)
    y = draws["test"].coefficients
    metrics["constant_baseline"] = {"test": {c: vars(regression_metrics(
        y[:, j].tolist(), [float(mean[j])]*len(y))) for j, c in enumerate(COMPONENTS)}}
    worst = max(metrics["full"]["test"][c]["rmse"]/metrics["constant_baseline"]["test"][c]["rmse"]
                for c in COMPONENTS)
    checks["full_to_constant_rmse_ratio"] = (worst, .5)
    psd = psd_log10_metrics(auto[:, :, 0].ravel().tolist(),
                            (10*auto[:, :, 0]).ravel().tolist())
    checks["log_psd_decade_error"] = (abs(psd.bias-1)+abs(psd.rmse-1), ROUNDOFF)

    rng = np.random.Generator(np.random.PCG64(rank_stream))
    histogram, exact = _rank_chi_square(rng, 1.)
    narrow_histogram, narrow = _rank_chi_square(rng, .7)
    checks["posterior_rank_chi_square"] = (exact, CHI_SQUARE_4)
    arrays.update(posterior_ranks=histogram, narrow_posterior_ranks=narrow_histogram)
    config = {"seed": seed, "rng": "PCG64/SeedSequence.spawn", "counts": COUNTS,
              "averages": AVERAGES, "coefficient_bounds": list(BOUNDS), "ridge": RIDGE,
              "components": list(COMPONENTS), "channels": list(CHANNELS),
              "frequency_hz": list(AXIS.frequencies_hz), "rank_cases": RANK_CASES,
              "rank_draws": RANK_DRAWS, "split_manifest_sha256": manifest.sha256}
    measurements = {"metrics": metrics, "narrow_posterior_rank_chi_square": narrow}
    return {"evaluation.npz": arrays}, _evidence(config, checks, measurements)


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _evidence(config, checks, measurements):
    evidence = {
        "schema": SCHEMA, "qualification": "numerical fixture", "configuration": config,
        "configuration_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "environment": {**{name: _version(name) for name in ("gw-ml-dl", "gw-core")},
                        "numpy": np.__version__,
                        "python": platform.python_version(), "machine": platform.machine()},
        "checks": {name: {"value": value, "limit": limit, "passed": bool(value <= limit)}
                   for name, (value, limit) in checks.items()},
        "measurements": measurements,
    }
    evidence["passed"] = all(c["passed"] for c in evidence["checks"].values())
    return evidence


def write(directory: Path, seed: int) -> dict:
    """Write into a new directory; an existing one is never modified."""
    files, evidence = build(seed)
    directory = Path(directory)
    directory.mkdir(parents=True)
    evidence["files_sha256"] = {}
    for name, content in files.items():
        np.savez(directory/name, **content)
        evidence["files_sha256"][name] = hashlib.sha256((directory/name).read_bytes()).hexdigest()
    (directory/"evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="ascii")
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args(argv)
    evidence = write(args.directory, args.seed)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
