# SPDX-License-Identifier: GPL-3.0-only
"""Framework-neutral complex CSD mixture datasets and spectral features."""

from dataclasses import dataclass

import numpy as np

from gw_core.spectral_matrix import SpectralMatrix


@dataclass(frozen=True, eq=False)
class Mixture:
    """Independent positive-power components with a common spectral contract."""

    names: tuple[str, ...]
    components: tuple[SpectralMatrix, ...]

    def __post_init__(self):
        if (not self.components or len(self.names) != len(self.components)
                or len(set(self.names)) != len(self.names)
                or any(not isinstance(n, str) or not n.strip() for n in self.names)
                or any(not isinstance(s, SpectralMatrix) for s in self.components)):
            raise ValueError("nonempty uniquely named spectral components required")
        first = self.components[0]
        if first.frequencies.frequencies_hz[0] <= 0:
            raise ValueError("proper complex draws require positive interior frequencies")
        for item in self.components:
            if (item.frequencies != first.frequencies or item.channels != first.channels
                    or item.amplitude_unit != first.amplitude_unit):
                raise ValueError("component grids, channels and units must match")

    @property
    def reference_scale(self) -> np.ndarray:
        """Fixed nominal ASD per frequency/channel, independent of latent targets."""
        power = sum(np.diagonal(s.values, axis1=1, axis2=2).real
                    for s in self.components)
        if not np.isfinite(power).all() or np.any(power <= 0):
            raise ValueError("nominal total autos must be positive and finite")
        return np.sqrt(power)

    def normalized_basis(self, reference: "Mixture") -> np.ndarray:
        """Whiten with the nominal reference, even for shifted configurations."""
        x, y = self.components[0], reference.components[0]
        if (self.names != reference.names or x.frequencies != y.frequencies
                or x.channels != y.channels or x.amplitude_unit != y.amplitude_unit):
            raise ValueError("reference mixture does not match labels and metadata")
        scale = reference.reference_scale
        basis = np.stack([s.values for s in self.components])
        return basis / scale[None, :, :, None] / scale[None, :, None, :]


def hermitian_features(csd: np.ndarray, *, diagonal_only: bool = False) -> np.ndarray:
    """Real vectorization: full features preserve the Hermitian Frobenius norm."""
    c = np.asarray(csd)
    if c.ndim < 3 or not c.size or c.shape[-1] != c.shape[-2] or not np.isfinite(c).all():
        raise ValueError("expected finite (..., frequency, channel, channel) matrices")
    if not np.allclose(c, c.conj().swapaxes(-1, -2), rtol=1e-12, atol=1e-14):
        raise ValueError("expected Hermitian normalized covariance")
    auto = np.diagonal(c, axis1=-2, axis2=-1).real
    if diagonal_only:
        return auto.reshape(*c.shape[:-3], -1)
    i, j = np.triu_indices(c.shape[-1], 1)
    cross = c[..., i, j]
    features = np.concatenate((auto, np.sqrt(2) * cross.real,
                               np.sqrt(2) * cross.imag), axis=-1)
    return features.reshape(*c.shape[:-3], -1)


def averaged_csd(covariance: np.ndarray, averages: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Mean of independent proper complex outer products at interior bins.

    Input is a dimensionless, nominally whitened CSD (frequency, channel,
    channel). This is a finite complex Wishart spectral experiment, not a
    time series or an overlapping Welch window. Cross phase is retained.
    """
    c = np.asarray(covariance)
    if (type(averages) is not int or averages < 1 or c.ndim != 3
            or not c.size or c.shape[-1] != c.shape[-2] or not np.isfinite(c).all()
            or not isinstance(rng, np.random.Generator)):
        raise ValueError("invalid covariance, average count or random generator")
    scale = np.max(np.abs(c), axis=(-1, -2))
    scale = np.where(scale > 0, scale, 1.)
    scaled = c / scale[:, None, None]
    if not np.allclose(scaled, scaled.conj().swapaxes(-1, -2),
                       rtol=0, atol=1e-12):
        raise ValueError("covariance must be Hermitian")
    eigenvalues, vectors = np.linalg.eigh((scaled + scaled.conj().swapaxes(-1, -2)) / 2)
    if np.min(eigenvalues) < -1e-12:
        raise ValueError("covariance must be positive semidefinite")
    factor = vectors * np.sqrt(np.maximum(eigenvalues, 0) * scale[:, None])[:, None, :]
    shape = (c.shape[0], averages, c.shape[1])
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    draws = np.einsum("fij,fkj->fki", factor, z)
    return np.einsum("fki,fkj->fij", draws, draws.conj()) / averages


@dataclass(frozen=True, eq=False)
class MixtureDraws:
    basis: np.ndarray
    measured: np.ndarray
    coefficients: np.ndarray
    identifiers: tuple[str, ...]


def simulate_mixtures(mixture: Mixture, reference: Mixture, count: int,
                      stream: np.random.SeedSequence, averages: int,
                      bounds: tuple[float, float]) -> MixtureDraws:
    """Sample independent coefficient vectors and Gaussian observations."""
    low, high = bounds
    if (type(count) is not int or count < 1 or not 0 <= low < high
            or not np.isfinite([low, high]).all()
            or not isinstance(stream, np.random.SeedSequence)):
        raise ValueError("invalid mixture count, prior bounds or random stream")
    basis = mixture.normalized_basis(reference)
    rng = np.random.default_rng(stream)
    coefficients = rng.uniform(low, high, (count, len(mixture.names)))
    truth = np.einsum("nk,kfij->nfij", coefficients, basis)
    measured = np.stack([averaged_csd(c, averages, rng) for c in truth])
    group = f"{stream.entropy}:{stream.spawn_key}"
    return MixtureDraws(basis, measured, coefficients,
                        tuple(f"{group}:{i}" for i in range(count)))


def calibration_radius(truth: np.ndarray, estimate: np.ndarray,
                       coverage: float = 0.9) -> np.ndarray:
    """Split-conformal marginal absolute-residual radii on independent calibration.

    The finite-sample quantile is ceil((n+1)*coverage), one-based. No joint
    coverage or transfer to a shifted distribution is guaranteed.
    """
    if (truth.ndim != 2 or truth.shape != estimate.shape or not len(truth)
            or not np.isfinite(truth).all() or not np.isfinite(estimate).all()
            or not 0 < coverage < 1):
        raise ValueError("invalid aligned calibration arrays or coverage")
    rank = int(np.ceil((len(truth) + 1) * coverage))
    if rank > len(truth):
        raise ValueError("calibration sample too small for finite requested radius")
    return np.sort(np.abs(truth - estimate), axis=0)[rank - 1]
