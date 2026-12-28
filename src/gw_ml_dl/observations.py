# SPDX-License-Identifier: GPL-3.0-only
"""Observation admission contract for detector-specific scientific training.

An analyst supplies an externally reviewed mapping of data checksums to
qualification-evidence checksums. A dataset cannot qualify itself merely
by declaring a status. This module checks metadata and admission, not
instrument physics or the contents of the evidence.
"""
from dataclasses import dataclass
from math import isfinite
import re
from typing import Mapping, Sequence

from .contracts import DatasetSplit


def _sha256(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


@dataclass(frozen=True)
class Observation:
    data_sha256: str
    evidence_sha256: str
    realization_group: str
    observable: str
    spectral_kind: str
    calibration_id: str
    model_id: str
    configuration_id: str
    channel_basis: str
    sample_rate_hz: float
    sample_count: int
    frequency_band_hz: tuple[float, float]
    window: str
    segment_samples: int
    overlap_samples: int

    def __post_init__(self):
        if not (_sha256(self.data_sha256) and _sha256(self.evidence_sha256)):
            raise ValueError("data and evidence SHA-256 digests required")
        identifiers = (self.realization_group, self.calibration_id, self.model_id,
                       self.configuration_id, self.channel_basis)
        if any(not isinstance(s, str) or not s.strip() for s in identifiers):
            raise ValueError("observation identifiers and calibration are required")
        if self.observable not in ("strain", "fractional_frequency"):
            raise ValueError("expected calibrated interferometer observable")
        if self.spectral_kind not in ("time_series", "periodogram", "welch_csd"):
            raise ValueError("observations must be sampled data, not theoretical PSDs")
        if (type(self.sample_count) is not int or self.sample_count < 2
                or not isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0):
            raise ValueError("invalid sampling")
        low, high = self.frequency_band_hz
        if not (isfinite(low) and isfinite(high) and 0 <= low < high <= self.sample_rate_hz/2):
            raise ValueError("invalid modeled band")
        if (type(self.segment_samples) is not int or type(self.overlap_samples) is not int):
            raise ValueError("segment and overlap must be integer sample counts")
        if self.spectral_kind == "time_series":
            if self.window != "none" or self.segment_samples != 0 or self.overlap_samples != 0:
                raise ValueError("untransformed samples have no spectral window or segment")
        elif (self.window not in ("boxcar", "hann")
              or not 2 <= self.segment_samples <= self.sample_count
              or not 0 <= self.overlap_samples < self.segment_samples):
            raise ValueError("invalid spectral estimator metadata")
        elif self.spectral_kind == "periodogram" and (
                self.segment_samples != self.sample_count or self.overlap_samples != 0):
            raise ValueError("periodogram requires one full-record segment")


def admit_observations(observations: Sequence[Observation], split: DatasetSplit, *,
                       expected_observable: str,
                       approved_evidence: Mapping[str, str]) -> None:
    """Reject unreviewed artifacts and mismatched or leaking group assignments.

    Evidence mapping is supplied independently of the dataset manifest.
    The caller must separately verify file checksums and evidence contents.
    """
    if expected_observable not in ("strain", "fractional_frequency"):
        raise ValueError("expected explicit detector observable")
    if not isinstance(split, DatasetSplit):
        raise ValueError("expected DatasetSplit")
    seen_data = set()
    groups = set()
    for item in observations:
        if not isinstance(item, Observation) or item.observable != expected_observable:
            raise ValueError("incompatible observation")
        if item.data_sha256 in seen_data:
            raise ValueError("duplicate observation data")
        if approved_evidence.get(item.data_sha256) != item.evidence_sha256:
            raise ValueError("observation lacks independently approved qualification evidence")
        seen_data.add(item.data_sha256)
        groups.add(item.realization_group)
    if groups != set(split.train + split.validation + split.test):
        raise ValueError("observed realization groups do not match split manifest")
