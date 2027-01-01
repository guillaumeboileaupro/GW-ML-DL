# SPDX-License-Identifier: GPL-3.0-only
"""Group-aware split manifests and train-only preprocessing.

Samples are correlated when they share a simulated universe, a catalogue or
a time/noise realization. No such identifier may occur in two partitions.
Identifiers must be globally unique: a reused local label such as "0" is
treated as the same group and rejected, never silently assumed independent.
"""
from dataclasses import dataclass
import hashlib
import json
from typing import Callable, Sequence, TypeVar

from .contracts import DatasetSplit

SCHEMA = "gw-ml-dl/split-manifest/1"
PARTITIONS = ("train", "validation", "test")
LEVELS = ("universe", "catalog", "realization")
_FIELDS = ("sample_id", *LEVELS, "partition")
Fitted = TypeVar("Fitted")


@dataclass(frozen=True)
class SplitSample:
    """One sample; None states that a universe or catalogue does not apply."""
    sample_id: str
    universe: str | None
    catalog: str | None
    realization: str
    partition: str

    def __post_init__(self) -> None:
        for name in ("sample_id", "realization"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("universe", "catalog"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or a nonempty string")
        if self.partition not in PARTITIONS:
            raise ValueError("partition must be train, validation or test")


@dataclass(frozen=True)
class SplitManifest:
    samples: tuple[SplitSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.samples, tuple) or not all(
                isinstance(s, SplitSample) for s in self.samples):
            raise ValueError("expected a tuple of SplitSample")
        if len({s.sample_id for s in self.samples}) != len(self.samples):
            raise ValueError("duplicate sample identifier")
        if {s.partition for s in self.samples} != set(PARTITIONS):
            raise ValueError("each partition must contain at least one sample")
        for level in LEVELS:
            owner: dict[str, str] = {}
            for sample in self.samples:
                group = getattr(sample, level)
                if group is None:
                    continue
                if owner.setdefault(group, sample.partition) != sample.partition:
                    raise ValueError(f"{level} {group!r} occurs in both "
                                     f"{owner[group]} and {sample.partition}")
            if owner and level != "realization" and any(
                    getattr(s, level) is None for s in self.samples):
                raise ValueError(f"{level} is declared for only part of the samples")

    def sample_ids(self, partition: str) -> tuple[str, ...]:
        if partition not in PARTITIONS:
            raise ValueError("partition must be train, validation or test")
        return tuple(s.sample_id for s in self.samples if s.partition == partition)

    def realization_split(self) -> DatasetSplit:
        """Realization groups in the form used by observation admission."""
        return DatasetSplit(*(tuple(sorted({
            s.realization for s in self.samples if s.partition == partition}))
            for partition in PARTITIONS))

    def to_json(self) -> str:
        """Canonical text, independent of sample order."""
        rows = [{name: getattr(s, name) for name in _FIELDS}
                for s in sorted(self.samples, key=lambda s: s.sample_id)]
        return json.dumps({"schema": SCHEMA, "samples": rows}, sort_keys=True,
                          separators=(",", ":"), ensure_ascii=True)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    @classmethod
    def from_json(cls, text: str) -> "SplitManifest":
        """Reject unknown schemas and missing or additional fields."""
        data = json.loads(text)
        if (not isinstance(data, dict) or set(data) != {"schema", "samples"}
                or data["schema"] != SCHEMA or not isinstance(data["samples"], list)):
            raise ValueError("unsupported split manifest")
        if any(not isinstance(row, dict) or set(row) != set(_FIELDS)
               for row in data["samples"]):
            raise ValueError("unexpected split manifest fields")
        return cls(tuple(SplitSample(**row) for row in data["samples"]))


def fit_on_train(manifest: SplitManifest, sample_ids: Sequence[str], rows: Sequence,
                 fit: Callable[[Sequence], Fitted]) -> Fitted:
    """Call fit(rows) only if every row belongs to the training partition.

    Rows and identifiers are aligned by position; the caller is responsible
    for that alignment. Use the returned object unchanged on other partitions.
    """
    if not isinstance(manifest, SplitManifest):
        raise ValueError("expected SplitManifest")
    identifiers = tuple(sample_ids)
    if not identifiers or len(identifiers) != len(rows):
        raise ValueError("one sample identifier per row is required")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate sample identifier")
    if not set(identifiers) <= set(manifest.sample_ids("train")):
        raise ValueError("preprocessing may only be fitted on training samples")
    return fit(rows)
