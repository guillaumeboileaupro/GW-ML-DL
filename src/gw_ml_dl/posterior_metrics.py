# SPDX-License-Identifier: GPL-3.0-only
"""Diagnostics for held-out predictive draws; no claim of posterior calibration."""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class DrawRank:
    below: int
    equal: int
    total: int

    def randomized_rank(self, tie_index: int) -> int:
        """Choose an integer uniformly from 0..equal externally.

        For exchangeable truth and predictive draws, ranks are discrete
        uniform on 0..total. The caller supplies independent random ties.
        """
        if type(tie_index) is not int or not 0 <= tie_index <= self.equal:
            raise ValueError("tie index must lie in the inclusive tie range")
        return self.below+tie_index


def draw_rank(truth: float, draws: Iterable[float]) -> DrawRank:
    """Finite-sample rank counts with explicit treatment of exact ties."""
    if not isfinite(truth):
        raise ValueError("truth must be finite")
    below = equal = total = 0
    for value in draws:
        if not isfinite(value):
            raise ValueError("draws must be finite")
        below += value < truth
        equal += value == truth
        total += 1
    if not total:
        raise ValueError("at least one draw required")
    return DrawRank(below,equal,total)


def rank_histogram(ranks: Iterable[int], draws_per_case: int) -> tuple[int,...]:
    """Integer histogram, retaining boundary ranks and testing count closure."""
    if type(draws_per_case) is not int or draws_per_case < 1:
        raise ValueError("draws per case must be positive")
    counts = [0]*(draws_per_case+1)
    for rank in ranks:
        if type(rank) is not int or not 0 <= rank <= draws_per_case:
            raise ValueError("rank outside discrete domain")
        counts[rank] += 1
    return tuple(counts)
