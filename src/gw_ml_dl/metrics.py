# SPDX-License-Identifier: GPL-3.0-only
"""Framework-independent evaluation on aligned held-out observations."""
from dataclasses import dataclass
from math import hypot, isfinite, log10, sqrt
from typing import Iterable


@dataclass(frozen=True)
class DetectionCounts:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @property
    def efficiency(self) -> float | None:
        n = self.true_positive+self.false_negative
        return self.true_positive/n if n else None

    @property
    def false_positive_fraction(self) -> float | None:
        n = self.false_positive+self.true_negative
        return self.false_positive/n if n else None


def detection_counts(
    labels: Iterable[bool], scores: Iterable[float], threshold: float,
) -> DetectionCounts:
    """Positive if score >= threshold. False positive fraction is not a time rate.

    Undefined class-conditional fractions are None, not zero. Each row is
    an evaluation observation; uncertainty requires accounting for groups.
    """
    if not isfinite(threshold):
        raise ValueError("threshold must be finite")
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores, strict=True):
        if not isinstance(label, bool) or not isfinite(score):
            raise ValueError("expected boolean labels and finite scores")
        if score >= threshold:
            if label:
                tp += 1
            else:
                fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    if tp+fp+tn+fn == 0:
        raise ValueError("evaluation set cannot be empty")
    return DetectionCounts(tp, fp, tn, fn)


@dataclass(frozen=True)
class RegressionMetrics:
    count: int
    bias: float
    rmse: float


def _regression_errors(errors: Iterable[float]) -> RegressionMetrics:
    # Scaled norm accumulation avoids premature squaring of extreme errors.
    n, norm, scale, scaled_sum, correction = 0, 0.0, 0.0, 0.0, 0.0
    for error in errors:
        if not isfinite(error):
            raise ValueError("regression errors must be finite")
        magnitude = abs(error)
        if magnitude > scale:
            ratio = scale/magnitude
            norm *= ratio
            scaled_sum *= ratio
            correction *= ratio
            scale = magnitude
        if scale:
            normalized = error/scale
            norm = hypot(norm, normalized)
            y = normalized-correction
            total = scaled_sum+y
            correction = (total-scaled_sum)-y
            scaled_sum = total
        n += 1
    if not n:
        raise ValueError("evaluation set cannot be empty")
    return RegressionMetrics(n, scale*(scaled_sum/n), scale*(norm/sqrt(n)))


def regression_metrics(truth: Iterable[float], predictions: Iterable[float]) -> RegressionMetrics:
    """Bias is prediction minus truth; RMSE is in the input parameter units."""
    return _regression_errors(p-y for y,p in zip(truth, predictions, strict=True))


def psd_log10_metrics(
    truth_psd: Iterable[float], predicted_psd: Iterable[float],
) -> RegressionMetrics:
    """Log10 predicted PSD minus log10 truth PSD, for matched positive bins.

    PSDs must share the same units, frequency grid and sidedness. No implicit
    zero handling or clipping: mask invalid or unobserved bins explicitly.
    """
    def errors():
        for truth,predicted in zip(truth_psd, predicted_psd, strict=True):
            if not all(isfinite(x) and x > 0 for x in (truth,predicted)):
                raise ValueError("log PSD metrics require positive finite PSDs")
            yield log10(predicted)-log10(truth)

    return _regression_errors(errors())


@dataclass(frozen=True)
class Coverage:
    covered: int
    count: int

    @property
    def fraction(self) -> float:
        return self.covered/self.count


def interval_coverage(
    truth: Iterable[float], lower: Iterable[float], upper: Iterable[float],
) -> Coverage:
    """Empirical inclusive coverage, without presuming interval calibration."""
    covered = count = 0
    for value, lo, hi in zip(truth, lower, upper, strict=True):
        if not all(isfinite(x) for x in (value,lo,hi)) or lo > hi:
            raise ValueError("expected finite truth and ordered interval")
        covered += lo <= value <= hi
        count += 1
    if count == 0:
        raise ValueError("evaluation set cannot be empty")
    return Coverage(covered,count)
