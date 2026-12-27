# Validation

`DatasetSplit` checks disjoint group identifiers across training, validation and test subsets. Independent identifiers alone do not prove physical independence.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- ML-01: Record sample provenance, units, features, labels, splits, seed, framework and numerical precision.
- ML-02: Define detection and regression metrics, uncertainty coverage, confidence intervals and evaluation aggregation.
- ML-03: Implement separate PyTorch, JAX, TensorFlow and scikit-learn integrations; avoid artificial model equivalence.
- ML-04: Prevent leakage across train/validation/test data; compare repeat runs and uncertainty metrics.
- ML-05: Measure memory, throughput, numerical agreement and resource use on supported Linux targets.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Implemented numerical reference and current limitations

- ML-02.1: tests exercise threshold equality, absent classes, analytic bias and RMSE, extreme scales, log PSD error, coverage, invalid values and length mismatches.
- False-positive fraction is per evaluation observation, not an event rate per observing time. Undefined class-conditional fractions are represented by None; invalid PSD bins require an explicit upstream mask.
- Limitations: no trained network, confidence intervals, grouped aggregation, backend comparisons or physical benchmark yet.

## Spectral research reference

- ML-02.1 / ML-04.1: tests cover exact ties, randomized tie rank support, edge ranks, integer counts and invalid input.
- For exchangeable truth and draws the theoretical rank is discrete uniform on 0..number_of_draws. A continuous uniform KS test on discrete or correlated draws is not a valid general calibration claim.
- Marginal ranks and coverage are not sufficient to establish joint posterior calibration.
