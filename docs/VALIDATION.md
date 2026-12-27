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
