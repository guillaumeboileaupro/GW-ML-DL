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

## Complex covariance experiment protocol

Mixtures use matched GW-Core spectral contracts and nonnegative component weights. Reference whitening uses the nominal sum of autos, never per-realization truth. Full real features retain both quadratures and use sqrt(2) weighting of the off-diagonal entries, preserving the Hermitian Frobenius norm; diagonal-only features deliberately discard cross phase.

Independent positive-frequency proper complex Gaussian outer products are averaged, without a time-series, duration or overlap claim. A 12000-draw test compares the complex expectation to an explicit covariance with absolute normalized tolerance 0.025; tests also check non-admissible inputs and stream isolation. The shared scikit-learn protocol fits only on training groups, calibrates 90% marginal absolute-residual intervals on independent calibration groups using rank ceil(0.9*(n+1)), then reports independent test and transfer-shift coverage, widths, coefficient bias/RMSE, normalized noise/signal CSD errors and last-channel noise PSD error. Bounds are the declared simulation bounds. The bounded least-squares baseline minimizes nominally whitened Frobenius residuals, not an exact Wishart likelihood. Coverage is marginal and not guaranteed under transfer shift. The tests exercise the pipeline; detector benchmarks separately report scientific results.

## Group-aware split manifests (ML-01.1)

- Each sample declares globally unique universe, catalogue and realization identifiers. `None` states that a universe or catalogue does not apply and must then hold for the whole manifest.
- `tests/test_splits.py` checks rejection of overlap at each level for every pair of partitions, separation of correlated windows, invalid fields, canonical JSON round trips and an order-independent SHA-256 digest.
- `fit_on_train` refuses validation, test, unknown or duplicate identifiers before the fit runs. Training statistics are compared with hand-evaluated values, including the scikit-learn `StandardScaler`.
- Limitations: the manifest checks declared identifiers; it cannot detect an undeclared shared origin or rows misaligned with their identifiers. Calling a framework's fit method directly bypasses `fit_on_train`.
