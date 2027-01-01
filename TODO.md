# GW-ML-DL - Backlog

- [ ] **ML-01 - Define experiment and dataset contracts**: Record sample provenance, units, features, labels, splits, seed, framework and numerical precision.
- [ ] **ML-02 - Implement framework-neutral metrics**: Define detection and regression metrics, uncertainty coverage, confidence intervals and evaluation aggregation.
- [ ] **ML-03 - Develop independent framework adapters**: Implement separate PyTorch, JAX, TensorFlow and scikit-learn integrations; avoid artificial model equivalence.
- [ ] **ML-04 - Test split isolation and reproducibility**: Prevent leakage across train/validation/test data; compare repeat runs and uncertainty metrics.
- [ ] **ML-05 - Qualify CPU and GPU execution**: Measure memory, throughput, numerical agreement and resource use on supported Linux targets.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [ ] **ML-01.1 - Define group-aware split manifests**: Partition by independent simulated universe, catalog or time realization, rather than correlated windows. Reject overlap and keep preprocessing fitted to train data.
- [ ] **ML-02.1 - Implement task-specific metrics**: Define PSD reconstruction error, detection operating curves, parameter bias and interval coverage; test zero denominators, masks and aggregation.
- [ ] **ML-03.1 - Define framework adapter contracts**: Keep training, serialization and hardware execution framework-specific; compare identical data manifests and metric outputs across frameworks.
- [ ] **ML-04.1 - Evaluate predictive calibration and distribution shift**: Define independent calibration datasets and controlled out-of-distribution cases. Test repeatability and uncertainty coverage against known simulated truth.
- [ ] **ML-05.1 - Benchmark model data pipelines**: Measure resident memory, transfer volume, batch throughput and reproducibility on CPU and available CUDA/ROCm devices.

## Current implementation evidence

- ML-02.1: Framework-neutral metric implementations complement group-aware split contracts: threshold detection counts, parameter bias and RMSE, log10 PSD reconstruction errors and inclusive interval coverage. See [validation](docs/VALIDATION.md). Checkpoints remain open for the outstanding acceptance criteria.

- ML-01.1: `gw_ml_dl.splits` rejects universes, catalogues or realizations shared across partitions and restricts preprocessing fits to training samples. Close the checkpoint after the Linux CI job passes.

## Current spectral research implementation

- Finite predictive-draw ranks and discrete rank histograms complement regression and interval-coverage metrics. See [validation](docs/VALIDATION.md). Further acceptance criteria remain open.

- ML-02.1 / ML-04.1 (partial): Added Hermitian CSD features, separate noise/signal covariance errors, independent complex Wishart draws and finite-sample marginal calibration on disjoint streams with transfer-shift evaluation. Detection operating curves, broader calibration, cross-framework and GPU contracts remain open.

## Observation and spectral qualification checkpoints

- [ ] Extend dataset manifests with physical observable, calibration, theoretical versus empirical spectral kind, observation duration, sample interval, model/dependency IDs, independent realization groups and versioned qualification evidence. Reject missing or incompatible fields at scientific-training entry points.
- [ ] Treat existing analytic covariance draws as numerical estimator fixtures, not qualified detector observations; validate metrics on independently generated time-series-derived periodograms before comparing frameworks.

- [x] Add an observation admission contract: explicit detector observable, spectral estimator metadata, band, calibration, model identity, group and data SHA-256; require a separately supplied approved evidence mapping and reject duplicate data or split mismatches. `tests/test_observations.py` verifies negative cases. Detector-specific training ingestion remains open; metadata checks alone cannot validate instrument physics.

## Next integrated scientific milestones (2026-12-29)

- [ ] **ML-01.2**: Adapt admission metadata to the versioned GW-Core spectral provenance envelope. Test contradictory kind, FFT grid, calibration and source checksum; distinguish estimator segment count from independent coefficient multiplicity. Keep physically approved evidence external to metadata validation.
- [ ] **ML-04.2**: Add reusable identifiability-negative-control evaluation for distinct latent parameters yielding identical model CSD. Check calibration/rank behavior with unidentifiable nuisance amplitude and distribution shifts before detector-specific scientific comparisons.

## Native-first architecture correction

- [ ] **Native production gate**: Keep PyTorch/JAX/TensorFlow/scikit-learn training adapters in Python where required; Rust-first production data preparation, inference interfaces, CSD and feature extraction, with C++/GPU where justified. Do not rewrite framework engines. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.
