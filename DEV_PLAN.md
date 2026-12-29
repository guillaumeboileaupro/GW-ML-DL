# GW-ML-DL - Development plan

## 1. ML-01 - Define experiment and dataset contracts

Record sample provenance, units, features, labels, splits, seed, framework and numerical precision.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. ML-02 - Implement framework-neutral metrics

Define detection and regression metrics, uncertainty coverage, confidence intervals and evaluation aggregation.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. ML-03 - Develop independent framework adapters

Implement separate PyTorch, JAX, TensorFlow and scikit-learn integrations; avoid artificial model equivalence.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. ML-04 - Test split isolation and reproducibility

Prevent leakage across train/validation/test data; compare repeat runs and uncertainty metrics.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. ML-05 - Qualify CPU and GPU execution

Measure memory, throughput, numerical agreement and resource use on supported Linux targets.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.

## Implementation sequence and acceptance

Own shared datasets, experiment manifests, split rules and metrics. Detector-specific network architectures and training experiments remain in LISA-ML-DL and ET-ML-DL.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| ML-01.1 | ML-01 | Define group-aware split manifests | Partition by independent simulated universe, catalog or time realization, rather than correlated windows. Reject overlap and keep preprocessing fitted to train data. |
| ML-02.1 | ML-02 | Implement task-specific metrics | Define PSD reconstruction error, detection operating curves, parameter bias and interval coverage; test zero denominators, masks and aggregation. |
| ML-03.1 | ML-03 | Define framework adapter contracts | Keep training, serialization and hardware execution framework-specific; compare identical data manifests and metric outputs across frameworks. |
| ML-04.1 | ML-04 | Evaluate predictive calibration and distribution shift | Define independent calibration datasets and controlled out-of-distribution cases. Test repeatability and uncertainty coverage against known simulated truth. |
| ML-05.1 | ML-05 | Benchmark model data pipelines | Measure resident memory, transfer volume, batch throughput and reproducibility on CPU and available CUDA/ROCm devices. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.

## Native production gate

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Keep PyTorch/JAX/TensorFlow/scikit-learn training adapters in Python where required; Rust-first production data preparation, inference interfaces, CSD and feature extraction, with C++/GPU where justified. Do not rewrite framework engines.

1. Inventory validated reference kernels and boundary contracts.
2. Implement independent Rust production libraries and C++ scientific/GPU kernels by demonstrated need; expose safe PyO3/pybind11 adapters.
3. Compare against Python/reference physics using versioned constants, data, seeds and tolerances.
4. Measure parallel scaling, memory, deterministic CPU behavior and supported GPU/HPC execution through GW-Compute; preserve Linux-only qualification.

Python-only implementation is not production completion.
