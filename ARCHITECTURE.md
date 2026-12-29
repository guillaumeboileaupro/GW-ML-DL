# GW-ML-DL - Architecture

## Responsibilities

Shared framework-neutral scientific machine-learning data contracts, metrics and experiment interfaces.

Dataset manifests, split identifiers, common metric contracts, experiment configs and framework-specific adapter interfaces.

## Component boundary

Own shared datasets, experiment manifests, split rules and metrics. Detector-specific network architectures and training experiments remain in LISA-ML-DL and ET-ML-DL.

The scientific or technical implementation owns its domain contracts and exposes tested interfaces. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Planned required integration dependency |

```mermaid
flowchart TD
  USER[User workflow] --> API[Public or local interface]
  API --> IMPL[GW-ML-DL implementation]
  IMPL --> OUT[GW-ML-DL results and diagnostics]
  IMPL --> DEP0[GW-Core]

```

## Execution

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Keep PyTorch/JAX/TensorFlow/scikit-learn training adapters in Python where required; Rust-first production data preparation, inference interfaces, CSD and feature extraction, with C++/GPU where justified. Do not rewrite framework engines.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.


## Shared physical constants

Consume [GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) at a pinned compatible catalog version when physical or detector reference values are needed. Do not introduce local duplicates. Keep explicit model parameters, actual orbits, and historical reproduction fixtures distinct from the universal catalog.
