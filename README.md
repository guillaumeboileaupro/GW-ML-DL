# GW-ML-DL

Shared framework-neutral scientific machine-learning data contracts, metrics and experiment interfaces.

## Scope

Dataset manifests, split identifiers, common metric contracts, experiment configs and framework-specific adapter interfaces.

## Development status

`DatasetSplit` checks disjoint group identifiers across training, validation and test subsets. Independent identifiers alone do not prove physical independence.

Finite predictive-draw ranks and discrete rank histograms complement regression and interval-coverage metrics.

Framework-neutral metric implementations complement group-aware split contracts: threshold detection counts, parameter bias and RMSE, log10 PSD reconstruction errors and inclusive interval coverage.

## Technology

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Keep PyTorch/JAX/TensorFlow/scikit-learn training adapters in Python where required; Rust-first production data preparation, inference interfaces, CSD and feature extraction, with C++/GPU where justified. Do not rewrite framework engines.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Optional spectral integration (schema 1) |

## Development

```bash
python3 -m pip install -r requirements-test.txt -e ".[sklearn-covariance]"
python3 -m unittest discover -s tests -v
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)
- [Notebook interface](docs/NOTEBOOK_INTERFACE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

### Component covariance experiments

The optional `spectral` extra supplies framework-neutral mixture contracts, fixed nominal whitening, Hermitian real feature maps, independent proper complex CSD averages and split-conformal marginal calibration. `sklearn-covariance` adds a common scikit-learn benchmark with bounded least squares, Ridge and MLP, full versus diagonal-only observations and independent transfer-shift tests. Install via the pinned test requirements on Python 3.11 or newer. Detector-specific covariance and response components remain in the detector repositories.
