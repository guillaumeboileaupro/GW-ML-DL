# GW-ML-DL

Shared framework-neutral scientific machine-learning data contracts, metrics and experiment interfaces.

## Scope

Dataset manifests, split identifiers, common metric contracts, experiment configs and framework-specific adapter interfaces.

## Development status

`DatasetSplit` checks disjoint group identifiers across training, validation and test subsets. Independent identifiers alone do not prove physical independence.

Finite predictive-draw ranks and discrete rank histograms complement regression and interval-coverage metrics.

Framework-neutral metric implementations complement group-aware split contracts: threshold detection counts, parameter bias and RMSE, log10 PSD reconstruction errors and inclusive interval coverage.

## Technology

Python with optional PyTorch, JAX, TensorFlow and scikit-learn backends. Linux is the target platform. Software releases are distributed through GitHub Releases and applicable Python and Conda package channels.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Planned required integration dependency |

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).
