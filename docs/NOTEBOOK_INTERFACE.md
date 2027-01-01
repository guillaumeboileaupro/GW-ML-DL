# Notebook interface

This page lists the GW-ML-DL interfaces that scientific notebooks can use, the evidence available for them and what remains unqualified. Notebooks call these functions; they do not reimplement them.

## Installation

GW-ML-DL has no published release. Pin a full commit SHA and record it with the notebook output:

```bash
git clone https://github.com/guillaumeboileaupro/GW-ML-DL.git && cd GW-ML-DL
git checkout <commit>
python -m pip install -r requirements-test.txt ".[sklearn-covariance]"
```

`requirements-test.txt` pins NumPy, SciPy, scikit-learn and GW-Core. The evidence command itself uses only NumPy and GW-Core. Splits and metrics need no dependency.

## Reproducible evidence

```bash
python -m gw_ml_dl.evaluation_evidence results/gw-ml-dl --seed 20270101
```

The command creates a new directory, prints the evidence and exits with status 1 if a check fails. It needs no network and about one second.

| File | Content |
| --- | --- |
| `evidence.json` | Configuration, seed, split digest, software versions, check values with limits, metrics, file digests; schema `gw-ml-dl/evaluation-evidence/1` |
| `evaluation.npz` | `<partition>_coefficients`, `<features>_<case>_estimates`, `posterior_ranks`, `narrow_posterior_ranks` |

| Check | Limit | Meaning |
| --- | --- | --- |
| Feature norm | 1e-10 relative | The real feature vector keeps the Frobenius norm of the complex CSD |
| Measured CSD bias | 5 standard errors | Simulated CSDs average to their true covariance |
| Shared universe accepted | 0 | A split with one universe in two partitions is rejected |
| Fit outside training accepted | 0 | Preprocessing fitted on a test sample is rejected |
| Coverage | 5 standard errors | Calibrated 90% intervals have the stated coverage on nominal test data |
| Full to constant RMSE ratio | 0.5 | The regression clearly beats a constant prediction |
| Log PSD decade | 1e-10 | A PSD that is ten times too large gives a bias of 1 decade |
| Posterior rank chi-square | 33.38 | Ranks are uniform for an exact Gaussian posterior (1e-6 tail, 4 degrees of freedom) |

Repeated runs in the same environment give identical files. Other library or CPU versions can change the last digits, so compare values with tolerances and digests only within one environment.

### Two results to keep in mind

`measurements` is not checked against limits. It shows what the tools are meant to reveal:

- **Transfer shift.** The test data of the `shift` case have another cross phase. The regression on full features then has a coverage of 0%, while the auto-only regression is unaffected. Intervals calibrated on nominal data give no protection against a changed configuration.
- **Overconfidence.** A posterior that is 30% too narrow gives a rank chi-square near 180, far above the limit.

## Supported interfaces

| Interface | Input | Output |
| --- | --- | --- |
| `splits.SplitManifest`, `fit_on_train` | Samples with universe, catalogue and realization groups | Leak-free split with SHA-256; train-only preprocessing |
| `observations.admit_observations` | Observation metadata, split, separately approved evidence digests | Error unless every data set is approved |
| `covariance.Mixture`, `simulate_mixtures` | Component `SpectralMatrix` objects, random stream, averages | Nominally whitened CSDs and true coefficients |
| `covariance.hermitian_features` | Hermitian CSDs | Real features, full or auto-only |
| `covariance.calibration_radius` | Truth and estimates of a calibration set | Split-conformal half-widths |
| `metrics` | Truth and predictions | Detection counts, bias, RMSE, log10 PSD errors, coverage |
| `posterior_metrics.draw_rank`, `rank_histogram` | Truth and posterior draws | Ranks and their histogram |
| `sklearn_covariance.evaluate_mixtures` | Nominal and shifted mixtures | Least squares, ridge and neural-network scores |

Conventions: whitening divides every CSD by the nominal total ASD of its channels, also for shifted data. Full features are the auto spectra followed by sqrt(2) times the real and imaginary cross spectra. Bias is prediction minus truth. The evidence uses a closed-form ridge regression; features are standardized on training rows only. Invalid input raises `ValueError`.

## Qualification status and blockers

The evidence level is **numerical fixture**. The channels and units are abstract. Good scores here say that the evaluation tools work, not that a detector analysis does. All content is generated under GPL-3.0-only; no external data are used.

| Open item | Consequence for notebooks |
| --- | --- |
| ML-01.2, qualified observations | No detector data set is approved for training |
| ML-03, ML-03.1, framework adapters | No PyTorch, JAX or TensorFlow adapter is provided |
| ML-04.1, ML-04.2, calibration and shift | Marginal coverage only; no joint or conditional guarantee, and no shift detector |
| ML-05, performance | No CPU or GPU benchmark is published |
