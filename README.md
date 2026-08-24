# Tripartite Fixed-Measurement Numerics

This repository is intended to host the numerical and reproducibility materials associated with the manuscript *Fixed-Measurement Quantum Realizability in the Tripartite Bell Scenario*.

## Status

The first reviewed source batch is now included. It contains the analytic and
constructive numerical core, independent optimization checks, immutable run
I/O, the orchestration driver, the run comparator, and the fixed pilot and
production configuration.

Historical production outputs have not yet been imported. They were generated
before this standalone repository existed and their manifests contain local
workstation paths. A fresh repository-native production run is required before
formal result artifacts are promoted here.

## Included checks

The imported workflow checks:

* radial quantum-boundary checks;
* explicit-state reconstruction checks;
* quantum, biseparable, and fully separable support-function checks;
* rank-one reduction checks;
* measurement-degenerate reductions;
* near-degenerate numerical conditioning tests.

The separate Fig. 2 plotting pipeline remains under migration review.

## Environment

The reviewed numerical environment uses Python 3.11 with the exact package
versions declared in `pyproject.toml`. Create an isolated environment and
install the project with:

```bash
python -m venv .venv
python -m pip install -e .
```

## Verification

Run the focused tests and script self-tests:

```bash
python -m unittest discover -s tests -v
python scripts/compare_numerical_runs.py --self-test
```

Run a pilot before any production calculation:

```bash
python scripts/verify_numerics.py --mode pilot
```

Every run is written once under `results/numerical_runs/<run-id>`. A validated
production run is promoted only with an explicit `--promote` flag; promoted
CSV, JSON, and TeX summaries go to `data/summaries/` and existing files are not
overwritten.

## Reproducibility policy

The mathematical conclusions of the manuscript are established analytically.
These computations are finite-precision consistency checks, not replacements
for analytical proofs. Solver statuses, independent primal residuals,
tolerances, seeds, environment metadata, source hashes, and output hashes are
recorded in each run manifest.

## Availability

This repository is currently maintained as a private development repository. Its license, citation metadata, public release, and archival identifier will be determined after author review.

