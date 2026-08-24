# Tripartite Fixed-Measurement Numerics

Numerical checks accompanying *Fixed-Measurement Quantum Realizability in the
Tripartite Bell Scenario*.

## Quick start

Python 3.11 is required. The numerical package versions are fixed in
`pyproject.toml`.

```bash
python -m venv .venv
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/verify_numerics.py --mode pilot
```

Use `--mode production` for the full sample counts. Adding `--promote` copies
the outputs of a successful production run to `data/summaries/`.

## Checks

- radial quantum-boundary SDPs with CLARABEL and SCS;
- explicit-state reconstruction and density-matrix residuals;
- quantum, biseparable, and fully separable support functions;
- random pure and mixed three-qubit states;
- rank-one and measurement-degenerate reductions;
- near-degenerate conditioning.

Each run is stored in `results/numerical_runs/<run-id>` and contains CSV result
tables, `numerical_summary.json`, `numerical_results.tex`, the seed streams,
and basic runtime information.

## Conventions

Physical operators use the order `A tensor B tensor C`. Correlation tensors
have axes `(x,y,z)`. Flattened eight-component vectors use Alice-fast order
`(111),(211),(121),(221),(112),(212),(122),(222)`.

The master seed, measurement settings, sample counts, solver options, and
acceptance tolerances are in `configs/numerics_config.json`. See
`docs/numerical_protocol.md` for the numerical procedure.

The calculations are finite-precision consistency checks of the analytical
results; they are not substitutes for the proofs in the manuscript.

