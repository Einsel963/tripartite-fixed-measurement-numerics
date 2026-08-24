# Numerical protocol

## Coordinates and ordering

Physical Hilbert-space ordering is `A tensor B tensor C`. Rank-three tensors
use axes `(x,y,z)`, while flattened vectors use Alice-fast order
`(111),(211),(121),(221),(112),(212),(122),(222)`. Round-trip and subsystem
permutation checks are included in the test suite.

## Sampling

The master seed is `20260713`. Independent NumPy `PCG64` streams are derived
for angles, directions, state ensembles, support functions, reductions, and
conditioning tests. Pilot and production sample counts are specified in
`configs/numerics_config.json`.

Random states include Haar pure states, Hilbert--Schmidt mixed states, fully
separable mixtures, and explicit biseparable constructions. The ensemble is
stored with each result.

## Numerical checks

The radial SDP is solved with CLARABEL and checked on a fixed subset with SCS.
Trace, Hermiticity, positive semidefiniteness, correlation constraints, and
radial residuals are recomputed with NumPy.

Quantum support is obtained from the largest Bell-operator eigenvalue. BSP
support is optimized independently over all three bipartitions. FSP support is
checked by deterministic multistart phase optimization. The product-state
optimizations provide numerical lower bounds for comparison with the analytic
formulas.

The reduction tests cover generic and canonical rank-one cases, one-, two-,
and three-party measurement degeneracies, and near-endpoint conditioning.

## Acceptance and output

All tolerances and solver options are fixed in the configuration file. Missing
result families, incorrect row counts, incomplete setting coverage, or any
over-tolerance case cause the run to fail.

```bash
python scripts/verify_numerics.py --mode pilot
python scripts/verify_numerics.py --mode production
```

The reference environment is Python 3.11.5, NumPy 2.1.2, SciPy 1.14.1, CVXPY
1.7.1, CLARABEL 0.11.1, and SCS 3.2.8.

