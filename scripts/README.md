# Scripts

- `verify_numerics.py` runs pilot or production numerical checks from the fixed
  configuration in `configs/numerics_config.json`.
- `compare_numerical_runs.py` compares two sealed run directories while
  separating scientific differences from explicitly non-scientific runtime
  metadata.

The reusable implementation is in `src/fixed_measurement_numerics/`. Run both
entry points from the repository root. `verify_numerics.py` always creates a
new immutable run directory and never overwrites an earlier run.

