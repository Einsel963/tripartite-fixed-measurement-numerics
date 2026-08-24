# First numerical-source migration inventory

Migration date: 2026-08-24

## Imported

| Historical path | Repository destination | Pre-migration SHA-256 | Decision |
| --- | --- | --- | --- |
| `scripts/numerics_core.py` | `src/fixed_measurement_numerics/numerics_core.py` | `966a1a2d64e21b6a6e4abb66fc023c4ae9f0834b597624c476007dfb6c92ea80` | Imported without content changes |
| `scripts/numerics_optim.py` | `src/fixed_measurement_numerics/numerics_optim.py` | `71da06c50bd8023888627637c60f1d0109a772e2c11c3b8ac34d568565d2306c` | Imported without content changes |
| `scripts/numerics_io.py` | `src/fixed_measurement_numerics/numerics_io.py` | `2498237f6b0eed31d34a676c12195153d9bbc9a8f15e34ce55ed317b9af2e971` | Imported, then adapted to separate raw runs from promoted summaries and record repository-relative source paths |
| `scripts/verify_numerics.py` | `scripts/verify_numerics.py` | `32557b32ba15c8847ae5b3dc33bea0dd597df17bc62e4d7527cf1ebf5d6e4fee` | Imported, then adapted to the standalone `src/`, `configs/`, `results/`, and `data/summaries/` layout |
| `scripts/compare_numerical_runs.py` | `scripts/compare_numerical_runs.py` | `799b3270f381689cb85a8ee6ac59d1426c0064340a2f2a533b7696cfd1997cae` | Imported without content changes |
| `scripts/numerics_config.json` | `configs/numerics_config.json` | `a0498b3d94f6adaf3e182aa43d73c28926642f054b74b7d9302a73f1ce016847` | Imported without content changes |

The historical production run `production-20260714-c` recorded the same hashes
for the core, optimizer, I/O module, driver, and configuration before the two
path adaptations above. Its promoted canonical artifacts still match the
promotion manifest byte-for-byte. A later c/d replay comparison passed with no
fatal scientific differences and exact seed streams.

## Deferred

- Historical run manifests and outputs: deferred because the manifests embed
  absolute workstation paths and predate this Git repository. A clean
  repository-native production run is required.
- `bell_figures/` and Fig. 2 outputs: deferred for a separate figure-to-script,
  input, seed, and run-ID audit.
- Older GHZ/W, mixed-state, Acín-search, and manuscript-stage directories:
  excluded from this repository batch because they are exploratory or outside
  the current fixed-measurement reproduction scope.
- Caches, LaTeX build products, delivery archives, duplicate figures, and local
  temporary directories: excluded as generated or non-source material.

## Checks completed for this batch

- No credentials or API keys were found in the imported source candidates.
- Random seed behavior, solver settings, acceptance tolerances, and tensor
  ordering are explicit in code and configuration.
- Imported modules compile in the reviewed Python 3.11 environment.
- Core internal checks, CLARABEL/SCS optimizer smoke checks, immutable I/O
  self-tests, and comparator self-tests pass.
- Repository-layout pilot `migration-pilot-20260824-b` completed with all nine
  expected sealed outputs, exact expected row counts, and zero over-tolerance
  cases. Because it ran before the migration commit, it is an ignored local
  validation record rather than a formal production artifact.

Formal production results remain pending until the repository-native workflow
is run from a clean commit and its outputs are reviewed.
