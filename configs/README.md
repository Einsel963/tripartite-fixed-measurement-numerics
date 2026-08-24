# Run configurations

Every future formal run should be controlled by a fixed, reviewable configuration file. A run record should preserve an auditable mapping among:

- the complete configuration used for the run;
- the exact code commit;
- the software environment;
- the run manifest and output files.

`numerics_config.json` is the reviewed configuration imported with the first
source batch. It fixes the master seed, solver options, tolerances, measurement
settings, and pilot/production sample counts. `config.example.yaml` remains a
non-executable structural example; its `null` values are not defaults.

