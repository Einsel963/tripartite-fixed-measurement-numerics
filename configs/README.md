# Run configurations

Every future formal run should be controlled by a fixed, reviewable configuration file. A run record should preserve an auditable mapping among:

- the complete configuration used for the run;
- the exact code commit;
- the software environment;
- the run manifest and output files.

The example file defines structure only. Its `null` values must not be treated as numerical defaults, and historical settings must not be copied into a formal configuration until they have been reviewed.

