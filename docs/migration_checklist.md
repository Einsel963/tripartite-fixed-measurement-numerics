# Numerical-file migration checklist

The completed decision record for the first reviewed source batch is in
`docs/migration_inventory.md`. The template below remains the required review
form for later files and figure/data batches.

Apply this checklist independently to every file proposed for migration. Record the decision and reviewer rather than assuming that files in the same historical directory share the same status.

## Candidate file

- Candidate relative path: Pending
- Proposed destination: Pending
- Review decision: Pending

## Required checks

- [ ] Source and author are identified.
- [ ] Relationship to this manuscript is confirmed.
- [ ] The file has been checked for obsolete formulas or superseded notation.
- [ ] Alice/Bob/Charlie index ordering is identified and matches the reviewed convention.
- [ ] Physical tensor-product ordering is identified and matches the reviewed convention.
- [ ] Random-seed behavior is identified and documented.
- [ ] Solver settings are identified and reviewed.
- [ ] Input and output paths are identified and made portable.
- [ ] Third-party dependencies are identified.
- [ ] Absolute paths have been removed or replaced by reviewed portable configuration.
- [ ] Personal information and credentials are absent.
- [ ] The component can run in a clean environment.
- [ ] Outputs agree with the numerical results reported in the manuscript.
- [ ] The file is suitable for public release.
- [ ] Any required license or attribution notice is identified.

