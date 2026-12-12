## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Verification

<!-- List commands, outcomes, and any checks still pending. For performance
changes include the baseline, numeric tolerance, and paired timings. -->

- [ ] Changes to native headers are mirrored via `Rscript frontends/r/tools/sync-core.R`.
- [ ] Code follows [`CONTRIBUTING.md`](../CONTRIBUTING.md) formatting and style (`.clang-format`, `frontends/r/air.toml`, `frontends/r/.lintr`).
- [ ] Cross-platform portability (Windows/Linux/macOS, x86-64/ARM64, `-DSMKOV_NO_DISPATCH`) and both CPU and GPU impact have been evaluated.
- [ ] Tests justify their existence and pass (`testthat`, `ctest`, and numerical parity checks).
- [ ] User-facing docs, roxygen (`frontends/r/man/`, `frontends/r/NAMESPACE`), and the NEWS of each affected frontend (`frontends/r/NEWS.md`, `frontends/python/NEWS.md`) are updated where relevant.

<!-- For a large change, attach the evidence described in docs/large-changes.md.
Record the base and candidate SHAs, the contracts and affected paths, the
independent reference and parity result, and any missing matrix entries. For
hot paths, link the raw timings and the runs that measured baseline noise. -->

## Release pull requests

<!-- Record the release version, reviewed commit SHA, independent agent
review and follow-up, and links to the platform and package check results.
See docs/releasing.md. -->

Agent reviewer:
Reviewed commit:
Agent verdict:
