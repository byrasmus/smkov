# Results

[`smkov.check()`][smkov.check] plans a solve without running it.
[`smkov.to_frame()`][smkov.to_frame] turns a result into a long Polars table, and
[`smkov.report()`][smkov.report] tells how a solve ran. See
[Getting started](../articles/getting-started.md#5-getting-results-out) for examples.

Use the `duration=` selector on results from `Density()`, `PointMass()`, `Tail()`
or `Full()`. A result from `MarginalComponents()` has separate columns for
density and point mass.

::: smkov.check

::: smkov.SolveCheck

::: smkov.OutputSize

::: smkov.to_frame

::: smkov.report

::: smkov.SolveReport

::: smkov.ProgressEvent

::: smkov.FunctionReport
