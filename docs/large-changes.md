# Working on large changes

Use this workflow for a rewrite, a change spanning runtime layers, or a change
to shared numerical behavior, runtime dispatch, or a documented interface or
file format. Start on a named branch from `origin/main` and follow the
[pull request and release process](releasing.md).

## 1. Pin the baseline and the contracts

- Record the base commit SHA. Keep an isolated baseline build or installation
  so the candidate can be built and tested independently. Record existing
  failures and slow cases with a command and a reproducible input.
- Write down what users rely on and any intentional changes. Include affected
  frontends, output shapes and ordering, input validation, saved-model
  compatibility, defaults and execution modes where they apply.
- Choose an independent answer such as a closed form, the training library, or
  a simple reference implementation. Run characterization tests on the base
  for contracts being preserved. For a bug fix, reproduce the bug with a test
  on the old code. Save the input, seed and expected behavior for each case.
- Choose the cases and tolerances before implementing. Include small, typical
  and stress workloads, plus boundaries specific to the feature. Run the
  cases on two builds of the base to measure timing noise when the change can
  affect performance.

### Stress cases

Select cases that exercise the changed path. Keep small reproductions in the
regular suite and run larger workloads in the extended tests or benchmarks.
Record which stress cases ran and which execution paths they reached.

- **State spaces and projections.** Include a single absorbing state, sparse
  chains, dense cycles, disconnected states and wide fan-out. For kernel or
  planner changes, test reachable state counts just below, at and above the
  affected threshold and verify the counts after pruning. Vary zero and extreme
  finite hazards, mixed starting states, grids, duration cutoffs and payments
  at interval boundaries. Compare each requested output with an independent
  calculation where feasible and check conservation of probability. The
  [native generator](../tests/runtime/random_portfolios.cpp) covers small
  topologies. Add the [20-state R fixture](../frontends/r/tests/testthat/test-robust-extreme.R)
  and the [34-reachable-state Python sweep case](../benchmarks/kernel_sweep.py)
  where applicable.
- **GLM data and fitting.** Cover extreme predictor scales, sparse extreme
  entries among ordinary rows, redundant and nearly collinear terms, and
  high-order polynomials with interactions. Exercise complete separation in
  binomial fits, sparse or fractional Poisson responses where supported,
  uneven or zero weights, and large offsets. Check the expected diagnostic for
  invalid inputs and the reported rank and convergence for difficult valid
  fits. Compare estimable coefficients, predictions, standard errors and
  deviance against an independent fit or analytic answer where defined. Test
  fitted rates in projection when that contract is affected. See the
  [native GLM tests](../tests/core/glm.cpp),
  [R stability tests](../frontends/r/tests/testthat/test-glm-stability.R),
  and [Python GLM tests](../frontends/python/tests/test_glm.py).
- **Batch and data size.** Exercise one row, sizes around relevant lane, tile
  and batch boundaries, a final partial batch, and sizes large enough to
  reach the changed large-input path. For fitting, vary both row count and
  design width. Use the same fixed inputs on the base and candidate.

## 2. Change the code in testable steps

- Keep characterization tests, mechanical moves, and intentional behavior or
  performance changes in focused commits where practical. Run the smallest
  relevant test after each step. For a new path or a bug fix, verify that a
  deliberately broken path or the original bug makes its test fail.
- Compare aligned outputs element by element. Include names, shapes, order,
  missing-value positions, infinities and the sign of zero where the contract
  distinguishes them. A refactor must produce byte-identical generated code or
  bit-identical results. For an intentional numeric change, show that each
  expected difference agrees with the independent reference under the stated
  tolerance.
- Assert execution evidence for the affected paths. For example, wait for the
  compiled kernel and check the report, require the requested OpenCL backend,
  or assert `is_jit()` where machine code is supported. Exercise the fallback
  with its reported reason in a separate test. See the
  [silent-error checklist](../AGENTS.md#checks-against-silent-errors).

## 3. Verify the candidate and measure it against the base

Run the [package and native checks](../CONTRIBUTING.md#package-and-native-checks)
and the applicable [extended CI checks](releasing.md#routine-changes) on the
exact candidate. Shared changes need native evidence and a public entry-point
check in R, Python, C++ and C. Use installed R and Python builds for their
package contracts. List any skipped tests and unverified combinations.

| Change touches | Evidence to collect |
| --- | --- |
| IR, lowering, emitters, evaluator or `fastmath` | Run `ctest` and `smkov_random_programs 20000`. Include scalar and SIMD widths, machine code and bytecode, and `-DSMKOV_NO_DISPATCH`. |
| Solver or portfolio planning | Run `ctest` and `smkov_random_portfolios 1000`. Cover single and batched people, trailing lanes, mixed horizons, duration limits and one versus several threads. |
| Compiled kernels, toolchains or GPU code | Verify the actual kernel and device on applicable Windows, Linux and macOS builds. Compare available CPU and OpenCL paths at the same precision. Run the compiled-platform workflow for changes to runtime compilation. |
| GLM fitting or prediction | Run the native GLM contract and the R and Python fit and prediction tests. Include the relevant stress designs, family, link, penalties and backend. For shared changes, exercise the C and C++ public entry points as well. |
| Public API or model exchange | Test valid and invalid inputs through the public entry points. For formats and model families, use real producer artifacts and the [cross-language contracts](../tests/integration/cross_language/README.md). |

For performance, use a quiet host with identical inputs, dependency versions,
compiler and flags, hardware, precision, threads, device and output requests.
Pair base and candidate runs and alternate their order. Keep build or
compilation time, the first call, and warm calls separate. Compare against the
two base builds to see how much variation the machine produces. Save raw
samples and confirm numerical parity before interpreting timings.

Collect both comparisons for affected kernel workloads.

1. **Base versus candidate.** Compare like execution paths to catch a slowdown
   shared by both kernels. The [paired R runner](benchmark.md#refresh-published-cpu-timings)
   covers the published R workloads. Use a matched run through the affected
   frontend and device for workloads outside that runner.
2. **Generic versus compiled within the candidate.** Check that the default
   kernel upgrade keeps its speed contract on fixed and generated models. The
   [Python CPU sweep](benchmark.md#check-python-cpu-kernels) can save and replay
   these cases. `Rscript --vanilla benchmarks/benchmark.R --check` validates the
   published receipt.

Treat differences within the measured noise as inconclusive. Resolve
reproducible slowdowns and unexpected numeric differences introduced by the
candidate before requesting review. Keep existing failures visible with their
baseline evidence.

## 4. Record the evidence for review

Put the evidence in the pull request so someone else can reproduce the result.

- Base and candidate SHAs, affected contracts and intended changes.
- Exact commands, build settings, fixtures or seeds, and the independent reference.
- Parity result and tolerance, tested execution paths, and any skipped or pending
  platforms, devices or frontends with reasons.
- For performance, raw samples or an artifact link, measured baseline noise,
  first-call and warm results, and the outcome of both kernel comparisons.

If the base or candidate changes before merge, rerun the affected checks and
refresh the evidence on the revision to be merged.

### Example

For a portfolio planner rewrite, capture a mixed-horizon portfolio containing
duplicate rows, unequal weights and a partial final recording interval. Check
individual outputs against an independent single-policy calculation, then
compare every aggregated output and its labels with the expected reduction.
Run the same cases through R, Python, C++ and C, confirm the requested paths,
and compare the base and candidate on both a small and a large portfolio.
