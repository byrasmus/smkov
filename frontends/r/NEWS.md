# smkov (development version)

- `solve_model()` now always runs one unified compiled CPU solver with in-process JIT
  expression evaluation (or OpenCL GPU when requested/selected) without spawning an
  external C++ compiler for model structures. The `generic` kernel mode,
  `options(smkov.kernel = ...)`, and `sm_kernels()` have been removed; `sm_cpp()`,
  `sm_native()`, and `sm_precompile()` continue to support explicit user C++ functions.
- Cold IR compilation, deferred small-table batching, row-group preparation,
  covariate packing, portfolio classification/planning/scattering, equivalence-class
  aggregation, probability state-frame summation, and GLM column centering/scaling
  now run in parallel across `threads` with bit-identical results across thread counts,
  and Poisson log-offset GLM row compression computes its reference deviance in a single pass.
- With `options(smkov.report = TRUE)`, a solve with more than one batch now sends a
  message after every batch: individuals done, time of the batch (tabulate and solve),
  time elapsed, an estimate of the time left and the kernel that ran.
  `sm_report(res)$actions` and the messages say what you can do, for example when a
  kernel failed to compile. `sm_report(res)$batches` keeps the same figures, and for a portfolio
  `sm_report()$kernel` now covers all batches, not only the first.
- CPU solves can reuse the last value of a rate or payment when its expression
  proves that longer durations give the same value. Functions with different
  captured scalars can share packed lookup tables and precomputed grids.
  Within a batch, states with the same starting durations share their grid.
  Long tables on a common grid evaluate repeated data rows once.
- Models without cycles, with 192 to 383 steps and at least four people whose intensities
  differ now use the FFT solver in the unified compiled CPU engine, up to 3.9 times as fast
  in the measured models.
- Workstation and laptop GPUs such as the Quadro P1000 and the RTX A1000 are no longer taken
  for datacenter GPUs when the device is chosen automatically.
- Fixed wrong results without a message:
  - `glm_to_r()` left out a constant offset written as a vector, such as
    `offset(rep(log(2), n))`, so the rate was wrong by that factor. An offset that differs
    between the training rows, or an `offset` that is missing or infinite, is now an error.
  - People with a payment after a waiting time (`cf_duration_event()`) got the amount of
    the first person in their group when both amounts and waiting times were individual,
    the only view was cumulated and the compiled CPU kernel ran.
  - With a duration limit, the generic kernel used a wrong hazard for arrivals after a
    pause in which everybody in the state had passed the limit. The probabilities then
    added up to more than one.
  - `AIC()` of a weighted binomial `sm_glm()` fit with proportions had the wrong sign in
    one term when fitted values were not kept, as is the default for large data.
  - `%%` and `%/%` with an infinite or huge divisor, `round(x, digits)` at ties,
    `round()` of infinite values and `as.logical()` of a number now give the values of
    base R in compiled functions.
  - `sm_glm(na.action = na.pass)` dropped rows with missing values. It is now an error, as
    for every function other than `na.omit()`, `na.exclude()` and `na.fail()`.
  - `sm_glm.fit()` finds a column of ones anywhere in `x`. Before, the null deviance and
    its degrees of freedom were those of a model without an intercept unless the column
    was the first one.
  - `predict()` of an `sm_glm()` fit read text or factor codes as numbers when `newdata`
    had them for a numeric predictor. It is now an error, as for `stats::glm()`. A function
    of your own as `na.action` is followed instead of ignored.
  - The traced form of a function is refused when it gives `Inf` where R gives `-Inf`, and
    `as.vector(x, mode = "integer")` no longer compiles without the truncation.
  - Functions that run in R at each time step (`options(smkov.allow_fallback = TRUE)`) got
    one value of `t` and not a vector as long as the other arguments. `ifelse(t < 1, x, 0)`
    then gave everybody the `x` of the first person. Write `ifelse()` and not `if` for
    conditions on `t`, as in compiled functions.
  - The same functions used the rate of a short duration for people beyond the duration
    limit when nobody in the state was below it.
  - A prepared model accepted an infinite `initial_duration`. `cf_duration_event()` used the
    first of two targets for the same state.
- Compiled functions keep the first of two equal zeros in `pmin()` and `pmax()`, as base R
  does. Before, the check against R rejected a function that divided by such a zero, and it
  ran in R.
- `predict()` for a table gives `numeric(0)` for data without rows.
- Misspelled names are errors: an unknown state in `ss_has_transition()`, a `device` such as
  `"gpu:7"` in `sm_glm()`, and `options(smkov.gpu_precision)` also when the CPU runs.
- `sm_cpp(params = )` explains lengths above the largest integer. Results with two
  full probability outputs list each duration once.
- A long compiler or driver message is no longer cut off after 1,023 characters, and a
  background compilation stops at its time limit also while the compiler writes output.
- A damaged OpenCL program in the disk cache is replaced on Windows. Before, the program was
  built again in each session.
- `sm_glm.fit()` warns when the algorithm does not converge.
- `tcrossprod()` of a vector compiles. A comment that contains the word `return` no longer
  stops `sm_cpp()` from compiling an expression.
- `sin()` and `cos()` are accurate to the last digits close to their zeros.
- `sm_table_check()` computes interpolation errors in the native engine. The root mean
  square error stays finite when intermediate squared differences exceed double precision.
- The check that a split `sm_cpp()` function gives the values of the code as written now
  runs in the shared engine with the same test points, tolerance and diagnostic.

- GLM fits reject non-finite `etastart` and `mustart` values before fitting.
- `sm_glm()` respects `options(smkov.gpu_fallback = FALSE)` when the selected GPU
  fails and when an explicit GPU request would estimate negative-binomial theta
  on the CPU.
- The shared C++17 engine and R tabulation pipeline now factor separable
  multi-axis expressions (such as `exp(c * (age + t - 30))`) into 1D axis
  tables with automatic overflow-safe retry, hoist shared positive constants
  out of `ifelse(cond, c, 0)` indicators, lower uniform-grid `stats::approx()`
  and `stats::approxfun()` calls to O(1) `sm_interp()`, widen SIMD/polynomial
  survival fast paths (`kPolyMax = 0.25`) with active-support tracking and
  hoisted duration-invariant exits on CPU fused and OpenCL GPU kernels, and
  pack `float32` GPU tables directly via cache-tiled SoA transposition while
  evaluating `mixed`-precision survival and half-survival polynomials in FP32
  with FP64 state and cashflow accumulation.
- The installed `examples/portfolio.R` accepts `--aggregate` to demonstrate
  weighted portfolio totals from `solve_model()`.
- Rates and payments that share a 3-axis (time, duration, individual) IR
  subexpression now reuse the shared evaluation in portable SIMD bytecode mode
  (`options(smkov.ir_jit = "interpret")` and non-JIT platforms such as ARM64)
  and inside OpenCL GPU kernels (`gpu:1d`, `gpu:2d`, and `gpu:cohort`), in
  addition to x86-64 JIT CPU execution.
- Compiled R intensities and payments now support runtime-bound O(1) table
  references (`sm_lookup()`, `sm_interp()`, `tbl[idx]`, `tbl[i, j]`,
  `tbl[cbind(i, j)]`), native O(log M) `findInterval()`, arbitrary-knot
  `approx()`, and `stats::approxfun()` closures without expanding tables at
  compile time, and automatically stage reusable `(profile, duration)` lookup
  subexpressions across calculation steps in `fused` / `strict` mode (on both
  CPU SIMD/JIT and OpenCL GPU).
- `options(smkov.kernel = "auto")` is now the default: `sm_prepare()` and the
  first `solve_model()` use the generic kernel if no built-in or cached kernel is ready.
  After a model structure has run generic solves for 0.5 seconds, compilation starts in
  the background. Later solves use the compiled kernel as soon as it is ready. Use
  `sm_kernels(wait = TRUE)` to inspect or wait for background compilations.
- `options(smkov.kernel = )` accepts `"auto"` and `"generic"`.
  `attr(result, "kernel")` and `sm_report()$kernel` report `"compiled"` for a compiled kernel.
- `sm_prepare()` now enforces an explicit parameter and environment-capture
  shape contract on reuse: fresh numeric values with matching dimensions flow
  through, 1D runtime table parameters adapt dynamically to new lengths, and
  incompatible matrix dimensions, fixed-shape parameter lengths, or specialized
  static parameters are rejected with a clear error instead of silently
  reading stale sizes.
- `solve_model()` now rejects unintended slow multi-axis or per-step R
  fallbacks by default (`options(smkov.allow_fallback = FALSE)`), showing the
  offending expression, diagnostic code, rewrite advice, and opt-out
  (`options(smkov.allow_fallback = TRUE)` or `options(smkov.auto_r = FALSE)`).
  Explicit `intensity_from_model()`, `sm_predict()`, and custom `probability`
  callbacks remain allowed.
- `sm_glm()` and `sm_glm.fit()` now handle sparse extreme predictor columns
  (via an on-demand full-scan power-of-2 rescale retry, including multi-way
  interactions), exact rank deficiency on well-conditioned designs (via
  left-to-right `dqrdc2_cholesky()`), and moderate ill-conditioning (via
  Björck iterative refinement on normal equations) directly on the fast
  Gram/OpenCL GPU path instead of falling back to dense CPU TSQR, while
  vectorising and compacting TSQR and `pivoted_qr_solve_from_r()` and trimming
  redundant rank-polishing passes.
- The shared C++17 engine headers now live in flat topic directories under
  `smkov/` (mirrored into `inst/include/smkov/`), with a single `smkov` CMake
  target replacing `smkov::core`, `smkov::compiler`, `smkov::runtime`, and
  `smkov::gpu`, and with C and C++ frontends under `frontends/c/` and
  `frontends/cpp/`. Upgrading invalidates existing on-disk compiled-module and
  OpenCL binary caches once because the header fingerprint reflects the new
  paths.
- `predict()` for `sm_glm` models with higher-order (3+ way) interactions now
  streams those interaction terms on the fly via native `BlockKind::kInteraction`
  blocks instead of materializing an `N x width` dense expansion buffer, cutting
  peak memory by 64–97% and speeding up prediction by 2–135x across `eta`, `se`,
  and `terms` modes.
- Portfolio initial-state grouping now keeps single-state groups pure even when
  one starting state reaches the full union of reachable states (such as
  Healthy in an illness-death portfolio), and native portfolio solves now honor
  `Execution::batch_size` (default 2000) and scatter each bucket directly into
  the output arrays instead of retaining all bucket results in memory.
- OpenCL GPU execution now overlaps multi-chunk device-to-host transfers with
  kernel execution using double-buffered pinned host staging, deduplicates
  static float32 uploads against source doubles with a reused staging buffer,
  packs view weights into table memory and passes packed buffer offsets and
  strides via `__constant` metadata so changing weights, portfolio size `B`, or
  horizon `N` reuses the compiled kernel, and shares the bounded on-disk OpenCL
  binary cache with GPU `sm_glm()`.
- Compiled-module and OpenCL binary caches now bound on-disk OpenCL binary
  growth under LRU eviction, sweep orphaned temporary files, automatically
  rebuild corrupt cached modules once, invalidate toolchain and failure caches
  when compiler binaries or `Makeconf` change, and respect
  `options(smkov.cpp_native_isa)` changes within a session.
- `sm_glm()` and `sm_glm.fit()` now equilibrate each design column independently
  and apply exact power-of-2 internal column scaling for extreme predictor
  magnitudes, use LINPACK `dqrdc2` left-to-right QR column pivoting so aliased
  `NA` coefficients match `stats::glm()`, project aliased weights onto the
  active basis with backtracking step-halving when polishing rank-deficient fits
  (preventing deviance blow-up), and return `aic = Inf` for non-integer
  `poisson()` responses to match `stats::glm()`.
- `sm_glm()` now sets `boundary = TRUE` only on domain violations or non-finite
  trial deviances (not on finite deviance overshoots during step-halving),
  zeroes zero-curvature columns under pure L1 penalty from nonzero starting
  values, safeguards negative binomial `theta` estimation with a bounded 1D
  fallback when Newton encounters non-concave steps, and keeps reported
  negative binomial `coefficients`, `deviance`, `theta`, `aic`, and `converged`
  mutually consistent.
- External C++ code generated for `sm_r()` (such as `sm_precompile()` and
  `options(smkov.ir_jit = "off")`) now preserves R's three-valued `NaN`
  semantics for comparisons, logical operators, and `ifelse()` (including lazy
  uniform branches), matching the JIT, bytecode, and OpenCL backends.
- Scalar `pow()` and bytecode scalar tails for `OP_FMA`/`OP_DOT_SPAN` now match
  the SIMD body bit-for-bit across lane positions and instruction-set widths.
- `sm_glm()` now validates response bounds for `stats::quasi()` variance
  functions (`"mu(1-mu)"`, `"mu"`, `"mu^2"`, `"mu^3"`, and `"mu^p"`) before
  fitting instead of silently fitting out-of-domain responses.
- Native spline basis construction now validates that interior knots lie
  strictly between the boundary knots, falls back cleanly in `sm_glm()` on
  unusual R knot vectors, and sorts interior knots before lowering in
  `glm_to_r()`.
- Cohort and parallel-in-time SIMD paths now propagate `NaN` exit hazards and
  half-step survival factors instead of replacing them with zero, compute
  parallel block bounds without 32-bit signed integer overflow on very long
  horizons, and validate floating-point table group codes before integer
  conversion on both CPU and OpenCL GPU.
- `sm_xgboost()` no longer reuses a cached compact forest from an earlier model
  of the same shape when models are loaded and freed in the same session.
- OpenCL GPU runs now propagate `NaN` exit hazards to state-rate cashflows like
  the CPU solver, complete static host-to-device uploads before returning on
  errors, and respect device `__local` memory limits in 2D cooperative mode.
- Intensities and payments compiled with `sm_r()` that compute the same expression
  of time, duration and data evaluate it once per person and step, in the fused
  and the generic kernel. Two transitions and two payments that share one field
  took 30 % less time with `options(smkov.kernel = "generic")` and 17 % less with
  the default fused kernel.
- The fused kernel evaluates intensities and payments only at durations that
  can hold probability, as the generic kernel does. It evaluated them at every
  duration up to the current time, so an expensive intensity of a state that
  people enter late could take several times longer than with
  `options(smkov.kernel = "generic")`.

- `sm_export_rate()` and `sm_read_rate()` exchange fitted numeric rates with
  Python, JACT, and the native C and C++ interfaces. Export supports numeric
  GLMs and single-output `nnet` fits, including networks with skip connections.
  Supported XGBoost boosters exchange their standard JSON model files with
  R, Python, C++ and C through a shared native reader.

- `as_sm_glm()` converts a fit from `stats::glm()` or `MASS::glm.nb()` without
  fitting again. `predict()` then runs in the C++ engine without the model matrix
  of `newdata`, and the object is smaller to store.
- Portfolio assembly checks output sizes before allocating combined probability
  and cashflow arrays. Oversized outputs report how to reduce the request.
- `glm_to_r()` follows R's interval order for unsorted `cut()` breakpoints and
  preserves numeric bin codes and reused factor labels.
- Portfolio buckets that reuse a plan validate the fitted factor levels, factor
  codes, and `cut()` bounds before evaluating rates.
- Projections reject covariates in a `cut()` interval absent from the fitted data.
  Computed `cut()` inputs outside the fitted intervals give a missing rate.
- Large portfolios with a narrow range of horizons within each initial-state
  group take less time to plan, even when one group has much longer horizons.
- Kernels for models where people only start in states, and nobody can enter
  one, compile with Apple Clang. These models used the slower generic kernel on
  macOS.
- Threads on macOS have the stack that a large compiled kernel needs.
- `predict()` without `newdata` works for `sm_glm(model = TRUE)` fits with
  transformed variables, with `se.fit = TRUE` or `type = "terms"`. It evaluated
  `log(x)` again and could read `x` from the workspace. It also respects `terms`.
- A matrix predictor with one column, for example `scale(x)`, gives a coefficient
  named `scale(x)` as in `stats::glm()`. The name was `scale(x)1`.
- New vignette `vignette("policyholder-behaviour")`: surrender, paid-up
  policies and rho-modified probabilities, also when the premium paying and
  paid-up states are not hierarchical.
- Model kernels compile on Linux installations of R whose `Makeconf` has a
  comment after the linker flags. The comment marker was passed to the compiler,
  and the projection used the slower generic kernel.
- Projections with the generic kernel no longer risk a crash on x86-64 Linux. The
  working arrays of the vectorised solver were aligned to 16 bytes, while its
  AVX2 and AVX-512 code needs 32 and 64.
- `floor()` and `ceiling()` of zero keep the sign that R gives in vectorised
  functions. `1 / ceiling(0)` was `-Inf` there.
- `predict()` for `sm_glm()` fits agrees with `stats::predict.glm()` in three more
  cases. `type = "terms"` is centred at plain column means when the fit has
  weights or a two-column binomial response. Standard errors are `NaN` when no
  residual degrees of freedom are left to estimate the dispersion. They were
  computed with a dispersion of 1, also in `summary()` and `vcov()`. Predictions
  without `newdata` include the rows that `na.exclude` left out.

# smkov 0.2.0

First public release.

- Fit transition intensities in R with `sm_glm()`, or supply rate tables and
  functions. Project multi-state models with time in state, individual
  covariates, and person-specific horizons.
- Get occupancy, duration distributions, expected cashflows, and present values
  from one projection. Filter output tables by the states, people, and times
  you need. Use prepared models for repeated scenarios and exact aggregation
  for portfolio totals.
- Run projections on multicore CPUs or supported OpenCL GPUs. Automatic device
  selection includes CPU fallback. GLM fitting also supports OpenCL float64.
- Use the shared C++17 engine from R, C++, and the versioned C interface.
  The documentation includes a fitted R projection, matching C and C++
  portfolio examples, and a live notebook for performance and numerical parity.
