# smkov (development version)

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
  first `solve_model()` return immediately with the generic kernel (or a
  built-in/disk-cached fused kernel) while unseen model structures compile in a
  background thread and upgrade automatically once ready. Use
  `sm_kernels(wait = TRUE)` to inspect or wait for background compilations.
- `options(smkov.kernel = )` accepts only `"auto"` and `"generic"`, as in Python,
  C++ and C; `"fused"`, which forced a synchronous compile, is gone.
  `attr(result, "kernel")` and `sm_report()$kernel` now name a compiled kernel
  `"compiled"` instead of `"fused"`, the same value as in the other frontends.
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
