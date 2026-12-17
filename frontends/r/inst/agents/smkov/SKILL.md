---
name: smkov
description: Use when writing R code with the smkov package or verifying how it fits transition rates, projects semi-Markov models on CPU or GPU, and returns probabilities, durations, and cashflows.
---

# Modelling with smkov

Use the installed package help for signatures and behavior. Start with
`?sm_glm`, `?glm_to_r`, `?solve_model`, and `?probability_outputs` as needed.
See [Answering questions](#answering-questions) for the corresponding guides.

## Fit or supply transition rates

- Use `sm_export_rate(fit, file)` to share a fitted numeric GLM or a
  single-output `nnet` fit with Python, JACT, or the native engine. Set
  `log_rate = TRUE` for networks trained on the log-rate. `sm_read_rate(file)`
  reads portable rates as R transition functions. See `?sm_export_rate`.

- For event counts and time at risk, fit a Poisson model with
  `sm_glm(events ~ predictors + offset(log(exposure)), family = poisson(), data = observations)`.
  Each fit uses exposure in the origin state for its transition. Keep exposure
  and the projection grid in the same time units. `sm_glm.fit()` accepts a
  matrix design.
- Pass a supported `sm_glm()`, `stats::glm()`, or `stats::lm()` formula fit to
  `glm_to_r()`. Map attained age with `map = list(attained_age = ~ age + t)`,
  time since entering the state with `d = "duration"` when the fit used a
  duration column, and exposure with `constants = list(exposure = 1)` to
  obtain a rate per unit time. Supply fitted factor levels or codes and keep
  policy covariates in `cut()` intervals represented in the fit.
- To predict many rows from an existing `stats::glm()` or `MASS::glm.nb()` fit,
  convert it with `as_sm_glm()` and call `predict()` on the result. Nothing is
  fitted again, and `newdata` is not expanded to a model matrix.
- For supplied rates, use scalars, vectorized functions, or `sm_table()`.
  `intensity_from_model()` accepts a compatible predictor and a feature
  function. For an expensive predictor, consider `sm_table_from_model()`
  with `sm_table_check(table, model, newdata = points)` for accuracy on held-out
  rows, or `sm_predict()` for batched predictions. Use
  `sm_xgboost()` or `sm_read_rate()` for compatible boosters saved as
  standard XGBoost JSON in any language.
- Rate arguments declare inputs. `t` is elapsed projection time, `d` resets
  when entering a state, and `initial_duration` is the starting duration
  where it is unambiguous. Other arguments name columns of `data`, entries of
  `params`, or fields declared with `derived`. Return one rate per person or a
  shared scalar. Use vectorized branching such as `ifelse()`.

## Project and choose outputs

1. Declare states and allowed transitions with `state_space()`. Give each
   transition one rate in `build_model()`, using `transitions`, `exits`, or
   `groups` as appropriate.
2. Pass one row of covariates per person to `solve_model()`. Supply initial
   states, optional starting durations, horizon, steps per unit, and a
   recording interval. Use `initial_per_individual()` for mixed starting
   states or `initial_distribution()` for mixtures of starting masses.
   `sm_check()` checks inputs and estimates output sizes without solving.
3. Name the requested results in `outputs`. Read them from `res$outputs`.
   Use one probability output and add the cashflow views you need to that
   solve.

| Need | Use |
|---|---|
| State occupancy | `prob_state()`. Use `as_df = TRUE` for long rows. |
| Probability by time in state | `prob_full(as_df = TRUE, time = 5, duration = c(0, 1, 2), state = "disabled")`. The duration table combines density and point mass. |
| Cashflows by period | `view_raw(as_df = TRUE)`, `view_by_state()`, or `view_by_kind()`. Use `view_group()` for a single sum. |
| Named columns for several sums | `view_table(benefits = ~ annuity + death, net = ~ benefits + premium)`. Put negative premium amounts in the cashflows if they are deductions. |
| Present values at several discount rates | Add separate `view_pv()` requests to the same `outputs` list. |

Declare payment amounts with `cashflows()` and `cf_state_rate()`,
`cf_transition_lump()`, `cf_scheduled_event()`, or `cf_duration_event()`.
Using amount 1 for a state rate gives expected time in that state. Using
amount 1 for a transition lump gives the expected transition count.

For probability data frames, `time`, `duration` (on duration outputs), `state`,
and `id` select rows in C++ before the table is built. For streamed cashflow
data frames (`view_table()` and `view_*(as_df = TRUE)`), `from`, `to`, and `id`
select intervals and individuals directly in C++. On a returned `sm_result`,
`as.data.frame()` accepts the same native filters (`time`, `state`, `id` for
probabilities; `view`, `component`, `from`, `to`, `id` for cashflows) plus
`weights` for weighted portfolio output (`as.data.frame(res, what = "cashflows",
view = "pv", weights = people$policies)`). Use `summary()` for portfolio totals
or `plot()` to inspect results.

## Run a fitted-rate example

The bundled example fits rates with both `sm_glm()` and `stats::glm()`,
maps the fits to projection inputs, and returns named occupancy and present
value outputs. The example runs from the installed package.

```r
library(smkov)
source(system.file("examples", "glm.R", package = "smkov"), local = TRUE)

disabled_at_end <- as.data.frame(
  res,
  time = max(res$times),
  state = "disabled"
)
present_values <- as.data.frame(res, what = "cashflows", view = "pv")
disabled_at_end
present_values
```

## Write optimal functions for the compiler

Keep three things separate: **native execution**, **numerical correctness**,
and **actual speed**. `sm_report(res)$optimal` proves that `smkov` ran the
model natively on the compiled kernel without R fallback; it does **not** prove
that your formula is written in the fastest mathematical form.

1. **Map `(profile, time, duration)` dependencies first.** For every expensive
   intensity or payment term, write down which of profile covariates (`data`),
   time (`t`), and state duration (`d`) it actually depends on:
   - Omit unused arguments so 1D (`t`, `d`, or profile-only) factors tabulate on
     small grids.
   - Split mathematically separable products or sums with `sm_product()` and
     `sm_sum()` so `(t)`-only and `(d)`-only factors stay on 1D grids instead of
     being recomputed on `(profile, time, duration)`.
   - For `(profile, duration)`-only subexpressions inside a 3-axis payment,
     either keep them cleanly isolated so the IR auto-stages them across
     calculation steps, or precompute a runtime numeric vector/matrix in
     `params` and index it natively with `sm_lookup()`, `sm_interp()`,
     `tbl[idx]`, or `mat[cbind(i, j)]` (use `cbind(i, j)` rather than
     `mat[i, j]` so vectorized R evaluation returns one value per point). Runtime table references
     bind as data in O(1) IR nodes without compile-time expansion and stay on
     the native compiled path while time-dependent factors remain native.
   - Use `approx()`, `approxfun()`, `findInterval()`, `sm_lookup()`,
     `sm_interp()`, or `sm_table()` for curves and tables of any knot count; all
     lower directly to native O(log M) / O(1) SIMD and OpenCL operations.
2. **Default fallback guard.** By default (`options(smkov.allow_fallback = FALSE)`),
   `solve_model()` rejects unintended slow multi-axis or per-step R fallbacks
   with the offending expression, diagnostic code, and rewrite advice. Fix the
   expression (e.g., replace `if ()` with `ifelse()`, use `sm_lookup()` /
   `approx()`, or split factors); only set `options(smkov.allow_fallback = TRUE)`
   (or `options(smkov.auto_r = FALSE)`) when you explicitly accept slow R
   execution. Explicit `intensity_from_model()`, `sm_predict()`, and custom
   `probability` callbacks remain allowed.
3. **Instant `sm_prepare()`, automatic parallelism, and reuse contract.** `sm_prepare()` and
   `solve_model()` always run the unified compiled kernel with in-process JIT
   evaluation—no external C++ kernel build or wait step is required. Cold IR
   compilation, small-table batching, row-group preparation, portfolio
   planning/scattering, aggregation, state-frame summation, and GLM column
   centering/scaling parallelize automatically across `threads` with bit-identical
   results across thread counts. On reuse, fresh
   numeric values with matching dimensions flow through; 1D runtime table
   parameters adapt dynamically to new lengths; changed matrix dimensions,
   fixed-shape parameter lengths, or specialized static parameters are rejected
   with an error asking you to call `sm_prepare()` again. Always verify plan
   reuse with an `A -> B -> A` check against fresh plans.
4. **Verify correctness per stream and profile, then benchmark A/B pairs.**
   - Check element-wise max deviation per cashflow stream and per profile
     (including first/last valid table indices and boundary durations), not only
     a global `all.equal()`. Confirm `sm_report(res)$optimal` and
     `attr(res, "kernel") == "compiled"` with zero fallback.
   - Run paired, interleaved A/B timings on identical profiles, grid, and
     outputs. Report input/table preparation, cold and cached `sm_prepare()`,
     first `solve_model()`, warm `solve_model()` median and spread (IQR), and
     the `tabulate` vs `solve` breakdown (`options(smkov.timing = TRUE)`).
   - Keep correctness assertions separate from fixed wall-clock second limits in
     CI, where CPU load varies.

## Choose a device and check the result

- Use `device = "auto"` for both `sm_glm()` and `solve_model()` unless there is
  a reason to choose separately. `sm_devices()` lists usable devices. A small
  portfolio or an exactly aggregated one can suit CPU SIMD. Benchmark large
  heterogeneous duration-dependent portfolios on the CPU and a usable
  OpenCL float64 GPU with identical inputs and output requests.
- An explicit GPU request can fall back to CPU. Set
  `options(smkov.gpu_fallback = FALSE)` when comparing backends and verify
  the actual device in `fit$used_gpu` or `attr(res, "device")`. Compare
  numerical values before drawing speed conclusions. Time first and warm
  calls separately. Supply a fixed negative-binomial theta for GPU fitting.
- Check that `start` follows coefficient order and that `etastart` and
  `mustart` are finite and aligned with the observations. To inspect the final
  working quantities, fit with `keep_fitted = TRUE`.
- Avoid solving once per person, discount basis, or report. Use
  `aggregate = TRUE` with optional `weights` when you need exact portfolio
  totals and inputs repeat. The `portfolio.R` example accepts `--aggregate` for
  the shared weighted portfolio. Use `sm_prepare()` to reuse a fixed plan with
  fresh data or parameters. Use `duration_limits()` only when a verified
  approximation is acceptable.
- Supported R expressions compile in process (`sm_r()` requires translation at
  declaration time). `sm_cpp()` and `sm_precompile()` need a C++ toolchain;
  prefer native R expressions with `sm_lookup()`/`approx()` over 3-axis
  `sm_cpp()` so the IR can split and stage subexpressions across axes.
- To diagnose a solve, enable `options(smkov.report = TRUE)` and run
  `sm_report(res)`. Validate unfamiliar models on a small case before
  scaling. Inspect probability mass and reconcile views to their components.
- To see where a long solve spends its time, run it with
  `options(smkov.report = TRUE)` and follow the "To do" lines
  (`sm_report(res)$actions`). Each batch sends a message (class
  `"sm_progress"`) with individuals done, `tabulate` and `solve` seconds, the
  estimated time left and the kernel. Afterwards read `sm_report(res)$batches`:
  much `tabulate` time points to the functions in `sm_report(res)$table`
  (tiers `C` and `D`). Stop early and fix the
  cause if the first batches predict too long a run. With
  `aggregate = TRUE`, a report keeps all batch results in memory.

## Answering questions

Prefer the installed help, `news(package = "smkov")`, and bundled examples
when the installed version matters. Run `vignette(package = "smkov")` to
list installed vignettes. For repository work, read the matching source below.
When working outside the repository, these paths are relative to
`https://raw.githubusercontent.com/byrasmus/smkov/main/`.

| Question | Read |
|---|---|
| Overview, installation, and refreshing the skill | `README.md`, `frontends/r/README.md` |
| Fitted models across frontends | `docs/fitted-models.md` |
| Run cross-language fitted model checks | `tests/integration/cross_language/README.md` |
| Build frontend packages, check a routine change, or select an extended CI check | `docs/releasing.md` |
| GLM fitting, predictor mapping, and rate tables | `frontends/r/vignettes/from-data.Rmd` |
| Initial conditions, state occupancy, and duration filters | `frontends/r/vignettes/smkov.Rmd` |
| Cashflow views, data frames, and interval filters | `frontends/r/vignettes/valuation.Rmd` |
| Shared predictors and derived fields | `frontends/r/vignettes/shared-calculations.Rmd` |
| Surrender, paid-up policies, and a factor locked in at a transition | `frontends/r/vignettes/policyholder-behaviour.Rmd` |
| CPU/GPU selection, aggregation, and reports | `frontends/r/vignettes/performance.Rmd` |
| Compiled rates and XGBoost | `frontends/r/vignettes/compiled-code.Rmd` |
| Long horizons and duration limits | `frontends/r/vignettes/long-horizons.Rmd` |
| Numerical checks and closed forms | `frontends/r/vignettes/validation.Rmd` |
| Live CPU/GPU fitting and projection timings | `docs/benchmark.qmd` |
| Published CPU benchmark protocol | `docs/benchmark.md` |
| Equations, GLM estimation, and numerical method | `docs/method.md` |
| Engine design and options | `docs/architecture.md` |
| C++ and C interfaces | `frontends/cpp/README.md`, `frontends/cpp/examples/README.md` |
| Documentation checks and maintenance | `CONTRIBUTING.md` |

If a repository source is unavailable, state which guidance you could not verify.
