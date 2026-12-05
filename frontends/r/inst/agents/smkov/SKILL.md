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
  with `sm_table_check()`, or `sm_predict()` for batched predictions. Use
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
  calls separately.
- Avoid solving once per person, discount basis, or report. Use
  `aggregate = TRUE` with optional `weights` when you need exact portfolio
  totals and inputs repeat. Use `sm_prepare()` to reuse a fixed plan with
  fresh data or parameters. Use `duration_limits()` only when a verified
  approximation is acceptable.
- Omit unused rate arguments so factors can be tabulated on smaller grids.
  Supported R expressions compile in process. Use `sm_product()` or
  `sm_sum()` for explicit factorization and `sm_r()` for strict translation.
  `sm_cpp()` and `sm_precompile()` need a C++ toolchain.
- To diagnose a solve, enable `options(smkov.report = TRUE)` and run
  `sm_report(res)`. Validate unfamiliar models on a small case before
  scaling. Inspect probability mass and reconcile views to their components.

## Answering questions

Prefer the installed help, `news(package = "smkov")`, and bundled examples
when the installed version matters. Run `vignette(package = "smkov")` to
list installed vignettes. For repository work, read the matching source below.
When working outside the repository, these paths are relative to
`https://raw.githubusercontent.com/byrasmus/smkov/main/`.

| Question | Read |
|---|---|
| Overview, installation, and refreshing the skill | `README.md`, `frontends/r/README.md` |
| JAX models and GLMs in Python | `frontends/python/README.md` |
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
| Check a routine change or select an extended CI check | `docs/releasing.md` |
| C++ and C interfaces | `core/README.md`, `examples/README.md` |
| Documentation checks and maintenance | `CONTRIBUTING.md` |

If a repository source is unavailable, state which guidance you could not verify.
