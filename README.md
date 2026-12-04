# smkov

![Workflow: fit transition rates with a native GLM or supply your own rates, project on CPU or OpenCL GPU, and return probabilities and cashflow tables.](.github/assets/smkov-hero.svg)

**Fit transition rates from data and project state probabilities, time in
state, and expected cashflows in one solve.** Start in R with a formula, a
fitted model, a rate table, or a function. The declarative interface and
approach to the semi-Markov forward equations were inspired by [JACT](https://github.com/stojl/jact).
smkov adds native GLM fitting and a C++17 engine shared by R, Python, C++, and C
on multicore CPUs and OpenCL GPUs. The Python package runs models written with JAX on that engine.

[Quickstart](#quickstart-in-r) · [Documentation](https://byrasmus.github.io/smkov/) · [CPU and GPU](#cpu-and-gpu) · [Benchmarks](#performance-at-a-glance) · [Python](frontends/python/README.md) · [C and C++](examples/README.md)

## From observed transitions to decisions

- **Fit rates.** `sm_glm()` fits GLMs in the native engine, with an R formula
  interface, regularization, and optional OpenCL float64 fitting. For event
  counts, a Poisson model with a log-exposure offset estimates rates per unit
  of time. `glm_to_r()` turns the fit into a rate for projection.
  [Fit from data](frontends/r/vignettes/from-data.Rmd)
- **Project a population.** A semi-Markov model can let recovery depend on
  time since onset and can pay for care after a waiting period. Rates and
  cashflows can depend on projection time, duration in the current state,
  and each person's covariates. [Projection guide](frontends/r/vignettes/smkov.Rmd)
- **Get several views in one solve.** Combine cashflow components with formulas
  in `view_table()` and calculate present values with `view_pv()`. Select
  intervals and individuals when requesting a table, or use `as.data.frame()`
  to select cashflow components and calculate weighted portfolio totals.
  [Cashflows and views](frontends/r/vignettes/valuation.Rmd)

## Quickstart in R

Install with `remotes::install_github("byrasmus/smkov", subdir = "frontends/r")`.
Building the package requires R ≥ 4.3 and a C++17 toolchain (Rtools on Windows).

### Fit a rate and project

Fit a disability onset rate from simulated event counts and person-years at risk. In the projection, attained age is starting age plus elapsed time `t`, and `d` is time since entering the current state.

The solve returns state occupancy, annual costs, and present values. Use
`as.data.frame()` to select the year-five disability probabilities directly,
or request `prob_full(as_df = TRUE)` for probabilities filtered by time,
duration, state, or individual. [Probability outputs](frontends/r/vignettes/smkov.Rmd)

```r
library(smkov)

set.seed(42)
training <- data.frame(
  attained_age = runif(8000, 35, 80),
  duration = runif(8000, 0, 8),
  exposure = runif(8000, 0.25, 1)
)
training$events <- with(training, {
  rate <- 0.012 * exp(0.055 * (attained_age - 50) + 0.65 * exp(-duration / 2))
  rpois(nrow(training), exposure * rate)
})
fit <- sm_glm(
  events ~ attained_age + exp(-duration / 2) + offset(log(exposure)),
  family = poisson(),
  data = training,
  threads = 2,
  device = "cpu"
)
onset <- glm_to_r(
  fit,
  d = "duration",
  map = list(attained_age = ~ age + t),
  constants = list(exposure = 1)
)

rates <- list(
  "healthy -> disabled" = onset,
  "healthy -> dead" = 0.01,
  "disabled -> healthy" = function(d) 0.18 * exp(-0.5 * d) + 0.04,
  "disabled -> dead" = 0.035
)
states <- state_space(c("healthy", "disabled", "dead"), names(rates))
model <- build_model(states, transitions = rates)
costs <- cashflows(
  states,
  care = cf_state_rate(disabled = 12000),
  onset = cf_transition_lump("healthy -> disabled" = 5000)
)

people <- data.frame(age = c(45, 55, 65), policies = c(120, 80, 40))
res <- solve_model(
  model,
  initial = "healthy",
  data = people,
  horizon = 5,
  steps_per_unit = 12,
  record_interval = 1,
  cashflows = costs,
  threads = 2,
  outputs = list(
    occupancy = prob_state(),
    annual = view_table(
      care_cost = ~ care,
      total = ~ care_cost + onset
    ),
    pv = view_pv(0.03, as_df = TRUE)
  )
)

year_five <- as.data.frame(
  res,
  time = 5,
  state = "disabled"
)
year_five
```

![Results from the quickstart: fitted annual disability onset by age and duration, projected state occupancy, and expected annual care and onset costs for a member starting at age 55.](.github/assets/smkov-quickstart-output.png)

For the member starting at age 55, the fitted model gives a 7.1% probability
of being disabled at year five.

[Read real-world input requirements](frontends/r/vignettes/from-data.Rmd#prepare-your-own-transition-data) · [Run the same supplied-rate example in R, Python, C, or C++](examples/README.md)

## CPU and GPU

Use `device = "auto"` for the default selection, or choose `"cpu"` or `"gpu"`
in both `sm_glm()` and `solve_model()`. `sm_devices()` lists usable devices.
A suitable OpenCL float64 GPU can help with large, parallel workloads.
CPU vectorization, multithreading, and exact cohort reduction can make small
or structured portfolios faster on CPU. Compare with your own inputs, output
requests, and hardware. GPU support uses the installed driver at run time,
with automatic CPU fallback and an option to require the GPU.

For large portfolios, request only the outputs you need. Use `aggregate = TRUE`
with optional `weights` when you need exact portfolio totals, or use
`sm_prepare()` to reuse the structure across scenarios.
[Performance guide](frontends/r/vignettes/performance.Rmd)

## Performance at a glance

[Run the live CPU/GPU notebook](docs/benchmark.qmd) · [Published CPU benchmark protocol](docs/benchmark.md)

<!-- benchmark-results:start -->

The first public release establishes the baseline for future paired measurements.
The live notebook measures the installed release and checks numerical agreement.

<!-- benchmark-results:end -->

## Documentation

| What you want to do | Read |
|---|---|
| Fit counts and exposure, map predictors, or use existing rates | [From transition data to projections](frontends/r/vignettes/from-data.Rmd) |
| Define starting states, durations, and per-person horizons | [Getting started in R](frontends/r/vignettes/smkov.Rmd) |
| Export tables, group cashflows, or compare discount curves | [Cashflows and views](frontends/r/vignettes/valuation.Rmd) |
| Choose a device, batch large runs, or inspect speed | [Performance guide](frontends/r/vignettes/performance.Rmd) |
| Check accuracy and understand the numerical scheme | [Validation](frontends/r/vignettes/validation.Rmd) · [Method](docs/method.md) |
| Project JAX models or fit rates from Python | [smkov for Python](frontends/python/README.md) |
| Use or extend the native engine | [C and C++ quickstart](examples/README.md) · [Architecture](docs/architecture.md) |

[Contributing](CONTRIBUTING.md) · [Changelog](frontends/r/NEWS.md) · [Citation](CITATION.cff) · [Apache 2.0 license](LICENSE) · [Notice](NOTICE)
