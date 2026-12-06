# smkov in R <img src="man/figures/logo.svg" align="right" height="100" alt="smkov logo" />

Fit transition rates with `sm_glm()` and feed them into a semi-Markov model,
or start with supplied rates. Compute state probabilities, time in state,
and expected cashflows on the multicore CPU or an OpenCL float64 GPU.

## Installation

Install with `remotes::install_github("byrasmus/smkov", subdir = "frontends/r")`.
Building from source requires R ≥ 4.3 and a C++17 toolchain (Rtools on Windows).
The installed package traces supported R expressions and compiles them in
process. A runtime toolchain is needed for `sm_cpp()` and for building custom
native modules. [Compiled code guide](https://byrasmus.github.io/smkov/r/articles/compiled-code.html)

## Quickstart

Start with the [fit-and-project example](https://github.com/byrasmus/smkov/blob/main/README.md#fit-a-rate-and-project)
to estimate disability rates from event counts and exposure. Project annual
costs, present value, and state probabilities in one solve, then filter the
results as you build the table. The [cashflow guide](https://byrasmus.github.io/smkov/r/articles/valuation.html)
covers formula views, interval filters, and weighted portfolio totals.

If you already have rates, run the three-person portfolio included with the
package. The same model and outputs are available in
[Python, C++, and C](https://github.com/byrasmus/smkov#choose-your-interface).

```r
library(smkov)
source(system.file("examples", "portfolio.R", package = "smkov"), local = TRUE)
summary(res)
head(as.data.frame(res, what = "cashflows", portfolio = TRUE))
```

## Guides

Use `sm_export_rate()` to send a fitted numeric GLM or single-output
`nnet` model to Python, JACT, or the native engine. XGBoost boosters travel
as standard JSON. `sm_read_rate()` accepts these files and scalar rate
files fitted in R or Python. See
[the R reference](https://byrasmus.github.io/smkov/r/reference/sm_export_rate.html)
and [cross-language model exchange guide](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md).

| Task | Guide |
|---|---|
| Fit counts and exposure, map a fitted model, or use a rate table | [From transition data to projections](https://byrasmus.github.io/smkov/r/articles/from-data.html) |
| Define states, initial conditions, and per-person horizons | [Getting started](https://byrasmus.github.io/smkov/r/articles/smkov.html) |
| Request multiple cashflow views and export data frames | [Cashflows and views](https://byrasmus.github.io/smkov/r/articles/valuation.html) |
| Share predictors across transitions and payments | [Shared calculations](https://byrasmus.github.io/smkov/r/articles/shared-calculations.html) |
| Compare CPU and GPU, aggregate, or reuse a solve plan | [Performance](https://byrasmus.github.io/smkov/r/articles/performance.html) |
| Model surrender and paid-up policies with rho-modified probabilities | [Policyholder behaviour](https://byrasmus.github.io/smkov/r/articles/policyholder-behaviour.html) |
| Choose duration cutoffs and check their effect | [Duration limits](https://byrasmus.github.io/smkov/r/articles/long-horizons.html) |
| Trace models, use XGBoost, or precompile custom rates | [Compiled code](https://byrasmus.github.io/smkov/r/articles/compiled-code.html) |
| Check accuracy against closed forms | [Validation](https://byrasmus.github.io/smkov/r/articles/validation.html) |

Use `help(package = "smkov")` for the function reference and
`vignette(package = "smkov")` for installed guides. The
[live notebook](https://github.com/byrasmus/smkov/blob/main/docs/benchmark.qmd) fits and solves on your machine.
The [method](https://github.com/byrasmus/smkov/blob/main/docs/method.md) documents the statistical and numerical
formulas.

## Runnable examples

Examples are available through `system.file("examples", package = "smkov")`.

| Script | Shows |
|---|---|
| [`portfolio.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/portfolio.R) | The three-person portfolio shared with Python, C++, and C |
| [`glm.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/glm.R) | Fit rates with `sm_glm()` and `stats::glm()` and project with both |
| [`gpu.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/gpu.R) | Inspect devices, require a GPU, and check agreement with the CPU |
| [`neural-net.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/neural-net.R) | Use or tabulate predictions from a fitted network |
| [`portable-rate.R`](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend) | Train a Poisson GLM or `nnet` in R and project the same fitted rate across frontends |
| [`xgboost.R`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/xgboost.R) | Use a saved XGBoost ensemble |
| [`disabilityhazards/`](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/examples/disabilityhazards/README.md) | Ship precompiled intensities in an R package |

## Agent skill

The [bundled skill](https://github.com/byrasmus/smkov/blob/main/frontends/r/inst/agents/smkov/SKILL.md) guides agents through
GLM fitting, CPU/GPU projection, and filtered outputs. Install it for the
current project with `sm_setup_skill(".agents")`, or use `".claude"` for
Claude Code. After upgrading smkov, refresh the project copy with
`sm_setup_skill(".agents", overwrite = TRUE)`. Use `sm_agent_skill()` to
find the copy bundled with the installed package.

## Acknowledgements

The declarative modeling workflow and the approach to the semi-Markov
forward equations were inspired by [JACT](https://github.com/stojl/jact).

The native GLM fitting workflow and the C++17 engine are smkov implementations.
[Method and references](https://github.com/byrasmus/smkov/blob/main/docs/method.md#6-references-and-prior-art)

[Changelog](https://byrasmus.github.io/smkov/r/news/index.html) · [Issues](https://github.com/byrasmus/smkov/issues) · [Security](https://github.com/byrasmus/smkov/blob/main/SECURITY.md)
