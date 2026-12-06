# smkov

![Workflow: fit transition rates with a native GLM or supply your own rates, project on CPU or OpenCL GPU, and return probabilities and cashflow tables.](.github/assets/smkov-hero.svg)

**Fit transition rates from data and project state probabilities, time in
state, and expected cashflows in one solve.** Start with fitted rates, tables,
or functions. The declarative interface and
approach to the semi-Markov forward equations were inspired by [JACT](https://github.com/stojl/jact).
smkov adds native GLM fitting and a C++17 engine shared by R, Python, C++, and C
on multicore CPUs and OpenCL GPUs. The Python package runs models written with JAX on that engine.

[Examples](#choose-your-interface) · [Fitted model exchange](docs/fitted-models.md) · [CPU and GPU](#cpu-and-gpu) · [Benchmarks](#performance-at-a-glance) · [Documentation](#documentation)

## Choose your interface

The portfolio examples project the same three people and check the same
probabilities, cashflows, and present values in all four interfaces.

| Interface | Install and learn | Run the shared portfolio | Agent skill |
|---|---|---|---|
| Python / JACT | [Python quickstart](frontends/python/README.md) | [portfolio.py](frontends/python/examples/portfolio.py) | [Python](frontends/python/src/smkov/agents/smkov-python/SKILL.md) |
| R | [R quickstart](frontends/r/README.md) | [portfolio.R](frontends/r/inst/examples/portfolio.R) | [R](frontends/r/inst/agents/smkov/SKILL.md) |
| C++ | [C++ quickstart](examples/README.md#c-quickstart) | [portfolio.cpp](examples/portfolio.cpp) | [C++](core/agents/smkov-cpp/SKILL.md) |
| C | [C ABI quickstart](examples/README.md#c-abi) | [portfolio.c](examples/portfolio.c) | [C](abi/agents/smkov-c/SKILL.md) |

The [fitted mortality example](docs/fitted-models.md#project-one-fit-in-every-frontend)
trains a GLM or neural network in Python or R and checks the same saved model
in every frontend. See the [cross-language checks](tests/integration/cross_language/README.md).

## From observed transitions to decisions

- **Fit rates.** Fit a Poisson GLM with a log-exposure offset to estimate
  event rates per unit time. Use [Python](frontends/python/README.md#from-data-to-a-projection),
  [R](frontends/r/vignettes/from-data.Rmd), or the [C++ GLM API](core/include/smkov/glm.h).
  Share compatible GLMs, networks, and XGBoost boosters through
  [fitted model files](docs/fitted-models.md).
- **Project a population.** A semi-Markov model can let recovery depend on
  time since onset and can pay for care after a waiting period. Rates and
  cashflows can depend on projection time, duration in the current state,
  and each person's covariates. See the [portfolio examples](#choose-your-interface).
- **Get several views in one solve.** Request occupancy, annual cashflows,
  and present values together. The [coverage table](docs/architecture.md#frontend-coverage)
  lists the available inputs and outputs for each interface.

## Fit a rate and project

Start with the [Python fit-and-project example](frontends/python/README.md#from-data-to-a-projection)
or the R example below. The [native C++ GLM API](core/include/smkov/glm.h)
accepts a design matrix and exposure offsets.

Fit a disability onset rate from simulated event counts and person-years at risk. In the projection, attained age is starting age plus elapsed time `t`, and `d` is time since entering the current state.

The solve returns state occupancy, annual costs, and present values. Use
`as.data.frame()` to select the year-five disability probabilities directly,
or request `prob_full(as_df = TRUE)` for probabilities filtered by time,
duration, state, or individual. [Probability outputs](frontends/r/vignettes/smkov.Rmd)

<details>
<summary>Run the R example</summary>

Follow the [R installation guide](frontends/r/README.md#installation) before running the example.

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

</details>

<details>
<summary>Run the Python example</summary>

Follow the [Python installation guide](frontends/python/README.md#installation) before running the example.

```python
import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov

rng = np.random.default_rng(1)
age = rng.uniform(30, 70, 5000)
sex = rng.choice(["female", "male"], 5000)
exposure = rng.uniform(0.5, 1.0, 5000)
level = exposure * np.exp(0.06 * (age - 50) + 0.4 * (sex == "male"))


def fit_rate(events):
    return smkov.glm(events, {"age": age, "sex": sex}, "poisson", offset=np.log(exposure))


onset = fit_rate(rng.poisson(0.02 * level))
death = fit_rate(rng.poisson(0.01 * level))


def terms(t, d, *, age, sex):
    return {"age": age[:, None] + t, "sex": sex[:, None]}


space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): onset.intensity(terms),
        ("healthy", "dead"): death.intensity(terms),
        ("disabled", "healthy"): lambda t, d, **_: 0.8 * jnp.exp(-0.7 * d) + 0.05,
        ("disabled", "dead"): death.intensity(terms),
    }
)
care = space.cashflows({"care": cf.StateRate({"disabled": lambda t, d, **_: 12000.0})})

result = smkov.solve(
    model,
    initial="healthy",
    horizon=10,
    steps_per_unit=12,
    record_every=12,
    cashflows=care,
    cashflow_views={
        "yearly": cf.Total(),
        "present_value": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True),
    },
    age=jnp.asarray([45.0, 60.0]),
    sex=jnp.asarray(onset.encode("sex", ["male", "female"])),
)
print(result.probability[-1])  # one row per person, one column per state
print(result.cashflows["present_value"])
```

</details>

![Results from the quickstart: fitted annual disability onset by age and duration, projected state occupancy, and expected annual care and onset costs for a member starting at age 55.](.github/assets/smkov-quickstart-output.png)

For the member starting at age 55, the fitted model gives a 7.1% probability
of being disabled at year five.

[Read real-world input requirements](frontends/r/vignettes/from-data.Rmd#prepare-your-own-transition-data) · [Run the same supplied-rate example in R, Python, C, or C++](examples/README.md)

## CPU and GPU

R and Python accept `"auto"`, `"cpu"`, and `"gpu"` for fitting and projections.
C++ exposes the device selection in its native API. The C ABI runs on CPU.
A suitable OpenCL float64 GPU can help with large, parallel workloads.
CPU vectorization, multithreading, and exact cohort reduction can make small
or structured portfolios faster on CPU. Compare with your own inputs, output
requests, and hardware. GPU support uses the installed driver at run time,
with automatic CPU fallback and an option to require the GPU.

For large portfolios, request only the outputs you need. See the
[Python execution guide](frontends/python/README.md#compiled-kernels-and-gpus),
[R performance guide](frontends/r/vignettes/performance.Rmd), and
[native OpenCL example](examples/README.md#opencl-and-verification).

## Performance at a glance

[Run the live CPU/GPU notebook](docs/benchmark.qmd) · [Published CPU benchmark protocol](docs/benchmark.md)

<!-- benchmark-results:start -->

The first public release establishes the baseline for future paired measurements.
The live notebook measures the installed release and checks numerical agreement.

<!-- benchmark-results:end -->

## Documentation

| What you want to do | Read |
|---|---|
| Run a portfolio in your language | [Shared examples](#choose-your-interface) |
| Project JACT models or fit rates from Python | [smkov for Python](frontends/python/README.md) |
| Exchange fitted rates across frontends | [Fitted model exchange](docs/fitted-models.md) |
| Use or extend the native engine | [C and C++ quickstart](examples/README.md) · [Architecture](docs/architecture.md) |
| Fit counts and exposure, map predictors, or use existing rates | [From transition data to projections](frontends/r/vignettes/from-data.Rmd) |
| Define starting states, durations, and per-person horizons | [Getting started in R](frontends/r/vignettes/smkov.Rmd) |
| Export tables, group cashflows, or compare discount curves | [Cashflows and views](frontends/r/vignettes/valuation.Rmd) |
| Choose a device, batch large runs, or inspect speed | [Performance guide](frontends/r/vignettes/performance.Rmd) |
| Check accuracy and understand the numerical scheme | [Validation](frontends/r/vignettes/validation.Rmd) · [Method](docs/method.md) |
| Build and verify package artifacts | [Changes and releases](docs/releasing.md) |

[Contributing](CONTRIBUTING.md) · Changes: [R](frontends/r/NEWS.md), [Python](frontends/python/NEWS.md) · [Citation](CITATION.cff) · [Apache 2.0 license](LICENSE) · [Notice](NOTICE)
