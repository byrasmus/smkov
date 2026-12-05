# smkov for Python

smkov runs [JACT](https://github.com/stojl/jact) models on its native C++ engine and fits
generalised linear models that give their intensities. You write the model with JACT's
`StateSpace`, `Model` and `cashflows`, and replace `jact.solve()` by `smkov.solve()`.
JACT and JAX are dependencies. smkov contains no copy of them.

## Install

A source install needs CPython 3.12 or later and GCC or Clang on `PATH`
(on Windows from [Rtools](https://cran.r-project.org/bin/windows/Rtools/) or MSYS2).

```sh
pip install "git+https://github.com/byrasmus/smkov#subdirectory=frontends/python"
```

A wheel built for your platform installs with `python -m pip install path/to/wheel.whl`.
It includes the native CPU extension and the headers used for optional runtime
kernel compilation. See [building and verifying Python artifacts](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#python-distribution).

## From data to a projection

Fit a death rate and a disability rate to counts of events and years of exposure. Then
project two people for ten years in monthly steps.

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

More examples, each with a printed result. From an installed wheel, run the
shared portfolio with `python -m smkov.examples.portfolio`.

| Example | Shows |
|---|---|
| [`portfolio.py`](examples/portfolio.py) | The model of the R, C++ and C examples |
| [`glm.py`](examples/glm.py) | Fitted rates with a spline in age and bins of duration |
| [`rate_tables.py`](examples/rate_tables.py) | Rates looked up in a table |
| [`neural_net.py`](examples/neural_net.py) | A neural network as intensity |
| [`xgboost_cox.py`](examples/xgboost_cox.py) | A saved XGBoost model with a baseline hazard |
| [`gpu.py`](examples/gpu.py) | The same portfolio on the CPU and on a GPU |

## What you can rely on

- **Same numbers as JACT.** The equations, the grid and the results are those of
  `jact.solve()`. The tests compare every probability output, cashflow type, view and
  duration limit element by element in float64, to a difference of 1e-12 (absolute, plus
  1e-12 of the value).
- **float64 everywhere.** The engine computes in float64, also when JAX is set to float32.
  `smkov.solve()` returns NumPy arrays, or JAX arrays in the precision of JAX under `jit`
  and when the model runs in JACT.
- **Results are not copied.** The NumPy arrays are the engine's own, in Fortran order. For
  large results that go on into JAX, call `smkov.solve()` in the same `jax.jit` function.
- **`jax.jit`, `jax.grad` and `jax.vmap` work.** Derivatives are computed by `jact.solve()`
  and take the time that JACT takes. A batch from `vmap` is solved one member at a time, so
  put people along the first axis of the inputs instead. A model may close over a traced
  number, such as a parameter that `jax.grad` differentiates: the engine reads its value at
  every solve.
- **A function is read once.** Its formula and the numbers that it captured are kept for
  later calls with the same function object, as in `jax.jit` and JACT. Define the function
  again after you change such a number, or pass the number as a solve input. Build the model
  once and reuse it. Cashflows, views and `derived` functions may be defined in the function
  that calls `smkov.solve()`: they are recognised by their code and the numbers they read.
- **No silent approximation.** smkov evaluates one formula per person and duration. It
  traces each of your functions for two small numbers of people and durations, and
  accepts the function only if every element is the same formula and the sizes of your
  solve give the same program. A function that takes a mean over people, branches on
  the number of people, draws random numbers or uses an operation without a translation
  runs in JACT instead, with a `smkov.FallbackWarning` that names the function and the
  reason. `engine="smkov"` gives an error instead of the warning.

smkov is made for portfolios and for models whose rates vary by person, time and duration.
JACT can be faster for repeated solves of one or a few people, and for rates that are
constant or have an expensive part that does not depend on time. Measure your own model.

Differences from `jact.solve()`:

- `threads=` and `device=` replace `devices=`.
- An input or a rate that is NaN or infinite gives an error instead of NaN results.
- A custom probability callback runs in JAX on the engine's probabilities, at all recorded
  times at once. One that reads JACT's integration state of a point mass (`d_0`,
  `initial_value` or `log_survival`), or closes over a value that JAX traces, runs in JACT.

smkov uses some of JACT's internal functions to validate input in the same way, and
therefore requires one exact version of JACT.

## GLMs

`smkov.glm()` takes one array per term:

```python
fit = smkov.glm(
    rng.poisson(0.02 * level),
    {
        "age": smkov.Spline(age, df=4, natural=True),
        "duration": smkov.Bins(rng.uniform(0, 8, 5000), [0, 1, 3, 25]),
        "sex": smkov.Factor(sex, reference="male"),
    },
    "poisson",
    interactions=[("age", "sex")],
    offset=np.log(exposure),
)
print(fit)  # estimates, standard errors, p-values, deviance and AIC
```

- Text becomes a factor. `Factor` sets the levels and the reference, `Bins` cuts a number into
  intervals, and `Spline` has the columns of R's `splines::bs()` and `splines::ns()`. An
  array with two axes gives one column per second index.
- An interaction is a product of two or more terms. Without an intercept the first factor has
  a coefficient for every level.
- There are weights, offsets and an elastic net penalty. The families are Gaussian, binomial,
  Poisson, gamma, inverse Gaussian, Tweedie, negative binomial, quasi-binomial and
  quasi-Poisson.
- A fit has `coefficients`, `standard_errors`, `covariance`, `deviance`, `aic`, `bic` and
  `log_likelihood`. `predict()` gives the mean, the linear predictor or the part of each term,
  with standard errors if you ask for them.
- `intensity()` turns the fit into a function for a JACT model, and `encode()` turns the values
  of a factor into the codes that the function expects.

## XGBoost

`smkov.read_xgboost("model.json")` reads a model that `Booster.save_model()` saved. XGBoost
itself is not needed. `intensity()` makes the predictions a rate of a JACT model. A
`survival:cox` model also needs its baseline hazard.

## Compiled kernels and GPUs

The engine has one solver for every model. When the solves of a model have taken half a
second, a background thread compiles a faster solver for its structure, and later solves use
it. This needs GCC or Clang on the computer. `kernel="compiled"` compiles it before the
first solve, and `kernel="generic"` never does. `smkov.kernels()` lists the kernels and the
reason if one failed.

Large solves run on an OpenCL GPU with float64 when that is expected to be faster.
`device="cpu"` or `device="gpu"` decides it yourself. `smkov.glm()` has the same argument.

| Environment variable | Effect |
|---|---|
| `SMKOV_CXX` | The command of the compiler for kernels |
| `SMKOV_CACHE_DIR` | The folder for compiled kernels and GPU programs |
| `OMP_NUM_THREADS` | The default number of CPU threads |

## Develop

```sh
pip install --editable "frontends/python[test]"
pytest frontends/python
ruff format --check frontends/python && ruff check frontends/python
```

`native/` is the extension module, written against CPython's stable ABI, so one build works
for all later Python versions. After a change to it or to the native headers, run
`python frontends/python/build_backend/smkov_build.py`.
