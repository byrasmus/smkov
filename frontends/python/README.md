# smkov for Python

smkov runs [JACT](https://github.com/stojl/jact) models on its native C++ engine and fits
generalised linear models that give their intensities. You write the model with JACT's
`StateSpace`, `Model` and `cashflows`, and replace `jact.solve()` by `smkov.solve()`.
JACT and JAX are dependencies. smkov contains no copy of them.

See the [Python documentation site](https://byrasmus.github.io/smkov/python/) for the
full [API reference](https://byrasmus.github.io/smkov/python/reference/), executed guides,
and [NEWS](https://byrasmus.github.io/smkov/python/news/).

## Install

A source install needs CPython 3.12 or later and GCC or Clang on `PATH`
(on Windows from [Rtools](https://cran.r-project.org/bin/windows/Rtools/) or MSYS2).

```sh
pip install "git+https://github.com/byrasmus/smkov#subdirectory=frontends/python"
```

The released wheels for Linux (x86-64 and ARM64), macOS 11 and later, and Windows x86-64
need no compiler and install with `python -m pip install path/to/wheel.whl`. They include
the native CPU extension and the headers used for optional runtime kernel compilation. See
[building and verifying Python artifacts](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#python-distribution).
The supported JAX versions are in the 0.12.0 series. JAX 0.12.1 changed
`jax.numpy.interp()` in a way that requires a native translation update.

For repeated source builds, set `SMKOV_BUILD_LAUNCHER=ccache` with ccache on
`PATH`. Use `SMKOV_BUILD_JOBS` to set the maximum number of concurrent C++
compilations. The default is two.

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
| [`portfolio.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/portfolio.py) | Project cashflows and probabilities for a three-person portfolio |
| [`glm.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/glm.py) | Fitted rates with a spline in age and bins of duration |
| [`rate_tables.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/rate_tables.py) | Rates looked up in a table |
| [`neural_net.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/neural_net.py) | A neural network as intensity |
| [`portable_rate.py`](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend) | Train a Poisson GLM or PyTorch network and send the fitted rate to R, C++, or C |
| [`xgboost_cox.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/xgboost_cox.py) | A saved XGBoost model with a baseline hazard |
| [`gpu.py`](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/gpu.py) | The same portfolio on the CPU and on a GPU |

Run `python -m smkov.examples.portfolio --aggregate` for the shared weighted
portfolio, or use `solve(aggregate=True, portfolio_weights=...)` with your own model.

The [Python agent skill](https://github.com/byrasmus/smkov/blob/main/frontends/python/src/smkov/agents/smkov-python/SKILL.md)
ships in the wheel at `smkov/agents/smkov-python/SKILL.md`. The
[shared example](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md)
has equivalent R, C++, and C versions.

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
  raises `smkov.UnsupportedFunctionError` by default. Pass `engine="auto"` to allow a
  JACT solve with a `smkov.FallbackWarning` naming the function and reason.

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

`smkov.glm()` takes a formula on a Polars table. Install the table extra with `pip install 'smkov[polars]'`.

```python
import polars as pl

table = pl.DataFrame(
    {
        "events": rng.poisson(0.02 * level),
        "age": age,
        "sex": sex,
        "duration": rng.uniform(0, 8, 5000),
        "years": exposure,
    }
)
fit = smkov.glm(
    "events ~ cr(age, df=4) * C(sex, reference='male') + bins(duration, [0, 1, 3, 25])",
    data=table,
    family="poisson",
    exposure="years",
)
print(fit)  # estimates, standard errors, p-values, deviance and AIC
print(fit.to_frame().head())  # the same as a table, with confidence intervals
```

The same model using arrays takes one array per term:

```python
fit = smkov.glm(
    table["events"].to_numpy(),
    {
        "age": smkov.Spline(age, df=4, natural=True),
        "sex": smkov.Factor(sex, reference="male"),
        "duration": smkov.Bins(table["duration"].to_numpy(), [0, 1, 3, 25]),
    },
    "poisson",
    interactions=[("age", "sex")],
    offset=np.log(exposure),
)
```

- In a formula, `cr()` is a natural cubic spline, `bs()` a B-spline, `bins()` intervals and
  `C()` a factor; `a:b` is a product and `a*b` means `a + b + a:b`. Options are literals.
- Text becomes a factor. `Factor` sets the levels and the reference, `Bins` cuts a number into
  intervals, and `Spline` supplies a B-spline or natural cubic spline basis. An array with
  two axes gives one column per second index.
- An interaction is a product of two or more terms. Without an intercept the first factor has
  a coefficient for every level.
- There are weights, offsets and an elastic net penalty. The families are Gaussian, binomial,
  Poisson, gamma, inverse Gaussian, Tweedie, negative binomial, quasi-binomial and
  quasi-Poisson.
- A fit has `coefficients`, `to_frame()`, `standard_errors`, `covariance`, `deviance`, `aic`, `bic` and
  `log_likelihood`. `predict()` gives the mean, the linear predictor or the part of each term,
  with standard errors if you ask for them.
- `intensity()` turns the fit into a function for a JACT model, and `encode()` turns the values
  of a factor into the codes that the function expects.

## Exchange fitted rates

`smkov.export_rate(fit, "glm.smrate")` saves a fitted smkov GLM with numeric
or spline terms, including interactions. R can read it with `sm_read_rate()`.
The exported response is per unit exposure, as in `fit.intensity()`.
The inverse link must lower to the supported scalar operations.

Open a rate fitted in R, Python, or PyTorch and map the projection inputs to
its features. In R, `sm_export_rate()` also accepts fitted single-output
`nnet` models. This example writes a small GLM first so it can run on its own.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import smkov

portable_fit = smkov.glm([2, 4, 3, 7], {"age": [0.0, 1.0, 2.0, 3.0]}, "poisson", threads=1)
with TemporaryDirectory() as directory:
    file = smkov.export_rate(portable_fit, Path(directory) / "mortality.smrate")
    rate = smkov.read_rate(file)


def features(t, d, *, age):
    return {"age": age[:, None] + t}


mortality = rate.intensity(features)
```

Pass `mortality` as a transition in a JACT model. For standalone predictions,
call `rate.predict(age=...)`. The feature names in `rate.inputs` come
from the file. Set `JAX_ENABLE_X64=1` for float64 predictions and for
float64 solves in JACT.

Use `smkov.export_rate(net.eval(), "network.smrate", inputs=["age", "d"])`
for a fitted float64 PyTorch `nn.Sequential` with `Linear`, `Tanh`, `ReLU`,
`Sigmoid` or `Identity` layers and one output per row.
`smkov.export_torch_rate()` is the network-specific entry point.
Set `log_rate=True` if the network returns a log-rate. Supply the same
feature transformations and input order as in training. PyTorch is
needed only for training and export.

## XGBoost

Save a fitted booster as standard XGBoost JSON with
`smkov.export_rate(booster, "model.json")`, `Booster.save_model()` in Python,
or `xgb.save()` in R. Read the same file with `smkov.read_rate()` or
`smkov.read_xgboost()` in Python, or `sm_read_rate()` in R. Prediction
needs only smkov.

`forest.intensity()` binds the saved names to individual covariates, `t` and
`d`. This form uses the native forest evaluator on CPU and OpenCL during
`smkov.solve()` and is also usable in JACT. Supply a constant baseline
with `forest.intensity(baseline=0.02)` for a Cox booster. Custom feature
and baseline functions use Python's general JAX expression path.

Supported models are single-output `gbtree` boosters with numeric splits
and objective `count:poisson`, `reg:squarederror` or `survival:cox`.
Pass `features=` in fitted column order to supply or rename feature names.

## Compiled kernels and GPUs

The engine has one solver for every model. When the solves of a model have taken half a
second, a background thread compiles a faster solver for its structure, and later solves use
it. This needs GCC or Clang on the computer. `kernel="compiled"` compiles it before the
first solve, and `kernel="generic"` never does. `smkov.kernels()` lists the kernels and the
reason if one failed.

Large solves run on an OpenCL GPU with float64 when that is expected to be faster.
For a projection, use `device="cpu"` or `device="gpu"`, with optional layouts
`"gpu:1d"`, `"gpu:2d"` and `"gpu:cohort"`. The GPU options are `gpu_device`,
`gpu_precision`, `gpu_max_chunk` and `gpu_fallback`. Set `gpu_fallback=False` to
require OpenCL when you request it. `smkov.devices()` lists the CPU and the detected GPUs.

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
pyright --project frontends/python
```

`native/` is the extension module, written against CPython's stable ABI, so one build works
for all later Python versions. After a change to it or to the native headers, run
`python frontends/python/build_backend/smkov_build.py`.

Install the `torch` extra to test PyTorch export. Set `SMKOV_TEST_RSCRIPT` to
the Rscript executable and make the matching smkov R package available
through `R_LIBS` to test the exchange in both directions.
