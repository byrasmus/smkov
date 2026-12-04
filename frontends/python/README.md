# smkov for Python

smkov runs [JACT](https://github.com/stojl/jact) models on its native C++ engine and fits
generalised linear models that give their intensities. You write the model with JACT's
`StateSpace`, `Model` and `cashflows`, and replace `jact.solve()` by `smkov.solve()`.
JACT and JAX are dependencies. smkov contains no copy of them.

## Install

The package is built from source and needs Python 3.12 or later and GCC or Clang
(on Windows from [Rtools](https://cran.r-project.org/bin/windows/Rtools/) or MSYS2).

```sh
pip install "git+https://github.com/byrasmus/smkov#subdirectory=frontends/python"
```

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

The [portfolio example](examples/portfolio.py) solves the model that the R, C++ and C
examples solve.

## What you can rely on

- **Same numbers as JACT.** The equations, the grid and the results are those of
  `jact.solve()`. The tests compare every probability output, cashflow type, view and
  duration limit element by element in float64, to a difference of 1e-12 (absolute, plus
  1e-12 of the value).
- **float64 everywhere.** The engine computes in float64, also when JAX is set to float32.
  `smkov.solve()` returns NumPy arrays, or JAX arrays in the precision of JAX under `jit`
  and when the model runs in JACT.
- **`jax.jit`, `jax.grad` and `jax.vmap` work.** Under `jit` the functions of the model are
  translated once, when JAX traces the call. Without `jit` they are translated in every
  call, so use `jit` when you solve the same model many times. Derivatives are computed by `jact.solve()` and take the time that JACT takes.
  A batch from `vmap` is solved one member at a time, so put people along the first axis
  of the inputs instead.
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

- `threads=` replaces `devices=`. Projections run on the CPU. `smkov.glm()` can also use
  an OpenCL GPU.
- An input or a rate that is NaN or infinite gives an error instead of NaN results.
- A custom probability callback works on JACT's solver state, so it runs in JACT.

smkov uses some of JACT's internal functions to validate input in the same way, and
therefore requires one exact version of JACT.

## GLMs

`smkov.glm()` takes one array per term. Text becomes a factor. `smkov.Factor` sets the levels
and the reference level. Without an intercept the first factor has a coefficient for every
level. There are interactions of two terms, weights, offsets and an elastic
net penalty. The families are Gaussian, binomial, Poisson, gamma, inverse Gaussian, Tweedie,
negative binomial, quasi-binomial and quasi-Poisson.

A fit has `coefficients`, `standard_errors`, `covariance` and `predict()`. `intensity()` turns
it into a function for a JACT model, and `encode()` turns the values of a factor into the
codes that the function expects.

## Develop

```sh
pip install --editable "frontends/python[test]"
pytest frontends/python
ruff format --check frontends/python && ruff check frontends/python
```

`native/` is the extension module, written against CPython's stable ABI, so one build works
for all later Python versions. After a change to it or to the native headers, run
`python frontends/python/build_backend/smkov_build.py`.
