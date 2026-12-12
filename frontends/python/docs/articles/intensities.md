# Writing intensities

An intensity, a payment and a view weight are ordinary JAX functions. smkov reads each one
once, translates it to the engine's intermediate representation, and evaluates it in native
code for every person and duration, using machine code where the platform supports it.

```python exec="on" source="above" session="intensities"
import warnings

import jact
import jax.numpy as jnp
import numpy as np

import smkov

space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
age = jnp.asarray([40.0, 55.0, 70.0])
```

## What translates

A function translates when every element of its result is the same formula of `t`, `d` and
the inputs of one person. That covers arithmetic, `jnp.exp`, `jnp.log`, powers, `jnp.where`,
comparisons, `jnp.minimum` and `jnp.maximum`, `jnp.clip`, `jnp.interp`,
`RegularGridInterpolator`, matrix products with fixed weights (small networks), indexing
into fixed tables, and the rates of fitted [GLMs](glm.md), [rate files](fitted-models.md)
and XGBoost models.

```python exec="on" source="above" result="text" session="intensities"
def gompertz_with_select(t, d, *, age):
    attained = age[:, None] + t
    select = jnp.where(d < 2, 1.5 - 0.25 * d, 1.0)
    return jnp.minimum(0.00005 * jnp.exp(0.09 * attained) * select, 1.0)


model = space.build(transitions={("alive", "dead"): gompertz_with_select})
result = smkov.solve(model, "alive", 20, 12, record_every=120, age=age, engine="smkov")
print(result.probability[:, :, 0].round(4))
```

With the default `engine="smkov"`, an unsupported function raises an error that names
the function and the reason.

## What falls back

smkov traces each function for two small numbers of people and durations, and accepts it
only if every element is the same formula and the sizes of your solve give the same program.
A function that takes a mean over people, branches on the number of people, draws random
numbers or uses an operation without a translation raises
[`UnsupportedFunctionError`][smkov.UnsupportedFunctionError]. Pass `engine="auto"` to
allow a JACT solve with a [`FallbackWarning`][smkov.FallbackWarning].

```python exec="on" source="above" result="text" session="intensities"
def relative_to_portfolio(t, d, *, age):
    attained = age[:, None] + t
    return 0.001 * jnp.exp(0.09 * (attained - jnp.mean(attained)))


mixing = space.build(transitions={("alive", "dead"): relative_to_portfolio})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    smkov.solve(mixing, "alive", 5, 12, age=age, engine="auto")
print(caught[0].category.__name__ + ":", caught[0].message)

try:
    smkov.solve(mixing, "alive", 5, 12, age=age)
except smkov.UnsupportedFunctionError as error:
    print("UnsupportedFunctionError:", error)
```

Turn the warning into an error in tests with
`warnings.simplefilter("error", smkov.FallbackWarning)`.

## Rate tables

A table is an interpolation in JAX. `jnp.interp` interpolates in one dimension and holds the
end values beyond the table; `RegularGridInterpolator` interpolates on a grid of any
dimension. Both run as native lookups.

```python exec="on" source="above" result="text" session="intensities"
AGES = np.arange(20.0, 101.0, 5.0)
RATES = 0.0003 + 0.000025 * np.exp(0.096 * AGES)


def table_mortality(t, d, *, age):
    return jnp.interp(age[:, None] + t, AGES, RATES)


tabled = space.build(transitions={("alive", "dead"): table_mortality})
print(smkov.solve(tabled, "alive", 10, 12, record_every=60, age=age).probability[:, :, 0].round(4))
```

### Any fitted model as a table

A model that JAX cannot trace, such as a scikit-learn or LightGBM estimator, a pipeline
or a function of a Polars table, becomes a rate with `smkov.tabulate()`. It passes a Polars
`DataFrame` to the predictor. If the predictor expects an array, wrap it in a function
that calls `frame.to_numpy()`. Tabulation evaluates every combination of the grid before
the solve. Numbers are
knots to interpolate between; text columns are factors, which the rate reads as the codes
of `encode()`. The table compares itself with the model at the midpoints between the
knots, so you see at once whether the grid is fine enough, and it raises above
`tolerance=`. Outside the knots the default stops the solve and names the person and
time. Set `extrapolate="clamp"`, `"linear"` or `"zero"` to stay at the closest value,
continue the boundary segment or return zero. You can set options per numeric axis.
For example, `method={"duration": "step"}` keeps age linear and holds the lower knot's
value between durations. Use `continuity={"duration": "left"}` to hold the upper knot's
value instead.

```python exec="on" source="above" result="text" session="intensities"
class Mortality:  # stands for any fitted estimator with predict()
    def predict(self, frame):
        male = np.where(frame["sex"] == "male", 1.25, 1.0)
        return 0.0003 + 0.000025 * np.exp(0.096 * frame["age"].to_numpy()) * male


table = smkov.tabulate(
    Mortality(),
    {"age": np.arange(20.0, 121.0, 2.0), "sex": ["female", "male"]},
    nonnegative=True,
)
print(table.check)

rate = table.intensity(lambda t, d, *, age, sex: {"age": age[:, None] + t, "sex": sex[:, None]})
tabulated = space.build(transitions={("alive", "dead"): rate})
sex = table.encode("sex", ["female", "male", "male"])
result = smkov.solve(tabulated, "alive", 10, 12, record_every=60, age=age, sex=sex)
print(result.probability[:, :, 0].round(4))
```

`smkov.RateTable(grid, values)` makes the same rate from values you already have.

Use `predict()` for rates at selected rows, and `compare()` to check agreement
with the fitted model on those rows. The comparison also works for a table you
created from values or tabulated with `check=False`.

```python exec="on" source="above" result="text" session="intensities"
import polars as pl

held_out = pl.DataFrame({"age": [31.5, 65.5], "sex": ["female", "male"]})
print(table.predict(held_out).round(6))
print(table.compare(Mortality(), points=held_out, tolerance=0.005))
```

### Exact predictions of any fitted model

`smkov.Predictor` calls the model at every time step, duration cell and person of the
projection grid, with no interpolation. It skips duration cells that no mass can reach yet,
so the model need not be defined at durations longer than the time elapsed, and it must give
finite predictions at every other point. The native solver collects the points of each batch
and calls
`predict()` with up to 65,536 rows at a time, so a vectorised model is called a few times
per solve, not once per step. The arguments of the feature function are one-dimensional
NumPy arrays with one entry per point. Return what `predict()` takes: an array with one row
per point, or a Polars or pandas table. Prefer a table when the model depends on few
continuous inputs and the portfolio is large; prefer a predictor when it reads many
continuous inputs per person or when its predictions must be exact.

```python exec="on" source="above" result="text" session="intensities"
class Hazard:  # stands for any fitted estimator with predict()
    def predict(self, x):
        return 0.0003 + 0.000025 * np.exp(0.096 * x[:, 0]) * (1 + 0.5 * np.exp(-x[:, 1]))


exact = smkov.Predictor(Hazard()).intensity(lambda t, d, *, age: np.column_stack([age + t, d]))
predicted = space.build(transitions={("alive", "dead"): exact})
result = smkov.solve(predicted, "alive", 10, 12, record_every=60, age=age)
print(result.probability[:, :, 0].round(4))
```

A feature function reads solve inputs that are numbers or have one value per person. The
solve stops with the person, time and duration of the first prediction that is not finite,
and an exception of the model reaches the caller unchanged. `jact.solve()` evaluates the same
intensity through `jax.pure_callback()`, which makes it a reference for the native result.

## Intensities written in C++

Some rates are clearer as a loop or with local arrays than as a JAX expression.
`smkov.cpp()` compiles the body of a C++ function that returns the value at one point, clock
time `t` and duration `d`, and the solver calls it from its parallel kernel with no Python in
between. Name the solve inputs that the code reads: `data` with one value per person,
`params` shared by everybody. A shared parameter is a number or a `smkov.Table`; the code
reads its first value as `p`, the array as `p_` and its length as `p_len_`.

```python
mortality = smkov.cpp(
    "real s = 0;"
    " for (int i = 0; i < level_len_; ++i) s += level_[i] * exp(-i * d);"
    " return s * exp(0.096 * (age + t));",
    data=["age"],
    params=["level"],
)
model = space.build(transitions={("alive", "dead"): mortality})
result = smkov.solve(model, "alive", 10, 12, age=age, level=smkov.Table([2.5e-5, 1.2e-5]))
```

Code that is one expression is split at its top-level `+`, `-` and `*` into parts by the
inputs they read, each compiled on its own: in `0.0002 * exp(0.08 * (age + t)) * (1 + exp(-d))`
the part of `d` is evaluated once per duration, not for every person and step. Each solve
compares the parts with the code as written at a few points and stops if they differ;
`split=False` keeps the code whole, and `rate.parts` shows the parts.

The code is compiled when `cpp()` is called, so a mistake raises at once with the compiler's
message, and the machine code is kept on disk for later sessions. Values that depend on `t` or
`d` have the type `real`, so that the solver evaluates several durations at once with SIMD
instructions; write `select(condition, a, b)` instead of `?:` and `if` on them. Code that
does not allow that is compiled as scalar code with a warning, and `simd=True` makes it an
error. `smkov.report(result).functions` shows `"c++"` or `"c++ in parts"` for such a rate and
the axes it reads, which come from the names `t`, `d` and `data` in the code.

`smkov.native()` uses a function that your own package compiled with `SM_POINT_FUNCTION` of
`<smkov/cpu/plugin.h>` (in `smkov.include_directory()`) and loads with `ctypes`. Both run on
the CPU: a solve that asks for the GPU runs on the CPU and records why, because OpenCL cannot
call machine code of the host. `jact.solve()` calls the same machine code through
`jax.pure_callback()`.

## Neural networks

A network written in JAX with fixed weights translates to a formula like any other. The
weights are numbers that the function captures.

```python exec="on" source="above" result="text" session="intensities"
key = np.random.default_rng(3)
W1, b1 = key.normal(0, 0.3, (2, 8)), key.normal(0, 0.1, 8)
W2, b2 = key.normal(0, 0.3, 8), -6.0


def network(t, d, *, age):
    attained, duration = jnp.broadcast_arrays((age[:, None] + t - 60) / 20, d / 10)
    hidden = jnp.tanh(jnp.stack([attained, duration], axis=-1) @ W1 + b1)
    return jnp.exp(hidden @ W2 + b2)


neural = space.build(transitions={("alive", "dead"): network})
print(
    smkov.solve(neural, "alive", 10, 12, record_every=60, age=age, engine="smkov")
    .probability[:, :, 0]
    .round(4)
)
```

The [neural network example](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/neural_net.py)
trains one on simulated data, and [Fitted models across languages](fitted-models.md) exports
a PyTorch network for R, C++ and C.

## Shared calculations

Rates and payments that compute the same expression of time, duration and person evaluate it
once per person and step, in the compiled and in the generic kernel. You do not have to do
anything for that. To share an expensive feature explicitly, declare it as a derived field
on `space.build(derived=...)`, `space.cashflows(derived=...)` or `smkov.solve(derived=...)`.
A field's argument names declare what it depends on.

```python exec="on" source="above" result="text" session="intensities"
two_state = jact.StateSpace(
    ["active", "disabled", "dead"],
    [("active", "disabled"), ("active", "dead"), ("disabled", "dead")],
)
model = two_state.build(
    transitions={
        ("active", "disabled"): lambda t, d, *, frailty, **_: 0.004 * frailty,
        ("active", "dead"): lambda t, d, *, frailty, **_: 0.001 * frailty,
        ("disabled", "dead"): lambda t, d, *, frailty, **_: 0.003 * frailty * (1 + jnp.exp(-d)),
    },
    derived={"frailty": lambda t, *, age: jnp.exp(0.08 * (age[:, None] + t - 50))},
)
print(smkov.solve(model, "active", 10, 12, record_every=120, age=age).probability[-1].round(4))
```

A field that depends on `d` but not on `t` is computed once per grid and reused at every step.

## Functions are read once

The formula of a function and the numbers that it captured are kept for later calls with the
same function object, as in `jax.jit` and JACT. Define the function again after you change
such a number, or pass the number as a solve input. Cashflows, views and `derived` functions
may be defined in the function that calls `smkov.solve()`: they are recognised by their code
and the numbers they read.

```python exec="on" source="above" result="text" session="intensities"
def scaled(t, d, *, age, level):
    return level * 0.00005 * jnp.exp(0.09 * (age[:, None] + t))


scaled_model = space.build(transitions={("alive", "dead"): scaled})
for level in (1.0, 1.5):
    alive = smkov.solve(scaled_model, "alive", 10, 12, age=age, level=level).probability[-1, :, 0]
    print(f"level {level}:", alive.round(4))
```

## Derivatives and transformations

`jax.jit`, `jax.grad` and `jax.vmap` work with `smkov.solve()`. Derivatives are computed by
`jact.solve()`; a model may close over a traced number, such as a parameter that `jax.grad`
differentiates, and the engine reads its value at every solve.

```python exec="on" source="above" result="text" session="intensities"
import jax


def survival(level):
    people = jnp.asarray([40.0, 55.0, 70.0])  # created in float64, like the parameter
    model = space.build(
        transitions={
            ("alive", "dead"): lambda t, d, *, age: (
                level * 0.00005 * jnp.exp(0.09 * (age[:, None] + t))
            )
        }
    )
    return smkov.solve(model, "alive", 10, 12, age=people).probability[-1, :, 0].sum()


with jax.enable_x64(True):
    print("expected survivors:", float(survival(1.0)))
    print("derivative in the level:", float(jax.grad(survival)(1.0)))
```
