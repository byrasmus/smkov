# Getting started

smkov projects who is in which state, and what that costs, for a portfolio of people moving
between states. Rates may depend on calendar time `t`, on the time `d` a person has spent in
the current state, and on each person's own data. You write the model with
[JACT](https://github.com/stojl/jact) and solve it with [`smkov.solve()`][smkov.solve]. To
estimate rates from observations first, see [From data to projections](from-data.md).

```python exec="on" source="above" session="start"
import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf
from jact import probability as prob

import smkov
```

## 1. Topology

A state space holds the states and the allowed transitions only. It has no rates and no data.

```python exec="on" source="above" result="text" session="start"
space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
print("states:   ", space.states)
print("absorbing:", space.absorbing)
print("exits of disabled:", space.exits("disabled"))
```

Use the state-space JSON format to exchange the state names and allowed moves.
It carries the topology. Add the transition intensities after loading it.

```python exec="on" source="above" result="text" session="start"
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temporary:
    file = Path(temporary) / "topology.json"
    space.to_json(str(file))
    space = smkov.read_state_space(file)
print(space.states)
```

## 2. Intensities

An intensity is a JAX function `f(t, d, **inputs)`:

| Argument | Shape | Meaning |
|---|---|---|
| `t` | scalar | Time since the start of the projection |
| `d` | `(D,)` | The grid of durations in the current state, duration axis last |
| an input, such as `age` | `(B,)` | One value per person, passed to `smkov.solve()` by name |

The result must broadcast to `(B, D)`: one rate per person and duration. A per-person value
therefore gets an axis for the duration, `age[:, None]`, and a rate of duration alone may
return `(D,)`. Declare only the inputs that a function reads, and catch the rest with `**_`.

```python exec="on" source="above" session="start"
def onset(t, d, *, age, sex, **_):
    return 0.0004 * jnp.exp(0.06 * (age[:, None] + t - 20)) * (1 + 0.2 * sex[:, None])


def healthy_death(t, d, *, age, **_):
    return 0.00005 * jnp.exp(0.09 * (age[:, None] + t - 20))


def recovery(t, d, **_):
    return 0.8 * jnp.exp(-0.7 * d) + 0.05


def disabled_death(t, d, *, age, **_):
    return 0.0002 * jnp.exp(0.08 * (age[:, None] + t - 20)) * (1 + 0.5 * jnp.exp(-d))


model = space.build(
    transitions={
        ("healthy", "disabled"): onset,
        ("healthy", "dead"): healthy_death,
        ("disabled", "healthy"): recovery,
        ("disabled", "dead"): disabled_death,
    }
)
```

!!! tip "One formula per person and duration"
    smkov translates each function into one formula that it evaluates in native code for
    every person and duration. Write the rate as you would for one person; anything that
    mixes people, such as a mean over the portfolio, raises
    [`UnsupportedFunctionError`][smkov.UnsupportedFunctionError]. Pass `engine="auto"`
    to allow a JACT solve with a warning. See
    [Writing intensities](intensities.md) for what translates.

## 3. Cashflows and views

Cashflows are declared once for the state space. Views choose what the solve returns: here
the yearly total, and its present value at 2% as one number per person.

```python exec="on" source="above" session="start"
cashflows = space.cashflows(
    {
        "premium": cf.StateRate({"healthy": lambda t, d, *, salary, **_: -0.05 * salary[:, None]}),
        "benefit": cf.StateRate(
            {"disabled": lambda t, d, *, salary, **_: 0.6 * salary[:, None] * (d >= 0.25)}
        ),
        "death": cf.TransitionLump(
            {("healthy", "dead"): lambda t, d, *, salary, **_: 2 * salary[:, None]}
        ),
    }
)
views = {
    "yearly": cf.Total(),
    "present_value": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True),
}
```

[Cashflows and views](valuation.md) covers every component and view.

## 4. Solve

```python exec="on" source="above" result="text" session="start"
age = jnp.asarray([30.0, 45.0, 60.0])
sex = jnp.asarray([0.0, 1.0, 0.0])
salary = jnp.asarray([4e5, 5e5, 6e5])

result = smkov.solve(
    model,
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
    record_every=12,
    cashflows=cashflows,
    cashflow_views=views,
    age=age,
    sex=sex,
    salary=salary,
)
print(result.probability[-1].round(5))
print(result.cashflows["present_value"].round(0))
```

`smkov.check()` takes the same arguments, translates every function and returns the
shape and memory of each output instead of solving, so that a mistake or a result too large
for memory shows up first:

```python exec="on" source="above" result="text" session="start"
plan = smkov.check(
    model,
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
    record_every=12,
    cashflows=cashflows,
    cashflow_views=views,
    age=age,
    sex=sex,
    salary=salary,
)
print(plan)
```

The grid has `steps_per_unit` steps per unit of time, here months of a year, for `horizon`
units. `record_every` sets how often probabilities and streamed cashflows are recorded.

| Argument | Meaning |
|---|---|
| `initial`, `initial_duration` | Where people start. See [initial distributions](#7-initial-distributions). |
| `horizon`, `steps_per_unit`, `record_every` | The grid: the length, the steps per unit of time and the steps per record. |
| `probability` | What to record about the states. See [probability outputs](#5-getting-results-out). |
| `cashflows`, `cashflow_views` | Payments and the views of them to return. |
| `intensity_duration_limit`, `payment_duration_limit`, `probability_duration_limit` | Hold functions constant above a duration, or compress the density. See [Performance](performance.md#duration-limits). |
| `derived` | Fields computed once and shared by several functions. See [Writing intensities](intensities.md#shared-calculations). |
| `threads`, `device`, `kernel`, `engine` | Where and how the solve runs. See [Performance](performance.md). |
| any other name | A solve input, read by functions that declare it. |

## 5. Getting results out

A result has three fields: `states`, `probability` and `cashflows`. Probabilities have the
axes (time, person, state). They include time 0, so 30 years recorded every 12 monthly
steps give 31 rows.

```python exec="on" source="above" result="text" session="start"
print(result.states)
print("probability:", result.probability.shape)
print("yearly cashflow:", result.cashflows["yearly"].shape)
print("present value:", result.cashflows["present_value"].shape)
print("each row sums to one:", np.allclose(result.probability.sum(axis=-1), 1))
```

Streamed cashflows have one row per recorded interval and no row for time 0. The arrays are
NumPy arrays in float64, owned by the engine, in Fortran order.

`smkov.to_frame()` turns them into one long Polars table, per person or summed over the
portfolio with optional weights, ready to plot, export or join. Selections by `time`,
`state`, `person`, `view`, `component`, `start` and `end` are made by the engine before
the table is built. It needs Polars: `pip install "smkov[polars]"`.

```python exec="on" source="above" result="text" session="start"
print(smkov.to_frame(result, time=[0, 30], state="disabled"))
policies = np.asarray([120.0, 80.0, 40.0])  # people each model point stands for
print(smkov.to_frame(result, weights=policies, time=30))
print(smkov.to_frame(result, "cashflows", view="present_value", weights=policies))
```

`probability=` chooses what to record about the states. Use the smallest output that answers
the question:

| Output | Shape | Contents |
|---|---|---|
| `prob.StateProbability()` (default) | `(T, B, S)` | Occupancy per state |
| `prob.DensityProbability()` | `(T, B, S)` | Occupancy without point masses |
| `prob.Density()` | `(T, B, S, D)` | The density over duration per state |
| `prob.PointMass()` | `{state: (T, B)}` | The mass that has not left its initial state |
| `prob.Tail()` | `mass`, `duration` `(T, B, S)` | The tail beyond a probability duration limit |
| `prob.Full()`, `prob.MarginalComponents()` | dictionaries | Density and point masses together |
| `None` | | No probabilities, for valuation only |

```python exec="on" source="above" result="text" session="start"
density = smkov.solve(
    model,
    "healthy",
    5,
    12,
    record_every=12,
    probability=prob.Density(),
    age=age,
    sex=sex,
    salary=salary,
)
print("density:", density.probability.shape)
# The share of the 60-year-old who is disabled after 5 years, by years since onset.
disabled = density.probability[-1, 2, 1]
print(np.add.reduceat(disabled, np.arange(0, disabled.size, 12)).round(5))
print(smkov.to_frame(density, time=5, state="disabled", person=2, duration=[0, 1, 2]))
```

Duration tables use the left edge of each density cell. `Full()` also includes the
exact duration of each initial point mass and the representative duration of the tail,
when recorded. The table combines their probabilities wherever the durations coincide.

## 6. Recipes: common quantities as cashflows

Many quantities are integrals over time, and a cashflow with a terminal view computes them
without recording the density.

```python exec="on" source="above" result="text" session="start"
measures = space.cashflows(
    {
        "years_disabled": cf.StateRate({"disabled": lambda t, d, **_: 1.0}),
        "years_disabled_over_1": cf.StateRate({"disabled": lambda t, d, **_: 1.0 * (d > 1)}),
        "onsets": cf.TransitionLump({("healthy", "disabled"): lambda t, d, **_: 1.0}),
    }
)
expected = smkov.solve(
    model,
    "healthy",
    30,
    12,
    probability=None,
    cashflows=measures,
    cashflow_views={"total": cf.Raw(terminal=True)},
    age=age,
    sex=sex,
    salary=salary,
)
for name, values in expected.cashflows["total"].items():
    print(f"{name:<22}", values.round(3))
```

| Quantity | Component |
|---|---|
| Expected time in a state | `StateRate` paying 1 |
| Expected time beyond a waiting period | `StateRate` paying `1.0 * (d > w)` |
| Expected number of transitions | `TransitionLump` paying 1 |
| Present value | any component and a view with `weight=` and `terminal=True` |

## 7. Initial distributions

Use the simplest start that represents the problem:

| Start | How |
|---|---|
| Everyone in one state at duration 0 | `initial="healthy"` |
| One state, a duration per person | `initial="disabled", initial_duration=durations` |
| A state per person | an integer array of state indices, with `initial_duration=` |
| A mixture of states | `space.initial_distribution({...})` |

```python exec="on" source="above" result="text" session="start"
two = jnp.asarray([45.0, 60.0])
mixed = space.initial_distribution(
    {
        "healthy": {"mass": jnp.asarray([0.9, 0.7]), "duration": 0.0},
        "disabled": {"mass": jnp.asarray([0.1, 0.3]), "duration": jnp.asarray([2.0, 5.0])},
    }
)
started = smkov.solve(
    model, mixed, 10, 12, record_every=60, age=two, sex=jnp.zeros(2), salary=jnp.ones(2)
)
print(started.probability[:, :, 1].round(4))  # disabled, at 0, 5 and 10 years

per_person = smkov.solve(
    model,
    jnp.asarray([0, 1]),
    10,
    12,
    initial_duration=jnp.asarray([0.0, 3.0]),
    record_every=60,
    age=two,
    sex=jnp.zeros(2),
    salary=jnp.ones(2),
)
print(per_person.probability[0].round(4))  # the first in healthy, the second disabled
```

## 8. Common pitfalls

- **A rate of shape `(B,)`.** Give per-person values a duration axis, `age[:, None]`, so the
  result broadcasts to `(B, D)`.
- **Inputs of different lengths.** Every input with a first axis must have the same number of
  people. Scalars are shared constants.
- **Changing a captured number.** A function is read once. Define it again after you change
  a number that it captures, or pass the number as a solve input.
- **NaN or infinite inputs.** smkov raises an error instead of returning NaN results.
- **`devices=`.** JACT's argument is replaced by `threads=` and `device=`.

## 9. Making large portfolios fast

- Put people along the first axis of the inputs and solve them in one call. A batch from
  `jax.vmap` is solved one member at a time.
- Build the model once and reuse it, so the translation is reused.
- Let the solver compile a kernel for the model, and use a GPU for large portfolios. See
  [Performance](performance.md).

## Further reading

- [Cashflows and views](valuation.md)
- [Fitting GLMs](glm.md)
- [Writing intensities](intensities.md)
- [`smkov.solve()` reference](../reference/solving.md)
