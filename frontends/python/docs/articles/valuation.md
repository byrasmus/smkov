# Cashflows and views

A valuation has two parts. **Components** say what is paid, where and when. **Views** say
which sums of the components the solve returns, with which weights. Both come from JACT's
`jact.cashflows` module, and smkov integrates them in its native engine.

```python exec="on" source="above" session="valuation"
import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov

space = jact.StateSpace(
    ["active", "disabled", "dead"],
    [("active", "disabled"), ("active", "dead"), ("disabled", "active"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("active", "disabled"): lambda t, d, *, age, **_: (
            0.002 * jnp.exp(0.05 * (age[:, None] + t - 40))
        ),
        ("active", "dead"): lambda t, d, *, age, **_: (
            0.0008 * jnp.exp(0.09 * (age[:, None] + t - 40))
        ),
        ("disabled", "active"): lambda t, d, **_: 0.6 * jnp.exp(-0.8 * d),
        ("disabled", "dead"): lambda t, d, *, age, **_: (
            0.002 * jnp.exp(0.08 * (age[:, None] + t - 40))
        ),
    }
)
age = jnp.asarray([35.0, 50.0])
salary = jnp.asarray([400000.0, 550000.0])
```

## The four component kinds

| Component | Pays | Function |
|---|---|---|
| `cf.StateRate({state: f})` | continuously while in a state, per unit of time | `f(t, d, **inputs)` |
| `cf.TransitionLump({(from, to): f})` | once on a transition | `f(t, d, **inputs)`, with `d` the duration before the jump |
| `cf.ScheduledEvent(when, {state: f})` | once at a fixed time, if in the state | `when(**inputs)` gives the time |
| `cf.DurationEvent({state: at}, {state: f})` | once when the duration in a state reaches `at` | `at` is a number, an array or `at(**inputs)` |

```python exec="on" source="above" result="text" session="valuation"
cashflows = space.cashflows(
    {
        "premium": cf.StateRate({"active": lambda t, d, *, salary, **_: -0.04 * salary[:, None]}),
        "disability_income": cf.StateRate(
            {"disabled": lambda t, d, *, salary, **_: 0.6 * salary[:, None] * (d >= 0.25)}
        ),
        "death_benefit": cf.TransitionLump(
            {
                ("active", "dead"): lambda t, d, *, salary, **_: 2.0 * salary[:, None],
                ("disabled", "dead"): lambda t, d, *, salary, **_: 1.0 * salary[:, None],
            }
        ),
        "retirement_lump": cf.ScheduledEvent(
            lambda *, age, **_: 67.0 - age,
            {"active": lambda t, d, *, salary, **_: 1.5 * salary[:, None]},
        ),
        "rehabilitation_grant": cf.DurationEvent(
            {"disabled": 2.0}, {"disabled": lambda t, d, **_: 25000.0}
        ),
    }
)
result = smkov.solve(
    model,
    initial="active",
    horizon=35,
    steps_per_unit=12,
    probability=None,
    cashflows=cashflows,
    cashflow_views={"total": cf.Raw(terminal=True)},
    age=age,
    salary=salary,
)
for name, values in result.cashflows["total"].items():
    print(f"{name:<22}", values.round(0))
```

A scheduled event pays at the time that `when` returns, one per person; here at age 67. A
duration event pays once when the time in the state reaches its target, here after two years
of disability. A target at or beyond the horizon pays nothing, even for a person whose initial
duration would reach it earlier.

## Views

A view is a sum of components with an optional weight. With `terminal=False`, the default, it
returns one value per recorded interval. With `terminal=True` it returns the accumulated sum
per person.

| View | Returns |
|---|---|
| `cf.Total()` | the sum of all components |
| `cf.Group([names])` | the sum of the named components |
| `cf.Raw()` / `cf.Raw(name)` | every component as a dictionary, or one component |
| `cf.ByState()` | a dictionary with one sum per state |
| `cf.ByKind()` | a dictionary with one sum per component kind |

The weight is a number, an array with one value per person, or a function `weight(t, **inputs)`
such as a discount factor. It is applied at every inner step, before the sums.

```python exec="on" source="above" result="text" session="valuation"
discount = lambda t, **_: jnp.exp(-0.025 * t)  # noqa: E731

views = {
    "pv": cf.Total(weight=discount, terminal=True),
    "pv_benefits": cf.Group(
        ["disability_income", "death_benefit", "retirement_lump", "rehabilitation_grant"],
        weight=discount,
        terminal=True,
    ),
    "pv_by_state": cf.ByState(weight=discount, terminal=True),
    "pv_by_kind": cf.ByKind(weight=discount, terminal=True),
    "yearly": cf.Total(),
}
valued = smkov.solve(
    model,
    "active",
    35,
    12,
    record_every=12,
    probability=None,
    cashflows=cashflows,
    cashflow_views=views,
    age=age,
    salary=salary,
)
print("present value:         ", valued.cashflows["pv"].round(0))
print("present value benefits:", valued.cashflows["pv_benefits"].round(0))
print("by state:", {k: v.round(0) for k, v in valued.cashflows["pv_by_state"].items()})
print("by kind: ", {k: v.round(0) for k, v in valued.cashflows["pv_by_kind"].items()})
print("yearly, first 5 years:\n", valued.cashflows["yearly"][:5].round(0))
```

## Several valuations in one solve

Every view comes from the same projection, so several bases cost little more than one. A
view weight that reads a solve input values each person on its own basis.

```python exec="on" source="above" result="text" session="valuation"
def discount_at(rate):
    return lambda t, **_: jnp.exp(-rate * t)


bases = {
    name: cf.Total(weight=discount_at(rate), terminal=True)
    for name, rate in {"1%": 0.01, "2.5%": 0.025, "4%": 0.04}.items()
}
bases["own rate"] = cf.Total(
    weight=lambda t, *, own_rate, **_: jnp.exp(-own_rate * t), terminal=True
)
several = smkov.solve(
    model,
    "active",
    35,
    12,
    probability=None,
    cashflows=cashflows,
    cashflow_views=bases,
    age=age,
    salary=salary,
    own_rate=jnp.asarray([0.02, 0.03]),
)
for name, values in several.cashflows.items():
    print(f"{name:<9}", values.round(0))
```

With Polars, `smkov.to_frame()` puts the views in one long table, and `pivot()`
gives one column per view: several named sums side by side.

```python exec="on" source="above" result="text" session="valuation"
import polars as pl

table = smkov.to_frame(several, "cashflows")
wide = table.pivot(index="person", on="view", values="value")
print(wide.with_columns(pl.col(pl.Float64).round(0)))
```

## Shared payment cores

When several payments are `weight(t, inputs) × core(t, d, inputs)`, register the core once
with `cores=` and refer to it with `cf.Scaled`. The engine integrates the core once and
scales it for each payment. Weights may not read `d`; keep duration in the core.

```python exec="on" source="above" result="text" session="valuation"
shared = space.cashflows(
    {
        "income": cf.StateRate(
            {"disabled": cf.Scaled("eligible", weight=lambda t, *, salary, **_: 0.60 * salary)}
        ),
        "pension": cf.StateRate(
            {"disabled": cf.Scaled("eligible", weight=lambda t, *, salary, **_: 0.10 * salary)}
        ),
    },
    cores={"eligible": lambda t, d, **_: jnp.where(d >= 0.5, 1.0, 0.0)},
)
scaled = smkov.solve(
    model,
    "active",
    35,
    12,
    probability=None,
    cashflows=shared,
    cashflow_views={"pv": cf.Raw(weight=discount, terminal=True)},
    age=age,
    salary=salary,
)
print({name: values.round(0) for name, values in scaled.cashflows["pv"].items()})
```

## Individual horizons

Pass the projection lengths in the same order as the other per-person inputs.
Here the second person stops halfway through their final annual interval.

```python exec="on" source="above" result="text" session="valuation"
portfolio = smkov.solve(
    model,
    "active",
    horizon=[2, 1.5],
    steps_per_unit=12,
    record_every=12,
    cashflows=cashflows,
    cashflow_views={"yearly": cf.Total(), "total": cf.Total(terminal=True)},
    age=age,
    salary=salary,
    kernel="generic",
)
print(portfolio.probability[:, :, 0].round(4))
print(portfolio.cashflows["yearly"].round(2))
print(portfolio.cashflows["total"].round(2))
```

The second person's probability at year 2 is `NaN`. Their second cashflow
interval includes payments through year 1.5, and their terminal view sums both
intervals. Any subsequent stream intervals are zero.

## Portfolio totals

Use `aggregate=True` when you need totals over the portfolio. Optional
`portfolio_weights` specify a count per person or profile. The engine merges
profiles with the same bound inputs, start durations, event times, and horizons,
and scales their initial masses by the weights. The person axis has one column.

```python exec="on" source="above" result="text" session="valuation"
totals = smkov.solve(
    model,
    "active",
    horizon=[2, 1.5],
    steps_per_unit=12,
    record_every=12,
    cashflows=cashflows,
    cashflow_views={"total": cf.Total(terminal=True)},
    age=age,
    salary=salary,
    aggregate=True,
    portfolio_weights=[2, 3],
    kernel="generic",
)
print(totals.probability[:, 0, :].sum(axis=-1).round(8))
print(totals.cashflows["total"].round(2))
```

The recorded mass is 5 at times 0 and 1, and 2 at time 2. The profile with weight
3 has stopped by time 2. The terminal cashflow includes that profile's payments
through time 1.5.

## Event timing rules

- Component weights are applied at every inner step, before the sums: at the midpoint of
  the step for rates and transition lumps, and at its left end for both kinds of event.
- Event times between grid points follow JACT's rounding rules.
- View weights apply to the sum of the components before it is recorded.
- A streamed view has no row for time 0. Its row `k` is the interval from record `k` to
  record `k + 1`.

For a shared integer horizon, the results agree with `jact.solve()` to 1e-12 for
every component kind and view. See [Validation](validation.md).
