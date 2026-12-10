# From transition data to projections

This guide fits a disability onset rate and a mortality rate from your own experience, takes
the mortality of disabled lives from a select table, and projects state probabilities and
the expected cost of onset for a new population. The experience data are simulated, so the
whole workflow runs as written. The [R version](https://byrasmus.github.io/smkov/r/articles/from-data.html)
of this guide uses the same model.

## Prepare your own transition data

Start with one row per observed interval at risk, or per group of intervals with the same
covariates. For each transition you fit, use the exposure in its origin state.

| Column | Meaning in the onset example |
|---|---|
| `events` | Number of observed `healthy → disabled` transitions. For one interval, 1 if it ends in disability and 0 otherwise. |
| `exposure` | Positive time at risk in `healthy`, in years. Sum exposures when you group intervals. |
| `age`, `duration` | Attained age and time since entering `healthy` for the interval. Split intervals where covariates change materially. |

A competing exit or the end of observation stops the exposure and contributes no events to
the onset fit. Use the same unit of time for exposure, duration and the projection grid.

## 1. Fit the onset rate

```python exec="on" source="above" result="text" session="from-data"
import numpy as np

import smkov

rng = np.random.default_rng(7)
rows = 20000
age = rng.uniform(30, 70, rows)
duration = rng.uniform(0, 10, rows)
exposure = rng.uniform(0.5, 1.0, rows)
true_onset = 0.008 * np.exp(0.055 * (age - 40) + 0.7 * np.exp(-duration / 1.5))
events = rng.poisson(exposure * true_onset)
print(f"{rows} intervals, {events.sum()} onsets in {exposure.sum():.0f} years at risk")
```

A Poisson model with the log of the exposure as offset has the mean exposure × rate. The
second term lets the rate depend on the time since the policy was underwritten. A term is
any array with one value per row, so a transformed covariate is just an array.
[`smkov.glm()`][smkov.glm] fits in the native engine, with CPU threads and an optional
OpenCL float64 GPU.

```python exec="on" source="above" result="text" session="from-data"
fit = smkov.glm(
    events,
    {"age": age - 40, "selection": np.exp(-duration / 1.5)},
    "poisson",
    offset=np.log(exposure),
)
print(fit)
```

`fit.intensity()` turns the fit into a rate that JACT and the engine can use. It takes a
function of time `t`, duration `d` and the solve inputs that returns the value of each term.
In the projection, attained age is the age at the start plus the elapsed time `t`, and `d` is
the time since entering the current state. The offset is not part of the intensity, so the
result is the onset rate per year.

```python exec="on" source="above" session="from-data"
import jax.numpy as jnp


def onset_terms(t, d, *, age):
    return {"age": age[:, None] + t - 40, "selection": jnp.exp(-d / 1.5)}


onset = fit.intensity(onset_terms)
```

Look at the fitted annual rate by attained age, at underwriting and after five years in the
healthy state.

```python exec="on" html="1" source="above" session="from-data"
from io import StringIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ages = np.arange(35.0, 76.0)
at_entry = np.asarray(onset(0.0, jnp.zeros(1), age=jnp.asarray(ages)))[:, 0]
after_five = np.asarray(onset(0.0, jnp.full(1, 5.0), age=jnp.asarray(ages)))[:, 0]

figure, axis = plt.subplots(figsize=(6, 3.4))
axis.plot(ages, 100 * at_entry, color="#126EAD", lw=2, label="Entering state")
axis.plot(ages, 100 * after_five, color="#008171", lw=2, ls="--", label="After 5 years")
axis.set_xlabel("Attained age")
axis.set_ylabel("Annual onset rate (%)")
axis.legend(frameon=False)
figure.tight_layout()


def show(figure):
    """Print a figure as inline SVG."""
    svg = StringIO()
    figure.savefig(svg, format="svg")
    plt.close(figure)
    print(svg.getvalue()[svg.getvalue().find("<svg") :])


show(figure)
```

## 2. Take mortality from rate tables

Mortality often comes from a published or internal table rather than from your own fit. In
Python a table is an interpolation in JAX. `jax.scipy.interpolate.RegularGridInterpolator`
interpolates linearly, and the engine translates it to the same arithmetic, so the table is
read in compiled code with no Python call during the solve. Clip the coordinates to the
table to hold the rate constant beyond its ends.

```python exec="on" source="above" result="text" session="from-data"
from jax.scipy.interpolate import RegularGridInterpolator

AGES = np.arange(20.0, 101.0, 5.0)
YEARS = np.asarray([0.0, 1.0, 2.0, 5.0, 10.0])
healthy_rates = 0.0003 + 0.000025 * np.exp(0.096 * AGES)
# Disabled lives have higher mortality shortly after onset.
select_rates = healthy_rates[:, None] * (1.8 + 2.2 * np.exp(-YEARS))

healthy_table = RegularGridInterpolator((AGES,), healthy_rates, bounds_error=False, fill_value=None)
select_table = RegularGridInterpolator(
    (AGES, YEARS), select_rates, bounds_error=False, fill_value=None
)


def healthy_death(t, d, *, age):
    attained_age = jnp.clip(age[:, None] + t, AGES[0], AGES[-1])
    return healthy_table(attained_age[..., None])


def disabled_death(t, d, *, age):
    attained_age, years = jnp.broadcast_arrays(age[:, None] + t, jnp.minimum(d, YEARS[-1]))
    return select_table(jnp.stack([attained_age, years], axis=-1))


# A 50-year-old at onset and five years after it.
print(disabled_death(0.0, jnp.asarray([0.0, 5.0]), age=jnp.asarray([50.0])))
```

## 3. Build the model

A JACT state space holds the states and the allowed transitions only. The model binds one
intensity to each transition.

```python exec="on" source="above" result="text" session="from-data"
import jact
from jact import cashflows as cf

space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): onset,
        ("healthy", "dead"): healthy_death,
        ("disabled", "dead"): disabled_death,
    }
)
print(space.states, space.absorbing)
```

## 4. Project a new population

The new population is three people aged 35, 50 and 62 at the start. Every solve input with a
first axis of people, here `age`, becomes a column that the intensities read by name. Each
onset costs 8000, discounted at 3% a year.

```python exec="on" source="above" result="text" session="from-data"
result = smkov.solve(
    model,
    initial="healthy",
    horizon=15,
    steps_per_unit=12,
    record_every=12,
    cashflows=space.cashflows(
        {"onset_cost": cf.TransitionLump({("healthy", "disabled"): lambda t, d, **_: 8000.0})}
    ),
    cashflow_views={
        "yearly": cf.Total(),
        "onset_pv": cf.Total(weight=lambda t, **_: 1.03**-t, terminal=True),
    },
    age=jnp.asarray([35.0, 50.0, 62.0]),
)
print("State probabilities after 15 years (one row per person):")
print(result.probability[-1].round(4))
print("Present value of the onset costs:", result.cashflows["onset_pv"].round(2))
```

`result.probability` has one row per recorded time, here every 12 steps from 0 to 15 years,
then one per person and one per state. The expected yearly cost is in the `yearly` view.

```python exec="on" html="1" source="above" session="from-data"
years = np.arange(result.probability.shape[0])
figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
for person, label in enumerate(["35", "50", "62"]):
    axes[0].plot(years, result.probability[:, person, 1], lw=2, label=f"age {label}")
    axes[1].step(years[1:], result.cashflows["yearly"][:, person], where="pre", lw=2)
axes[0].set_title("Probability of being disabled", fontsize=10)
axes[1].set_title("Expected onset cost per year", fontsize=10)
axes[0].set_xlabel("Years")
axes[1].set_xlabel("Years")
axes[0].legend(frameon=False)
figure.tight_layout()
show(figure)
```

## 5. Check the fit against JACT

`smkov.solve()` takes the arguments of `jact.solve()` and gives its results. Comparing the two
is a cheap check of a new model.

```python exec="on" source="above" result="text" session="from-data"
import jax

with jax.enable_x64(True):  # JACT solves in float64 too
    reference = jact.solve(
        model, "healthy", 15, 12, record_every=12, age=jnp.asarray([35.0, 50.0, 62.0])
    )
difference = np.max(np.abs(np.asarray(reference.probability) - result.probability))
print(f"largest difference from jact.solve(): {difference:.1e}")
```

## Next steps

- [Getting started](getting-started.md) explains the solve arguments and results in detail.
- [Cashflows and views](valuation.md) adds premiums, benefits and discounting.
- [Fitting GLMs](glm.md) covers factors, bins, splines and interactions.
- [Fitted models across languages](fitted-models.md) sends the fitted rate to R, C++ or C.
