"""Mortality from rate tables: one by attained age, and one by attained age and duration."""

import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf
from jax.scipy.interpolate import RegularGridInterpolator

import smkov

AGES = np.arange(20.0, 101.0, 5.0)
YEARS = np.asarray([0.0, 1.0, 2.0, 5.0, 10.0])
healthy_rates = 0.0003 + 0.000025 * np.exp(0.096 * AGES)
# Disabled lives have higher mortality shortly after onset.
select_rates = healthy_rates[:, None] * (1.8 + 2.2 * np.exp(-YEARS))

# Linear interpolation. Cap attained age for the healthy rate and duration for the select rate.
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


space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: (
            0.008 * jnp.exp(0.055 * (age[:, None] + t - 40) + 0.7 * jnp.exp(-d / 1.5))
        ),
        ("healthy", "dead"): healthy_death,
        ("disabled", "dead"): disabled_death,
    }
)
result = smkov.solve(
    model,
    initial="healthy",
    horizon=15,
    steps_per_unit=12,
    record_every=12,
    cashflows=space.cashflows(
        {"onset_cost": cf.TransitionLump({("healthy", "disabled"): lambda t, d, **_: 8000.0})}
    ),
    cashflow_views={"onset_pv": cf.Total(weight=lambda t, **_: 1.03**-t, terminal=True)},
    age=[35.0, 50.0, 62.0],
)

if __name__ == "__main__":
    print("State probabilities after 15 years:")
    print(np.round(result.probability[-1], 4))
    print("Present value of the onset costs:", np.round(result.cashflows["onset_pv"], 2))
