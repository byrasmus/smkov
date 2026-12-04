"""Fitted GLMs as transition rates: one in age, and one with a spline and bins of duration."""

import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf

import smkov

# Simulated transition data: events and years at risk.
rng = np.random.default_rng(2027)
ROWS = 20000
healthy_age = rng.uniform(30, 75, ROWS)
healthy_years = rng.uniform(0.2, 1, ROWS)
onsets = rng.poisson(healthy_years * np.exp(-5.6 + 0.045 * (healthy_age - 30)))

disabled_age = rng.uniform(30, 90, ROWS)
duration = rng.uniform(0, 8, ROWS)
disabled_years = rng.uniform(0.2, 1, ROWS)
true_rate = np.exp(-4 + 0.035 * (disabled_age - 50) + 0.9 * (duration <= 1) + 0.4 * (duration <= 3))
deaths = rng.poisson(disabled_years * true_rate)

onset_fit = smkov.glm(onsets, {"age": healthy_age}, "poisson", offset=np.log(healthy_years))
mortality_fit = smkov.glm(
    deaths,
    {
        "age": smkov.Spline(disabled_age, df=3, natural=True),
        "duration": smkov.Bins(duration, [0, 1, 3, 25], right=True),
    },
    "poisson",
    offset=np.log(disabled_years),
)


# The offset is not part of the intensity, so these are rates per year. `age` is the age at
# the start of the projection.
def onset_terms(t, d, *, age):
    return {"age": age[:, None] + t}


def mortality_terms(t, d, *, age):
    return {"age": age[:, None] + t, "duration": d}


space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): onset_fit.intensity(onset_terms),
        ("healthy", "dead"): lambda t, d, *, age: 0.0005 + jnp.exp(-10 + 0.09 * (age[:, None] + t)),
        ("disabled", "dead"): mortality_fit.intensity(mortality_terms),
    }
)
result = smkov.solve(
    model,
    initial="healthy",
    horizon=20,
    steps_per_unit=12,
    record_every=60,
    cashflows=space.cashflows({"annuity": cf.StateRate({"disabled": lambda t, d, **_: 100000.0})}),
    cashflow_views={"pv": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True)},
    age=[35.0, 50.0, 65.0],
)

if __name__ == "__main__":
    print(mortality_fit)
    print("State probabilities after 20 years:")
    print(np.round(result.probability[-1], 4))
    print("Present value of the annuity:", np.round(result.cashflows["pv"]))
