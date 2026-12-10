"""A disability portfolio: state probabilities, yearly cash flows and present values."""

import sys

import jact
import jax.numpy as jnp
from jact import cashflows as cf

import smkov

AGE = [30.0, 45.0, 60.0]
SALARY = [4e5, 5e5, 6e5]


def onset(t, d, *, age, **_):
    return 0.0004 * jnp.exp(0.06 * (age[:, None] + t - 20))


def healthy_death(t, d, *, age, **_):
    return 0.00005 * jnp.exp(0.09 * (age[:, None] + t - 20))


def recovery(t, d, **_):
    return 0.8 * jnp.exp(-0.7 * d) + 0.05


def disabled_death(t, d, *, age, **_):
    return 0.0002 * jnp.exp(0.08 * (age[:, None] + t - 20)) * (1 + 0.5 * jnp.exp(-d))


space = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
model = space.build(
    transitions={
        ("healthy", "disabled"): onset,
        ("healthy", "dead"): healthy_death,
        ("disabled", "healthy"): recovery,
        ("disabled", "dead"): disabled_death,
    }
)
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

aggregate = __name__ == "__main__" and "--aggregate" in sys.argv[1:]
result = smkov.solve(
    model,
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
    record_every=12,
    cashflows=cashflows,
    cashflow_views=views,
    age=AGE,
    salary=SALARY,
    aggregate=aggregate,
    portfolio_weights=[2, 1, 3] if aggregate else None,
)

if __name__ == "__main__":
    print("individual", *result.states, "yearly_cashflow", "present_value", sep=",")
    for person in range(result.probability.shape[1]):
        last_year = result.cashflows["yearly"][-1, person]
        present_value = result.cashflows["present_value"][person]
        print(person + 1, *result.probability[-1, person], last_year, present_value, sep=",")
