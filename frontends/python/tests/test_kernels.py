"""Unified compiled CPU engine: parity, shared fields, and concurrent solves."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jact
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf
from jact import probability as prob
from test_portfolio_oracle import check_integrated_hazard

import smkov

SPACE = jact.StateSpace(
    ["active", "ill", "gone"], [("active", "ill"), ("ill", "active"), ("ill", "gone")]
)
MODEL = SPACE.build(
    transitions={
        ("active", "ill"): lambda t, d, *, age, **_: 0.1 * jnp.exp(0.01 * (age[:, None] + t)),
        ("ill", "active"): lambda t, d, **_: 0.9 * jnp.exp(-d),
        ("ill", "gone"): lambda t, d, *, age, **_: 0.001 * age[:, None] * (1 + jnp.exp(-2 * d)),
    }
)
CASHFLOWS = SPACE.cashflows(
    {
        "benefit": cf.StateRate({"ill": lambda t, d, **_: 1.0 + d}),
        "claim": cf.TransitionLump({("ill", "gone"): lambda t, d, **_: 10.0 + t}),
    }
)
AGE = jnp.linspace(30.0, 60.0, 9)


def solve(horizon=4, age=AGE, solver=smkov.solve, **options):
    options.setdefault("probability", prob.Full())
    return solver(
        MODEL,
        initial="active",
        horizon=horizon,
        steps_per_unit=12,
        record_every=6,
        cashflows=CASHFLOWS,
        cashflow_views={"all": cf.Raw(), "total": cf.Total(terminal=True)},
        age=age,
        **options,
    )


def test_compiled_portfolio_agrees_with_integrated_hazard():
    run = partial(smkov.solve, device="cpu")
    check_integrated_hazard(19, 4, run, "compiled")


def test_shared_field_matches_jact_and_threads(shared_field, field_payment, same_result):
    single = shared_field(smkov.solve, field_payment, device="cpu", threads=1)
    multi = shared_field(smkov.solve, field_payment, device="cpu", threads=4)
    assert smkov.report(multi).kernel == "compiled"
    same_result(multi, single)


def test_concurrent_solves_keep_their_own_inputs(same_result):
    ages = [AGE + shift for shift in (0.0, 3.0, 6.0, 9.0)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda a: solve(age=a, device="cpu"), ages))
    for a, res in zip(ages, results, strict=True):
        assert smkov.report(res).kernel == "compiled"
        same_result(res, solve(age=a, device="cpu", threads=1))


def test_shared_state_group_matches_individual_solves(same_result):
    space = jact.StateSpace(["active", "ill", "dead"], [("active", "ill"), ("ill", "dead")])
    model = space.build(
        transitions={
            ("active", "ill"): lambda t, d, **_: 0.03 + 0.002 * t,
            ("ill", "dead"): lambda t, d, **_: 0.05 + 0.01 * d,
        }
    )
    cashflows = space.cashflows(
        {
            "benefit": cf.StateRate({"ill": lambda t, d, *, wage, **_: wage[:, None] * (1 + d)}),
            "premium": cf.StateRate({"active": lambda t, d, *, wage, **_: -0.1 * wage[:, None]}),
        }
    )
    wage = np.linspace(1.0, 4.0, 17)
    options = dict(
        horizon=3,
        steps_per_unit=6,
        record_every=2,
        cashflows=cashflows,
        cashflow_views={"pv": cf.Total(weight=lambda t, **_: 1.03**-t, terminal=True)},
        device="cpu",
    )
    grouped = smkov.solve(model, "active", wage=wage, threads=4, **options)
    assert smkov.report(grouped).kernel == "compiled"
    for idx in (0, 8, 16):
        alone = smkov.solve(model, "active", wage=wage[idx : idx + 1], threads=1, **options)
        np.testing.assert_allclose(
            grouped.probability[:, idx : idx + 1, :], alone.probability, rtol=1e-13, atol=1e-14
        )
        np.testing.assert_allclose(
            grouped.cashflows["pv"][idx : idx + 1], alone.cashflows["pv"], rtol=1e-13, atol=1e-14
        )
