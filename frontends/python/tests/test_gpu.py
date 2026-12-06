"""Projections on an OpenCL GPU against the CPU."""

from concurrent.futures import ThreadPoolExecutor

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf
from jact import probability as prob

import smkov

SPACE = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)
AGE = np.linspace(30.0, 60.0, 37)
LIMITS = jnp.asarray([0.0, 40.0, 60.0, jnp.inf])


def make_model(scale=1.0):
    """Two intensities of person, time and duration: a formula, and a table times a formula."""
    levels = scale * jnp.asarray([jnp.nan, 0.01, 0.02, 0.05, jnp.nan])

    def disabled_death(t, d, *, age):
        attained = age[:, None] + t
        return levels[jnp.searchsorted(LIMITS, attained)] * jnp.exp(-d * attained / 90)

    return SPACE.build(
        transitions={
            ("healthy", "disabled"): lambda t, d, *, age: (
                scale * (0.001 + jnp.exp(-9 + 0.07 * (age[:, None] + t)))
            ),
            ("healthy", "dead"): lambda t, d, *, age: (
                0.0005 + jnp.exp(-10 + 0.09 * (age[:, None] + t))
            ),
            ("disabled", "healthy"): lambda t, d, *, age: jnp.exp(
                -d * (0.6 + 0.01 * (age[:, None] + t))
            ),
            ("disabled", "dead"): disabled_death,
        }
    )


CASHFLOWS = SPACE.cashflows(
    {
        "annuity": cf.StateRate({"disabled": lambda t, d, **_: 1e3 * (d > 0.25)}),
        "death": cf.TransitionLump({("healthy", "dead"): lambda t, d, **_: 2e3}),
    }
)
VIEWS = {
    "yearly": cf.Total(),
    "present_value": cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True),
}


def solve(device, model, age=AGE, **options):
    options = {"cashflows": CASHFLOWS, "cashflow_views": VIEWS, **options}
    return smkov.solve(
        model, "healthy", 10, 12, record_every=12, engine="smkov", device=device, age=age, **options
    )


@pytest.fixture(scope="module")
def gpu():
    try:
        solve("gpu", make_model())
    except ValueError as error:
        if "GPU execution unavailable" not in str(error):
            raise
        pytest.skip(str(error))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"probability": prob.Full()},
        {"probability": prob.DensityProbability()},
        {"probability_duration_limit": 2.0, "probability": prob.MarginalComponents()},
        {"initial_duration": np.linspace(0.0, 3.0, 37)},
    ],
    ids=["state", "full", "density", "limit", "duration"],
)
def test_gpu_gives_the_numbers_of_the_cpu(gpu, same_result, options):
    model = make_model()
    same_result(solve("gpu", model, **options), solve("cpu", model, **options))


def test_a_field_of_rates_and_payments_gives_the_numbers_of_the_cpu(
    gpu, shared_field, field_payment, same_result
):
    same_result(
        shared_field(smkov.solve, field_payment, device="gpu"),
        shared_field(smkov.solve, field_payment, device="cpu"),
    )


def test_gpu_solves_under_jit(gpu, same_result):
    model = make_model()
    run = jax.jit(lambda age: solve("gpu", model, age))
    for shift in (0.0, 5.0):
        same_result(run(jnp.asarray(AGE + shift)), solve("cpu", model, AGE + shift))


def test_solves_at_the_same_time_keep_their_own_functions(gpu, same_result):
    """The solves share machine code and OpenCL programs, but not the numbers of their tables."""
    models = [make_model(scale) for scale in (0.5, 1.0, 1.5, 2.0)] * 3
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda model: solve("gpu", model), models))
    for model, result in zip(models, results, strict=True):
        same_result(result, solve("cpu", model))


def test_a_large_solve_chooses_a_device(same_result):
    """Without a GPU this is the CPU, with the same numbers and no warning."""
    age = np.linspace(30.0, 60.0, 700)
    model = make_model()
    same_result(solve("auto", model, age), solve("cpu", model, age))


def test_the_device_is_checked():
    with pytest.raises(ValueError, match="device must be"):
        solve("tpu", make_model())
    with pytest.raises(ValueError, match="kernel='compiled'"):
        solve("gpu", make_model(), kernel="compiled")


def test_a_model_for_jact_does_not_run_on_a_gpu():
    model = jact.StateSpace(["alive", "dead"], [("alive", "dead")]).build(
        transitions={("alive", "dead"): lambda t, d, *, age: jnp.mean(age) / 1000 + 0 * d}
    )
    with pytest.raises(smkov.UnsupportedFunctionError, match="alive -> dead"):
        smkov.solve(model, "alive", 2, 4, device="gpu", age=AGE)
