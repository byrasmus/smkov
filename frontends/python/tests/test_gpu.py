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


def make_model(scale=1.0, recovery=None):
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
            ("disabled", "healthy"): recovery
            or (lambda t, d, *, age: jnp.exp(-d * (0.6 + 0.01 * (age[:, None] + t)))),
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


def test_devices_lists_the_host_and_opencl_gpu_capabilities():
    cpu, *gpus = smkov.devices()
    assert cpu.index is None
    assert cpu.name.startswith("CPU (")
    assert cpu.compute_units > 0
    assert cpu.supports_float64 and cpu.supports_float32
    assert cpu.memory_bytes is None
    assert cpu.float64_reason == cpu.float32_reason == ""
    assert len({gpu.index for gpu in gpus}) == len(gpus)
    for gpu in gpus:
        assert gpu.index is not None and gpu.index >= 0
        assert gpu.name
        assert gpu.memory_bytes is not None and gpu.memory_bytes >= 0
        assert gpu.supports_float64 == (gpu.float64_reason == "")
        assert gpu.supports_float32 == (gpu.float32_reason == "")


def solve(device, model, age=AGE, **options):
    options = {"cashflows": CASHFLOWS, "cashflow_views": VIEWS, "gpu_fallback": False, **options}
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


def test_cpu_lookup_with_shared_attained_age_matches_jact():
    model = make_model()
    options = dict(age=AGE, record_every=12)
    expected = jact.solve(model, "healthy", 10, 12, **options).probability
    for threads in (1, 4, 1, 4):
        actual = smkov.solve(
            model,
            "healthy",
            10,
            12,
            engine="smkov",
            device="cpu",
            kernel="generic",
            threads=threads,
            **options,
        ).probability
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_a_field_of_rates_and_payments_gives_the_numbers_of_the_cpu(
    gpu, shared_field, field_payment, same_result
):
    same_result(
        shared_field(smkov.solve, field_payment, device="gpu", gpu_fallback=False),
        shared_field(smkov.solve, field_payment, device="cpu"),
    )


def test_predictions_of_a_fitted_model_give_the_numbers_of_the_cpu(gpu, same_result):
    def predict(x):
        return np.exp(-x[:, 1] * (0.6 + 0.01 * x[:, 0]))

    recovery = smkov.Predictor(predict).intensity(
        lambda t, d, *, age: np.column_stack([age + t, d])
    )
    model = make_model(recovery=recovery)
    same_result(solve("gpu", model), solve("cpu", model))
    assert smkov.report().device == "cpu"
    solve("gpu", model)
    assert smkov.report().device.startswith("gpu")


def test_an_intensity_in_cpp_runs_on_the_cpu_and_says_why(gpu, same_result):
    # OpenCL cannot call machine code of the host, so the solve runs on the CPU.
    try:
        recovery = smkov.cpp("exp(-d * (0.6 + 0.01 * (age + t)))", data=["age"])
    except smkov.KernelError as error:
        pytest.skip(str(error))
    model = make_model(recovery=recovery)
    on_cpu = solve("cpu", model)
    with pytest.warns(RuntimeWarning, match="native row function"):
        same_result(solve("gpu", model, gpu_fallback=True), on_cpu)
    report = smkov.report()
    assert report.device == "cpu"
    assert "native row function" in report.fallback_reason
    with pytest.raises(ValueError, match="native row function"):
        solve("gpu", model)
    same_result(on_cpu, solve("cpu", make_model()), atol=1e-15, rtol=1e-13)


def test_gpu_solves_under_jit(gpu, same_result):
    model = make_model()
    run = jax.jit(lambda age: solve("gpu", model, age))
    for shift in (0.0, 5.0):
        same_result(run(jnp.asarray(AGE + shift)), solve("cpu", model, AGE + shift))


@pytest.mark.parametrize("aggregate", [False, True])
def test_gpu_solves_each_person_to_their_own_horizon(gpu, same_result, aggregate):
    model = make_model()
    options = dict(
        horizon=[2.5, 1.0, 0.25],
        steps_per_unit=4,
        record_every=4,
        age=AGE[:3],
        cashflows=CASHFLOWS,
        cashflow_views=VIEWS,
        probability=prob.Full(),
        probability_duration_limit=0.5,
        kernel="generic",
        threads=1,
        aggregate=aggregate,
        portfolio_weights=[2, 1, 3] if aggregate else None,
    )
    same_result(
        smkov.solve(model, "healthy", device="gpu", gpu_fallback=False, **options),
        smkov.solve(model, "healthy", device="cpu", **options),
    )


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
    with pytest.raises(ValueError, match="kernel must be 'auto' or 'generic'"):
        solve("gpu", make_model(), kernel="compiled")


@pytest.mark.parametrize(
    "options",
    [
        {"gpu_device": -1},
        {"gpu_device": 2**31},
        {"gpu_device": np.nan},
        {"gpu_precision": "float16"},
        {"gpu_max_chunk": np.inf},
        {"gpu_max_chunk": [2]},
        {"gpu_fallback": None},
    ],
)
def test_gpu_options_are_checked(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        solve("cpu", make_model(), **options)


def test_unavailable_gpu_is_reported_or_raises(same_result):
    model = make_model()
    options = {"gpu_device": 2**31 - 1}
    with pytest.warns(RuntimeWarning, match="GPU did not finish"):
        fallback = solve("gpu:1d", model, gpu_fallback=True, **options)
    same_result(fallback, solve("cpu", model))
    with pytest.raises(ValueError, match="GPU execution unavailable"):
        solve("gpu:1d", model, **options)


@pytest.mark.parametrize("layout", ["gpu:1d", "gpu:2d", "gpu:cohort"])
def test_opencl_layouts_use_the_selected_device_and_chunk_limit(gpu, same_result, layout):
    model = make_model()
    device = next(
        device for device in smkov.devices() if device.index is not None and device.supports_float64
    )
    age = AGE[:5]
    same_result(
        solve(layout, model, age, gpu_device=device.index, gpu_max_chunk=2, kernel="generic"),
        solve("cpu", model, age, kernel="generic"),
    )


@pytest.mark.parametrize("precision", ["mixed", "float32"])
def test_gpu_precision_against_closed_form(gpu, precision):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d: 0.1})
    result = smkov.solve(
        model, "alive", 2, 4, device="gpu:1d", gpu_precision=precision, gpu_fallback=False
    )
    hazard = 0.1 * np.arange(9) / 4
    expected = np.stack((np.exp(-hazard), -np.expm1(-hazard)), axis=1)
    np.testing.assert_allclose(result.probability[:, 0], expected, rtol=3e-6, atol=1e-8)


def test_a_model_for_jact_does_not_run_on_a_gpu():
    model = jact.StateSpace(["alive", "dead"], [("alive", "dead")]).build(
        transitions={("alive", "dead"): lambda t, d, *, age: jnp.mean(age) / 1000 + 0 * d}
    )
    with pytest.raises(smkov.UnsupportedFunctionError, match="alive -> dead"):
        smkov.solve(model, "alive", 2, 4, device="gpu", age=AGE)
