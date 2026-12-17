"""smkov.solve() against jact.solve(), element by element."""

import dataclasses
import functools

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf
from jact import probability as prob
from jact import wrappers

import smkov
from smkov._lowering import InputLayout, lower_function
from smkov._probability_callback import callback_output

SPACE = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "healthy"), ("disabled", "dead")],
)


def test_individual_horizons_keep_partial_cashflows_and_mask_late_probabilities():
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d: 0.1})
    cashflows = space.cashflows({"claim": cf.TransitionLump({("alive", "dead"): lambda t, d: 100})})
    horizons = np.array([2.5, 1.0, 0.25])
    result = smkov.solve(
        model,
        "alive",
        horizon=horizons,
        steps_per_unit=4,
        record_every=4,
        cashflows=cashflows,
        cashflow_views={"stream": cf.Total(), "total": cf.Total(terminal=True)},
        device="cpu",
        threads=1,
    )
    expected = np.array(
        [
            [1, 1, 1],
            [np.exp(-0.1), np.exp(-0.1), np.nan],
            [np.exp(-0.2), np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ]
    )
    np.testing.assert_allclose(result.probability[:, :, 0], expected, rtol=1e-14)
    survival = np.exp(-0.1 * np.minimum(np.arange(4)[:, None], horizons))
    np.testing.assert_allclose(
        result.cashflows["stream"], -100 * np.diff(survival, axis=0), rtol=1e-14
    )
    np.testing.assert_allclose(
        result.cashflows["total"], -100 * np.expm1(-0.1 * horizons), rtol=1e-14
    )


@pytest.mark.parametrize(
    "horizon",
    [[], [0.25, np.nan], [0.25, np.inf], [0.25, -1.0], [0.25, 0.3], [0.25, 1e30], [[0.25, 1.0]]],
)
def test_invalid_individual_horizons_raise(horizon):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d: 0.2})
    with pytest.raises(ValueError, match="horizon"):
        smkov.solve(model, "alive", horizon, 4, threads=1)


def test_horizon_count_must_match_individual_count():
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d, *, age: age[:, None] / 1000})
    with pytest.raises(ValueError, match="horizon.*length"):
        smkov.solve(model, "alive", [0.25, 1.0], 4, age=np.arange(3), threads=1)


def test_aggregate_solves_weighted_policies_through_their_own_horizons():
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d, *, rate: rate[:, None]})
    cashflows = space.cashflows(
        {"claim": cf.TransitionLump({("alive", "dead"): lambda t, d, **_: 100})}
    )
    horizons = np.array([2.5, 2.5, 1.0])
    rates = np.array([0.1, 0.1, 0.2])
    weights = np.array([2.0, 3.0, 4.0])
    result = smkov.solve(
        model,
        "alive",
        horizons,
        4,
        record_every=4,
        rate=rates,
        cashflows=cashflows,
        cashflow_views={"stream": cf.Total(), "total": cf.Total(terminal=True)},
        aggregate=True,
        portfolio_weights=weights,
        device="cpu",
        threads=1,
    )
    times = np.arange(4)[:, None]
    survival = np.exp(-rates * np.minimum(times, horizons))
    expected_alive = np.where(times <= horizons, survival * weights, 0).sum(axis=1)
    np.testing.assert_allclose(result.probability[:, :, 0], expected_alive[:, None], rtol=1e-14)
    np.testing.assert_allclose(
        result.cashflows["stream"],
        (-100 * np.diff(survival, axis=0) @ weights)[:, None],
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        result.cashflows["total"], [-100 * (np.expm1(-rates * horizons) @ weights)], rtol=1e-14
    )


def test_jit_aggregate_accepts_changing_weights():
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d: 0.1})

    @jax.jit
    def run(weights):
        return smkov.solve(
            model,
            "alive",
            1,
            4,
            record_every=4,
            initial_duration=np.zeros(3),
            aggregate=True,
            portfolio_weights=weights,
            device="cpu",
            threads=1,
        ).probability

    for weights in ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]):
        result = run(jnp.asarray(weights))
        np.testing.assert_allclose(result[:, 0, 0], np.exp(-0.1 * np.arange(2)) * sum(weights))


@pytest.mark.parametrize("weights", [[], [1, 2], [1, np.nan, 3], [1, -2, 3], np.inf, 1e308])
def test_aggregate_validates_weights(weights):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d: 0.1})
    with pytest.raises(ValueError, match="weights"):
        smkov.solve(
            model,
            "alive",
            1,
            4,
            initial_duration=np.zeros(3),
            aggregate=True,
            portfolio_weights=weights,
            device="cpu",
            threads=1,
        )


def test_static_individual_horizons_work_with_jitted_covariates(same_result):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d, *, rate: rate[:, None]})

    def run(rate):
        return smkov.solve(
            model,
            "alive",
            (0.25, 1.5),
            4,
            record_every=4,
            rate=rate,
            threads=1,
            device="cpu",
        )

    rates = jnp.array([0.1, 0.2])
    same_result(jax.jit(run)(rates), run(rates))


AGE = jnp.asarray([30.0, 45.5, 60.0])
DURATION = jnp.asarray([0.0, 0.5, 1.25])


def onset(t, d, *, age, **_):
    return 0.004 * jnp.exp(0.06 * (age[:, None] + t - 20))


def healthy_death(t, d, *, age, **_):
    return 0.0005 * jnp.exp(0.09 * (age[:, None] + t - 20))


def recovery(t, d, **_):
    return 0.8 * jnp.exp(-0.7 * d) + 0.05


def disabled_death(t, d, *, age, **_):
    return healthy_death(t, d, age=age) * (1 + 0.5 * jnp.exp(-d))


MODEL = SPACE.build(
    transitions={
        ("healthy", "disabled"): onset,
        ("healthy", "dead"): healthy_death,
        ("disabled", "healthy"): recovery,
        ("disabled", "dead"): disabled_death,
    }
)
CASHFLOWS = SPACE.cashflows(
    {
        "premium": cf.StateRate({"healthy": lambda t, d, **_: -1.0}),
        "benefit": cf.StateRate({"disabled": lambda t, d, **_: jnp.where(d >= 0.25, 12.0, 0.0)}),
        "claim": cf.TransitionLump(
            {
                ("healthy", "dead"): lambda t, d, *, age, **_: 100.0 - age[:, None],
                ("disabled", "dead"): lambda t, d, **_: 50.0 + d,
            }
        ),
        "retirement": cf.ScheduledEvent(
            when=lambda *, age, **_: jnp.maximum(61.2 - age, 0.0),
            payments={"healthy": lambda t, d, **_: 10.0 + t, "disabled": lambda t, d, **_: d},
        ),
        "anniversary": cf.DurationEvent(
            at_durations={"disabled": 1.5},
            payments={"disabled": lambda t, d, **_: 3.0 + 0.1 * t},
        ),
    }
)
VIEWS = {
    "raw": cf.Raw(),
    "one": cf.Raw("claim"),
    "group": cf.Group(["claim", "benefit"]),
    "state": cf.ByState(),
    "kind": cf.ByKind(),
    "present_value": cf.Total(weight=lambda t, **_: jnp.exp(-0.03 * t), terminal=True),
    "terminal_state": cf.ByState(terminal=True),
}
LIMITS = {
    "none": {},
    "probability": {"probability_duration_limit": 2.0},
    "intensity": {"intensity_duration_limit": 1.5},
    "payment": {"payment_duration_limit": 2.0},
    "all": {
        "probability_duration_limit": 2.0,
        "intensity_duration_limit": 1.5,
        "payment_duration_limit": 1.75,
    },
    "beyond": {"probability_duration_limit": 10.0, "intensity_duration_limit": 10.0},
}
PROBABILITIES = [
    prob.StateProbability(),
    prob.DensityProbability(),
    prob.Density(),
    prob.PointMass(),
    prob.MarginalComponents(),
    prob.Tail(),
    prob.Full(),
]


def both(model=MODEL, initial="healthy", horizon=4, steps=4, **arguments):
    arguments.setdefault("age", AGE)
    actual = smkov.solve(model, initial, horizon, steps, engine="smkov", **arguments)
    return actual, jact.solve(model, initial, horizon, steps, **arguments)


@pytest.mark.parametrize("limits", LIMITS.values(), ids=LIMITS)
@pytest.mark.parametrize("probability", PROBABILITIES, ids=lambda p: type(p).__name__)
def test_probabilities_equal_jact(probability, limits, same_result):
    same_result(*both(probability=probability, initial_duration=DURATION, **limits))


def state_and_tail(state):
    """A probability callback: the probability of each state and the mass in its tail."""
    occupancy = []
    for carry in state:
        mass = carry.density.sum(axis=-1)
        mass += 0.0 if carry.tail is None else carry.tail.mass
        mass += 0.0 if carry.point_mass is None else carry.point_mass.value
        occupancy.append(mass)
    tail = [jnp.zeros_like(mass) if carry.tail is None else carry.tail.mass for carry in state]
    return {"state": jnp.stack(occupancy, -1), "tail": jnp.stack(tail, -1)}


def first_cells(state):
    """A callback that reads density cells."""
    return jnp.stack([carry.density[:, :2].sum(-1) * carry.density[:, -1] for carry in state], -1)


def point_masses(state):
    return sum(carry.point_mass.value for carry in state if carry.point_mass is not None)


def mean_cells(state):
    """A callback that depends on the number of cells, not only on their sum."""
    return jnp.stack([carry.density.mean(-1) for carry in state], -1)


def several_cells(state):
    """A callback that sums the cells, but only when there are several."""
    return jnp.stack([carry.density.sum(-1) * (carry.density.shape[-1] > 1) for carry in state], -1)


# JACT's own reducer is a jitted function, which the classification must look into.
jitted_states = prob._state_probability_callback


@pytest.mark.parametrize("limits", [LIMITS["none"], LIMITS["all"]], ids=["none", "all"])
@pytest.mark.parametrize(
    "callback",
    [state_and_tail, first_cells, point_masses, mean_cells, several_cells, jitted_states],
)
def test_probability_callbacks_equal_jact(callback, limits, same_result):
    arguments = {"probability": callback, "initial_duration": DURATION, "record_every": 2}
    same_result(*both(**arguments, **limits))
    reference = jact.solve(MODEL, "healthy", 4, 4, **arguments, **limits, age=AGE)
    jitted = jax.jit(
        lambda age: smkov.solve(
            MODEL, "healthy", 4, 4, **arguments, **limits, engine="smkov", age=age
        )
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12),
        jitted(AGE).probability,
        reference.probability,
    )


def test_probability_callbacks_get_cells_only_when_they_read_them():
    reachable, initial = ("healthy", "disabled", "dead"), ("healthy",)
    outputs = {
        state_and_tail: prob.MarginalComponents,
        jitted_states: prob.MarginalComponents,
        first_cells: prob.Full,
        mean_cells: prob.Full,
        several_cells: prob.Full,
    }
    for durations in (5, 1009):
        for callback, output in outputs.items():
            actual = callback_output(callback, reachable, initial, False, durations)
            assert type(actual) is output
    # With a duration limit, the sum of the cells is not recorded on its own.
    assert type(callback_output(state_and_tail, reachable, initial, True, 5)) is prob.Full


def test_probability_callbacks_on_jact_internals_run_in_jact():
    def durations(state):
        return state[0].point_mass.d_0

    with pytest.warns(smkov.FallbackWarning, match="solver state that smkov does not record"):
        actual = smkov.solve(MODEL, "healthy", 2, 4, probability=durations, age=AGE, engine="auto")
    expected = jact.solve(MODEL, "healthy", 2, 4, probability=durations, age=AGE)
    np.testing.assert_array_equal(actual.probability, expected.probability)


def test_probability_callbacks_that_close_over_a_traced_value_run_in_jact():
    def scaled(solver, scale):
        def callback(state):
            return scale * state[0].density.sum(-1)

        return solver(MODEL, "healthy", 2, 4, probability=callback, age=AGE).probability

    expected = jax.jit(lambda scale: scaled(jact.solve, scale))(2.0)
    with_fallback = functools.partial(smkov.solve, engine="auto")
    with pytest.warns(smkov.FallbackWarning, match="The probability callback captures"):
        actual = jax.jit(lambda scale: scaled(with_fallback, scale))(2.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("record_every", [1, 4])
@pytest.mark.parametrize("initial", ["healthy", "disabled"])
@pytest.mark.parametrize("limits", LIMITS.values(), ids=LIMITS)
def test_cashflows_equal_jact(initial, limits, record_every, same_result):
    same_result(
        *both(
            initial=initial,
            initial_duration=DURATION,
            cashflows=CASHFLOWS,
            cashflow_views=VIEWS,
            record_every=record_every,
            **limits,
        )
    )


def test_mixed_initial_distribution_equals_jact(same_result):
    initial = jact.InitialDistribution(
        {
            "healthy": {"mass": jnp.asarray([0.25, 1.0, 0.0]), "duration": 0.0},
            "disabled": {
                "mass": jnp.asarray([0.75, 0.0, 1.0]),
                "duration": jnp.asarray([0.5, 0.0, 2.25]),
            },
        }
    )
    same_result(*both(initial=initial, cashflows=CASHFLOWS, cashflow_views=VIEWS))


def test_initial_masses_need_not_sum_to_one(same_result):
    initial = jact.InitialDistribution(
        {
            "healthy": {"mass": jnp.asarray([0.5, 0.0, 3.0]), "duration": 0.25},
            "disabled": {"mass": jnp.asarray([0.2, 0.0, 1.0]), "duration": 0.0},
        },
        normalise=False,
    )
    same_result(
        *both(
            initial=initial,
            probability=prob.Full(),
            cashflows=CASHFLOWS,
            cashflow_views=VIEWS,
            **LIMITS["probability"],
        )
    )


def one_mass(mass):
    return jact.InitialDistribution({"healthy": {"mass": mass, "duration": 0.25}}, normalise=False)


@pytest.mark.parametrize("mass", [2.5, 0.0])
def test_one_initial_mass_scales_the_results_as_in_jact(mass, same_result):
    same_result(*both(initial=one_mass(mass), cashflows=CASHFLOWS, cashflow_views=VIEWS))


@pytest.mark.parametrize("mass", [np.nan, np.inf])  # JACT rejects a negative mass itself
def test_one_initial_mass_must_be_finite(mass):
    with pytest.raises(ValueError, match="Initial masses must be finite and non-negative"):
        smkov.solve(MODEL, one_mass(mass), 4, 4, engine="smkov", age=AGE)


def test_initial_state_per_individual_equals_jact(same_result):
    initial = jact.InitialDistribution.per_individual(
        jnp.asarray([1, 0, 1]), DURATION, initial_states=("healthy", "disabled")
    )
    same_result(*both(initial=initial, probability=prob.Full()))


def test_grouped_exits_derived_fields_and_shared_cores_equal_jact(same_result):
    def exits(t, d, *, hazard, **_):
        return jnp.stack([hazard, 0.5 * hazard])

    model = SPACE.build(
        transitions={("disabled", "healthy"): recovery, ("disabled", "dead"): disabled_death},
        exits={"healthy": exits},
        derived={
            "attained": lambda t, age: age + t,
            "hazard": lambda attained, d: 0.001 * jnp.exp(0.05 * attained[:, None]) * (1 + d),
        },
    )
    cashflows = SPACE.cashflows(
        {
            "benefit": cf.StateRate(
                {"disabled": cf.Scaled("level", weight=lambda t, *, index, **_: index)}
            ),
            "bonus": cf.TransitionLump({("healthy", "dead"): cf.Scaled("level", weight=2.0)}),
        },
        cores={"level": lambda t, d, **_: jnp.exp(-d)},
        derived={"index": lambda t, interest: (1 + interest) ** t},
    )
    same_result(
        *both(
            model=model,
            cashflows=cashflows,
            cashflow_views={"raw": cf.Raw(), "total": cf.Total(terminal=True)},
            interest=0.02,
        )
    )


@pytest.mark.parametrize(
    "limit",
    [{}, {"probability_duration_limit": 1.0}, {"intensity_duration_limit": 1.0}],
    ids=["none", "probability", "intensity"],
)
def test_a_field_of_rates_and_payments_equals_jact(shared_field, limit, same_result):
    actual = shared_field(smkov.solve, engine="smkov", **limit)
    with jax.enable_x64(True):
        same_result(actual, shared_field(jact.solve, **limit))


def test_payments_around_a_field_equal_jact(shared_field, field_payment, same_result):
    actual = shared_field(smkov.solve, field_payment, engine="smkov")
    with jax.enable_x64(True):
        # Relative only: some payments are near 1e-200.
        same_result(actual, shared_field(jact.solve, field_payment), atol=0.0)


def test_fitted_networks_bound_by_jact_equal_jact(same_result):
    parameters = {
        "hidden": jnp.asarray([[0.3, -0.2], [0.1, 0.4], [-0.5, 0.2]]),
        "exits": jnp.asarray([[0.5, -0.4], [0.2, 0.7]]),
    }

    def features(t, d, *, age, **_):
        shape = jnp.broadcast_shapes(age[:, None].shape, d.shape)
        parts = ((age[:, None] + t - 45) / 10, d / 5, t / 5)
        return jnp.stack([jnp.broadcast_to(part, shape) for part in parts], axis=-1)

    def network(parameters, x, scale):
        return scale * jax.nn.softplus(jnp.tanh(x @ parameters["hidden"]) @ parameters["exits"])

    options = {"apply_kwargs": {"scale": 0.05}}
    exits = wrappers.bind_exit_intensity(network, parameters, features, output_count=2, **options)
    death = wrappers.bind_intensity(
        lambda *arguments, **scale: network(*arguments, **scale)[..., 0],
        parameters,
        features,
        **options,
    )
    space = jact.StateSpace(
        ["healthy", "disabled", "dead"],
        [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
    )
    model = space.build(exits={"healthy": exits}, transitions={("disabled", "dead"): death})
    same_result(*both(model=model, probability=prob.Full(), initial_duration=DURATION))


@pytest.mark.parametrize("duration", [0, 0.0, -0.0, 0.5, 2, np.float32(0.5), DURATION])
def test_initial_durations_equal_jact(duration, same_result):
    for _ in range(2):  # the second solve reuses the checked number
        same_result(*both(initial_duration=duration))
    with pytest.raises(ValueError, match="non-negative"):
        both(initial_duration=-1.0)


def test_negative_rates_equal_jact(same_result):
    space = jact.StateSpace(["a", "b", "c"], [("a", "b"), ("a", "c")])
    model = space.build(
        transitions={
            ("a", "b"): lambda t, d, **_: 1.0 - d,
            ("a", "c"): lambda t, d, **_: -0.5,
        }
    )
    same_result(*both(model=model, initial="a"))


def test_one_individual_and_scalar_inputs(same_result):
    model = SPACE.build(
        transitions={
            ("healthy", "disabled"): lambda t, d, *, level, **_: level * jnp.ones_like(d),
            ("healthy", "dead"): lambda t, d, *, level, **_: level * d,
            ("disabled", "healthy"): lambda t, d, **_: 0.1,
            ("disabled", "dead"): lambda t, d, *, level, **_: level,
        }
    )
    actual = smkov.solve(model, "healthy", 3, 4, engine="smkov", level=0.2)
    same_result(actual, jact.solve(model, "healthy", 3, 4, level=0.2))


def test_jit_equals_eager_for_every_call(same_result):
    @jax.jit
    def solve(age, duration):
        return smkov.solve(
            MODEL,
            "healthy",
            4,
            4,
            initial_duration=duration,
            probability=prob.Full(),
            cashflows=CASHFLOWS,
            cashflow_views=VIEWS,
            engine="smkov",
            probability_duration_limit=2.0,
            age=age,
        )

    for shift in (0.0, 3.0):
        eager = smkov.solve(
            MODEL,
            "healthy",
            4,
            4,
            initial_duration=DURATION,
            probability=prob.Full(),
            cashflows=CASHFLOWS,
            cashflow_views=VIEWS,
            probability_duration_limit=2.0,
            age=AGE + shift,
        )
        same_result(solve(AGE + shift, DURATION), eager, atol=0, rtol=0)


def test_gradients_equal_jact():
    def value(solver, age, duration):
        views = {"pv": VIEWS["present_value"]}
        result = solver(MODEL, "disabled", 3, 4, duration, None, CASHFLOWS, views, age=age)
        return result.cashflows["pv"].sum()

    for argument in (0, 1):
        gradient = jax.grad(lambda *a: value(smkov.solve, *a), argument)(AGE, DURATION)
        expected = jax.grad(lambda *a: value(jact.solve, *a), argument)(AGE, DURATION)
        np.testing.assert_allclose(gradient, expected, rtol=1e-12)
        assert np.abs(gradient).max() > 0


def test_large_results_are_the_arrays_of_the_engine():
    """NumPy sees them in Fortran order, and JAX gets the same numbers in its own order."""

    def solve(age):
        return smkov.solve(MODEL, "healthy", 4, 4, probability=prob.Density(), age=age).probability

    eager = jax.tree.leaves(solve(AGE))
    assert all(array.flags.f_contiguous and array.dtype == np.float64 for array in eager)
    with jax.enable_x64(True):
        for a, b in zip(eager, jax.tree.leaves(jax.jit(solve)(AGE)), strict=True):
            np.testing.assert_array_equal(a, b)


def test_vmap_equals_a_loop():
    def solve(age):
        return smkov.solve(MODEL, "healthy", 3, 4, engine="smkov", age=age).probability

    ages = jnp.stack([AGE, AGE + 1])
    np.testing.assert_array_equal(jax.vmap(solve)(ages), jnp.stack([solve(a) for a in ages]))


def test_float32_jax_gets_float64_accuracy():
    expected = jact.solve(MODEL, "healthy", 4, 4, age=AGE).probability
    with jax.enable_x64(False):
        age = jnp.asarray(AGE, jnp.float32)
        eager = smkov.solve(MODEL, "healthy", 4, 4, engine="smkov", age=age).probability
        jitted = jax.jit(
            lambda a: smkov.solve(MODEL, "healthy", 4, 4, engine="smkov", age=a).probability
        )(age)
    assert eager.dtype == np.float64
    assert jitted.dtype == np.float32
    np.testing.assert_allclose(eager, expected, rtol=1e-12)
    np.testing.assert_array_equal(jitted, eager.astype(np.float32))


def test_fallback_has_the_precision_of_jax():
    with jax.enable_x64(False):
        age = jnp.asarray(AGE, jnp.float32)
        model = jact.StateSpace(["a", "b"], [("a", "b")]).build(
            transitions={("a", "b"): NOT_POINTWISE["mean"]}
        )
        with pytest.warns(smkov.FallbackWarning):
            probability = smkov.solve(model, "a", 2, 4, age=age, engine="auto").probability
    assert isinstance(probability, jax.Array)
    assert probability.dtype == np.float32


def test_thread_count_does_not_change_the_numbers():
    age = jnp.linspace(20.0, 70.0, 37)
    results = [
        smkov.solve(MODEL, "healthy", 3, 4, threads=threads, engine="smkov", age=age).probability
        for threads in (1, 2)
    ]
    np.testing.assert_array_equal(*results)


# Functions whose value for one individual or duration depends on something else.
NOT_POINTWISE = {
    "mean": lambda t, d, *, age, **_: 0.001 * age.mean() * jnp.ones_like(d),
    "count": lambda t, d, *, age, **_: 0.01 * age.shape[0] * jnp.ones_like(d),
    "durations": lambda t, d, **_: 0.01 * d.shape[1] * jnp.ones_like(d),
    "cumulative": lambda t, d, **_: 0.01 * jnp.cumsum(d, axis=1),
    "reversed": lambda t, d, *, age, **_: 0.001 * age[::-1, None],
    "first": lambda t, d, *, age, **_: 0.001 * age[:1, None],
    "position": lambda t, d, *, age, **_: 0.01 * jnp.arange(age.shape[0])[:, None],
    "last duration": lambda t, d, **_: 0.01 * d[:, -1:],
    "sorted": lambda t, d, *, age, **_: 0.001 * jnp.sort(age)[:, None],
    "captured": lambda t, d, **_: 0.01 * jnp.asarray([1.0, 2.0, 3.0])[:, None],
    "first duration": lambda t, d, **_: 0.01 * (1 + d[:1]),
}


# Branches that take the same side for a few individuals and durations.
BRANCHES = {
    "individuals": lambda t, d, *, age, **_: (0.5 if age.shape[0] > 6 else 0.1) * jnp.ones_like(d),
    "operation": lambda t, d, *, age, **_: jnp.sin(d) if age.shape[0] > 6 else jnp.exp(-d),
    "captured": lambda t, d, *, age, **_: jnp.asarray(
        [0.5, 0.2] if age.shape[0] > 6 else [0.1, 0.2]
    )[(d > 1).astype(int)],
    "durations": lambda t, d, **_: (0.5 if d.shape[1] > 8 else 0.1) * jnp.ones_like(d),
    "point mass": lambda t, d, **_: (0.5 if d.shape[1] == 1 else 0.1) * jnp.ones_like(d),
}


@pytest.mark.parametrize("rate", BRANCHES.values(), ids=BRANCHES)
def test_branches_on_the_shape_run_in_jact(rate, same_result):
    space = jact.StateSpace(["a", "b"], [("a", "b"), ("b", "a")])
    model = space.build(transitions=dict.fromkeys((("a", "b"), ("b", "a")), rate))
    age = jnp.linspace(20.0, 70.0, 10)
    with pytest.warns(smkov.FallbackWarning, match="number of individuals or durations"):
        actual = smkov.solve(model, "a", 3, 4, age=age, engine="auto")
    same_result(actual, jact.solve(model, "a", 3, 4, age=age), atol=0, rtol=0)


@pytest.mark.parametrize("individuals", [1, 2, 3, 5, 8, 300, 1000, 123456])
def test_the_number_of_individuals_does_not_cause_a_fallback(individuals, same_result):
    table = jnp.linspace(0.01, 0.2, 60)

    def rate(t, d, *, age, x, **_):
        index = jnp.clip((age[:, None] + t).astype(int), 0, len(table) - 1)
        score = (x @ jnp.asarray([0.1, -0.2, 0.3])).reshape(-1)[:, None]
        grid = jnp.interp(d, jnp.asarray([0.0, 1.0, 4.0]), jnp.asarray([1.0, 2.0, 0.5]))
        full = jnp.broadcast_to(grid, (age.shape[0], d.shape[1]))
        return jax.nn.softplus(table[index] * full.reshape(-1).reshape(full.shape) + score)

    space = jact.StateSpace(["a", "b"], [("a", "b"), ("b", "a")])
    model = space.build(transitions=dict.fromkeys((("a", "b"), ("b", "a")), rate))
    inputs = {
        **{f"unused_{k}": jnp.ones(individuals) for k in range(9)},
        "age": jnp.linspace(0.0, 70.0, individuals),
        "x": jnp.ones((individuals, 3)) * jnp.arange(individuals)[:, None] / individuals,
    }
    for horizon in (1, 5):
        actual = smkov.solve(model, "a", horizon, 1, engine="smkov", **inputs)
        same_result(actual, jact.solve(model, "a", horizon, 1, **inputs))


@pytest.mark.parametrize("rate", NOT_POINTWISE.values(), ids=NOT_POINTWISE)
def test_functions_across_individuals_run_in_jact(rate, same_result):
    space = jact.StateSpace(["a", "b"], [("a", "b")])
    model = space.build(transitions={("a", "b"): rate})
    with pytest.raises(smkov.UnsupportedFunctionError, match="a -> b"):
        smkov.solve(model, "a", 2, 4, age=AGE)
    with pytest.warns(smkov.FallbackWarning, match="a -> b"):
        actual = smkov.solve(model, "a", 2, 4, age=AGE, engine="auto")
    same_result(actual, jact.solve(model, "a", 2, 4, age=AGE), atol=0, rtol=0)


def test_nested_inputs_equal_jact(same_result):
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass
    class Person:
        age: jax.Array
        risks: jax.Array

    weights = jnp.asarray([[0.1, -0.2], [0.3, 0.4], [0.0, 0.5]])

    def network(t, d, *, person, **_):
        """A small neural network of time, duration and two risk factors."""
        shape = (person.age.shape[0], d.shape[1])
        features = jnp.stack(
            [
                jnp.broadcast_to(t / 10, shape),
                jnp.broadcast_to(d, shape),
                jnp.broadcast_to((person.risks @ jnp.asarray([0.5, 2.0]))[:, None], shape),
            ],
            axis=-1,
        )
        return 0.1 * jax.nn.softplus(jnp.tanh(features @ weights).sum(-1))

    space = jact.StateSpace(["a", "b"], [("a", "b")])
    model = space.build(transitions={("a", "b"): network})
    person = Person(AGE, jnp.asarray([[0.0, 1.0], [0.5, 0.25], [1.0, 0.0]]))
    actual = smkov.solve(model, "a", 3, 4, engine="smkov", person=person)
    same_result(actual, jact.solve(model, "a", 3, 4, person=person))


def test_table_lookups_equal_jact(same_result):
    table = jnp.asarray([0.01, 0.02, 0.05, 0.11, 0.2])
    by_sex = jnp.asarray([[0.01, 0.03, 0.1], [0.02, 0.04, 0.3]])

    def interpolated(t, d, *, age, **_):
        return jnp.interp(age[:, None] + t + 0 * d, jnp.linspace(20.0, 80.0, 5), table)

    def stepped(t, d, *, age, sex, **_):
        row = jnp.clip(((age[:, None] + t - 20) // 20).astype(int), 0, 2)
        return by_sex[sex[:, None], row] * jnp.ones_like(d)

    space = jact.StateSpace(["a", "b", "c"], [("a", "b"), ("a", "c")])
    model = space.build(transitions={("a", "b"): interpolated, ("a", "c"): stepped})
    same_result(*both(model=model, initial="a", sex=jnp.asarray([0, 1, 0])))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("length", [1, 2, 3, 7, 8, 100])
def test_searches_count_the_same_entries_as_jax(length, side):
    table = np.cumsum(np.random.default_rng(length).integers(0, 3, length)) / 4
    around = np.concatenate([table, table - 0.1, table + 0.1, [-1e300, 1e300, -0.0]])

    def position(t, d, *, query, **_):
        return jnp.searchsorted(jnp.asarray(table), query, side=side)[:, None] + 0.0 * d

    space = jact.StateSpace(["a", "b"], [("a", "b")])
    model = space.build(transitions={("a", "b"): lambda t, d, **_: 0.0})
    cashflows = space.cashflows({"position": cf.StateRate({"a": position})})
    result = smkov.solve(
        model,
        "a",
        1,
        1,
        cashflows=cashflows,
        cashflow_views={"raw": cf.Raw()},
        engine="smkov",
        query=jnp.asarray(around),
    )
    expected = np.searchsorted(table, around, side=side)
    np.testing.assert_array_equal(result.cashflows["raw"]["position"][0], expected)


def test_loops_equal_jact(same_result):
    def polynomial(t, d, *, age, **_):
        start = jnp.zeros(jnp.broadcast_shapes(age[:, None].shape, d.shape))
        step = lambda total, coefficient: (total * d + coefficient * age[:, None], None)  # noqa: E731
        return jax.lax.scan(step, start, jnp.asarray([1e-4, 1e-3, 2e-3]))[0]

    space = jact.StateSpace(["a", "b"], [("a", "b")])
    same_result(*both(model=space.build(transitions={("a", "b"): polynomial}), initial="a"))


@pytest.mark.parametrize("when", [0.0, 0.25, 0.26, 1.0 - 1e-10, 1.0 + 1e-6, 4.0, 5.0, jnp.inf])
def test_event_times_fall_on_the_same_step_as_in_jact(when, same_result):
    cashflows = SPACE.cashflows(
        {
            "time": cf.ScheduledEvent(
                when=lambda *, at, **_: at, payments={"healthy": lambda t, d, **_: 1 + t}
            ),
            "duration": cf.DurationEvent(
                at_durations={"healthy": lambda *, at, **_: at},
                payments={"healthy": lambda t, d, **_: 1 + t},
            ),
        }
    )
    views = {"raw": cf.Raw(), "end": cf.Total(terminal=True)}
    at = jnp.full(3, when)
    same_result(*both(cashflows=cashflows, cashflow_views=views, at=at))


def captured_value(solver, level, age=AGE, **arguments):
    """A solve whose intensity and payment close over `level`."""
    space = jact.StateSpace(["a", "b"], [("a", "b")])
    rate = {("a", "b"): lambda t, d, *, age: level * jnp.exp(age[:, None] / 50) + 0.01 * d}
    pension = cf.StateRate(payments={"a": lambda t, d, **_: level + t})
    result = solver(
        space.build(transitions=rate),
        "a",
        2,
        4,
        cashflows=space.cashflows({"pension": pension}),
        cashflow_views={"end": cf.Total(terminal=True)},
        age=age,
        **arguments,
    )
    return result.cashflows["end"].sum()


def test_values_captured_from_an_outer_trace_are_solve_inputs():
    engine = jax.jit(lambda level: captured_value(smkov.solve, level, engine="smkov"))
    programs = len(smkov._program_cache._programs)
    for level in (0.01, 0.03):
        np.testing.assert_allclose(engine(level), captured_value(jact.solve, level), rtol=1e-12)
    assert len(smkov._program_cache._programs) == programs


def test_captured_values_need_no_outer_trace_of_the_inputs():
    def solve(level):
        # The inputs of the solve are numbers. Only the captured value is traced.
        return captured_value(functools.partial(smkov.solve, engine="smkov"), level)

    expected = jax.grad(lambda level: captured_value(jact.solve, level))(0.02)
    np.testing.assert_allclose(jax.jit(solve)(0.02), captured_value(jact.solve, 0.02))
    np.testing.assert_allclose(jax.grad(solve)(0.02), expected, rtol=1e-12)


def test_derivatives_by_captured_values_equal_jact():
    def solver(level, age):
        return captured_value(functools.partial(smkov.solve, engine="smkov"), level, age)

    def reference(level, age):
        return captured_value(jact.solve, level, age)

    expected = jax.grad(reference, (0, 1))(0.02, AGE)
    gradients = [jax.grad(solver, (0, 1)), jax.jit(jax.grad(solver, (0, 1)))]
    for gradient in [*gradients, jax.grad(jax.jit(solver), (0, 1))]:
        for actual, wanted in zip(gradient(0.02, AGE), expected, strict=True):
            np.testing.assert_allclose(actual, wanted, rtol=1e-12)
    tangent = jax.jvp(lambda level: solver(level, AGE), (0.02,), (1.0,))[1]
    np.testing.assert_allclose(tangent, expected[0], rtol=1e-12)


def test_captured_values_and_callbacks_follow_float32_traces():
    age = AGE.astype(jnp.float32)

    def solver(level):
        return captured_value(functools.partial(smkov.solve, engine="smkov"), level, age)

    def reference(level):
        return captured_value(jact.solve, level, age)

    with jax.enable_x64(False):
        # JACT itself computes in float32 here.
        transforms = [
            jax.jit,
            jax.grad,
            lambda f: jax.jit(jax.grad(f)),
            lambda f: jax.grad(jax.jit(f)),
        ]
        for transform in transforms:
            actual = transform(solver)(0.02)
            assert actual.dtype == jnp.float32
            np.testing.assert_allclose(actual, transform(reference)(0.02), rtol=1e-5)
        arguments = {"probability": jitted_states, "age": age}
        actual = jax.jit(lambda: smkov.solve(MODEL, "healthy", 2, 4, engine="smkov", **arguments))
        expected = jact.solve(MODEL, "healthy", 2, 4, **arguments)
        np.testing.assert_allclose(actual().probability, expected.probability, atol=1e-6)


def test_captured_values_that_the_engine_cannot_read_run_in_jact():
    space = jact.StateSpace(["a", "b"], [("a", "b")])

    def value(solver, level, at):
        rate = {("a", "b"): lambda t, d, **_: 0.1 * level}
        bonus = cf.ScheduledEvent(when=lambda **_: at, payments={"a": lambda t, d, **_: 1.0})
        result = solver(
            space.build(transitions=rate),
            "a",
            2,
            4,
            cashflows=space.cashflows({"bonus": bonus}),
            cashflow_views={"end": cf.Total(terminal=True)},
        )
        return result.cashflows["end"].sum()

    cases = {
        "The event time of 'bonus' captures a value": (1, 0.1, 1.0),
        "The intensity 'a -> b' captures a value": (0, 1, 1.0),  # an integer
    }
    with_fallback = functools.partial(smkov.solve, engine="auto")
    for label, (argument, level, at) in cases.items():
        expected = jax.jit(lambda *a: value(jact.solve, *a))(level, at)
        with pytest.warns(smkov.FallbackWarning, match=label):
            actual = jax.jit(lambda *a: value(with_fallback, *a))(level, at)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        if argument == 1:
            expected = jax.grad(lambda *a: value(jact.solve, *a), argument)(level, at)
            with pytest.warns(smkov.FallbackWarning, match=label):
                gradient = jax.grad(lambda *a: value(with_fallback, *a), argument)(level, at)
            np.testing.assert_allclose(gradient, expected, rtol=1e-12)


def test_captured_values_by_individual_run_in_jact():
    by_individual = jnp.asarray([0.01, 0.02, 0.03])
    with_fallback = functools.partial(smkov.solve, engine="auto")
    solve = jax.jit(lambda level: captured_value(with_fallback, level[:, None]))
    with pytest.warns(smkov.FallbackWarning, match="individuals"):
        actual = solve(by_individual)
    expected = captured_value(jact.solve, by_individual[:, None])
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_solves_of_numbers_inside_an_outer_trace_equal_jact():
    """The work on the numbers runs at once, so no value of the trace reaches the engine or a
    cache that a later solve reads."""
    space = jact.StateSpace(["a", "b"], [("a", "b")])
    bonus = cf.ScheduledEvent(when=lambda age, **_: age / 40, payments={"a": lambda t, d, **_: 1.0})
    model = space.build(transitions={("a", "b"): lambda t, d, *, age: 0.001 * age[:, None] + d})
    arguments = {
        "cashflows": space.cashflows({"bonus": bonus}),
        "cashflow_views": {"end": cf.Total(terminal=True)},
        "initial_duration": 0.375,  # a start that no other test caches
        "age": AGE,
    }
    expected = jact.solve(model, "a", 2, 4, **arguments)
    traced = jax.jit(lambda: smkov.solve(model, "a", 2, 4, engine="smkov", **arguments))
    for actual in (traced(), smkov.solve(model, "a", 2, 4, engine="smkov", **arguments)):
        np.testing.assert_allclose(actual.probability, expected.probability, rtol=1e-12)
        np.testing.assert_allclose(
            actual.cashflows["end"], expected.cashflows["end"], rtol=1e-12, atol=1e-12
        )


def test_random_rates_run_in_jact():
    space = jact.StateSpace(["a", "b"], [("a", "b")])
    draw = lambda t, d, **_: jax.random.uniform(jax.random.key(1), d.shape)  # noqa: E731
    with pytest.warns(smkov.FallbackWarning, match="random"):
        smkov.solve(space.build(transitions={("a", "b"): draw}), "a", 1, 4, engine="auto")


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_inputs_that_are_not_finite_are_rejected(bad):
    age = AGE.at[1].set(bad)
    with pytest.raises(ValueError, match="'age' must be finite"):
        smkov.solve(MODEL, "healthy", 2, 4, age=age)


def test_arguments_are_checked():
    solve = functools.partial(smkov.solve, MODEL, "healthy", age=AGE)
    with pytest.raises(ValueError, match="horizon"):
        solve(0, 4)
    with pytest.raises(ValueError, match="record_every must divide"):
        solve(2, 4, record_every=3)
    with pytest.raises(ValueError, match="engine must be"):
        solve(2, 4, engine="jax")
    with pytest.raises(ValueError, match="requires cashflows"):
        solve(2, 4, cashflow_views=VIEWS)
    with pytest.raises(TypeError, match="threads="):
        solve(2, 4, devices=2)
    with pytest.raises(ValueError, match="threads"):
        solve(2, 4, threads=0)
    with pytest.raises(ValueError, match="2 individuals"):
        solve(2, 4, initial_duration=jnp.zeros(2))
    with pytest.raises(ValueError, match="no individuals"):
        smkov.solve(MODEL, "healthy", 2, 4, age=jnp.zeros((0,)))


def test_tables_may_hold_numbers_that_are_not_finite(same_result):
    limits = jnp.asarray([0.0, 40.0, 60.0, jnp.inf])
    rates = jnp.asarray([jnp.nan, 0.01, 0.02, 0.05, jnp.nan])

    def rate(t, d, *, age):
        return rates[jnp.searchsorted(limits, age[:, None] + t)] + 0.001 * d

    model = jact.StateSpace(["alive", "dead"], [("alive", "dead")]).build(
        transitions={("alive", "dead"): rate}
    )
    options = {"initial": "alive", "horizon": 5, "steps_per_unit": 12}
    age = jnp.asarray([30.0, 38.0, 58.0])
    actual = smkov.solve(model, engine="smkov", age=age, **options)
    same_result(actual, jact.solve(model, age=age, **options))


def test_model_functions_run_as_machine_code(has_machine_code):
    layout = InputLayout(((3,),), (np.dtype("float64"),), 3, 12)
    if not has_machine_code:
        pytest.skip("this build has no machine code")
    table = jnp.asarray([[0.01, 0.02], [0.03, 0.05], [0.04, 0.01]])

    def from_table(t, d, *, age):
        """Reads the numbers of one column, which are not adjacent in the table."""
        return table[jnp.searchsorted(jnp.asarray([40.0, 60.0]), age[:, None] + t), 1] + 0 * d

    for rate in (onset, healthy_death, disabled_death, from_table):
        (function,) = lower_function(
            lambda t, d, a, f=rate: f(t, d, age=a)[None], layout, uses_duration=True
        )
        assert function.is_machine_code


@pytest.mark.parametrize("bad_device", ["Auto", "", None])
def test_device_validation_matches_between_solve_and_glm(bad_device):
    with pytest.raises(ValueError) as solve_err:
        smkov.solve(MODEL, "healthy", 2, 4, age=AGE, device=bad_device)
    with pytest.raises(ValueError) as glm_err:
        smkov.glm(np.zeros(4), {"x": np.arange(4.0)}, device=bad_device)
    assert str(solve_err.value) == str(glm_err.value)


@pytest.mark.parametrize("bad_prob_type", [-1, 99])
def test_core_solve_rejects_out_of_range_probability_output_type(bad_prob_type):
    from smkov import _core

    model_spec = (("alive", "dead"), (("alive", "dead", 0.1),))
    grid_spec = (2, 2, 1, None, None, None)
    initial_spec = (
        ("alive", np.array([1.0], dtype=np.float64), np.array([0.0], dtype=np.float64)),
    )
    cashflows_spec = ((), ())
    outputs_spec = (bad_prob_type, ())
    with pytest.raises(ValueError, match="unknown probability output type"):
        _core.solve(
            model_spec,
            grid_spec,
            initial_spec,
            1,
            cashflows_spec,
            outputs_spec,
            1,
            False,
            "cpu",
            "",
            False,
            None,
            None,
        )


def test_jit_row_major_transpose_releases_gil_and_matches_eager(same_result):
    import threading

    @jax.jit
    def solve_jit(age, duration):
        return smkov.solve(
            MODEL,
            "healthy",
            4,
            4,
            initial_duration=duration,
            probability=prob.Full(),
            engine="smkov",
            device="cpu",
            age=age,
        )

    eager = smkov.solve(
        MODEL,
        "healthy",
        4,
        4,
        initial_duration=DURATION,
        probability=prob.Full(),
        engine="smkov",
        device="cpu",
        age=AGE,
    )
    # Warm up JIT compilation, then run concurrently with a Python ticker thread.
    same_result(solve_jit(AGE, DURATION), eager)
    stop = threading.Event()
    ticks = 0

    def ticker():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1

    worker = threading.Thread(target=ticker)
    worker.start()
    try:
        actual = solve_jit(AGE, DURATION)
    finally:
        stop.set()
        worker.join()
    same_result(actual, eager)
    assert ticks > 0


def test_shared_multi_exp_policy_duration_subexpression_matches_jact(same_result):
    def payment_fraction(d, wage):
        return (
            0.4 / (1.0 + wage[:, None] * jnp.exp(-0.5 * d))
            + 0.3 / (1.0 + wage[:, None] * jnp.exp(-0.2 * d))
            + 0.2 / (1.0 + wage[:, None] * jnp.exp(0.1 * d))
            + 0.1 / (1.0 + wage[:, None] * jnp.exp(0.3 * d))
        )

    space = jact.StateSpace(["a", "b"], [("a", "b"), ("b", "a")])
    model = space.build(
        transitions={("a", "b"): lambda t, d, **_: 0.08, ("b", "a"): lambda t, d, **_: 0.04}
    )
    cashflows = space.cashflows(
        {
            "benefit": cf.StateRate(
                {
                    "b": lambda t, d, *, wage, **_: jnp.maximum(
                        0.0, (wage[:, None] - t) * payment_fraction(d, wage)
                    )
                }
            ),
            "reserve": cf.StateRate(
                {
                    "b": lambda t, d, *, wage, **_: (
                        0.25 * payment_fraction(d, wage) * jnp.exp(-0.02 * t)
                    )
                }
            ),
        }
    )
    wages = np.array([1.2, 2.5, 0.8, 3.1])
    options = {
        "cashflows": cashflows,
        "cashflow_views": {"benefit": cf.Raw("benefit"), "reserve": cf.Raw("reserve")},
        "probability": None,
        "wage": wages,
    }
    fast = smkov.solve(model, "a", 3, 12, engine="smkov", **options)
    with jax.enable_x64(True):
        ref = jact.solve(model, "a", 3, 12, **options)
    same_result(fast, ref)
