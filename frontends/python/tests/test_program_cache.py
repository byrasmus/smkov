"""Calls outside jax.jit translate a model once, and never use the program of another one."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf

import smkov
from smkov import _program_cache
from smkov import _solve as solve_module

SPACE = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
AGE = np.array([40.0, 50.0, 60.0])


@pytest.fixture
def translated(monkeypatch):
    """The number of translations so far, with an empty cache at the start."""
    monkeypatch.setattr(_program_cache, "_programs", type(_program_cache._programs)())
    calls = []
    lower = solve_module.lower_solve

    def counted(*arguments):
        calls.append(arguments)
        return lower(*arguments)

    monkeypatch.setattr(solve_module, "lower_solve", counted)
    return lambda: len(calls)


def make_model(level=0.01):
    return SPACE.build(
        transitions={("alive", "dead"): lambda t, d, *, age: level * jnp.exp(age[:, None] / 50)}
    )


def check(model, age=AGE, horizon=3, steps=4, **arguments):
    """A solve that must agree with JACT."""
    actual = smkov.solve(model, "alive", horizon, steps, engine="smkov", age=age, **arguments)
    with jax.enable_x64(True):
        expected = jact.solve(
            model, "alive", horizon, steps, age=jnp.asarray(age, float), **arguments
        )
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12), actual, expected)


def test_a_second_solve_uses_the_program_with_its_own_inputs(translated):
    model = make_model()
    check(model)
    check(model, AGE + 1)
    assert translated() == 1


def test_a_new_function_gives_new_numbers(translated):
    for level in (0.01, 0.02, 0.01):
        check(make_model(level))
    assert translated() == 3


def test_everything_that_shapes_a_program_separates_it(translated):
    model = make_model()
    variants = [
        {},
        {"age": AGE[:2]},
        {"age": AGE.astype(int)},
        {"horizon": 4},
        {"steps": 6},
        {"record_every": 2},
        {"probability": jact.probability.Tail()},
        {"probability_duration_limit": 1.0},
        {"intensity_duration_limit": 1.0},
    ]
    for _ in range(2):
        for variant in variants:
            check(model, **variant)
    assert translated() == len(variants)


def test_payments_and_views_separate_programs(translated):
    model = make_model()

    def flows(amount):
        return SPACE.cashflows({"annuity": cf.StateRate({"alive": amount})})

    def solve(declaration, view):
        check(model, cashflows=declaration, cashflow_views={"pv": view})

    first, second = flows(lambda t, d, **_: 1.0 + 0 * d), flows(lambda t, d, **_: 2.0 + 0 * d)
    solve(first, cf.Total())
    solve(first, cf.Total(terminal=True))
    solve(first, cf.Total(weight=lambda t, **_: 1.02**-t, terminal=True))
    solve(first, cf.Total(weight=lambda t, **_: 1.05**-t, terminal=True))
    solve(second, cf.Total())
    assert translated() == 5
    solve(first, cf.Total())
    assert translated() == 5


def test_changed_derived_fields_are_seen(translated):
    def risk(scale):
        return {"risk": lambda t, *, age: (age[:, None] + t) / scale}

    intensity = {("alive", "dead"): lambda t, d, *, risk, **_: risk + 0 * d}
    model = SPACE.build(transitions=intensity)
    check(model, derived=risk(1000))
    check(model, derived=risk(500))
    model = SPACE.build(transitions=intensity, derived=risk(1000))
    check(model)
    model.derived["risk"] = risk(250)["risk"]
    check(model)
    assert translated() == 4


def test_numbers_that_compare_equal_have_their_own_key():
    values = [0.0, -0.0, 0, False, 1, 1.0, True, None, (), [], "1"]
    assert len({_program_cache._key(value) for value in values}) == len(values)
    assert _program_cache._key(float("nan")) == _program_cache._key(float("nan"))


def test_the_number_of_programs_is_limited(translated, monkeypatch):
    monkeypatch.setattr(_program_cache, "MAX_PROGRAMS", 2)
    models = [make_model(level) for level in (0.01, 0.02, 0.03)]
    for model in models:
        check(model)
    assert len(_program_cache._programs) == 2
    check(models[2])
    assert translated() == 3
    check(models[0])
    assert translated() == 4


def test_the_inputs_of_a_solve_are_not_kept(translated):
    class Inputs(np.ndarray):
        """An array that a weak reference can follow."""

    age = AGE.copy().view(Inputs)
    followed = weakref.ref(age)
    smkov.solve(make_model(), "alive", 3, 4, age=age)
    assert translated() == 1 and len(_program_cache._programs) == 1
    del age
    gc.collect()
    assert followed() is None


def test_solves_at_the_same_time(translated):
    models = [make_model(level) for level in (0.01, 0.02)]

    def solve(index):
        return smkov.solve(models[index % 2], "alive", 3, 4, age=AGE + index).probability

    expected = [solve(index) for index in range(8)]
    _program_cache._programs.clear()
    with ThreadPoolExecutor(4) as pool:
        for actual, one in zip(pool.map(solve, range(8)), expected, strict=True):
            jax.tree.map(np.testing.assert_array_equal, actual, one)
    assert translated() <= 2 + 4


def test_a_trace_of_jax_does_not_use_the_cache(translated):
    model = make_model()
    jax.jit(lambda age: smkov.solve(model, "alive", 3, 4, age=age))(AGE)
    assert translated() == 1 and not _program_cache._programs


SCALE = 1.0


def double(x):
    return 2 * x


def solve_with_discount(model, rate, **arguments):
    """A solve whose functions are new objects with the same code in every call."""
    flows = SPACE.cashflows(
        {
            "annuity": cf.StateRate({"alive": lambda t, d, **_: SCALE * double(1.0) + 0 * d}),
            "bonus": cf.ScheduledEvent(
                when=lambda age, **_: 41.0 + rate - age, payments={"alive": lambda t, d, **_: 1 + d}
            ),
        }
    )
    views = {"pv": cf.Total(weight=lambda t, **_: jnp.exp(-rate * t), terminal=True)}
    check(model, cashflows=flows, cashflow_views=views, **arguments)


def test_a_function_with_the_same_code_and_numbers_is_translated_once(translated):
    model = make_model()
    for rate in (0.5, 0.25, 0.5, 0.25):
        solve_with_discount(model, rate)
    assert translated() == 2


def test_a_changed_global_is_seen(translated, monkeypatch):
    model = make_model()
    solve_with_discount(model, 0.5)
    monkeypatch.setattr(f"{__name__}.SCALE", 3.0)
    solve_with_discount(model, 0.5)
    monkeypatch.setattr(f"{__name__}.double", lambda x: 4 * x)
    solve_with_discount(model, 0.5)
    assert translated() == 3


def test_an_event_time_comes_from_the_cashflows_of_the_solve(translated):
    """JAX calls it at every solve, and the variable of an earlier one can have changed."""
    model = make_model()

    def solve(whens):
        for when in whens:
            bonus = cf.ScheduledEvent(lambda **_: when, {"alive": lambda t, d, **_: 1 + d})  # noqa: B023
            check(
                model,
                cashflows=SPACE.cashflows({"bonus": bonus}),
                cashflow_views={"pv": cf.Total(terminal=True)},
            )

    solve([0.5, 1.5])
    solve([0.5])
    assert translated() == 2


def mutable_sources():
    """Functions of a number that can change although the function stays equal."""
    array = np.array([0.1])
    table = {"rate": 0.1}

    class Config:
        rate = 0.1

    def from_array(change=None):
        array[0] = change or array[0]
        return lambda t, *, age: array[0] * age[:, None] + 0 * t

    def from_table(change=None):
        table["rate"] = change or table["rate"]
        return lambda t, *, age: table["rate"] * age[:, None] + 0 * t

    def from_class(change=None):
        Config.rate = change or Config.rate
        return lambda t, *, age: Config.rate * age[:, None] + 0 * t

    def from_import(change=None):
        _program_cache.RATE_OF_TEST = change or 0.1

        def rate(t, *, age):
            from smkov._program_cache import RATE_OF_TEST

            return RATE_OF_TEST * age[:, None] + 0 * t

        return rate

    return {"array": from_array, "table": from_table, "class": from_class, "import": from_import}


@pytest.mark.parametrize("name", ["array", "table", "class", "import"])
def test_a_function_that_reads_something_mutable_is_read_again(translated, monkeypatch, name):
    monkeypatch.setattr(_program_cache, "RATE_OF_TEST", 0.0, raising=False)
    make = mutable_sources()[name]
    model = SPACE.build(transitions={("alive", "dead"): lambda t, d, *, risk, **_: risk + 0 * d})
    check(model, derived={"risk": make()})
    check(model, derived={"risk": make(0.2)})
    assert translated() == 2


def test_the_key_of_a_function_separates_what_it_reads():
    array = jnp.arange(2.0)

    def make(value, default=1):
        def function(t, scale=default, *, shift=value):
            return t * scale + shift + value

        return function

    values = [0.0, -0.0, 0, False, np.float32(0), np.float64(0), None, (0,), (0.0,), "0", array]
    keys = [_program_cache._key(make(value)) for value in values]
    assert len(set(keys)) == len(values)
    assert keys == [_program_cache._key(make(value)) for value in values]
    assert _program_cache._key(make(0.0, 2)) not in keys
    assert _program_cache._key(make(double)) == _program_cache._key(make(double))
    for value in (np.arange(2.0), [0.0], {"a": 0.0}, object(), np.vectorize(double)):
        assert _program_cache._key(make(value)) != _program_cache._key(make(value))
