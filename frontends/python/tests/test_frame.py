"""smkov.check() and smkov.to_frame() against the arrays of the solve itself."""

import jact
import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from jact import cashflows as cf
from jact import probability as prob

import smkov

SPACE = jact.StateSpace(
    ["healthy", "disabled", "dead"],
    [("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
MODEL = SPACE.build(
    transitions={
        ("healthy", "disabled"): lambda t, d, *, age: 0.002 * jnp.exp(0.05 * (age[:, None] + t)),
        ("healthy", "dead"): lambda t, d, *, age: 0.001 * jnp.exp(0.06 * (age[:, None] + t)),
        ("disabled", "dead"): lambda t, d, **_: 0.1 + 0.02 * d,
    }
)
CASHFLOWS = SPACE.cashflows(
    {
        "care": cf.StateRate({"disabled": lambda t, d, **_: 1200.0}),
        "death": cf.TransitionLump({("healthy", "dead"): lambda t, d, **_: 5000.0}),
    }
)
VIEWS = {
    "yearly": cf.Total(),
    "by_state": cf.ByState(),
    "present_value": cf.Total(weight=lambda t, **_: 1.03**-t, terminal=True),
}
AGE = jnp.asarray([40.0, 55.0, 70.0, 62.0])
OPTIONS = {"steps_per_unit": 12, "record_every": 6, "threads": 1, "kernel": "generic"}


def solve(**options):
    arguments = {"cashflows": CASHFLOWS, "cashflow_views": VIEWS, **OPTIONS, **options}
    return smkov.solve(MODEL, "healthy", age=AGE, **arguments)


@pytest.fixture(scope="module")
def result():
    return solve(horizon=3)


# ---- check ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "probability", [prob.StateProbability(), prob.Full(), prob.PointMass(), None]
)
def test_check_gives_the_shapes_of_the_solve(probability):
    arguments = {"horizon": 3, "probability": probability}
    planned = smkov.check(
        MODEL, "healthy", cashflows=CASHFLOWS, cashflow_views=VIEWS, age=AGE, **OPTIONS, **arguments
    )
    result = solve(**arguments)
    leaves = [
        leaf
        for part in ({"probability": result.probability}, {"cashflows": result.cashflows})
        for leaf in jax.tree_util.tree_flatten_with_path(part)[0]
    ]
    assert [output.shape for output in planned.outputs] == [leaf.shape for _, leaf in leaves]
    assert [output.name for output in planned.outputs] == [
        ".".join(str(getattr(key, "key", key)) for key in path) for path, _ in leaves
    ]
    assert planned.bytes == sum(np.asarray(leaf).nbytes for _, leaf in leaves)
    assert planned.states == result.states
    assert planned.individuals == 4 and planned.steps == 36
    np.testing.assert_array_equal(planned.times, np.arange(7) * 0.5)
    assert "total:" in str(planned)


@pytest.mark.parametrize("initial_duration", [0.0, 0.5])
def test_a_solve_after_check_reuses_its_program_and_gives_the_same_numbers(initial_duration):
    from smkov import _program_cache

    options = {"horizon": 2, "initial_duration": initial_duration}
    _program_cache._programs.clear()
    alone = solve(**options)
    _program_cache._programs.clear()
    smkov.check(
        MODEL, "healthy", cashflows=CASHFLOWS, cashflow_views=VIEWS, age=AGE, **OPTIONS, **options
    )
    assert len(_program_cache._programs) == 1
    after = solve(**options)
    assert len(_program_cache._programs) == 1  # the solve found the program of check()
    for left, right in zip(jax.tree.leaves(alone), jax.tree.leaves(after), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_check_gives_the_times_of_individual_horizons():
    planned = smkov.check(MODEL, "healthy", horizon=[1.0, 2.5, 0.5, 3.0], age=AGE, **OPTIONS)
    np.testing.assert_array_equal(planned.times, np.arange(7) * 0.5)
    assert planned.outputs[0].shape == (7, 4, 3)


def test_check_rejects_what_the_solve_rejects():
    with pytest.raises(ValueError, match="record_every must divide"):
        smkov.check(MODEL, "healthy", horizon=3, steps_per_unit=12, record_every=7, age=AGE)
    random = SPACE.build(
        transitions={
            ("healthy", "disabled"): lambda t, d, *, age: jnp.mean(age) * 0 + 0.01 + 0 * t,
            ("healthy", "dead"): lambda t, d, **_: 0.01,
            ("disabled", "dead"): lambda t, d, **_: 0.1,
        }
    )
    with pytest.raises(smkov.UnsupportedFunctionError):
        smkov.check(random, "healthy", horizon=3, age=AGE, **OPTIONS)
    with pytest.raises(ValueError, match="concrete inputs"):
        jax.jit(lambda age: smkov.check(MODEL, "healthy", horizon=3, age=age, **OPTIONS))(AGE)


# ---- probability tables ------------------------------------------------------------


def test_the_probability_table_has_every_element_of_the_array(result):
    table = smkov.to_frame(result)
    values = np.asarray(result.probability)  # time x person x state
    times, people, states = np.meshgrid(
        np.arange(7) * 0.5, np.arange(4), np.arange(3), indexing="ij"
    )
    expected = pl.DataFrame(
        {
            "time": times.ravel(),
            "person": people.ravel(),
            "state": pl.Series(
                np.asarray(result.states)[states.ravel()], dtype=pl.Enum(result.states)
            ),
            "probability": values.ravel(),
        }
    )
    actual = table.sort("time", "person", "state")
    expected = expected.sort("time", "person", "state")
    assert list(table.columns) == ["time", "person", "state", "probability"]
    assert table.schema["state"] == pl.Enum(result.states)
    np.testing.assert_array_equal(actual["time"], expected["time"])
    np.testing.assert_array_equal(actual["person"], expected["person"])
    np.testing.assert_array_equal(actual["state"], expected["state"])
    np.testing.assert_array_equal(actual["probability"], expected["probability"])


def test_the_portfolio_table_sums_weighted_people(result):
    weights = np.asarray([1.0, 2.5, 0.0, 4.0])
    table = smkov.to_frame(result, weights=weights, time=[0.5, 3.0], state="disabled")
    assert list(table.columns) == ["time", "state", "expected"]
    expected = np.einsum("tp,p->t", np.asarray(result.probability)[[1, 6], :, 1], weights)
    np.testing.assert_allclose(table["expected"], expected, rtol=1e-15)
    np.testing.assert_array_equal(table["time"], [0.5, 3.0])


def test_people_past_their_horizon_add_nothing():
    result = solve(horizon=np.asarray([1.0, 3.0, 0.5, 2.0]))
    table = smkov.to_frame(result, portfolio=True, state="healthy")
    values = np.asarray(result.probability)[:, :, 0]
    np.testing.assert_allclose(table["expected"], np.nansum(values, axis=1), rtol=1e-15)
    per_person = smkov.to_frame(result, person=2, state="healthy")
    assert per_person["probability"].is_nan().sum() == 5


# ---- cashflow tables ---------------------------------------------------------------


def test_the_cashflow_table_has_every_stream_and_total(result):
    table = smkov.to_frame(result, "cashflows")
    assert list(table.columns) == ["view", "component", "start", "end", "person", "value"]
    yearly = table.filter(pl.col("view") == "yearly")
    assert set(yearly["component"]) == {"yearly"}
    np.testing.assert_array_equal(
        yearly["value"], np.asarray(result.cashflows["yearly"]).ravel(order="F")
    )
    np.testing.assert_array_equal(yearly["start"], np.tile(np.arange(6) * 0.5, 4))
    np.testing.assert_array_equal(yearly["end"], np.tile(np.arange(1, 7) * 0.5, 4))
    disabled = table.filter(view="by_state", component="disabled")
    np.testing.assert_array_equal(
        disabled["value"], np.asarray(result.cashflows["by_state"]["disabled"]).ravel(order="F")
    )
    present = table.filter(view="present_value")
    np.testing.assert_array_equal(present["value"], result.cashflows["present_value"])
    np.testing.assert_array_equal(present["end"], np.full(4, 3.0))


def test_the_cashflow_selection_and_portfolio(result):
    table = smkov.to_frame(
        result, "cashflows", view="yearly", start=1.0, end=2.0, weights=2.0, person=[3, 1]
    )
    stream = np.asarray(result.cashflows["yearly"])[2:4][:, [3, 1]]
    np.testing.assert_allclose(table["value"], 2.0 * stream.sum(axis=1), rtol=1e-15)
    np.testing.assert_array_equal(table["start"], [1.0, 1.5])
    by_component = smkov.to_frame(result, "cashflows", component="healthy")
    assert set(by_component["view"]) == {"by_state"}


def test_an_aggregated_solve_has_one_column(result):
    total = solve(horizon=3, aggregate=True)
    table = smkov.to_frame(total, "cashflows", view="yearly")
    np.testing.assert_allclose(
        table["value"], np.asarray(result.cashflows["yearly"]).sum(axis=1), rtol=1e-12
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"what": "tables"}, "what must be"),
        ({"view": "yearly"}, "use it with what='cashflows'"),
        ({"what": "cashflows", "view": "monthly"}, "Unknown view 'monthly'"),
        ({"what": "cashflows", "component": "pension"}, "Unknown component 'pension'"),
        ({"what": "cashflows", "time": 1.0}, "selects probabilities"),
        ({"state": "retired"}, "Unknown state 'retired'"),
        ({"time": 0.25}, "not a recording time"),
        ({"time": np.nan}, "finite"),
        ({"person": 4}, "from 0 to 3"),
        ({"person": 1.5}, "integer"),
        ({"weights": [1.0, 2.0]}, "length 1 or 4"),
        ({"weights": np.inf}, "finite"),
        ({"weights": True}, "not True"),
        ({"portfolio": 1}, "True or False"),
        ({"what": "cashflows", "start": 2.0, "end": 1.0}, "less than or equal"),
        ({"what": "cashflows", "start": -1.0}, "non-negative"),
    ],
)
def test_table_mistakes_are_explained(result, options, message):
    options = dict(options)
    what = options.pop("what", None)
    with pytest.raises(ValueError, match=message):
        smkov.to_frame(result, what, **options)


def test_a_result_without_recorded_times_is_refused(result):
    copied = jact.ModelResult(result.states, result.probability, result.cashflows)
    with pytest.raises(ValueError, match="outside jax.jit"):
        smkov.to_frame(copied)
    density = solve(horizon=3, probability=lambda probabilities: probabilities[0].density[..., 0])
    with pytest.raises(ValueError, match="StateProbability"):
        smkov.to_frame(density)


@pytest.mark.parametrize("kind", [prob.Density, prob.PointMass, prob.Tail, prob.Full])
def test_duration_rows_match_each_recorded_mass_at_its_own_duration(kind):
    starts = np.array([0.0, 0.625, 1.0, 0.25])
    horizons = np.array([1.0, 2.5, 1.5, 3.0])
    result = solve(
        horizon=horizons,
        probability=kind(),
        initial_duration=starts,
        probability_duration_limit=1.0,
    )
    actual = smkov.to_frame(result)
    values = result.probability
    expected = {}

    def add(key, mass):
        if np.isfinite(mass) and mass != 0:
            expected[key] = expected.get(key, 0.0) + mass

    if kind in (prob.Density, prob.Full):
        density = values if kind is prob.Density else values["density"]
        for t, person, state, cell in np.ndindex(density.shape):
            add((t / 2, person, result.states[state], cell / 12), density[t, person, state, cell])
    if kind in (prob.PointMass, prob.Full):
        points = values if kind is prob.PointMass else values["point_mass"]
        for state, point in points.items():
            for t, person in np.ndindex(point.shape):
                add((t / 2, person, state, starts[person] + t / 2), point[t, person])
    if kind in (prob.Tail, prob.Full):
        tail = (values if kind is prob.Tail else values["tail"])["mass"]
        for t, person, state in np.ndindex(tail.shape):
            add((t / 2, person, result.states[state], 1.0), tail[t, person, state])
    names = ("time", "person", "state", "duration")
    keys = list(actual.select(*names).iter_rows())
    assert len(keys) == len(set(keys)) and set(keys) == expected.keys()
    np.testing.assert_array_equal(actual["probability"], [expected[key] for key in keys])
    chosen = smkov.to_frame(result, time=[3.0, 0.5], duration=[0.625, 1.125, 1.0], person=[3, 1])
    subset = actual.filter(
        pl.col("time").is_in([3.0, 0.5]),
        pl.col("duration").is_in([0.625, 1.125, 1.0]),
        pl.col("person").is_in([3, 1]),
    )
    assert chosen.sort(*names).equals(subset.sort(*names))


def test_point_mass_tables_snapshot_starts_and_sum_by_duration():
    starts = np.array([0.0, 0.5, 0.5, 1.0])
    result = solve(horizon=1, initial_duration=starts, probability=prob.PointMass())
    starts[:] = 0.0
    total = smkov.to_frame(result, time=0.0, weights=[2, 3, 5, 7]).sort("duration")
    np.testing.assert_array_equal(total["duration"], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(total["expected"], [2, 8, 7])
    assert "person" not in total.columns

    options = dict(
        horizon=1, initial_duration=np.array([0.0, 0.5, 0.5, 1.0]), probability=prob.PointMass()
    )
    aggregated = solve(**options, aggregate=True)
    with pytest.raises(ValueError, match="several initial durations"):
        smkov.to_frame(aggregated)
    assert smkov.to_frame(aggregated, state="dead").is_empty()
    scalar = smkov.to_frame(solve(**{**options, "initial_duration": 0.25}, aggregate=True))
    assert "person" not in scalar.columns
    np.testing.assert_array_equal(scalar["duration"], [0.25, 0.75, 1.25])


def test_marginal_components_keep_separate_columns_and_ignore_past_horizons_in_totals():
    result = solve(horizon=[1.0, 2.0, 0.5, 1.5], probability=prob.MarginalComponents())
    values = result.probability
    table = smkov.to_frame(result, state="healthy", weights=[1.0, 2.0, 3.0, 4.0])
    assert table.columns == ["time", "state", "density", "point_mass"]
    for column, data in (
        ("density", values["density"][:, :, 0]),
        ("point_mass", values["point_mass"]["healthy"]),
    ):
        np.testing.assert_allclose(table[column], np.nansum(data * [1, 2, 3, 4], axis=1))
    table = smkov.to_frame(result, state="dead")
    assert ((table["point_mass"] == 0) | table["point_mass"].is_nan()).all()


@pytest.mark.parametrize("duration", [-1.0, np.inf, np.nan, True, [], [1 << 1000]])
def test_duration_selection_rejects_bad_values(duration):
    result = solve(horizon=1, probability=prob.Full())
    with pytest.raises(ValueError, match="duration must be"):
        smkov.to_frame(result, duration=duration)


def test_tail_without_duration_limit_has_no_rows():
    assert smkov.to_frame(solve(horizon=1, probability=prob.Tail())).is_empty()


def test_recording_metadata_lasts_as_long_as_the_result():
    kept = [solve(horizon=1) for _ in range(129)]
    assert smkov.to_frame(kept[0], state="healthy", time=0)["probability"].to_list() == [1.0] * 4


def test_cashflow_tables_keep_individual_horizons_between_records():
    horizons = np.asarray([1.25, 3.0, 0.5, 2.0])  # 1.25 ends inside a recorded interval
    result = solve(horizon=horizons)
    table = smkov.to_frame(result, "cashflows")
    present = table.filter(view="present_value")
    np.testing.assert_array_equal(present["end"], horizons)
    np.testing.assert_array_equal(present["value"], result.cashflows["present_value"])
    yearly = table.filter(view="yearly")
    stream = np.asarray(result.cashflows["yearly"])
    np.testing.assert_array_equal(yearly["value"], stream.ravel(order="F"))
    first = yearly.filter(person=0)
    assert first["value"][2] > 0 and (first["value"][3:] == 0).all()
    total = smkov.to_frame(result, "cashflows", view="present_value", portfolio=True)
    np.testing.assert_array_equal(total["end"], [3.0])
    np.testing.assert_allclose(
        total["value"], np.sum(result.cashflows["present_value"]), rtol=1e-15
    )
