"""smkov.tabulate() and RateTable against interpolation written independently."""

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate

import smkov

pl = pytest.importorskip("polars")

AGES = np.array([20.0, 35.0, 50.0, 70.0, 100.0])
DURATIONS = np.array([0.0, 1.0, 5.0])
SEXES = ["female", "male"]
SPACE = jact.StateSpace(["alive", "dead"], [("alive", "dead")])


def mortality(frame):
    male = np.where(frame["sex"] == "male", 1.3, 1.0)
    return 1e-4 * np.exp(0.08 * frame["age"]) * male / (1.0 + frame["duration"])


def columns(t, d, *, age, sex):
    return {"age": age[:, None] + t, "duration": d, "sex": sex[:, None]}


@pytest.fixture(scope="module")
def table():
    grid = {"age": AGES, "duration": DURATIONS, "sex": SEXES}
    return smkov.tabulate(mortality, grid, extrapolate="clamp")


def test_the_grid_holds_the_predictions_of_every_combination(table):
    age, duration, sex = np.meshgrid(AGES, DURATIONS, SEXES, indexing="ij")
    frame = pl.DataFrame({"age": age.ravel(), "duration": duration.ravel(), "sex": sex.ravel()})
    np.testing.assert_array_equal(table.values.ravel(), mortality(frame))
    assert list(table.grid) == ["age", "duration", "sex"]


def test_the_rate_interpolates_like_scipy_and_looks_up_factors(table):
    rng = np.random.default_rng(7)
    age = rng.uniform(20, 95, 9)
    sex = rng.choice(SEXES, 9)
    d = np.array([[0.0, 0.3, 2.5, 4.9]])
    rate = np.asarray(table.intensity(columns)(1.5, d, age=age, sex=table.encode("sex", sex)))
    for level, name in enumerate(SEXES):
        oracle = scipy.interpolate.RegularGridInterpolator(
            (AGES, DURATIONS), table.values[:, :, level]
        )
        rows = sex == name
        points = np.stack(np.broadcast_arrays(age[rows, None] + 1.5, d), axis=-1)
        np.testing.assert_allclose(rate[rows], oracle(points), rtol=1e-14, atol=0)


@pytest.mark.parametrize("extrapolate", ["clamp", "linear", "error"])
def test_outside_the_knots(extrapolate):
    values = np.array([1.0, 3.0, 4.0])
    table = smkov.RateTable({"x": [0.0, 1.0, 3.0]}, values, extrapolate=extrapolate)
    rate = table.intensity(lambda t, d, **_: {"x": t + d})
    points = np.array([[-1.0, 0.0, 0.5, 2.0, 3.0, 5.0]])
    got = np.asarray(rate(0.0, points))
    inside = np.interp(points, [0.0, 1.0, 3.0], values)
    expected = {
        "clamp": inside,
        "linear": np.array([[-1.0, 1.0, 2.0, 3.5, 4.0, 5.0]]),
        "error": np.where((points < 0) | (points > 3), np.nan, inside),
    }[extrapolate]
    np.testing.assert_array_equal(got, expected)


def test_a_step_table_keeps_the_value_of_the_knot_at_or_below():
    table = smkov.RateTable({"x": [0.0, 1.0, 3.0]}, np.array([1.0, 3.0, 4.0]), method="step")
    rate = table.intensity(lambda t, d, **_: {"x": t + d})
    got = rate(0.0, np.array([[0.0, 0.99, 1.0, 2.9, 3.0]]))
    np.testing.assert_array_equal(got, [[1.0, 1.0, 3.0, 3.0, 4.0]])


def test_interpolation_options_can_differ_by_axis_and_run_in_native_projections():
    table = smkov.RateTable(
        {"time": [0.0, 1.0, 2.0], "duration": [0.0, 2.0]},
        np.array([[1.0, 3.0], [4.0, 6.0], [7.0, 9.0]]) / 100,
        method={"time": "step"},
        continuity={"time": "left"},
        extrapolate={"time": "zero", "duration": "clamp"},
    )
    points = pl.DataFrame(
        {"time": [-1.0, 0.0, 0.5, 1.0, 1.25, 2.0, 2.5], "duration": [0, 0, 1, 2, 4, 0, 0]}
    )
    np.testing.assert_allclose(table.predict(points), [0, 0.01, 0.05, 0.06, 0.09, 0.07, 0])

    rate = table.intensity(lambda t, d: {"time": t, "duration": d})
    model = SPACE.build(transitions={("alive", "dead"): rate})
    result = smkov.solve(model, "alive", 3, 2, device="cpu", threads=1)
    assert smkov.report(result).device == "cpu"
    # Each step uses the hazard at its midpoint, with elapsed time equal to duration.
    rates = np.array([0.0425, 0.0475, 0.0825, 0.0875, 0, 0])
    np.testing.assert_allclose(
        result.probability[1:, 0, 0], np.exp(-np.cumsum(rates) * 0.5), rtol=1e-14
    )


def test_a_code_that_is_no_level_gives_nan(table):
    rate = table.intensity(columns)
    got = rate(0.0, np.zeros((1, 1)), age=np.full(3, 40.0), sex=np.array([0.0, 2.0, 0.5]))
    assert np.isfinite(got[0, 0]) and np.isnan(got[1:, 0]).all()


def test_the_table_runs_natively_and_gives_the_numbers_of_the_same_jax_function():
    knots = np.array([20.0, 40.0, 60.0, 80.0, 110.0])
    table = smkov.tabulate(lambda frame: 1e-4 * np.exp(0.09 * frame["age"]), {"age": knots})
    with jax.enable_x64(False):  # JAX's default: the table must still enter in float64
        rate = table.intensity(lambda t, d, *, age: {"age": age[:, None] + t + 0 * d})
    by_hand = SPACE.build(
        transitions={
            ("alive", "dead"): lambda t, d, *, age: (
                jnp.interp(age[:, None] + t, knots, table.values) + 0 * d
            )
        }
    )
    options = {"engine": "smkov", "threads": 1}
    age = np.array([30.0, 52.0, 71.0])
    result = smkov.solve(
        SPACE.build(transitions={("alive", "dead"): rate}), "alive", 20, 12, age=age, **options
    )
    assert smkov.report(result).kernel == "compiled"
    reference = smkov.solve(by_hand, "alive", 20, 12, age=age, **options)
    np.testing.assert_allclose(result.probability, reference.probability, rtol=1e-14, atol=0)


def test_a_solve_outside_the_knots_stops_with_the_place():
    table = smkov.tabulate(lambda frame: 0.01 + 0 * frame["age"], {"age": [20.0, 60.0]})
    rate = table.intensity(lambda t, d, *, age: {"age": age[:, None] + t + 0 * d})
    model = SPACE.build(transitions={("alive", "dead"): rate})
    with pytest.raises(ValueError, match="non-finite value at individual 0"):
        smkov.solve(model, "alive", 20, 12, engine="smkov", age=np.array([50.0]))


def test_the_check_finds_the_midpoint_error_of_a_parabola():
    knots = np.array([0.0, 1.0, 3.0, 4.0])
    table = smkov.tabulate(lambda frame: frame["x"] ** 2, {"x": knots})
    width = np.diff(knots)
    assert table.check.points == 3
    assert table.check.max_abs_error == pytest.approx(np.max(width**2 / 4), rel=1e-14)
    assert table.check.worst["x"] == 2.0
    # Errors 0.25, 1 and 0.25 at 0.5, 2 and 3.5; relative 1, 0.25 and 0.02.
    with pytest.raises(ValueError, match="more than tolerance=0.2 at 2 of 3 midpoints"):
        smkov.tabulate(lambda frame: frame["x"] ** 2, {"x": knots}, tolerance=0.2)
    smkov.tabulate(lambda frame: frame["x"] ** 2, {"x": knots}, tolerance=0.3)


def test_model_objects_constants_and_column_order():
    seen = []

    class Fitted:
        feature_names_in_ = np.array(["exposure", "age"])

        def predict(self, frame):
            seen.append(list(frame.columns))
            return frame["age"].to_numpy() * frame["exposure"].to_numpy()

    table = smkov.tabulate(Fitted(), {"age": [1.0, 2.0]}, constants={"exposure": 3.0})
    np.testing.assert_array_equal(table.values, [3.0, 6.0])
    assert seen[0] == ["exposure", "age"]


def test_compare_checks_held_out_points_and_inherits_tabulation_settings():
    def fitted(frame):
        factor = np.where(frame["sex"] == "male", 2.0, 1.0)
        return factor * (frame["age"].to_numpy() ** 2 - frame["offset"].to_numpy())

    grid = {"age": [0.0, 2.0, 4.0], "sex": ["female", "male"]}
    table = smkov.tabulate(fitted, grid, constants={"offset": 4.0}, nonnegative=True, check=False)
    points = pl.DataFrame({"age": [1.0, 3.5], "sex": ["female", "male"]})
    with jax.enable_x64(False):
        predictions = table.predict(points)
    assert predictions.dtype == np.float64
    np.testing.assert_array_equal(predictions, [0.0, 18.0])
    check = table.compare(fitted, points=points)
    assert check.points == 2
    assert check.max_abs_error == 1.5
    assert check.max_rel_error == pytest.approx(1.5 / 16.5)
    assert check.max_combined_error == check.max_rel_error
    assert check.rmse == pytest.approx(1.5 / np.sqrt(2))
    assert check.worst == {"age": 3.5, "sex": "male", "model": 16.5, "table": 18.0}
    assert table.compare(fitted, max_points=3).points == 3
    with pytest.raises(ValueError, match="at 1 of 2 test points"):
        table.compare(fitted, points=points, tolerance=0.08)


def test_compare_can_check_a_value_table_against_a_model_with_extra_columns():
    points = pl.DataFrame({"x": [0.25, 0.75], "exposure": [1.0, 3.0]})
    table = smkov.RateTable({"x": [0.0, 1.0]}, np.array([4.0, 6.0]))
    check = table.compare(lambda frame: 4 + 2 * frame["x"] * frame["exposure"], points=points)
    assert check.worst == {"x": 0.75, "exposure": 3.0, "model": 8.5, "table": 5.5}


def test_comparison_root_mean_square_does_not_overflow_before_the_square_root():
    table = smkov.RateTable({"x": [0.0, 1.0]}, np.array([1e200, 1e200]))
    check = table.compare(lambda frame: np.zeros(len(frame)))
    assert check.rmse == 1e200


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (pl.DataFrame({"x": []}), "non-empty Polars DataFrame"),
        (pl.DataFrame({"a": [0.5]}), "missing grid columns"),
        (pl.DataFrame({"x": [None]}), "'x' must contain finite numbers"),
        (pl.DataFrame({"x": [np.nan]}), "'x' must contain finite numbers"),
        (pl.DataFrame({"x": [np.inf]}), "'x' must contain finite numbers"),
        (pl.DataFrame({"x": ["0.5"]}), "'x' must contain finite numbers"),
        (pl.DataFrame({"x": [1.5]}), "non-finite prediction at row 0"),
    ],
)
def test_table_predict_checks_held_out_data(points, message):
    table = smkov.RateTable({"x": [0.0, 1.0]}, np.array([4.0, 6.0]))
    with pytest.raises(ValueError, match=message):
        table.predict(points)


def test_tabulation_preserves_declared_polars_enum_levels():
    levels = pl.Enum(["male", "female"])

    def predict(frame):
        assert frame.schema["sex"] == levels
        return frame.select(pl.when(pl.col("sex") == "male").then(2.0).otherwise(1.0)).to_series()

    result = smkov.tabulate(predict, {"sex": pl.Series(["female"], dtype=levels)})
    np.testing.assert_array_equal(result.values, [2.0, 1.0])
    np.testing.assert_array_equal(result.encode("sex", ["female", "male"]), [1, 0])


@pytest.mark.parametrize(
    ("model", "options", "message"),
    [
        (lambda f: f["x"][:1], {}, "returned 1 values for 2 rows"),
        (lambda f: np.where(f["x"] > 1.5, np.inf, 1.0), {}, "returned inf at"),
        (lambda f: np.random.default_rng().uniform(size=len(f)), {}, "deterministic model"),
        (lambda f: f["x"], {"check": False, "tolerance": 1.0}, "tolerance needs check=True"),
        (lambda f: f["x"], {"method": "cubic"}, "method must be 'linear' or 'step'"),
        (lambda f: f["x"], {"method": {"y": "step"}}, "unknown numeric axis 'y'"),
        (lambda f: f["x"], {"continuity": {"x": "both"}}, "continuity for 'x' must be"),
        (lambda f: f["x"], {"constants": {"x": 1}}, "both grid columns and constants"),
        (lambda f: f["x"], {"check": 0}, "check must be True, False or a positive number"),
        (42, {}, "must have predict"),
    ],
)
def test_tabulate_rejects(model, options, message):
    with pytest.raises(ValueError, match=message):
        smkov.tabulate(model, {"x": [1.0, 2.0]}, **options)


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ({"x": [1.0]}, "at least two finite, increasing knots"),
        ({"x": [2.0, 1.0]}, "at least two finite, increasing knots"),
        ({"x": [1.0, np.nan]}, "at least two finite, increasing knots"),
        ({"x": ["a", "a"]}, "repeats a level"),
        ({"x": []}, "non-empty list"),
        ({}, "must map each column"),
    ],
)
def test_grids_are_checked(grid, message):
    with pytest.raises(ValueError, match=message):
        smkov.RateTable(grid, np.zeros(tuple(len(v) for v in grid.values())))


def test_values_must_match_the_grid_and_be_finite():
    with pytest.raises(ValueError, match=r"values must have shape \(2,\)"):
        smkov.RateTable({"x": [1.0, 2.0]}, np.zeros(3))
    with pytest.raises(ValueError, match="values must be finite"):
        smkov.RateTable({"x": [1.0, 2.0]}, np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="male"):
        smkov.RateTable({"s": ["female"]}, np.zeros(1)).encode("s", ["male"])


def test_rate_table_missing_group_fallback():
    pl = pytest.importorskip("polars")
    table = smkov.RateTable(
        {"age": [20.0, 60.0], "sex": ["female", "male"]},
        np.array([[0.01, 0.02], [0.05, 0.06]]),
        extrapolate="error",
        missing=0.03,
    )
    codes = table.encode("sex", ["female", "unknown", "male"])
    np.testing.assert_array_equal(codes, np.array([0, -1, 1], dtype=np.int32))

    # Unknown factor returns `missing` even if numeric axis is outside knots;
    # known factor outside knots still fails under extrapolate="error".
    preds = table.predict(
        pl.DataFrame({"age": [40.0, 200.0, 60.0], "sex": ["female", "unknown", "male"]})
    )
    np.testing.assert_allclose(preds, [0.03, 0.03, 0.06], rtol=1e-12)
    with pytest.raises(ValueError, match="non-finite prediction"):
        table.predict(pl.DataFrame({"age": [200.0], "sex": ["female"]}))

    # Runs identically in native smkov.solve() and JACT reference.
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    rate = table.intensity(lambda t, d, *, age, sex: {"age": age[:, None] + t, "sex": sex[:, None]})
    model = space.build(transitions={("alive", "dead"): rate})
    age = np.array([20.0, 40.0, 20.0])
    sex = table.encode("sex", ["female", "unknown", "male"])
    got = smkov.solve(model, "alive", 2, 4, age=age, sex=sex, threads=1)
    ref = jact.solve(model, "alive", 2, 4, age=age, sex=sex)
    np.testing.assert_allclose(got.probability, ref.probability, rtol=1e-12, atol=1e-12)

    # tabulate(..., missing=...) forwards the fallback and rejects non-finite/bool values.
    tab = smkov.tabulate(
        lambda f: np.where(f["sex"] == "male", 0.04, 0.02) + 0.001 * f["age"],
        {"age": [20.0, 40.0], "sex": ["female", "male"]},
        missing=0.0,
    )
    assert tab.missing == 0.0
    np.testing.assert_allclose(
        tab.predict(pl.DataFrame({"age": [30.0, 30.0], "sex": ["female", "other"]})),
        [0.05, 0.0],
        rtol=1e-12,
    )
    for bad in (True, float("nan"), float("inf"), "0"):
        with pytest.raises(ValueError, match="missing must be a finite number or None"):
            smkov.RateTable({"s": ["a"]}, np.zeros(1), missing=bad)  # type: ignore[arg-type]
