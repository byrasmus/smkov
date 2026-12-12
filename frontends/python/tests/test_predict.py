"""Predictions of a model that JAX cannot trace, evaluated natively in blocks of points."""

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf

import smkov

AGE = np.array([30.0, 45.0, 60.0, 75.0])
SPACE = jact.StateSpace(
    ["healthy", "ill", "dead"],
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "healthy"), ("ill", "dead")],
)


class Recovery:
    """A fitted model with a NumPy predict(), like a scikit-learn estimator."""

    def __init__(self):
        self.calls = 0
        self.points = 0

    def predict(self, x):
        self.calls += 1
        self.points += len(x)
        return 0.3 * np.exp(-0.5 * x[:, 1]) + 0.002 * np.exp(0.05 * (x[:, 0] - 40))


def recovery_in_jax(t, d, *, age, **_):
    return 0.3 * jnp.exp(-0.5 * d) + 0.002 * jnp.exp(0.05 * (age[:, None] + t - 40))


def features(t, d, *, age):
    return np.column_stack([age + t, d])


def onset(t, d, *, age, **_):
    return 0.001 * jnp.exp(0.06 * (age[:, None] + t - 40))


def model(recovery):
    return SPACE.build(
        transitions={
            ("healthy", "ill"): onset,
            ("healthy", "dead"): lambda t, d, **_: 0.004 + 0.0 * t,
            ("ill", "healthy"): recovery,
            ("ill", "dead"): lambda t, d, *, age, **_: 0.01 + 0.0002 * age[:, None] + 0.0 * d,
        }
    )


def cashflows(benefit):
    return SPACE.cashflows({"benefit": cf.StateRate({"ill": benefit})})


VIEWS = {"total": cf.Total(), "present_value": cf.Total(weight=lambda t, **_: 1.03**-t)}

CASES = {
    "plain": {},
    "initial_duration": {"initial": "ill", "initial_duration": np.array([0.0, 0.5, 1.0, 2.0])},
    "duration_limits": {
        "probability_duration_limit": 1.0,
        "intensity_duration_limit": 0.75,
        "payment_duration_limit": 0.5,
    },
    "horizon_per_person": {"horizon": np.array([1.0, 2.5, 4.0, 3.0])},
    "aggregate": {
        "age": np.array([30.0, 45.0, 30.0, 45.0]),
        "aggregate": True,
        "portfolio_weights": [1.0, 2.0, 3.0, 4.0],
    },
}


@pytest.mark.parametrize("case", list(CASES))
def test_predictions_equal_the_same_rate_in_jax(case, same_result):
    fitted = Recovery()
    rate = smkov.Predictor(fitted).intensity(features)
    options = {
        "initial": "healthy",
        "horizon": 4,
        "steps_per_unit": 6,
        "record_every": 3,
        "age": AGE,
        "cashflow_views": VIEWS,
        **CASES[case],
    }
    got = smkov.solve(model(rate), cashflows=cashflows(rate), **options)
    want = smkov.solve(model(recovery_in_jax), cashflows=cashflows(recovery_in_jax), **options)
    same_result(got, want)
    # The model saw each table of the solve in a few large blocks, not one point per call.
    assert 0 < fitted.calls <= 8
    assert fitted.points >= 50 * fitted.calls


@pytest.mark.parametrize("case", ["plain", "duration_limits", "horizon_per_person", "aggregate"])
def test_a_model_need_not_be_defined_at_durations_no_one_reaches(case, same_result):
    # Mass that entered at the start has the longest duration, so a duration longer than the
    # time elapsed (plus one step) is never used, as with sm_predict() in R.
    asked = []

    def predict(x):
        asked.append(np.max(x[:, 1] - x[:, 2]))
        return np.where(x[:, 1] > x[:, 2] + 1 / 6, np.nan, Recovery().predict(x))

    rate = smkov.Predictor(predict).intensity(lambda t, d, *, age: np.column_stack([age + t, d, t]))
    options = {
        "initial": "healthy",
        "horizon": 4,
        "steps_per_unit": 6,
        "record_every": 3,
        "age": AGE,
        "cashflow_views": VIEWS,
        **CASES[case],
    }
    got = smkov.solve(model(rate), cashflows=cashflows(rate), **options)
    want = smkov.solve(model(recovery_in_jax), cashflows=cashflows(recovery_in_jax), **options)
    same_result(got, want)
    assert asked and max(asked) <= 1 / 6


def test_jact_calls_the_same_predictions(same_result):
    rate = smkov.Predictor(Recovery()).intensity(features)
    options = {"record_every": 3, "age": AGE}
    native = smkov.solve(model(rate), "healthy", 3, 6, **options)
    same_result(native, jact.solve(model(rate), "healthy", 3, 6, **options))


def test_a_function_and_all_inputs_work_as_well(same_result):
    def predict(columns):
        return 0.3 * np.exp(-0.5 * columns["d"]) + 0.002 * np.exp(0.05 * (columns["x"] - 40))

    def named(t, d, **inputs):
        return {"x": inputs["age"] + t, "d": d}

    rate = smkov.Predictor(predict).intensity(named)
    options = {"record_every": 3, "age": AGE, "unused": 1.0}
    same_result(
        smkov.solve(model(rate), "healthy", 3, 6, **options),
        smkov.solve(model(recovery_in_jax), "healthy", 3, 6, **options),
    )


def test_predictions_inside_jit(same_result):
    rate = smkov.Predictor(Recovery()).intensity(features)
    solve = jax.jit(lambda age: smkov.solve(model(rate), "healthy", 3, 6, record_every=3, age=age))
    same_result(
        solve(AGE), smkov.solve(model(recovery_in_jax), "healthy", 3, 6, record_every=3, age=AGE)
    )


def _solve(predict, read=features, **inputs):
    rate = smkov.Predictor(predict).intensity(read)
    survival = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    return smkov.solve(
        survival.build(transitions={("alive", "dead"): rate}),
        "alive",
        2,
        4,
        **({"age": AGE} | inputs),
    )


def test_a_wrong_number_of_predictions_is_an_error():
    with pytest.raises(ValueError, match="predictions for .* points"):
        _solve(lambda x: np.zeros(len(x) + 1))


def test_a_non_finite_prediction_names_the_individual():
    def predict(x):
        values = np.full(len(x), 0.1)
        values[x[:, 0] >= 75] = np.nan
        return values

    with pytest.raises(ValueError, match="individual 3"):
        _solve(predict)


def test_an_error_of_the_model_reaches_the_caller():
    class ModelError(Exception):
        pass

    def predict(x):
        raise ModelError("model failed")

    with pytest.raises(ModelError, match="model failed"):
        _solve(predict)
    # The engine is still usable after the failure.
    assert np.isfinite(_solve(lambda x: np.full(len(x), 0.1)).probability).all()


def test_inputs_that_a_predictor_cannot_read():
    with pytest.raises(smkov.UnsupportedFunctionError, match="'age' as a number or one value"):
        _solve(lambda x: x[:, 0], age=np.ones((4, 2)))
    with pytest.raises(smkov.UnsupportedFunctionError, match="solve input 'bmi'"):
        _solve(lambda x: x[:, 0], read=lambda t, d, *, age, bmi: np.column_stack([age, bmi]))
    with pytest.raises(smkov.UnsupportedFunctionError, match="'age' as a number"):
        _solve(lambda x: x[:, 0], age=smkov.Table(AGE))


def test_a_predictor_needs_a_model():
    with pytest.raises(TypeError, match="predict"):
        smkov.Predictor(object())
    with pytest.raises(TypeError, match="features"):
        smkov.Predictor(lambda x: x).intensity(None)


@pytest.mark.parametrize("case", ["initial_duration", "duration_limits"])
def test_jact_calls_the_same_predictions_in_every_case(case, same_result):
    rate = smkov.Predictor(Recovery()).intensity(features)
    options = {"initial": "healthy", "record_every": 3, "age": AGE, **CASES[case]}
    initial = options.pop("initial")
    native = smkov.solve(model(rate), initial, 3, 6, **options)
    same_result(native, jact.solve(model(rate), initial, 3, 6, **options))


def test_compiled_kernel_and_threads_give_the_same_predictions(monkeypatch, same_result):
    from smkov import _kernels

    rate = smkov.Predictor(Recovery()).intensity(features)
    options = {"record_every": 3, "age": AGE, "cashflows": cashflows(rate), "cashflow_views": VIEWS}
    generic = smkov.solve(model(rate), "healthy", 4, 6, kernel="generic", threads=1, **options)
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    smkov.solve(model(rate), "healthy", 4, 6, **options)
    smkov.kernels(wait=True, timeout=300)
    compiled = smkov.solve(model(rate), "healthy", 4, 6, threads=4, **options)
    assert smkov.report(compiled).kernel == "compiled"
    same_result(compiled, generic)


class Keeper:
    """A model that keeps its input and changes it in place."""

    def __init__(self):
        self.kept = []

    def predict(self, x):
        self.kept.append(x)
        values = 0.3 * np.exp(-0.5 * x[:, 1]) + 0.002 * np.exp(0.05 * (x[:, 0] - 40))
        x[:] = -1.0
        return values


def test_a_model_may_keep_and_change_its_input(same_result):
    def read(t, d, *, age):
        x = np.column_stack([age + t, d])
        t[:] = -5.0
        d[:] = -5.0
        return x

    fitted = Keeper()
    rate = smkov.Predictor(fitted).intensity(read)
    options = {"record_every": 3, "age": AGE}
    same_result(
        smkov.solve(model(rate), "healthy", 3, 6, **options),
        smkov.solve(model(recovery_in_jax), "healthy", 3, 6, **options),
    )
    assert all((kept == -1.0).all() for kept in fitted.kept)


@pytest.mark.parametrize("aggregate", [False, True])
def test_people_in_several_batches_get_their_own_predictions(aggregate, same_result):
    # A table of 960 steps and duration cells needs 7.4 MB per person, so the 64 MB limit
    # puts the 12 people in two batches.
    def predict(x):
        return 0.3 * np.exp(-0.5 * x[:, 1]) + 0.002 * np.exp(0.05 * (x[:, 0] - 40))

    rate = smkov.Predictor(predict).intensity(lambda t, d, *, age: np.column_stack([age + t, d, t]))
    options = {
        "record_every": 240,
        "age": np.linspace(30.0, 85.0, 12),
        "aggregate": aggregate,
        "portfolio_weights": np.arange(1.0, 13.0) if aggregate else None,
    }
    same_result(
        smkov.solve(model(rate), "healthy", 80, 12, **options),
        smkov.solve(model(recovery_in_jax), "healthy", 80, 12, **options),
    )
