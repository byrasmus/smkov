"""Prepared projections bind fresh inputs and reuse the native routing."""

import jact
import jax
import numpy as np
import pytest
from jact import cashflows as cf

import smkov


def test_prepared_projection_reuses_the_plan_with_fresh_rates_and_payments(same_result):
    space = jact.StateSpace(["alive", "dead", "disconnected"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d, *, rate: rate[:, None]})
    cashflows = space.cashflows({"benefit": cf.StateRate({"alive": lambda t, d, **_: 10.0})})
    settings = dict(
        horizon=2,
        steps_per_unit=4,
        record_every=4,
        cashflows=cashflows,
        cashflow_views={"total": cf.Total(terminal=True)},
        device="cpu",
        kernel="generic",
        threads=1,
    )
    rates = np.array([0.05, 0.1, 0.2])
    prepared = smkov.prepare(model, "alive", rate=rates, **settings)

    for rate in (rates, rates + 0.03, rates):
        saved = prepared.solve(rate=rate)
        regular = smkov.solve(model, "alive", rate=rate, **settings)
        assert smkov.report(saved).prepared_plan
        assert not smkov.report(regular).prepared_plan
        same_result(saved, regular, atol=0, rtol=0)
        np.testing.assert_allclose(
            saved.probability[:, :, 0], np.exp(-np.arange(3)[:, None] * rate)
        )
        midpoints = (np.arange(8) + 0.5) / 4
        np.testing.assert_allclose(
            saved.cashflows["total"], 2.5 * np.exp(-midpoints[:, None] * rate).sum(axis=0)
        )

    with pytest.raises(ValueError, match="names, shapes and types"):
        prepared.solve(rate=np.array([0.1]))
    with pytest.raises(ValueError, match="names, shapes and types"):
        prepared.solve(other=rates)
    with pytest.raises(ValueError, match="names, shapes and types"):
        prepared.solve(rate=rates.astype(np.float32))
    with pytest.raises(ValueError, match="Starting states"):
        prepared.solve(initial="dead", rate=rates)
    with pytest.raises(ValueError, match="concrete inputs"):
        jax.jit(lambda rate: prepared.solve(rate=rate))(rates)


def test_prepared_projection_replans_when_payment_dates_stop_sharing(same_result):
    space = jact.StateSpace(["alive"], [])
    model = space.build(transitions={})
    cashflows = space.cashflows(
        {
            "one": cf.ScheduledEvent(
                when=lambda first, **_: first, payments={"alive": lambda t, d, **_: 2.0}
            ),
            "two": cf.ScheduledEvent(
                when=lambda second, **_: second, payments={"alive": lambda t, d, **_: 3.0}
            ),
        }
    )
    settings = dict(
        horizon=2,
        steps_per_unit=4,
        record_every=4,
        cashflows=cashflows,
        cashflow_views={"stream": cf.Total()},
        device="cpu",
        kernel="generic",
        threads=1,
    )
    prepared = smkov.prepare(model, "alive", first=0.5, second=0.5, **settings)
    for second, reused in [(0.5, True), (1.5, False), (0.5, True)]:
        actual = prepared.solve(first=0.5, second=second)
        expected = smkov.solve(model, "alive", first=0.5, second=second, **settings)
        assert smkov.report(actual).prepared_plan is reused
        same_result(actual, expected, atol=0, rtol=0)
        np.testing.assert_array_equal(
            actual.cashflows["stream"][:, 0], [5.0, 0.0] if reused else [2.0, 3.0]
        )


def test_prepared_aggregate_accepts_fresh_initial_durations_and_weights(same_result):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(transitions={("alive", "dead"): lambda t, d, **_: 0.02 + 0.05 * d})
    settings = dict(horizon=1, steps_per_unit=4, aggregate=True, kernel="generic", device="cpu")
    initial = np.array([0, 0, 0])
    prepared = smkov.prepare(model, initial, **settings)
    with pytest.raises(ValueError, match="Pass initial="):
        prepared.solve()
    durations = np.array([0.0, 0.5, 1.0])
    weights = np.array([3.0, 2.0, 0.0])
    actual = prepared.solve(initial=initial, initial_duration=durations, portfolio_weights=weights)
    expected = smkov.solve(
        model, initial, **settings, initial_duration=durations, portfolio_weights=weights
    )
    assert smkov.report(actual).prepared_plan
    same_result(actual, expected, atol=0, rtol=0)
