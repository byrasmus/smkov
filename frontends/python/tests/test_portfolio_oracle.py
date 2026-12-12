"""Closed forms for a mixed-horizon portfolio through the public solver."""

from functools import partial

import jact
import numpy as np
import pytest
from jact import cashflows as cf

import smkov


@pytest.mark.parametrize(
    "people, record_every",
    [(1, 1), (3, 4), (5, 2), (19, 4)],
    ids=["single-step", "partial-interval", "mixed-hazards", "reordered-duplicates"],
)
def test_portfolio_against_integrated_hazard(people, record_every):
    solve = partial(smkov.solve, kernel="generic", device="cpu")
    check_integrated_hazard(people, record_every, solve, "generic")


def test_opencl_portfolio_against_integrated_hazard():
    gpu = next((d for d in smkov.devices() if d.index is not None and d.supports_float64), None)
    if gpu is None:
        pytest.skip("no usable float64 OpenCL GPU")
    solve = partial(
        smkov.solve, kernel="generic", device="gpu:1d", gpu_fallback=False, gpu_device=gpu.index
    )
    check_integrated_hazard(19, 4, solve, "gpu", reported_device="gpu-1d")


def check_integrated_hazard(people, record_every, solve, expected_kernel, reported_device="cpu"):
    # Repeat policies and use lengths on both sides of the SIMD lane width.
    order = np.random.default_rng(7281).permutation(np.arange(people) % 5)
    horizon = np.array([1, 9, 4, 8, 2])[order] / 4
    rate = np.array([0.0, 1e-14, 0.125, 32.0, 1.0])[order]
    start = np.array([0.0, 0.5, 1.25, 2.0, 0.125])[order]
    amount = np.array([7.0, 11.0, -5.0, 3.0, 13.0])[order]
    due = np.array([-0.125, 0.0, 1.0, 1.75, 0.375])[order]
    weights = (np.arange(1, people + 1) % 7) / 2
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    model = space.build(
        transitions={("alive", "dead"): lambda t, d, *, rate, **_: rate[:, None] * (1 + d / 4)}
    )
    cashflows = space.cashflows(
        {
            "claim": cf.TransitionLump(
                {("alive", "dead"): lambda t, d, *, amount, **_: amount[:, None]}
            ),
            "review": cf.ScheduledEvent(
                when=lambda *, due, **_: due, payments={"alive": lambda t, d, **_: 1.0}
            ),
        }
    )

    # The midpoint rule integrates this linear hazard exactly. The closed form also
    # resolves very small claims without subtracting nearly equal survival values.
    def hazard(time):
        return rate * time * (1 + start / 4 + time / 8)

    intervals = int(np.ceil(horizon.max() * 4 / record_every))
    times = (np.arange(intervals + 1) * record_every / 4)[:, None]
    visible = times <= horizon
    probability = np.stack((np.exp(-hazard(times)), -np.expm1(-hazard(times))), axis=-1)
    left = np.minimum(times[:-1], horizon)
    right = np.minimum(times[1:], horizon)
    step_hazard = rate * (right - left) * (1 + start / 4 + (right + left) / 8)
    claim = amount * np.exp(-hazard(left)) * -np.expm1(-step_hazard)
    event_time = np.floor(4 * due) / 4
    event_pays = (event_time >= times[:-1]) & (event_time < right)
    review = np.where(event_pays, np.exp(-hazard(event_time)), 0.0)
    payments = {"claim": claim, "review": review}

    for aggregate in (False, True):
        result = solve(
            model,
            "alive",
            horizon,
            4,
            record_every=record_every,
            initial_duration=start,
            cashflows=cashflows,
            cashflow_views={"stream": cf.Raw(), "terminal": cf.Raw(terminal=True)},
            rate=rate,
            amount=amount,
            due=due,
            threads=2 if aggregate else 1,
            engine="smkov",
            aggregate=aggregate,
            portfolio_weights=weights if aggregate else None,
        )
        report = smkov.report(result)
        assert report is not None
        assert (report.device, report.kernel) == (reported_device, expected_kernel)
        assert report.precision == "float64" and not report.fallback_reason
        assert tuple(result.states) == ("alive", "dead")
        if aggregate:
            weighted = np.where(visible[..., None], probability * weights[None, :, None], 0)
            expected = weighted.sum(axis=1, keepdims=True)
        else:
            expected = np.where(visible[..., None], probability, np.nan)
        label = f"seed 7281, aggregate={aggregate}"
        assert result.probability.shape == expected.shape, label
        np.testing.assert_allclose(
            result.probability, expected, rtol=2e-13, atol=1e-27, err_msg=label
        )
        assert result.cashflows.keys() == {"stream", "terminal"}, label
        assert (
            result.cashflows["stream"].keys()
            == result.cashflows["terminal"].keys()
            == payments.keys()
        )
        for name, stream in payments.items():
            if aggregate:
                stream = (stream @ weights)[:, None]
            assert result.cashflows["stream"][name].shape == stream.shape, (label, name)
            assert result.cashflows["terminal"][name].shape == stream.shape[1:], (label, name)
            np.testing.assert_allclose(
                result.cashflows["stream"][name],
                stream,
                rtol=2e-13,
                atol=1e-27,
                err_msg=f"{label}, {name}",
            )
            np.testing.assert_allclose(
                result.cashflows["terminal"][name],
                stream.sum(axis=0),
                rtol=2e-13,
                atol=1e-27,
                err_msg=f"{label}, {name}",
            )
