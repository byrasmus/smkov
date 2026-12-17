"""The table of functions in the report of a solve."""

import jact
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf

import smkov
from smkov import _execution

SPACE = jact.StateSpace(
    ["healthy", "ill", "dead"],
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "healthy"), ("ill", "dead")],
)


def solve():
    recovery = smkov.Predictor(lambda x: 0.3 * np.exp(-0.5 * x[:, 1])).intensity(
        lambda t, d, *, age: np.column_stack([age + t, d])
    )
    model = SPACE.build(
        transitions={
            ("healthy", "ill"): lambda t, d, *, age, **_: (
                0.001 * jnp.exp(0.06 * (age[:, None] + t))
            ),
            ("healthy", "dead"): lambda t, d, **_: 0.004,
            ("ill", "healthy"): recovery,
            ("ill", "dead"): lambda t, d, **_: jnp.full_like(d, 0.02),
        }
    )
    cashflows = SPACE.cashflows(
        {
            "benefit": cf.StateRate({"ill": lambda t, d, **_: jnp.exp(-0.1 * d)}),
            "death": cf.TransitionLump({("healthy", "dead"): lambda t, d, **_: 2.0}),
        }
    )
    views = {"present_value": cf.Total(weight=lambda t, **_: 1.03**-t)}
    return smkov.solve(
        model,
        "healthy",
        3,
        6,
        cashflows=cashflows,
        cashflow_views=views,
        age=np.array([30.0, 50.0]),
    )


def test_the_report_says_how_each_function_was_evaluated():
    rows = {row.name: row for row in smkov.report(solve()).functions}
    assert list(rows) == [
        "healthy -> dead",
        "healthy -> ill",
        "ill -> dead",
        "ill -> healthy",
        "benefit in ill",
        "death in healthy -> dead",
        "weight of view present_value",
    ]
    compiled = {"machine code", "bytecode"}
    assert rows["healthy -> ill"].evaluation in compiled
    assert rows["healthy -> ill"].axes == ("individual", "time")
    assert (rows["healthy -> dead"].evaluation, rows["healthy -> dead"].axes) == ("constant", ())
    assert rows["ill -> dead"].evaluation == "constant"
    assert rows["ill -> healthy"].evaluation == "predict"
    assert rows["ill -> healthy"].axes == ("individual", "time", "duration")
    assert rows["benefit in ill"].axes == ("duration",)
    assert rows["weight of view present_value"].axes == ("time",)


def test_a_solve_makes_the_table_only_when_it_is_read(monkeypatch):
    made = []
    real = _execution.function_reports
    monkeypatch.setattr(_execution, "function_reports", lambda p: made.append(p) or real(p))
    report = smkov.report(solve())
    assert made == []
    assert report.functions == report.functions
    assert len(made) == 1


def test_progress_callback_and_report_batches(capsys):
    model = SPACE.build(
        transitions={
            ("healthy", "ill"): lambda t, d, *, age, **_: (
                0.002 * jnp.exp(0.05 * (age[:, None] + t))
            ),
            ("healthy", "dead"): lambda t, d, **_: 0.004,
            ("ill", "healthy"): lambda t, d, **_: 0.05,
            ("ill", "dead"): lambda t, d, **_: 0.02,
        }
    )
    events: list[smkov.ProgressEvent] = []
    res = smkov.solve(
        model,
        np.array([0, 0, 2, 2]),
        horizon=np.array([2.0, 4.0, 2.0, 4.0]),
        steps_per_unit=4,
        record_every=4,
        age=np.array([30.0, 40.0, 50.0, 60.0]),
        threads=1,
        progress=events.append,
    )
    rep = smkov.report(res)
    assert rep is not None
    assert len(events) >= 2
    assert rep.batches == tuple(events)
    assert events[0].batch == 1
    assert events[-1].batch == events[-1].total_batches == len(events)
    assert events[-1].individuals_done == events[-1].individuals_total == 4
    assert events[-1].eta_seconds == 0.0
    assert events[-1].kernel == "compiled"
    assert "batch " in str(events[0])

    # progress=True writes human-readable progress lines to stderr.
    smkov.solve(model, "healthy", 2, 4, age=np.array([35.0, 45.0]), threads=1, progress=True)
    assert "batch 1/1:" in capsys.readouterr().err

    # PreparedProjection.solve() supports progress= as well.
    prep = smkov.prepare(model, "healthy", 2, 4, age=np.array([35.0, 45.0]), threads=1)
    prep_events: list[smkov.ProgressEvent] = []
    prep_res = prep.solve(age=np.array([36.0, 46.0]), progress=prep_events.append)
    assert len(prep_events) == 1
    assert smkov.report(prep_res).batches == tuple(prep_events)

    # Callback exceptions propagate cleanly, and invalid progress values raise TypeError.
    def abort(_event: smkov.ProgressEvent) -> None:
        raise RuntimeError("stop-progress")

    with pytest.raises(RuntimeError, match="stop-progress"):
        smkov.solve(model, "healthy", 2, 4, age=np.array([35.0]), threads=1, progress=abort)
    with pytest.raises(TypeError, match="progress must be a boolean or a callable"):
        smkov.solve(model, "healthy", 2, 4, age=np.array([35.0]), threads=1, progress="yes")  # type: ignore[arg-type]
