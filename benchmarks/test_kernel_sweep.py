"""Deterministic tests for the benchmark's pass/fail rules."""

import json
import sys
from types import SimpleNamespace

import jact
import kernel_sweep as sweep
import numpy as np
import pytest


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_shared_nonfinite_output_fails_parity(value):
    values = np.array([1.0, value])
    with pytest.raises(ValueError, match="non-finite"):
        sweep.largest_difference(values, values)


def test_parity_checks_states_shapes_and_individual_numbers():
    def result(states, values):
        return jact.ModelResult(states, np.array(values))

    expected = result(("a", "b"), [[0.75, 0.25]])
    assert sweep.largest_difference(expected, expected) == 0
    with pytest.raises(ValueError, match="result structure"):
        sweep.largest_difference(result(("b", "a"), [[0.75, 0.25]]), expected)
    with pytest.raises(ValueError, match="shape or dtype"):
        sweep.largest_difference(result(("a", "b"), [0.75, 0.25]), expected)
    with pytest.raises(ValueError, match="signed zero"):
        sweep.largest_difference(np.array([-0.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="empty output"):
        sweep.largest_difference(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="compiled .* generic"):
        sweep.largest_difference(result(("a", "b"), [[0.25, 0.75]]), expected)


def test_each_timed_call_checks_the_executed_kernel(monkeypatch):
    order = []

    def run(kernel):
        order.append(kernel)
        return kernel

    def report(kernel):
        expected = "compiled" if kernel == "auto" and len(order) < 6 else "generic"
        return SimpleNamespace(
            kernel=expected, device="cpu", precision="float64", fallback_reason=""
        )

    monkeypatch.setattr(sweep.smkov, "report", report)
    monkeypatch.setattr(sweep.smkov, "kernels", tuple)
    with pytest.raises(RuntimeError, match="expected compiled on CPU"):
        sweep.paired(run, budget=0, least=3)
    assert order == ["generic", "auto", "auto", "generic", "generic", "auto"]


@pytest.mark.parametrize(
    "report, message",
    [
        (None, "no native execution report"),
        ({"device": "gpu:1d"}, "expected compiled on CPU"),
        ({"precision": "float32"}, "expected compiled on CPU"),
        ({"fallback_reason": "unexpected fallback"}, "unexpected fallback"),
    ],
)
def test_benchmark_rejects_an_unverified_execution(monkeypatch, report, message):
    defaults = {
        "kernel": "compiled",
        "device": "cpu",
        "precision": "float64",
        "fallback_reason": "",
    }
    actual = None if report is None else SimpleNamespace(**(defaults | report))
    monkeypatch.setattr(sweep.smkov, "report", lambda result: actual)
    monkeypatch.setattr(sweep.smkov, "kernels", tuple)
    with pytest.raises(RuntimeError, match=message):
        sweep.check_path(object(), "compiled")


@pytest.mark.parametrize(
    "measurements, strict, status",
    [
        ({"error": "wrong numbers"}, False, 1),
        ({"fallback": ["compiler unavailable"]}, False, 1),
        ({"compiled_ms": 4, "compiled_min_ms": 3.9}, False, 0),
        ({"compiled_ms": 4, "compiled_min_ms": 3.9}, True, 1),
        ({"compiled_ms": 4, "compiled_min_ms": 1.99}, True, 0),
    ],
)
def test_replay_exit_status(monkeypatch, tmp_path, measurements, strict, status):
    spec = sweep.targeted_specs()[0] | {"people": 19}
    receipt = tmp_path / "timing.jsonl"
    receipt.write_text(
        json.dumps({"spec": spec, "error": "old run"}) + "\n", encoding="utf-8"
    )

    def measure(actual, budget):
        assert actual == spec
        row = {"spec": actual} | measurements
        if "compiled_ms" in row:
            row.update(
                generic_ms=2,
                generic_min_ms=1.99,
                ratio=2,
                max_error_fraction=0,
                first_generic_ms=3,
                ready_s=1,
            )
        return row

    monkeypatch.setattr(sweep, "measure", measure)
    flags = ["--strict"] if strict else []
    monkeypatch.setattr(
        sys, "argv", ["kernel_sweep.py", "--replay", str(receipt), "--only=-1", *flags]
    )
    assert sweep.main() == status


def test_empty_sweep_exits_with_an_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["kernel_sweep.py", "--models", "0"])
    with pytest.raises(SystemExit) as exc:
        sweep.main()
    assert exc.value.code == 2
    assert "no models selected" in capsys.readouterr().err


def test_outline_workload_keeps_more_than_32_reachable_states():
    outline = next(
        spec for spec in sweep.targeted_specs() if spec["name"] == "outline_late"
    )
    direct = {
        int(pair.split(">")[1]) for pair in outline["rates"] if pair.startswith("0>")
    }
    assert len(direct | {0}) > 32
