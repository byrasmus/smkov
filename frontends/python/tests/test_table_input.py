"""Runtime lookup tables bind new values to the same native function."""

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import smkov
from smkov import _program_cache

SPACE = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
OPTIONS = {
    "horizon": 1,
    "steps_per_unit": 4,
    "kernel": "generic",
    "threads": 1,
    "gpu_fallback": False,
}


def build(rate):
    return SPACE.build(transitions={("alive", "dead"): rate})


def take_rate(t, d, *, index, curve):
    return jnp.take(curve.values, index[:, None], mode="clip")


def alive(model, *, curve, device="cpu", **inputs):
    result = smkov.solve(
        model, "alive", device=device, curve=smkov.Table(curve), **OPTIONS, **inputs
    )
    if device != "cpu":
        assert smkov.report(result).device.startswith("gpu")
    return result.probability[-1, :, 0]


def test_shared_table_reuses_its_native_program_and_reads_current_values(has_machine_code):
    model = build(take_rate)
    index = np.array([-4, 2, 20])
    values = np.array([0.1, 0.26, 0.35, 0.5])
    _program_cache._programs.clear()
    check = smkov.check(
        model, "alive", device="cpu", curve=smkov.Table(values), index=index, **OPTIONS
    )
    assert check.individuals == len(index)
    (program,) = _program_cache._programs.values()
    fn = program.transitions[0][2]
    assert any(node.leaf is not None and node.leaf[0] == "whole_table" for node in fn.nodes)
    if has_machine_code:
        assert fn.is_machine_code
    for scale in (1.0, 0.5, 2.0):
        np.testing.assert_allclose(
            alive(model, index=index, curve=scale * values),
            np.exp(-scale * values[[0, 2, 3]]),
            rtol=1e-14,
        )
    assert list(_program_cache._programs.values()) == [program]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_runtime_interval_search_matches_jax_at_duplicates_and_nan(side, device):
    if device == "gpu" and not any(
        gpu.index is not None and gpu.supports_float64 for gpu in smkov.devices()
    ):
        pytest.skip("OpenCL float64 GPU unavailable")

    def rate(t, d, *, x, curve):
        query = jnp.log(x[:, None])
        return 0.1 * jnp.searchsorted(curve.values, query, side=side)

    values = np.array([-2.0, 0.0, 0.0, 2.0])
    x = np.array([0.0, 0.1, 1.0, 2.0, 12.0, -1.0])
    reference = np.exp(-0.1 * jnp.searchsorted(values, jnp.log(x), side=side))
    np.testing.assert_allclose(alive(build(rate), device=device, curve=values, x=x), reference)


def test_runtime_matrix_indices_and_linear_interpolation():
    def matrix_rate(t, d, *, row, curve):
        return curve.values[row[:, None], jnp.clip(d.astype(jnp.int32), 0, 1)]

    matrix = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(
        alive(build(matrix_rate), curve=matrix, row=np.array([0, 1]), initial_duration=1.0),
        np.exp(-matrix[:, 1]),
    )

    def linear_rate(t, d, *, x, curve):
        return jnp.interp(x[:, None], jnp.arange(curve.values.size), curve.values)

    x = np.array([-0.5, 0.5, 2.8])
    values = np.array([0.1, 0.4, 0.5])
    np.testing.assert_allclose(
        alive(build(linear_rate), x=x, curve=values), np.exp(-np.interp(x, np.arange(3), values))
    )


def test_jit_and_derivatives_accept_table_values_as_arguments():
    model = build(take_rate)
    indices = jnp.array([0, 2])
    values = jnp.array([0.1, 0.02, 0.3])
    project = jax.jit(lambda table: alive(model, curve=table, index=indices))
    expected = np.exp(-values[indices])
    np.testing.assert_allclose(project(values), expected)
    np.testing.assert_allclose(project(2 * values), expected**2)
    np.testing.assert_allclose(jax.jacrev(project)(values), -expected[:, None] * np.eye(3)[indices])


def test_default_reference_fallback_understands_the_table_without_a_batch_axis():
    def rate(t, d, *, index, curve):
        return jnp.mean(index) * take_rate(t, d, index=index, curve=curve)

    with pytest.warns(smkov.FallbackWarning, match="The model runs in JACT"):
        got = alive(
            build(rate), curve=np.array([0.1, 0.2, 0.3]), index=np.array([1, 2]), engine="auto"
        )
    np.testing.assert_allclose(got, np.exp(-1.5 * np.array([0.2, 0.3])))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_runtime_tables_reject_nonfinite_values(bad):
    with pytest.raises(ValueError, match="curve.*must be finite"):
        alive(build(take_rate), curve=np.array([bad, 0.5]), index=np.array([0]))


@pytest.mark.parametrize("bad", [1.0, [[[1.0]]], [True], [1 + 2j], ["1"]])
def test_table_requires_a_vector_or_matrix_of_real_numbers(bad):
    with pytest.raises(ValueError, match="one- or two-dimensional real numeric"):
        smkov.Table(bad)
