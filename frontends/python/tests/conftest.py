import os
import platform
import tempfile

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf

# JACT solves in float64, so that both engines can agree to rounding.
jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="session", autouse=True)
def kernel_cache():
    """Compiled kernels go to a directory of this test run, not to the user's cache."""
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setitem(os.environ, "SMKOV_CACHE_DIR", directory)
        yield directory


@pytest.fixture(scope="session")
def has_machine_code():
    """Whether model functions run as machine code: on x86-64 in a build with AVX2 dispatch."""
    is_x86 = platform.machine().lower() in ("amd64", "x86_64")
    return is_x86 and "-DSMKOV_NO_DISPATCH" not in os.environ.get("CXXFLAGS", "")


@pytest.fixture
def same_result():
    """Asserts that two results have the same structure and the same elements."""

    def check(actual, expected, atol=1e-12, rtol=1e-12):
        assert actual.states == expected.states
        actual_leaves = jax.tree_util.tree_flatten_with_path(actual)
        expected_leaves = jax.tree_util.tree_flatten_with_path(expected)
        assert [path for path, _ in actual_leaves[0]] == [path for path, _ in expected_leaves[0]]
        for (path, a), (_, b) in zip(actual_leaves[0], expected_leaves[0], strict=True):
            name = jax.tree_util.keystr(path)
            assert np.shape(a) == np.shape(b), name
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=name)

    return check


# Payments of a field of time, duration and person that every function with it can share, each
# with the scale of its input `size`: the last two leave the range of float64 if their constants
# are multiplied out.
FIELD_PAYMENTS = {
    "affine": (lambda t, d, field, size: 1.0 + 5.0 * field, 1.0),
    "difference": (lambda t, d, field, size: 3.0 * (2.0 - 4.0 * field), 1.0),
    "negated": (lambda t, d, field, size: -(0.5 + field) * 2.0, 1.0),
    "divided": (lambda t, d, field, size: (1.0 + field) / 4.0, 1.0),
    "fewer_axes": (lambda t, d, field, size: (1.0 + jnp.exp(-d)) * (0.01 * t + field), 1.0),
    "divided_by_fewer_axes": (lambda t, d, field, size: (0.01 * t + field) / (1.0 + d), 1.0),
    "nested": (lambda t, d, field, size: 2.0 * (1.0 + 5.0 * (0.1 + 3.0 * field)), 1.0),
    "exponential": (lambda t, d, field, size: jnp.exp(2.0 * field) - 1.0, 1.0),
    "square": (lambda t, d, field, size: (1.0 + field) ** 2, 1.0),
    "where": (lambda t, d, field, size: jnp.where(field > 0.1, field, 0.5 * field), 1.0),
    "large_constants": (lambda t, d, field, size: 1e200 * (1.0 + 1e200 * (size * field)), 1e-200),
    "small_constants": (lambda t, d, field, size: 1e-200 * (1.0 + 1e-200 * (size * field)), 1e200),
}


def pytest_generate_tests(metafunc):
    """Every payment of `FIELD_PAYMENTS`, unless the test names its own."""
    named = any(
        "field_payment" in marker.args[0]
        for marker in metafunc.definition.iter_markers("parametrize")
    )
    if "field_payment" in metafunc.fixturenames and not named:
        metafunc.parametrize("field_payment", list(FIELD_PAYMENTS))


@pytest.fixture(scope="session")
def shared_field():
    """A solve whose derived field of time, duration and person is the rate of both transitions
    and, inside a payment of `FIELD_PAYMENTS`, paid in both states and on both transitions."""
    space = jact.StateSpace(("a", "b"), (("a", "b"), ("b", "a")))

    def field(t, d, x):
        return 0.1 + 0.05 * jnp.sin(3 * (d + x + 0.1 * t) ** 2)

    def rate(t, d, *, field, **_):
        return field

    model = space.build(transitions={("a", "b"): rate, ("b", "a"): rate}, derived={"field": field})
    views = {"total": cf.Total(terminal=True), "raw": cf.Raw()}
    x = jnp.linspace(0.0, 1.0, 5)[:, None]

    def solve(solver, payment="affine", **options):
        shape, size = FIELD_PAYMENTS[payment]

        def paid(t, d, *, field, size, **_):
            return shape(t, d, field, size)

        cashflows = space.cashflows(
            {
                "rate": cf.StateRate({"a": paid, "b": paid}),
                "jump": cf.TransitionLump({("a", "b"): paid, ("b", "a"): paid}),
            }
        )
        return solver(
            model,
            "a",
            3,
            12,
            x=x,
            size=size * (1.0 + x),
            cashflows=cashflows,
            cashflow_views=views,
            **options,
        )

    return solve
