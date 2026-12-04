import os
import platform
import tempfile

import jax
import numpy as np
import pytest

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
