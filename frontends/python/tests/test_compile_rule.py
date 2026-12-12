"""The rule for when a model structure gets a compiled kernel comes from the engine."""

from smkov import _core, _kernels


def test_the_threshold_is_the_engines():
    # R reads the same constant (smkov::runtime::kCompileAfterSeconds) through the engine.
    assert _kernels.COMPILE_AFTER == _core.COMPILE_AFTER == 0.5
    assert _kernels.MAX_KERNELS == _core.MAX_KERNELS == 1024
