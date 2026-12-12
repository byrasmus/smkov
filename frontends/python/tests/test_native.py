"""Intensities and payments written in C++ (smkov.cpp) or taken from a library (smkov.native)."""

import ctypes
import shutil
import sys

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf

import smkov
from smkov import _kernels

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None
    and shutil.which("clang++") is None
    and not _kernels.os.environ.get("SMKOV_CXX"),
    reason="needs a C++ compiler",
)

AGE = np.array([30.0, 45.0, 60.0, 75.0])
SALARY = np.array([1.0, 2.0, 3.0, 4.0])
SPACE = jact.StateSpace(
    ["healthy", "ill", "dead"],
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "healthy"), ("ill", "dead")],
)
MORTALITY = "0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))"


def mortality_in_jax(t, d, *, age, **_):
    return 0.0002 * jnp.exp(0.08 * (age[:, None] + t - 20)) * (1 + 0.5 * jnp.exp(-d))


def annuity_in_jax(t, d, *, salary, waiting, **_):
    return jnp.where(d >= waiting, 0.6 * salary[:, None], 0.0) + 0.0 * t


def model(mortality):
    return SPACE.build(
        transitions={
            ("healthy", "ill"): lambda t, d, *, age, **_: (
                0.001 * jnp.exp(0.06 * (age[:, None] + t))
            ),
            ("healthy", "dead"): lambda t, d, **_: 0.004 + 0.0 * t,
            ("ill", "healthy"): lambda t, d, **_: 0.3 * jnp.exp(-0.5 * d),
            ("ill", "dead"): mortality,
        }
    )


def cashflows(annuity):
    return SPACE.cashflows({"annuity": cf.StateRate({"ill": annuity})})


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


@pytest.fixture(scope="module")
def compiled():
    mortality = smkov.cpp(MORTALITY, data=["age"])
    annuity = smkov.cpp(
        "select(d >= waiting, 0.6 * salary, real(0))", data=["salary"], params=["waiting"]
    )
    return mortality, annuity


@pytest.mark.parametrize("case", list(CASES))
def test_cpp_gives_the_numbers_of_the_same_rate_in_jax(case, compiled, same_result):
    mortality, annuity = compiled
    options = {
        "initial": "healthy",
        "horizon": 4,
        "steps_per_unit": 6,
        "record_every": 3,
        "age": AGE,
        "salary": SALARY,
        "waiting": 0.5,
        **CASES[case],
    }
    got = smkov.solve(model(mortality), cashflows=cashflows(annuity), **options)
    want = smkov.solve(model(mortality_in_jax), cashflows=cashflows(annuity_in_jax), **options)
    same_result(got, want)
    rows = {row.name: row for row in smkov.report(got).functions}
    assert rows["ill -> dead"].evaluation == "c++ in parts"
    assert rows["ill -> dead"].axes == ("individual", "time", "duration")
    assert rows["annuity in ill"].axes == ("individual", "duration")


def test_jact_calls_the_same_compiled_code(compiled):
    mortality, annuity = compiled
    options = {"age": AGE, "salary": SALARY, "waiting": 0.5, "cashflows": cashflows(annuity)}
    with jax.enable_x64(True):
        native = smkov.solve(model(mortality), "healthy", 3, 6, **options)
        called = jact.solve(model(mortality), "healthy", 3, 6, **options)
    for got, want in zip(jax.tree.leaves(called), jax.tree.leaves(native), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=1e-15)


def test_split_parts_give_the_numbers_of_the_code_as_written(same_result):
    whole = smkov.cpp(MORTALITY, data=["age"], split=False)
    split = smkov.cpp(MORTALITY, data=["age"])
    assert whole.parts is None
    assert split.parts == (("(0.0002) * (exp(0.08 * (age + t - 20)))", "((1 + 0.5 * exp(-d)))"),)
    for aggregate in (False, True):
        options = {
            "record_every": 3,
            "age": AGE,
            "aggregate": aggregate,
            "portfolio_weights": SALARY if aggregate else None,
        }
        got = smkov.solve(model(split), "healthy", 4, 6, **options)
        same_result(got, smkov.solve(model(whole), "healthy", 4, 6, **options))
        rows = {row.name: row.evaluation for row in smkov.report(got).functions}
        assert rows["ill -> dead"] == "c++ in parts"


def test_a_sum_is_split_into_terms_with_their_own_data(same_result):
    code = "0.001 * exp(0.05 * (age + t)) + 0.002 * level + 0.01 * exp(-d)"
    split = smkov.cpp(code, data=["age", "level"])
    assert split.parts is not None and len(split.parts) >= 2
    options = {"record_every": 3, "age": AGE, "level": SALARY, "threads": 2}
    same_result(
        smkov.solve(model(split), "healthy", 4, 6, **options),
        smkov.solve(
            model(smkov.cpp(code, data=["age", "level"], split=False)), "healthy", 4, 6, **options
        ),
    )


def test_a_macro_that_changes_a_part_stops_the_solve():
    # Inside a part, LEVEL reads 1 + 0.5 = 1.5 * ...; in the whole it is 1 + 0.5 * ...
    macro = "#define LEVEL 1 + 0.5"
    rate = smkov.cpp(
        "LEVEL * exp(-d) * 0.01 * exp(0.05 * (age + t))", data=["age"], includes=[macro]
    )
    assert rate.parts is not None
    with pytest.raises(ValueError, match="other values than the code as written"):
        smkov.solve(model(rate), "healthy", 3, 6, age=AGE, engine="smkov")
    whole = smkov.cpp(
        "LEVEL * exp(-d) * 0.01 * exp(0.05 * (age + t))",
        data=["age"],
        includes=[macro],
        split=False,
    )
    smkov.solve(model(whole), "healthy", 3, 6, age=AGE)


def test_a_vector_parameter_is_read_with_its_length(same_result):
    weights = smkov.Table([0.5, 0.25, 0.125])
    rate = smkov.cpp(
        "real s = 0; for (int i = 0; i < weights_len_; ++i) s += weights_[i] * exp(-i * d);"
        " return 0.01 * s;",
        params=["weights"],
    )

    def in_jax(t, d, *, weights, **_):
        return 0.01 * sum(weights.values[i] * jnp.exp(-i * d) for i in range(3)) + 0.0 * t

    options = {"age": AGE, "weights": weights}
    same_result(
        smkov.solve(model(rate), "healthy", 3, 6, **options),
        smkov.solve(model(in_jax), "healthy", 3, 6, **options),
    )


def test_code_that_is_not_simd_is_compiled_as_scalar_code_with_a_warning(same_result):
    code = "double x = d; if (x > 1) return 0.01; return 0.02 + 0 * t;"
    with pytest.warns(UserWarning, match="scalar code"):
        rate = smkov.cpp(code)
    assert rate.simd is False

    def in_jax(t, d, **_):
        return jnp.where(d > 1, 0.01, 0.02) + 0.0 * t

    same_result(
        smkov.solve(model(rate), "healthy", 3, 6, age=AGE),
        smkov.solve(model(in_jax), "healthy", 3, 6, age=AGE),
    )
    with pytest.raises(ValueError, match="does not compile"):
        smkov.cpp(code, simd=True)


def test_mistakes_in_the_code_and_the_names_are_reported():
    # GCC and Clang word this differently, and GCC quotes names by locale.
    with pytest.raises(ValueError, match=r"does not compile:\n.*error: .*undefined_name"):
        smkov.cpp("0.1 + undefined_name")
    with pytest.raises(ValueError, match="not a valid C\\+\\+ identifier"):
        smkov.cpp("0.1", data=["my age"])
    with pytest.raises(ValueError, match="reserved"):
        smkov.cpp("0.1", data=["exp"])
    with pytest.raises(ValueError, match="unique"):
        smkov.cpp("0.1", data=["age"], params=["age"])
    with pytest.raises(TypeError, match="sequences of names"):
        smkov.cpp("0.1", data="age")
    with pytest.raises(TypeError, match="split must be"):
        smkov.cpp("0.1", split=None)
    with pytest.raises(ValueError, match="non-empty"):
        smkov.cpp("  ")


def test_a_solve_rejects_inputs_that_the_code_cannot_read(compiled):
    mortality, annuity = compiled
    flows = cashflows(annuity)

    def solve(**inputs):
        return smkov.solve(
            model(mortality), "healthy", 3, 6, cashflows=flows, engine="smkov", **inputs
        )

    with pytest.raises(smkov.UnsupportedFunctionError, match="'salary', which is missing"):
        solve(age=AGE, waiting=0.5)
    with pytest.raises(smkov.UnsupportedFunctionError, match="one value per individual"):
        solve(age=AGE, salary=np.ones((4, 2)), waiting=0.5)
    with pytest.raises(smkov.UnsupportedFunctionError, match="a number or a smkov.Table"):
        solve(age=AGE, salary=SALARY, waiting=AGE)
    with pytest.raises(ValueError, match="must be finite"):
        solve(age=np.array([30.0, np.nan, 50.0, 60.0]), salary=SALARY, waiting=0.5)


def test_a_value_that_is_not_finite_stops_the_solve():
    rate = smkov.cpp("log(age - 40) + 0 * t + 0 * d", data=["age"])
    with pytest.raises(ValueError, match="not finite|non-finite"):
        smkov.solve(model(rate), "healthy", 3, 6, age=np.array([45.0, 50.0, 38.0, 55.0]))


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    source = tmp_path_factory.mktemp("hazards") / "hazards.cpp"
    source.write_text(
        """
#include <smkov/cpu/plugin.h>
SM_POINT_FUNCTION(mortality, 1, 2) {
  SM_USING_MATH;
  return in.par<0>() * exp(in.par<1>() * (in.x<0>() + t - 20)) * (1.0 + 0.5 * exp(-d));
}
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
smkov::point_fns mortality_functions() { return smkov::point_functions<mortality>(); }
""",
        encoding="utf-8",
    )
    output = source.with_suffix(".dll" if sys.platform == "win32" else ".so")
    ok, log = _kernels._compile(str(source), str(output), _kernels._compile_flags())
    assert ok, "\n".join(log)
    return ctypes.CDLL(str(output))


class PointFns(ctypes.Structure):
    _fields_ = [("row", ctypes.c_void_p), ("points", ctypes.c_void_p)]


def test_native_uses_a_function_of_another_library(library, same_result):
    library.mortality_functions.restype = PointFns
    found = library.mortality_functions()
    rate = smkov.native(found.row, points=found.points, data=["age"], params=["level", "slope"])
    options = {"age": AGE, "level": 0.0002, "slope": 0.08}
    got = smkov.solve(model(rate), "healthy", 3, 6, **options)
    same_result(got, smkov.solve(model(mortality_in_jax), "healthy", 3, 6, **options))
    assert {row.name: row.evaluation for row in smkov.report(got).functions}["ill -> dead"] == "c++"


def test_native_needs_a_function_pointer():
    with pytest.raises(TypeError, match="function pointer"):
        smkov.native(None)
    with pytest.raises(TypeError, match="function pointer"):
        smkov.native("mortality")
    with pytest.raises(ValueError, match="uses"):
        smkov.native(1, uses=("t", "x"))


def test_include_directory_holds_the_plugin_header():
    assert (smkov.include_directory() / "smkov" / "cpu" / "plugin.h").is_file()


def test_simd_and_scalar_code_give_the_same_numbers(same_result):
    options = {"record_every": 3, "age": AGE}
    simd = smkov.cpp(MORTALITY, data=["age"], simd=True)
    scalar = smkov.cpp(MORTALITY, data=["age"], simd=False)
    assert (simd.simd, scalar.simd) == (True, False)
    same_result(
        smkov.solve(model(simd), "healthy", 4, 6, **options),
        smkov.solve(model(scalar), "healthy", 4, 6, **options),
    )


def test_compiled_kernel_and_threads_give_the_same_numbers(compiled, monkeypatch, same_result):
    mortality, annuity = compiled
    options = {
        "record_every": 3,
        "age": AGE,
        "salary": SALARY,
        "waiting": 0.5,
        "cashflows": cashflows(annuity),
    }
    generic = smkov.solve(model(mortality), "healthy", 4, 6, kernel="generic", threads=1, **options)
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    smkov.solve(model(mortality), "healthy", 4, 6, **options)
    smkov.kernels(wait=True, timeout=300)
    fast = smkov.solve(model(mortality), "healthy", 4, 6, threads=4, **options)
    assert smkov.report(fast).kernel == "compiled"
    same_result(fast, generic)


@pytest.mark.parametrize("aggregate", [False, True])
def test_people_in_several_batches_get_their_own_data(compiled, aggregate, same_result):
    # More people than the 2,000 of a batch, so later batches read data at an offset.
    mortality, _ = compiled
    people = 4501
    options = {
        "record_every": 12,
        "age": np.linspace(20.0, 90.0, people),
        "aggregate": aggregate,
        "portfolio_weights": np.linspace(1.0, 2.0, people) if aggregate else None,
        "threads": 3,
    }
    same_result(
        smkov.solve(model(mortality), "healthy", 3, 12, **options),
        smkov.solve(model(mortality_in_jax), "healthy", 3, 12, **options),
        atol=1e-13,
    )


def test_a_call_outside_the_engine_reads_a_table_parameter():
    # jact.solve() and engine="auto" call the function itself, through jax.pure_callback().
    rate = smkov.cpp("0.01 * (weights_[0] + weights_[2] * exp(-d)) + 0 * t", params=["weights"])
    t, d = jnp.asarray(0.5), jnp.asarray([0.0, 0.25, 1.0])
    with jax.enable_x64(True):
        got = rate(t, d, weights=smkov.Table([0.5, 0.25, 0.125]))
    want = 0.01 * (0.5 + 0.125 * np.exp(-np.asarray(d)))
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-15, atol=0)


def test_without_a_compiler_cpp_raises_kernel_error(monkeypatch):
    monkeypatch.setenv("SMKOV_CXX", "no-such-compiler-smkov")
    with pytest.raises(smkov.KernelError):
        smkov.cpp("0.123456 + 0 * t")
