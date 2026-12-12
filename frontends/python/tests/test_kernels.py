"""Solver kernels compiled in the background."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jact
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jact import cashflows as cf
from jact import probability as prob
from test_portfolio_oracle import check_integrated_hazard

import smkov
from smkov import _core, _kernels

try:
    _kernels._compiler()
except smkov.KernelError as error:
    if os.environ.get("CI"):
        raise
    pytestmark = pytest.mark.skip(reason=str(error))

SPACE = jact.StateSpace(
    ["active", "ill", "gone"], [("active", "ill"), ("ill", "active"), ("ill", "gone")]
)
MODEL = SPACE.build(
    transitions={
        ("active", "ill"): lambda t, d, *, age, **_: 0.1 * jnp.exp(0.01 * (age[:, None] + t)),
        ("ill", "active"): lambda t, d, **_: 0.9 * jnp.exp(-d),
        ("ill", "gone"): lambda t, d, *, age, **_: 0.001 * age[:, None] * (1 + jnp.exp(-2 * d)),
    }
)
CASHFLOWS = SPACE.cashflows(
    {
        "benefit": cf.StateRate({"ill": lambda t, d, **_: 1.0 + d}),
        "claim": cf.TransitionLump({("ill", "gone"): lambda t, d, **_: 10.0 + t}),
    }
)
AGE = jnp.linspace(30.0, 60.0, 9)


def solve(kernel, horizon=4, age=AGE, solver=smkov.solve, **options):
    options.setdefault("probability", prob.Full())
    return solver(
        MODEL,
        initial="active",
        horizon=horizon,
        steps_per_unit=12,
        record_every=6,
        cashflows=CASHFLOWS,
        cashflow_views={"all": cf.Raw(), "total": cf.Total(terminal=True)},
        kernel=kernel,
        age=age,
        **options,
    )


@pytest.fixture
def isolated_kernels(monkeypatch):
    """Start each test with an empty in-memory registry."""
    _kernels.kernels(wait=True)
    _core.forget_kernels()
    monkeypatch.setattr(_kernels, "_kernels", {})
    yield
    _kernels.kernels(wait=True)
    _core.forget_kernels()


@pytest.fixture
def fresh(isolated_kernels, monkeypatch, tmp_path):
    """Use a cold disk cache for tests that exercise compilation itself."""
    monkeypatch.setenv("SMKOV_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def model_kernel_cache(tmp_path_factory):
    """Keep the shared test model's kernel file available throughout this run."""
    return tmp_path_factory.mktemp("model_kernel_cache")


@pytest.fixture
def cached_model_kernel(isolated_kernels, monkeypatch, model_kernel_cache):
    monkeypatch.setenv("SMKOV_CACHE_DIR", str(model_kernel_cache))
    return model_kernel_cache


@pytest.fixture
def without_kernel(monkeypatch):
    """The structures of the solves that had no kernel."""
    missed = []
    note = _kernels.note_solve

    def record(structure, seconds):
        missed.append(structure)
        note(structure, seconds)

    monkeypatch.setattr(_kernels, "note_solve", record)
    return missed


def solve_and_wait(monkeypatch, fn, *args, **kwargs):
    """Solve with kernel='auto', wait for the background kernel, and solve again on it."""
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    fn(*args, kernel="auto", **kwargs)
    smkov.kernels(wait=True, timeout=300)
    result = fn(*args, kernel="auto", **kwargs)
    rep = smkov.report(result)
    assert rep is not None and rep.kernel == "compiled"
    return result


def test_compiled_portfolio_agrees_with_integrated_hazard(fresh, monkeypatch):
    run = partial(solve_and_wait, monkeypatch, smkov.solve, device="cpu")
    check_integrated_hazard(19, 4, run, "compiled")


def test_compiled_kernel_gives_the_numbers_of_the_generic_solver(
    cached_model_kernel, monkeypatch, same_result
):
    for people in (1, 3, 9):
        age = AGE[:people]
        compiled = solve_and_wait(monkeypatch, solve, age=age)
        same_result(solve("auto", age=age), compiled)
        gen = solve("generic", age=age)
        assert smkov.report(gen).kernel == "generic"
        same_result(compiled, gen)
    total = jax.jit(lambda age: solve("auto", age=age).cashflows["total"])(AGE)
    np.testing.assert_allclose(total, compiled.cashflows["total"], rtol=1e-15)
    assert {kernel.state for kernel in smkov.kernels()} == {"ready"}
    prepared = solve("auto", solver=smkov.prepare).solve(age=AGE)
    report = smkov.report(prepared)
    assert report.prepared_plan and report.kernel == "compiled"
    same_result(prepared, compiled, atol=0, rtol=0)


# These payments vary the row functions while sharing the same solver structure.
@pytest.mark.parametrize("field_payment", ["nested", "fewer_axes", "large_constants"])
def test_a_field_of_rates_and_payments_runs_in_the_compiled_kernel(
    isolated_kernels, monkeypatch, shared_field, field_payment, same_result
):
    compiled = solve_and_wait(monkeypatch, shared_field, smkov.solve, field_payment)
    rep = smkov.report(compiled)
    assert rep is not None and rep.kernel == "compiled"
    same_result(compiled, shared_field(smkov.solve, field_payment, kernel="generic"))


def test_people_are_solved_with_those_who_reach_the_same_states(fresh, monkeypatch, same_result):
    space = jact.StateSpace(
        ["active", "ill", "gone"], [("active", "ill"), ("active", "gone"), ("ill", "gone")]
    )
    model = space.build(
        transitions={
            ("active", "ill"): lambda t, d, *, age: 0.002 * age[:, None] * jnp.exp(-d),
            ("active", "gone"): lambda t, d, *, age: 0.01 + 0.001 * t,
            ("ill", "gone"): lambda t, d, *, age: 0.001 * age[:, None] * (1 + jnp.exp(-2 * d)),
        }
    )
    options = dict(
        horizon=3,
        steps_per_unit=12,
        record_every=6,
        probability=prob.Full(),
        cashflows=space.cashflows(
            {
                "benefit": cf.StateRate({"ill": lambda t, d, **_: 1.0 + d}),
                "claim": cf.TransitionLump({("ill", "gone"): lambda t, d, **_: 10.0 + t}),
            }
        ),
        cashflow_views={"raw": cf.Raw(), "total": cf.Total(terminal=True)},
    )
    start = jnp.asarray([0, 1, 2, 1, 0, 0, 1])
    duration = jnp.linspace(0.0, 1.5, 7)
    age = jnp.linspace(30.0, 60.0, 7)
    everybody = jact.InitialDistribution.per_individual(start, duration, space.states)
    result = solve_and_wait(monkeypatch, smkov.solve, model, everybody, age=age, **options)
    same_result(result, jact.solve(model, everybody, age=age, **options))
    # One structure per group, so nobody pays for states that they cannot reach.
    assert len(smkov.kernels()) >= 2
    for person in range(7):
        alone = jact.InitialDistribution.per_individual(
            start[person : person + 1], duration[person : person + 1], space.states
        )
        single = smkov.solve(
            model, alone, kernel="generic", age=age[person : person + 1], **options
        )
        np.testing.assert_allclose(
            result.cashflows["total"][person], single.cashflows["total"][0], rtol=1e-13
        )


def test_generic_solves_ask_for_no_kernel(fresh, without_kernel):
    solve("generic")
    assert without_kernel == []
    assert smkov.kernels() == ()


def test_a_structure_is_compiled_when_its_solves_have_taken_enough_time(
    fresh, without_kernel, monkeypatch, same_result
):
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 1e9)
    before = solve("auto")
    solve("auto")
    assert len(without_kernel) == 2
    (waiting,) = smkov.kernels(wait=True)
    assert waiting.state == "waiting"
    assert waiting.seconds > 0

    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    solve("auto")
    (ready,) = smkov.kernels(wait=True, timeout=300)
    assert (ready.state, ready.reason) == ("ready", None)
    same_result(solve("auto"), before)
    assert len(without_kernel) == 3


def test_kernels_are_found_on_disk(cached_model_kernel, without_kernel, monkeypatch):
    solve_and_wait(monkeypatch, solve)
    _core.forget_kernels()
    monkeypatch.setattr(_kernels, "_kernels", {})
    monkeypatch.setattr(_kernels, "_compile", None)  # so it cannot compile again
    before_misses = len(without_kernel)
    solve("auto")
    # The first solve has made the background thread look for it.
    deadline = time.monotonic() + 60
    while smkov.kernels()[0].state != "ready" and time.monotonic() < deadline:
        time.sleep(0.01)
    res = solve("auto")
    assert smkov.report(res).kernel == "compiled"
    assert len(without_kernel) == before_misses + 1


@pytest.mark.parametrize("compiler_missing", [False, True], ids=["exits", "missing"])
def test_a_failing_compiler_is_reported_and_changes_no_numbers(
    fresh, monkeypatch, tmp_path, without_kernel, same_result, compiler_missing
):
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    monkeypatch.setattr(_kernels, "_flags", None)
    if compiler_missing:
        monkeypatch.setenv("SMKOV_CXX", str(tmp_path / "missing-compiler"))
    else:
        monkeypatch.setenv("SMKOV_CXX", f'"{sys.executable}" -c "raise SystemExit(1)"')
    solve("auto")
    (structure,) = without_kernel
    statuses = {status.structure: status for status in smkov.kernels(wait=True, timeout=60)}
    failed = statuses[structure]
    assert failed.state == "failed"
    assert failed.reason
    if compiler_missing:
        assert "SMKOV_CXX was not found" in failed.reason
    same_result(solve("auto"), solve("generic"))


def test_an_interrupted_compilation_can_be_repeated(fresh, monkeypatch):
    compile_source = _kernels._compile

    def interrupt(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(_kernels, "_compile", interrupt)
    solve("auto")
    structure = smkov.kernels()[0].structure
    with pytest.raises(KeyboardInterrupt):
        _kernels.compile_kernel(structure)
    assert [kernel.state for kernel in smkov.kernels(wait=True, timeout=1)] == ["waiting"]
    monkeypatch.setattr(_kernels, "_compile", compile_source)
    solve_and_wait(monkeypatch, solve)
    assert [kernel.state for kernel in smkov.kernels()] == ["ready"]


def test_the_number_of_remembered_structures_is_limited(fresh, monkeypatch):
    monkeypatch.setattr(_kernels, "MAX_KERNELS", 3)
    with _kernels._lock:
        _kernels._remember(smkov.KernelStatus("first", "compiling", 0.0))
        for name in "abcde":
            _kernels._remember(smkov.KernelStatus(name, "waiting", 0.0))
        assert list(_kernels._kernels) == ["first", "d", "e"]
        _kernels._kernels.clear()


def test_solves_and_compilations_at_the_same_time(fresh, monkeypatch, same_result):
    """Other threads keep their numbers while a kernel takes over."""
    monkeypatch.setattr(_kernels, "COMPILE_AFTER", 0.0)
    expected = solve("generic")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: solve("auto"), range(40)))
    for result in results:
        same_result(result, expected)


def test_kernel_argument_is_checked():
    with pytest.raises(ValueError, match="kernel must be"):
        solve("fast")


def test_compile_flags_probe_runs_once_under_concurrent_threads(monkeypatch):
    import threading
    import time

    calls = 0
    real_run = _kernels._run

    def slow_probe(arguments):
        nonlocal calls
        calls += 1
        time.sleep(0.01)
        return True, ()

    monkeypatch.setattr(_kernels, "_compiler", lambda: ["g++"])
    monkeypatch.setattr(_kernels, "_run", slow_probe)
    monkeypatch.setattr(
        _kernels._core, "kernel_flags", lambda accepts: "-O2" if accepts(("-O2",)) else ""
    )
    for _ in range(5):
        calls = 0
        monkeypatch.setattr(_kernels, "_flags", None)
        barrier = threading.Barrier(2)
        out: list[str] = []

        def worker(b=barrier, results=out):
            b.wait()
            results.append(_kernels._compile_flags())

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert calls == 1
        assert len(out) == 2 and out[0] == out[1]
    monkeypatch.setattr(_kernels, "_run", real_run)


def test_corrupt_cached_kernel_recovers_with_single_rebuild(
    cached_model_kernel, monkeypatch, tmp_path, same_result
):
    expected = solve_and_wait(monkeypatch, solve)
    cached = [
        p
        for p in cached_model_kernel.iterdir()
        if p.name.startswith("sm_") and p.suffix in {".so", ".dll", ".dylib"}
    ]
    assert len(cached) == 1
    # Place a truncated artifact with the same filename in a fresh cache directory
    # so the test works cleanly even on platforms that keep loaded DLLs locked.
    corrupt_dir = tmp_path / "corrupt_cache"
    corrupt_dir.mkdir()
    corrupt_artifact = corrupt_dir / cached[0].name
    corrupt_artifact.write_bytes(b"corrupt")
    _kernels._core.forget_kernels()
    with _kernels._lock:
        _kernels._kernels.clear()
    monkeypatch.setenv("SMKOV_CACHE_DIR", str(corrupt_dir))
    rebuilt = solve_and_wait(monkeypatch, solve)
    same_result(rebuilt, expected)
    assert corrupt_artifact.stat().st_size > 100
    assert [kernel.state for kernel in smkov.kernels()] == ["ready"]
