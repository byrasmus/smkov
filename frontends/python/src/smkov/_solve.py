"""smkov.solve(): a drop-in for jact.solve() on the native engine."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from functools import lru_cache
from typing import Any

import jact
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jact.cashflows import CashflowDeclaration, CashflowView
from jact.probability import StateProbability

from . import _core, _jact
from ._execution import result_structure, run_program
from ._interpreter import UnsupportedFunctionError
from ._program import EventSource, Grid, Program, SolveArrays, event_sources, lower_solve
from ._program_cache import cached_program, inputs_key, is_concrete_array
from ._terms import check_device


class FallbackWarning(UserWarning):
    """A solve ran in JACT because smkov cannot run one of its functions.

    The message names the function and the reason. The results are those of
    ``jact.solve()``, without the speed of the engine. Make it an error in tests with
    ``warnings.simplefilter("error", smkov.FallbackWarning)``, or pass ``engine="smkov"``
    to raise ``UnsupportedFunctionError`` instead.
    """


def solve(
    model: jact.Model,
    initial: Any,
    horizon: int,
    steps_per_unit: int,
    initial_duration: Any = 0.0,
    probability: Any = StateProbability(),  # noqa: B008
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    *,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: jact.typing.Derived | None = None,
    threads: int | None = None,
    engine: str = "auto",
    kernel: str = "auto",
    device: str = "auto",
    **inputs: Any,
) -> jact.ModelResult[Any]:
    """Solve a JACT model on the native smkov engine.

    The arguments and the result are those of ``jact.solve()``. The engine evaluates in
    float64 and returns its own arrays as NumPy arrays, in Fortran order. Inside ``jax.jit``
    the result has JAX's default float type. Derivatives come from ``jact.solve()``.

    The functions of a solve are translated once, and later calls with the same model object,
    functions and input shapes use the translation, as in ``jax.jit``. Define a function again
    after a change to the numbers that it captures, or pass them as solve inputs.

    Parameters
    ----------
    model
        A model from ``jact.StateSpace.build()``. Its intensities are functions
        ``f(t, d, **inputs)`` whose result broadcasts to (people, durations).
    initial
        Where people start: a state name, an integer array with one state index per
        person, or a ``jact.InitialDistribution`` from ``space.initial_distribution()``.
    horizon
        Length of the projection in units of time.
    steps_per_unit
        Steps of the grid per unit of time, such as 12 for months of a year.
    initial_duration
        Time already spent in the initial state, a number or one per person. Use it with
        a state name or state indices as ``initial``.
    probability
        What to record about the states: a ``jact.probability`` output such as
        ``StateProbability()`` (the default), ``Density()`` or ``PointMass()``, a callback,
        or ``None`` for no probabilities.
    cashflows
        Payments from ``space.cashflows()``.
    cashflow_views
        Named views of the payments, such as ``jact.cashflows.Total(weight=..., terminal=True)``.
    record_every
        Steps between two recorded times.
    intensity_duration_limit, payment_duration_limit
        Durations above which intensities or payments are held constant.
    probability_duration_limit
        Duration above which the density is kept as one continuous tail.
    derived
        Named fields computed once and shared by the functions of the solve.
    threads
        Number of CPU threads. The default is all processors, or fewer if
        ``OMP_NUM_THREADS`` says so.
    engine
        ``"auto"`` runs the model in JACT, with a ``FallbackWarning``, when one of its
        functions cannot be translated to a formula per individual and duration.
        ``"smkov"`` raises ``UnsupportedFunctionError`` instead.
    kernel
        With ``"auto"`` a background thread compiles the solver for the structure of the
        model when its solves have taken half a second, and later solves use it. It can
        change the last digits of the results. ``"compiled"`` compiles it now and raises
        ``KernelError`` if that fails. ``"generic"`` never compiles. ``kernels()`` shows
        what happened.
    device
        ``"auto"`` runs large solves on an OpenCL GPU with float64 when that is expected to
        be faster, ``"cpu"`` never does. ``"gpu"`` gives an error if the solve cannot run there.
    **inputs
        Solve inputs, passed by name to the functions that declare them. Arrays have one
        value per person along their first axis; scalars are shared.

    Returns
    -------
    jact.ModelResult
        ``states`` in the order of the probability axis, ``probability`` with the axes
        (time, person, state) for the default output, and ``cashflows`` with one entry per
        view: (interval, person) for a stream, (person,) for a terminal view.

    Raises
    ------
    ValueError
        For an invalid option, a NaN or infinite input or rate, inputs of different lengths,
        or ``device="gpu"`` when the solve cannot run on a GPU.
    TypeError
        For JACT's ``devices=``, which ``threads=`` and ``device=`` replace.
    UnsupportedFunctionError
        With ``engine="smkov"``, when a function cannot be translated.
    KernelError
        With ``kernel="compiled"``, when no kernel can be compiled.

    Warns
    -----
    FallbackWarning
        With ``engine="auto"``, when the model runs in JACT instead.

    Examples
    --------
    >>> import jact, jax.numpy as jnp
    >>> import smkov
    >>> space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    >>> model = space.build(transitions={("alive", "dead"): lambda t, d, **_: 0.02})
    >>> result = smkov.solve(model, "alive", horizon=10, steps_per_unit=12, record_every=60)
    >>> result.states
    ('alive', 'dead')
    >>> result.probability[:, 0, 0].round(6)  # exp(-0.02 t) at t = 0, 5 and 10
    array([1.      , 0.904837, 0.818731])
    """
    if engine not in ("auto", "smkov"):
        raise ValueError(f"engine must be 'auto' or 'smkov', got {engine!r}.")
    if kernel not in ("auto", "compiled", "generic"):
        raise ValueError(f"kernel must be 'auto', 'compiled' or 'generic', got {kernel!r}.")
    check_device(device)
    if device == "gpu" and kernel == "compiled":
        raise ValueError("kernel='compiled' is for solves on the CPU. Use one of the two.")
    if "devices" in inputs:
        raise TypeError("smkov.solve() takes threads= and device= instead of devices=.")
    threads = _core.default_threads() if threads is None else threads
    _jact.check_positive_integer("threads", threads)
    grid = _make_grid(
        horizon,
        steps_per_unit,
        record_every,
        probability_duration_limit,
        intensity_duration_limit,
        payment_duration_limit,
    )
    _check_cashflows(model, cashflows, cashflow_views)
    fields = _jact.FieldGraph.build(
        model.derived, None if cashflows is None else cashflows.derived, derived, inputs
    )

    traced = _is_traced((inputs, initial, initial_duration))
    captured: tuple[Any, ...] = ()
    # Numbers keep their own precision. Traced values follow the precision of their trace.
    # Numbers are computed at once, also inside an outer trace that the solve does not read.
    # Otherwise JAX would stage them into that trace, and the engine and the cache of
    # `_start_at_number()` would get values of the trace.
    now = nullcontext if traced else jax.ensure_compile_time_eval
    with nullcontext() if traced else jax.enable_x64(True):
        states = tuple(model.state_space.states)
        with now():
            if not traced and type(initial) is str and type(initial_duration) in (int, float):
                sign = math.copysign(1.0, initial_duration)
                distribution, start = _start_at_number(states, initial, initial_duration, sign)
            else:
                distribution, start = _start(states, initial, initial_duration)
            convert = _jact.as_field_value if traced else _concrete_field_value
            values = {name: convert(value, name) for name, value in inputs.items()}
        reason = ""  # why the model runs in JACT
        try:
            distribution.validate_for_model(states)
            initial_states = tuple(distribution.active_initial_states(states))
            individuals = _individuals(start, values)
            static = (probability, cashflows, cashflow_views, grid, threads, kernel, device)

            def lower() -> Program:
                nonlocal captured
                lowered = lower_solve(model, initial_states, values, individuals, fields, *static)
                program, captured = lowered
                return program

            if not traced:
                known = (initial_states, individuals, fields.nodes, *static)
                program = cached_program(model, inputs_key(values), known, lower)
                if not captured:
                    events = event_sources(program, cashflows)
                    with now():
                        return run_program(program, _arrays(start, values, fields, events))
            else:
                program = lower()
        except UnsupportedFunctionError as error:
            if engine == "smkov" or device == "gpu":
                raise
            reason = f"{error}."
            program = None

    def reference(values: dict[str, Any], distribution: jact.InitialDistribution) -> Any:
        return jact.solve(
            model,
            distribution,
            horizon,
            steps_per_unit,
            probability=probability,
            cashflows=cashflows,
            cashflow_views=cashflow_views,
            record_every=record_every,
            intensity_duration_limit=intensity_duration_limit,
            payment_duration_limit=payment_duration_limit,
            probability_duration_limit=probability_duration_limit,
            derived=derived,
            **values,
        )

    if program is not None:
        try:
            in_jact = _in_jact(reference, captured, values, distribution)
        except UnsupportedFunctionError as error:
            if engine == "smkov" or device == "gpu":
                raise
            reason = f"{error}."
        else:
            events = event_sources(program, cashflows)
            return _solve_traced(program, model, distribution, values, fields, events, in_jact)
    warnings.warn(
        f"{reason} The model runs in JACT. Use engine='smkov' to get an error instead.",
        FallbackWarning,
        stacklevel=2,
    )
    return reference(inputs, _jact.initial_distribution(initial, initial_duration))


def _make_grid(horizon: int, steps_per_unit: int, record_every: int, *limits: float | None) -> Grid:
    horizon = _jact.check_positive_integer("horizon", horizon)
    steps_per_unit = _jact.check_positive_integer("steps_per_unit", steps_per_unit)
    record_every = _jact.check_positive_integer("record_every", record_every)
    if horizon * steps_per_unit % record_every != 0:
        raise ValueError("record_every must divide horizon * steps_per_unit.")
    names = ("probability", "intensity", "payment")
    checked = (
        _jact.check_duration_limit(f"{name}_duration_limit", limit)
        for name, limit in zip(names, limits, strict=True)
    )
    return Grid(horizon, steps_per_unit, record_every, *checked)


def _check_cashflows(model: jact.Model, cashflows: Any, cashflow_views: Any) -> None:
    if cashflows is None:
        if cashflow_views is not None:
            raise ValueError("cashflow_views requires cashflows.")
        return
    if not isinstance(cashflows, CashflowDeclaration):
        raise TypeError("cashflows must be a CashflowDeclaration or None.")
    if cashflows.state_space is not model.state_space:
        raise ValueError("cashflows must be declared from model.state_space.")


def _is_traced(tree: Any) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(tree))


def _start(
    states: tuple[str, ...], initial: Any, duration: Any
) -> tuple[jact.InitialDistribution, Any]:
    """The initial distribution, and its masses and durations per initial state."""
    distribution = _jact.initial_distribution(initial, duration)
    return distribution, distribution.canonicalize(states)


@lru_cache(maxsize=64, typed=True)
def _start_at_number(
    states: tuple[str, ...], initial: str, duration: float, sign: float
) -> tuple[jact.InitialDistribution, Any]:
    """`_start()` for one state and one number. JACT checks them in JAX, which takes longer
    than a small solve. `sign` separates -0.0 from 0.0."""
    return _start(states, initial, duration)


def _individuals(start: Any, values: dict[str, Any]) -> int:
    from_initial = start.batch_size
    from_inputs = _input_individuals(values)
    if 0 in (from_initial, from_inputs):
        raise ValueError("The solve inputs have no individuals. Pass at least one.")
    if None not in (from_initial, from_inputs) and from_initial != from_inputs:
        raise ValueError(
            f"The initial distribution has {from_initial} individuals, "
            f"but the solve inputs have {from_inputs}."
        )
    return from_initial or from_inputs or 1


def _concrete_field_value(value: Any, name: str) -> Any:
    """JACT's value of an input that JAX does not trace, with 64-bit numbers enabled.

    JACT returns a JAX array itself, and its conversion costs more than a small solve.
    """
    return value if is_concrete_array(value) else _jact.as_field_value(value, name)


def _input_individuals(values: dict[str, Any]) -> int | None:
    """The individuals of the inputs, as JACT counts them. Its error names a mismatch."""
    sizes = set()
    for value in values.values():
        if not isinstance(value, jax.Array):
            return _jact.input_batch_size(values)
        if value.ndim:
            sizes.add(value.shape[0])
    if len(sizes) > 1:
        return _jact.input_batch_size(values)
    return next(iter(sizes), None)


def _arrays(
    start: Any,
    values: dict[str, Any],
    fields: _jact.FieldGraph,
    sources: tuple[EventSource, ...],
) -> SolveArrays:
    """The arrays that a solve needs at run time, computed by JAX."""
    event_fields = fields.input_only(values) if sources else {}
    events = tuple(
        jnp.asarray(source(**event_fields)) if callable(source) else np.float64(source)
        for source in sources
    )
    return SolveArrays(
        tuple(jax.tree.leaves(values)),
        start.masses,
        start.durations,
        events,
    )


def _solve_traced(
    program: Program,
    model: jact.Model,
    distribution: jact.InitialDistribution,
    values: dict[str, Any],
    fields: _jact.FieldGraph,
    sources: tuple[EventSource, ...],
    in_jact: tuple[Callable[..., Any], tuple[Any, ...]],
) -> jact.ModelResult[Any]:
    """A call of the engine inside a JAX computation.

    Derivatives come from JACT. The values of an outer trace that the model closed over are
    arguments too, so that JAX passes their tangents. See `_in_jact()`.
    """
    solve_in_jact, captured = in_jact
    dtype = jnp.result_type(float)
    structure = result_structure(program, dtype)

    def host(arrays: tuple[Any, ...]) -> Any:
        result = run_program(program, SolveArrays(*arrays), row_major=True)
        return jax.tree.map(lambda array: np.asarray(array, dtype=dtype, order="C"), result)

    @jax.custom_jvp
    def run(
        values: dict[str, Any], distribution: jact.InitialDistribution, numbers: list[Any]
    ) -> Any:
        start = distribution.canonicalize(model.state_space.states)
        arrays = _arrays(start, values, fields, sources)
        inputs = (*arrays.inputs, *map(jnp.ravel, numbers))
        parts = (inputs, arrays.masses, arrays.durations, arrays.events)
        return jax.pure_callback(host, structure, parts, vmap_method="sequential")

    @run.defjvp
    def differentiate(primals: Any, tangents: Any) -> Any:
        def in_dtype(*arguments: Any) -> Any:
            return jax.tree.map(lambda x: x.astype(dtype), solve_in_jact(*arguments))

        return jax.jvp(in_dtype, primals, tangents)

    return run(values, distribution, list(captured))


def _in_jact(
    reference: Callable[..., Any],
    captured: tuple[Any, ...],
    values: dict[str, Any],
    distribution: jact.InitialDistribution,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """JACT's solve as a function of the inputs and of the values that the model closed over.

    Also returns those values in the order of the engine. `jax.closure_convert` finds them in
    a trace of JACT's solve, which therefore runs only when the model closed over a value.
    """
    if not captured:
        return lambda values, distribution, numbers: reference(values, distribution), ()
    converted, hoisted = jax.closure_convert(reference, values, distribution)
    order = [_position(value, hoisted) for value in captured]
    if len(order) != len(hoisted):
        raise UnsupportedFunctionError(
            "closes over a traced value in a function that smkov does not run"
        )

    # The rule of the derivative lives as long as a jitted function, so it keeps no tracer.
    count = len(hoisted)

    def solve_in_jact(values: dict[str, Any], distribution: Any, numbers: list[Any]) -> Any:
        arguments = [None] * count
        for number, position in zip(numbers, order, strict=True):
            arguments[position] = number
        return converted(values, distribution, *arguments)

    return solve_in_jact, captured


def _position(value: Any, hoisted: Sequence[Any]) -> int:
    """Where JACT's solve receives a value that the engine reads."""
    for position, known in enumerate(hoisted):
        if known is value:
            return position
    raise UnsupportedFunctionError("captures a traced value that JACT does not read")
