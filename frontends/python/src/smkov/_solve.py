"""smkov.solve(): a drop-in for jact.solve() on the native engine."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from functools import lru_cache
from numbers import Integral
from typing import Any, NamedTuple

import jact
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jact.cashflows import CashflowDeclaration, CashflowView
from jact.probability import StateProbability

from . import _core, _jact
from ._devices import SolveDevice
from ._execution import ProgressEvent, normalize_progress, result_structure, run_program
from ._interpreter import UnsupportedFunctionError
from ._program import (
    PROBABILITY_TYPES,
    EventSource,
    Grid,
    Program,
    SolveArrays,
    event_sources,
    lower_solve,
)
from ._program_cache import cached_program, inputs_key, is_concrete_array
from ._table_input import Table


class FallbackWarning(UserWarning):
    """A solve ran in JACT because smkov cannot run one of its functions.

    The message names the function and the reason. The results are those of
    ``jact.solve()``. This warning is possible when you pass ``engine="auto"``.
    The default ``engine="smkov"`` raises ``UnsupportedFunctionError`` for the same model.
    """


def solve(
    model: jact.Model,
    initial: Any,
    horizon: int | Sequence[float] | np.ndarray | jax.Array,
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
    engine: str = "smkov",
    device: str = "auto",
    gpu_device: int | None = None,
    gpu_precision: str = "float64",
    gpu_max_chunk: int = 0,
    gpu_fallback: bool = True,
    aggregate: bool = False,
    portfolio_weights: float | Sequence[float] | np.ndarray | jax.Array | None = None,
    progress: Callable[[ProgressEvent], Any] | bool = False,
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
        A positive integer projection length in time units, or a one-dimensional array
        with one length per person. Every length must span a whole number of steps. For individual
        horizons, probabilities after each person's horizon are NaN, streaming cashflows
        include any partial final interval, and terminal views end at each person's horizon.
        An array can set the number of people when the other inputs are scalars. Under
        ``jax.jit``, these lengths must be known during tracing. Derivatives and custom
        probability callbacks are available for a shared integer horizon.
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
        ``"smkov"`` (default) raises ``UnsupportedFunctionError`` when a function
        cannot be translated to a formula per individual and duration. ``"auto"`` allows
        a shared integer horizon solve to run in JACT with a ``FallbackWarning``.
    device
        ``"auto"`` uses OpenCL when predicted to be faster. ``"cpu"`` runs on the CPU.
        ``"gpu"`` requests OpenCL, optionally with ``"gpu:1d"``, ``"gpu:2d"`` or
        ``"gpu:cohort"`` to select a layout.
    gpu_device
        A zero-based index from ``devices()``. ``None`` selects the strongest compatible GPU.
    gpu_precision
        ``"float64"``, ``"mixed"`` (float32 functions and float64 accumulation), or
        ``"float32"`` (single precision throughout the OpenCL calculation).
    gpu_max_chunk
        Maximum people per GPU launch. Zero lets the engine choose using available memory.
    gpu_fallback
        Allow a failed GPU solve to run on CPU with a warning. Set to ``False`` to raise an error.
    aggregate
        Return exact portfolio totals with one column on the person axis. The engine merges
        equivalent people before solving and sums their trajectories. Probabilities after
        each person's horizon contribute zero. Use a built-in probability output or ``None``.
        Aggregated projections work inside ``jax.jit`` without a derivative rule.
    portfolio_weights
        With ``aggregate=True``, a finite nonnegative weight or an array with one weight per
        person. The default assigns unit weights.
    progress
        Batch progress reporting for concrete solves: ``False`` (default) disables it, ``True``
        prints a summary line to stderr after each solved batch, or pass a callable receiving a
        ``ProgressEvent`` after each batch.
    **inputs
        Solve inputs, passed by name to the functions that declare them. Arrays have one
        value per person along their first axis; scalars and ``smkov.Table`` values are
        shared by everyone.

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
        or a failed GPU solve with ``gpu_fallback=False``.
    TypeError
        For JACT's ``devices=``, which ``threads=`` and ``device=`` replace.
    UnsupportedFunctionError
        With ``engine="smkov"``, when a function cannot be translated.

    Warns
    -----
    FallbackWarning
        With ``engine="auto"``, when the model runs in JACT instead.
    RuntimeWarning
        With ``gpu_fallback=True``, when a requested GPU solve runs on the CPU after failure.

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
    progress_cb = normalize_progress(progress)
    settings = checked_settings(
        model,
        horizon,
        steps_per_unit,
        record_every,
        (probability_duration_limit, intensity_duration_limit, payment_duration_limit),
        probability,
        cashflows,
        cashflow_views,
        derived,
        threads,
        SolveDevice.checked(device, gpu_device, gpu_precision, gpu_max_chunk, gpu_fallback),
        aggregate,
        portfolio_weights,
        inputs,
    )
    grid, horizons, weights, threads, backend, fields = settings
    # A requested GPU solve never runs in JACT, which has no GPU path.
    gpu_requested = backend.mode.startswith("gpu")

    traced = _is_traced((inputs, initial, initial_duration, weights))
    captured: tuple[Any, ...] = ()
    # Numbers keep their own precision. Traced values follow the precision of their trace.
    # Numbers are computed at once, also inside an outer trace that the solve does not read.
    # Otherwise JAX would stage them into that trace, and the engine and the cache of
    # `_start_at_number()` would get values of the trace.
    now = nullcontext if traced else jax.ensure_compile_time_eval
    with nullcontext() if traced else jax.enable_x64(True):
        states = tuple(model.state_space.states)
        with now():
            if traced:
                distribution, start = _start(states, initial, initial_duration)
            else:
                distribution, start = concrete_start(states, initial, initial_duration)
            convert = _jact.as_field_value if traced else _concrete_field_value
            values = {name: convert(value, name) for name, value in inputs.items()}
        reason = ""  # why the model runs in JACT
        try:
            distribution.validate_for_model(states)
            initial_states = tuple(distribution.active_initial_states(states))
            individuals = _individuals(start, values, horizons)
            static = (probability, cashflows, cashflow_views, grid, threads, backend)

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
                        return run_program(
                            program,
                            _arrays(start, values, fields, events),
                            horizons=horizons,
                            portfolio_weights=weights,
                            progress=progress_cb,
                        )
            else:
                program = lower()
        except UnsupportedFunctionError as error:
            if engine == "smkov" or gpu_requested or horizons is not None or aggregate:
                raise
            reason = f"{error}."
            program = None

    def reference(values: dict[str, Any], distribution: jact.InitialDistribution) -> Any:
        shared = {
            name: _table_field(value) for name, value in values.items() if isinstance(value, Table)
        }
        if shared:
            values = {name: value for name, value in values.items() if name not in shared}
        return jact.solve(
            model,
            distribution,
            grid.steps // grid.steps_per_unit,
            steps_per_unit,
            probability=probability,
            cashflows=cashflows,
            cashflow_views=cashflow_views,
            record_every=record_every,
            intensity_duration_limit=intensity_duration_limit,
            payment_duration_limit=payment_duration_limit,
            probability_duration_limit=probability_duration_limit,
            derived={**(derived or {}), **shared} if shared else derived,
            **values,
        )

    if program is not None:
        if horizons is not None or aggregate:
            events = event_sources(program, cashflows)
            return _solve_traced(
                program,
                model,
                distribution,
                values,
                fields,
                events,
                (None, captured),
                horizons,
                weights,
            )
        try:
            in_jact = _in_jact(reference, captured, values, distribution)
        except UnsupportedFunctionError as error:
            if engine == "smkov" or gpu_requested:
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


class Settings(NamedTuple):
    """The checked options of a solve, shared by `solve()` and `check()`."""

    grid: Grid
    horizons: np.ndarray | None
    weights: Any
    threads: int
    backend: SolveDevice
    fields: _jact.FieldGraph


def checked_settings(
    model: jact.Model,
    horizon: Any,
    steps_per_unit: int,
    record_every: int,
    limits: tuple[float | None, float | None, float | None],
    probability: Any,
    cashflows: Any,
    cashflow_views: Any,
    derived: Any,
    threads: int | None,
    backend: SolveDevice,
    aggregate: bool,
    portfolio_weights: Any,
    inputs: dict[str, Any],
) -> Settings:
    """Validate the options of a solve. `limits`: probability, intensity, payment."""
    if "devices" in inputs:
        raise TypeError("smkov.solve() takes threads= and device= instead of devices=.")
    threads = _core.default_threads() if threads is None else threads
    _jact.check_positive_integer("threads", threads)
    horizons = _projection_horizons(horizon)
    weights = _portfolio_weights(aggregate, portfolio_weights)
    if probability is not None and type(probability) not in PROBABILITY_TYPES:
        if aggregate:
            raise ValueError("aggregate=True requires a built-in probability output or None.")
        if horizons is not None:
            raise ValueError("A custom probability function requires a shared integer horizon.")
    grid = _make_grid(horizon, steps_per_unit, record_every, *limits, horizons=horizons)
    _check_cashflows(model, cashflows, cashflow_views)
    fields = _jact.FieldGraph.build(
        model.derived, None if cashflows is None else cashflows.derived, derived, inputs
    )
    return Settings(grid, horizons, weights, threads, backend, fields)


def concrete_program(
    model: jact.Model,
    initial: Any,
    initial_duration: Any,
    settings: Settings,
    probability: Any,
    cashflows: Any,
    cashflow_views: Any,
    inputs: dict[str, Any],
    *,
    use_cache: bool,
) -> tuple[Program, Any, dict[str, Any], tuple[EventSource, ...]]:
    """Lower a concrete projection and prepare its engine inputs, shared by check() and prepare()."""
    states = tuple(model.state_space.states)
    distribution, start = concrete_start(states, initial, initial_duration)
    distribution.validate_for_model(states)
    values = {name: _concrete_field_value(value, name) for name, value in inputs.items()}
    initial_states = tuple(distribution.active_initial_states(states))
    individuals = _individuals(start, values, settings.horizons)
    static = (
        probability,
        cashflows,
        cashflow_views,
        settings.grid,
        settings.threads,
        settings.backend,
    )

    def lower() -> Program:
        return lower_solve(
            model, initial_states, values, individuals, settings.fields, *static
        )[0]

    if use_cache:
        known = (initial_states, individuals, settings.fields.nodes, *static)
        program = cached_program(model, inputs_key(values), known, lower)
    else:
        program = lower()
    events = event_sources(program, cashflows)
    return program, _arrays(start, values, settings.fields, events), values, events


def _projection_horizons(horizon: Any) -> np.ndarray | None:
    if isinstance(horizon, Integral) and not isinstance(horizon, bool):
        return None
    if _is_traced(horizon):
        raise ValueError("horizon must be known during tracing. Pass it as a static value.")
    values = np.asarray(horizon)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iuf":
        raise ValueError("horizon must be a positive integer or a nonempty 1-D array of numbers.")
    return np.array(values, dtype=np.float64, order="C")


def _portfolio_weights(aggregate: bool, weights: Any) -> Any:
    if not isinstance(aggregate, (bool, np.bool_)):
        raise ValueError("aggregate must be True or False.")
    if not aggregate:
        if weights is not None:
            raise ValueError("portfolio_weights requires aggregate=True.")
        return None
    if weights is None:
        return np.ones(1)
    values = jnp.asarray(weights) if _is_traced(weights) else np.asarray(weights)
    if values.ndim > 1 or values.size == 0 or values.dtype.kind not in "iuf":
        raise ValueError("portfolio_weights must be a number or a nonempty 1-D array of numbers.")
    return values


def _make_grid(
    horizon: Any,
    steps_per_unit: int,
    record_every: int,
    *limits: float | None,
    horizons: np.ndarray | None,
) -> Grid:
    steps_per_unit = _jact.check_positive_integer("steps_per_unit", steps_per_unit)
    record_every = _jact.check_positive_integer("record_every", record_every)
    if horizons is None:
        steps = _jact.check_positive_integer("horizon", horizon) * steps_per_unit
        if steps % record_every != 0:
            raise ValueError("record_every must divide horizon * steps_per_unit.")
    else:
        steps = _core.horizon_steps(horizons, steps_per_unit)
    names = ("probability", "intensity", "payment")
    checked = (
        _jact.check_duration_limit(f"{name}_duration_limit", limit)
        for name, limit in zip(names, limits, strict=True)
    )
    return Grid(steps, steps_per_unit, record_every, *checked)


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


def concrete_start(states: tuple[str, ...], initial: Any, initial_duration: Any) -> tuple[Any, Any]:
    """The start of a solve with concrete inputs. One state at a number shares a cached start."""
    if type(initial) is str and type(initial_duration) in (int, float):
        sign = math.copysign(1.0, initial_duration)
        return _start_at_number(states, initial, initial_duration, sign)
    return _start(states, initial, initial_duration)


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


def _individuals(start: Any, values: dict[str, Any], horizons: np.ndarray | None) -> int:
    from_initial = start.batch_size
    from_inputs = _input_individuals(values)
    if 0 in (from_initial, from_inputs):
        raise ValueError("The solve inputs have no individuals. Pass at least one.")
    if None not in (from_initial, from_inputs) and from_initial != from_inputs:
        raise ValueError(
            f"The initial distribution has {from_initial} individuals, "
            f"but the solve inputs have {from_inputs}."
        )
    size = from_initial or from_inputs
    if horizons is not None and horizons.size > 1:
        if size is not None and size != horizons.size:
            raise ValueError(f"horizon must have length 1 or {size} (one per individual).")
        return horizons.size
    return size or 1


def _concrete_field_value(value: Any, name: str) -> Any:
    """JACT's value of an input that JAX does not trace, with 64-bit numbers enabled.

    JACT returns a JAX array itself, and its conversion costs more than a small solve.
    """
    return value if is_concrete_array(value) else _jact.as_field_value(value, name)


def _input_individuals(values: dict[str, Any]) -> int | None:
    """The individuals of the inputs, as JACT counts them. Its error names a mismatch."""
    sizes = set()
    for value in values.values():
        if isinstance(value, Table):
            continue
        if not isinstance(value, jax.Array):
            break
        if value.ndim:
            sizes.add(value.shape[0])
    else:
        if len(sizes) <= 1:
            return next(iter(sizes), None)
    return _jact.input_batch_size(
        {name: value for name, value in values.items() if not isinstance(value, Table)}
    )


def _table_field(value: Table) -> Callable[[], Table]:
    # JACT resolves input-only derived fields after it sets the number of people.
    return lambda: value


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
    in_jact: tuple[Callable[..., Any] | None, tuple[Any, ...]],
    horizons: np.ndarray | None = None,
    portfolio_weights: Any = None,
) -> jact.ModelResult[Any]:
    """A call of the engine inside a JAX computation.

    Derivatives come from JACT. The values of an outer trace that the model closed over are
    arguments too, so that JAX passes their tangents. See `_in_jact()`.
    """
    solve_in_jact, captured = in_jact
    dtype = jnp.result_type(float)
    structure = result_structure(program, dtype, aggregate=portfolio_weights is not None)

    def host(arrays: tuple[Any, ...]) -> Any:
        result = run_program(
            program,
            SolveArrays(*arrays[:4]),
            horizons=horizons,
            portfolio_weights=arrays[4],
            row_major=True,
        )
        return jax.tree.map(lambda array: np.asarray(array, dtype=dtype, order="C"), result)

    def run(
        values: dict[str, Any],
        distribution: jact.InitialDistribution,
        numbers: list[Any],
        weights: Any,
    ) -> Any:
        start = distribution.canonicalize(model.state_space.states)
        arrays = _arrays(start, values, fields, sources)
        inputs = (*arrays.inputs, *map(jnp.ravel, numbers))
        parts = (inputs, arrays.masses, arrays.durations, arrays.events, weights)
        return jax.pure_callback(host, structure, parts, vmap_method="sequential")

    if solve_in_jact is None:
        return run(values, distribution, list(captured), portfolio_weights)
    differentiable = jax.custom_jvp(run)

    @differentiable.defjvp
    def differentiate(primals: Any, tangents: Any) -> Any:
        def in_dtype(*arguments: Any) -> Any:
            return jax.tree.map(lambda x: x.astype(dtype), solve_in_jact(*arguments[:3]))

        return jax.jvp(in_dtype, primals, tangents)

    return differentiable(values, distribution, list(captured), None)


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
