"""Runs a lowered program in the native engine and shapes its results as JACT does."""

from __future__ import annotations

import math
import os
import sys
import threading
import warnings
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal

import jact
import jax
import numpy as np
from jact import probability as prob

from . import _core, _kernels
from ._probability_callback import run_callback
from ._program import (
    PROBABILITY_TYPES,
    VIEW_BY_KIND,
    VIEW_BY_STATE,
    VIEW_RAW_ALL,
    Amount,
    Payment,
    Program,
    SolveArrays,
    View,
    function_reports,
)

KIND_NAMES = ("state_rate", "transition_lump", "scheduled_event", "duration_event")

# JACT counts an event this close to a grid point, in steps, as on the grid.
EVENT_TOLERANCE = {4: math.sqrt(np.finfo(np.float32).eps), 8: math.sqrt(np.finfo(np.float64).eps)}


@dataclass(frozen=True)
class ProgressEvent:
    """Progress after one solved batch of a projection.

    Passed to a ``progress`` callback in ``smkov.solve()`` or ``PreparedProjection.solve()``,
    and recorded in ``SolveReport.batches``.
    """

    batch: int
    total_batches: int
    individuals_done: int
    individuals_total: int
    batch_seconds: float
    elapsed_seconds: float
    eta_seconds: float
    kernel: str
    device: str

    def __str__(self) -> str:
        return (
            f"batch {self.batch}/{self.total_batches}: "
            f"{self.individuals_done}/{self.individuals_total} individuals, "
            f"{self.batch_seconds:.3f}s (elapsed {self.elapsed_seconds:.3f}s, "
            f"eta {self.eta_seconds:.3f}s) [{self.kernel}/{self.device}]"
        )


def normalize_progress(
    progress: Callable[[ProgressEvent], Any] | bool | None,
) -> Callable[[ProgressEvent], Any] | None:
    """Validate and normalise ``progress=`` to a callback or ``None``."""
    if progress is None or progress is False:
        return None
    if progress is True:
        return lambda event: print(event, file=sys.stderr, flush=True)
    if callable(progress):
        return progress
    raise TypeError(f"progress must be a boolean or a callable, got {type(progress).__name__}.")


@dataclass(frozen=True)
class SolveReport:
    """How a native solve ran, from ``smkov.report()``.

    Attributes
    ----------
    kernel
        ``"compiled"`` on CPU or ``"gpu"`` on OpenCL.
    device
        ``"cpu"``, or the OpenCL layout that ran: ``"gpu-1d"``, ``"gpu-2d-coop"`` or
        ``"gpu-cohort"``.
    device_name
        The name of the processor or GPU.
    precision
        ``"float64"``, ``"mixed"`` or ``"float32"``.
    fallback_reason
        Why a requested GPU solve ran on the CPU, or ``""``.
    chunks
        GPU launches, or 0 on the CPU.
    row_groups
        Groups of compiled rows of time, duration and person that share a subexpression,
        which the solver evaluated together; 0 when there were none.
    prepared_plan
        Whether at least one solve bucket used the plan made by ``smkov.prepare()``.
    batches
        One ``ProgressEvent`` per solved batch in execution order.
    functions
        How each intensity, payment and weight that is not a number was evaluated, in the
        order of the transitions, the cashflows and the views.
    """

    kernel: str
    device: str
    device_name: str
    precision: str
    fallback_reason: str
    chunks: int
    row_groups: int
    prepared_plan: bool = False
    batches: tuple[ProgressEvent, ...] = field(default=(), compare=False)
    _program: Program | None = field(default=None, repr=False, compare=False, kw_only=True)

    @cached_property
    def functions(self) -> tuple[FunctionReport, ...]:
        # Made when it is read, so that a solve does not pay for it.
        if self._program is None:
            return ()
        return tuple(FunctionReport(*row) for row in function_reports(self._program))


@dataclass(frozen=True)
class FunctionReport:
    """How a solve evaluated one intensity, payment or weight.

    Attributes
    ----------
    name
        The transition (``"healthy -> ill"``), the payment (``"benefit in ill"``), its
        weight (``"weight of benefit in ill"``), a payment core (``"core pension"``) or the
        weight of a view (``"weight of view present_value"``).
    evaluation
        ``"machine code"`` or ``"bytecode"`` for a function translated from JAX (bytecode
        where the platform has no machine code), ``"constant"`` for one that returns a
        number, ``"xgboost"`` for a native ``smkov.XGBoostModel``, ``"predict"`` for a
        ``smkov.Predictor``, and ``"c++"`` for ``smkov.cpp()`` or ``smkov.native()``, or
        ``"c++ in parts"`` when ``smkov.cpp()`` split the code by the inputs its parts read.
    axes
        What its values vary over: ``"individual"``, ``"time"`` and ``"duration"``.
    """

    name: str
    evaluation: str
    axes: tuple[str, ...]


@dataclass(frozen=True)
class ResultGrid:
    """The grid and initial point locations a JACT result does not carry."""

    times: np.ndarray  # recording times, the first axis of the probabilities
    horizons: np.ndarray  # one horizon, or one per person
    steps_per_unit: int
    aggregated: bool
    probability: int | None
    tail_duration: float | None
    point_starts: dict[str, np.ndarray | None]


# What smkov knows about the results it returned, while they are alive. A JACT result
# has no room for it. The weak reference tells a live result from a new object that
# reuses the id of a collected one.
_lock = threading.Lock()
_last_report: SolveReport | None = None
_results: dict[int, tuple[weakref.ref[Any], SolveReport, ResultGrid]] = {}


def _remember(result: jact.ModelResult[Any], rep: SolveReport, grid: ResultGrid) -> None:
    global _last_report
    key = id(result)

    def forget(ref: weakref.ref[Any]) -> None:
        with _lock:
            entry = _results.get(key)
            if entry is not None and entry[0] is ref:
                del _results[key]

    with _lock:
        _last_report = rep
        _results[key] = (weakref.ref(result, forget), rep, grid)


def _entry(result: Any) -> tuple[weakref.ref[Any], SolveReport, ResultGrid] | None:
    with _lock:
        entry = _results.get(id(result))
    return entry if entry is not None and entry[0]() is result else None


def result_grid(result: jact.ModelResult[Any]) -> ResultGrid | None:
    """The grid of a live result of `run_program()`, else None."""
    entry = _entry(result)
    return None if entry is None else entry[2]


def report(result: jact.ModelResult[Any] | None = None) -> SolveReport | None:
    """How a solve ran: the kernel, the device, the precision and any GPU fallback.

    Parameters
    ----------
    result
        A result of ``smkov.solve()`` outside ``jax.jit``. Without it, the report of the
        most recent native solve in this process.

    Returns
    -------
    SolveReport or None
        None for a result that ``smkov.solve()`` did not return, or that ran in JACT or
        inside ``jax.jit``, and when no solve has run.

    Examples
    --------
    >>> import jact, smkov
    >>> space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    >>> model = space.build(transitions={("alive", "dead"): lambda t, d, **_: 0.02})
    >>> result = smkov.solve(model, "alive", 10, 12, device="cpu")
    >>> smkov.report(result).kernel
    'compiled'
    """
    if result is None:
        with _lock:
            return _last_report
    entry = _entry(result)
    return None if entry is None else entry[1]


def run_program(
    program: Program,
    arrays: SolveArrays,
    *,
    horizons: np.ndarray | None = None,
    portfolio_weights: Any = None,
    row_major: bool = False,
    prepared_plan: Any = None,
    progress: Callable[[ProgressEvent], Any] | bool | None = None,
) -> jact.ModelResult[Any]:
    """Solve with numbers. The result holds float64 NumPy arrays.

    They are the engine's own arrays in Fortran order, or copies in C order if `row_major`.
    """
    progress_cb = normalize_progress(progress)
    native_progress = None if progress_cb is None else (lambda *ev: progress_cb(ProgressEvent(*ev)))
    if portfolio_weights is None:
        masses, totals = _unit_masses(program, arrays.masses)
    else:
        masses = [np.ascontiguousarray(mass, dtype=np.float64) for mass in arrays.masses]
        totals = None
        portfolio_weights = np.ascontiguousarray(portfolio_weights, dtype=np.float64)
    durations = [_snap_duration(program, duration) for duration in arrays.durations]
    arguments = (
        *_projection_arguments(program, arrays, masses, durations),
        program.threads,
        program.device,
        _kernels.program_directory(os.environ.get("SMKOV_CACHE_DIR")),
        row_major,
        horizons,
        portfolio_weights,
        prepared_plan,
        native_progress,
    )
    states, outputs, gpu_failure, raw_report = _core.solve(*arguments)
    if gpu_failure is not None:
        warnings.warn(
            f"The GPU did not finish a solve, so it ran on the CPU. {gpu_failure}",
            RuntimeWarning,
            stacklevel=2,
        )
    collected = _collect(program, states, outputs, totals, "C" if row_major else "F")
    grid = program.grid
    shared = np.array([grid.steps / grid.steps_per_unit])
    batch_events = tuple(ProgressEvent(*row) for row in raw_report[8])
    _remember(
        collected,
        SolveReport(*raw_report[:8], batches=batch_events, _program=program),
        ResultGrid(
            grid.recorded_times,
            shared if horizons is None else horizons,
            grid.steps_per_unit,
            portfolio_weights is not None,
            program.probability if program.callback is None else None,
            grid.probability_limit,
            _point_starts(program, arrays, durations, portfolio_weights) if not row_major else {},
        ),
    )
    return collected


def prepare_program(program: Program, arrays: SolveArrays) -> Any:
    masses, _ = _unit_masses(program, arrays.masses)
    durations = [_snap_duration(program, duration) for duration in arrays.durations]
    return _core.prepare_projection(*_projection_arguments(program, arrays, masses, durations))


def describe_program(
    program: Program,
    arrays: SolveArrays,
    *,
    horizons: np.ndarray | None = None,
    portfolio_weights: Any = None,
) -> tuple[int, tuple[str, ...], int, int, int, np.ndarray, tuple[Any, ...]]:
    """Plan a solve in the native engine without running it."""
    if portfolio_weights is None:
        masses, _ = _unit_masses(program, arrays.masses)
    else:
        masses = [np.ascontiguousarray(mass, dtype=np.float64) for mass in arrays.masses]
        portfolio_weights = np.ascontiguousarray(portfolio_weights, dtype=np.float64)
    durations = [_snap_duration(program, duration) for duration in arrays.durations]
    individuals, states, steps, intervals, cells, raw_times, outputs = _core.describe(
        *_projection_arguments(program, arrays, masses, durations),
        horizons,
        portfolio_weights,
    )
    times = np.array(raw_times, dtype=np.float64, copy=True)
    if steps % program.grid.record_every != 0 and times.size:
        times[-1] = steps / program.grid.steps_per_unit
    return individuals, states, steps, intervals, cells, times, outputs


def _projection_arguments(
    program: Program, arrays: SolveArrays, masses: list[np.ndarray], durations: list[np.ndarray]
) -> tuple[Any, Any, Any, int, Any, Any]:
    events = [_snap_event(program, event) for event in arrays.events]
    native = _native_functions(program, arrays.inputs)
    grid = program.grid
    return (
        (program.states, tuple((a, b, native(rate)) for a, b, rate in program.transitions)),
        (
            grid.steps,
            grid.steps_per_unit,
            grid.record_every,
            grid.probability_limit,
            grid.intensity_limit,
            grid.payment_limit,
        ),
        tuple(zip(program.initial_states, masses, durations, strict=True)),
        program.individuals,
        (
            tuple(
                (name, kind, tuple(_native_payment(entry, native, events) for entry in payments))
                for name, kind, payments in program.components
            ),
            tuple((name, native(amount)) for name, amount in program.cores),
        ),
        (
            program.probability,
            tuple(
                (view.name, view.type, view.members, view.terminal, native(view.weight))
                for view in program.views or ()
            ),
        ),
    )


def _point_starts(
    program: Program,
    arrays: SolveArrays,
    durations: list[np.ndarray],
    weights: np.ndarray | None,
) -> dict[str, np.ndarray | None]:
    if program.callback is not None or program.probability not in (
        PROBABILITY_TYPES[prob.PointMass],
        PROBABILITY_TYPES[prob.Full],
    ):
        return {}
    starts: dict[str, np.ndarray | None] = {}
    for state, mass, original, duration in zip(
        program.initial_states, arrays.masses, arrays.durations, durations, strict=True
    ):
        if np.ndim(original) == 0:
            starts[state] = duration[:1].copy()
        elif weights is None:
            starts[state] = duration.copy()
        else:
            active = (np.asarray(mass) > 0) & (weights != 0)
            used = duration[np.broadcast_to(active, duration.shape)]
            first = used[:1] if used.size else np.zeros(1)
            starts[state] = None if np.any(used != first[0]) else first
    return starts


# ---- inputs ---------------------------------------------------------------------


def _native_functions(program: Program, inputs: tuple[Any, ...]) -> Callable[[Amount], Any]:
    columns: dict[tuple[int, tuple[int, ...] | None, bool], np.ndarray] = {}

    def column(
        position: int, index: tuple[int, ...] | None, allow_missing: bool = False
    ) -> np.ndarray:
        key = (position, index, allow_missing)
        if key not in columns:
            values = np.asarray(inputs[position])
            if index is None:
                values = values.ravel()
            else:
                values = values[(slice(None), *index)] if values.ndim else values.reshape(1)
            columns[key] = np.ascontiguousarray(values, dtype=np.float64)
            if not allow_missing and not np.isfinite(columns[key]).all():
                raise ValueError(
                    f"The solve input '{program.input_names[position]}' must be finite. "
                    "Remove or replace NaN and infinite values."
                )
        return columns[key]

    return lambda amount: amount if isinstance(amount, int | float) else amount.native(column)


def _native_payment(payment: Payment, native: Callable[[Amount], Any], events: list[Any]) -> Any:
    event = None if payment.event is None else events[payment.event]
    weight = native(payment.weight)
    return (payment.state, payment.target, native(payment.amount), event, payment.core, weight)


def _per_individual(program: Program, values: Any) -> np.ndarray:
    wide = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(np.broadcast_to(wide, (program.individuals,)))


def _unit_masses(
    program: Program, masses: tuple[Any, ...]
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Masses that sum to one for each individual, and the totals that were divided out.

    The equations are linear in the initial mass, so scaling the results by the total is
    exact. The engine itself accepts probabilities only.
    """
    if len(masses) == 1 and np.ndim(masses[0]) == 0:
        # One mass for every individual: the unit mass is 1, as `mass / mass` or 0 -> 1 gives.
        mass = float(np.asarray(masses[0], dtype=np.float64))
        if not math.isfinite(mass) or mass < 0:
            raise ValueError("Initial masses must be finite and non-negative.")
        ones = np.ones(program.individuals)
        return [ones], None if mass == 1 else np.full(program.individuals, mass)
    values = np.stack([_per_individual(program, mass) for mass in masses])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Initial masses must be finite and non-negative.")
    totals = values.sum(axis=0)
    if (totals == 1).all():
        return list(values), None
    values[0, totals == 0] = 1.0
    values /= np.where(totals == 0, 1.0, totals)
    return [np.ascontiguousarray(row) for row in values], totals


def _snap_duration(program: Program, duration: Any) -> np.ndarray:
    """Initial durations, with grid points that float32 rounded restored."""
    values = _per_individual(program, duration)
    if np.asarray(duration).dtype != np.float32:
        return values
    steps = values * program.grid.steps_per_unit
    nearest = np.round(steps)
    rounding = 2 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(steps))
    return np.where(np.abs(steps - nearest) <= rounding, nearest, steps) / (
        program.grid.steps_per_unit
    )


def _snap_event(program: Program, event: Any) -> np.ndarray:
    """Event times or durations, on the grid point that JACT chooses for their precision."""
    raw = np.asarray(event)
    values = _per_individual(program, raw)
    if np.isnan(values).any():
        raise ValueError("Event times and durations must not be NaN.")
    # An infinite event never happens. The engine wants a finite time after the horizon.
    end = program.grid.steps / program.grid.steps_per_unit
    values = np.clip(values, -1.0, end + 1.0)
    steps = values * program.grid.steps_per_unit
    nearest = np.round(steps)
    tolerance = EVENT_TOLERANCE[4 if raw.dtype == np.float32 else 8]
    on_grid = np.abs(steps - nearest) <= tolerance
    return np.where(on_grid, nearest, np.floor(steps)) / program.grid.steps_per_unit


# ---- results --------------------------------------------------------------------


def _collect(
    program: Program,
    states: tuple[str, ...],
    outputs: Any,
    totals: np.ndarray | None,
    order_in_memory: Literal["C", "F"],
) -> jact.ModelResult[Any]:
    order = [states.index(state) for state in program.reachable]

    def read(dimensions: tuple[int, ...], buffer: Any) -> np.ndarray:
        values = np.frombuffer(buffer, dtype=np.float64)
        values = values.reshape(dimensions, order=order_in_memory)
        if totals is not None:
            # The individual is the first axis of terminal values and the second elsewhere.
            axis = 0 if values.ndim == 1 else 1
            values *= totals.reshape([-1 if i == axis else 1 for i in range(values.ndim)])
        return values

    named = [{name: read(shape, buffer) for name, shape, buffer in output} for output in outputs]
    probability = None
    if program.probability is not None:
        arrays = named.pop(0)
        if order != sorted(order):
            arrays = {name: values[:, :, order] for name, values in arrays.items()}
        if "tail_duration" in arrays:
            # A representative duration does not scale with the initial mass.
            arrays["tail_duration"][...] = program.grid.probability_limit or 0.0
        probability = _probability(program, arrays)
    cashflows = None
    if program.views is not None:
        cashflows = {
            view.name: _view_value(program, view, arrays)
            for view, arrays in zip(program.views, named, strict=True)
        }
    return jact.ModelResult(program.reachable, probability, cashflows)


def _probability(program: Program, arrays: dict[str, Any]) -> Any:
    """The probability output in the layout of the requested JACT type."""

    def point_mass() -> dict[str, Any]:
        return {
            state: arrays["point_mass"][:, :, index]
            for index, state in enumerate(program.reachable)
            if state in program.initial_states
        }

    def tail() -> dict[str, Any]:
        return {"mass": arrays["tail_mass"], "duration": arrays["tail_duration"]}

    def full() -> dict[str, Any]:
        value = {"density": arrays["density"], "point_mass": point_mass()}
        if program.grid.probability_limit is not None:
            value["tail"] = tail()
        return value

    readers: tuple[Callable[[], Any], ...] = (
        lambda: arrays["occupancy"],
        lambda: arrays["density_marginal"],
        lambda: arrays["density"],
        point_mass,
        lambda: {"density": arrays["density_marginal"], "point_mass": point_mass()},
        tail,
        full,
    )
    if program.callback is not None:
        with jax.enable_x64(True):
            result = run_callback(
                program.callback, program.reachable, program.initial_states, arrays
            )
        return jax.tree.map(np.asarray, result)
    assert program.probability is not None
    return readers[program.probability]()


def _mapping_names(program: Program, view: View) -> tuple[str, ...] | None:
    """The keys of a view that returns several arrays, or None for a single array."""
    if view.type == VIEW_RAW_ALL:
        return tuple(name for name, _, _ in program.components)
    if view.type == VIEW_BY_STATE:
        return program.reachable
    return KIND_NAMES if view.type == VIEW_BY_KIND else None


def _view_value(program: Program, view: View, arrays: dict[str, Any]) -> Any:
    names = _mapping_names(program, view)
    if names is None:
        (value,) = arrays.values()
        return value
    return {name: arrays[name] for name in names}


def result_structure(
    program: Program, dtype: Any, aggregate: bool = False
) -> jact.ModelResult[Any]:
    """The shapes of a result, for callers that need them before the solve."""
    grid = program.grid
    individuals = 1 if aggregate else program.individuals
    marginal = (grid.intervals + 1, individuals, len(program.reachable))
    stream = (grid.intervals, individuals)

    def blank(*shape: int) -> np.ndarray:
        return np.broadcast_to(np.float64(0), shape)

    probability = None
    if program.probability is not None:
        names = ("occupancy", "density_marginal", "point_mass", "tail_mass", "tail_duration")
        arrays = {name: blank(*marginal) for name in names}
        arrays["density"] = blank(*marginal, grid.durations)
        if program.callback is None:
            probability = _probability(program, arrays)
        else:
            callback = program.callback
            # The records of the engine output, as a callback receives them.
            cells = program.probability == PROBABILITY_TYPES[prob.Full]
            kept = {"point_mass", "density" if cells else "density_marginal"}
            if grid.probability_limit is not None:
                kept |= {"tail_mass", "tail_duration"}
            records = {name: arrays[name] for name in kept}
            with jax.enable_x64(True):
                probability = jax.eval_shape(
                    lambda values: run_callback(
                        callback, program.reachable, program.initial_states, values
                    ),
                    records,
                )
    cashflows = None
    if program.views is not None:
        cashflows = {}
        for view in program.views:
            value = blank(*stream[view.terminal :])
            names = _mapping_names(program, view)
            cashflows[view.name] = value if names is None else dict.fromkeys(names, value)
    result = jact.ModelResult(program.reachable, probability, cashflows)
    return jax.tree.map(lambda array: jax.ShapeDtypeStruct(array.shape, dtype), result)
