"""Runs a lowered program in the native engine and shapes its results as JACT does."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable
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
)

KIND_NAMES = ("state_rate", "transition_lump", "scheduled_event", "duration_event")

# JACT counts an event this close to a grid point, in steps, as on the grid.
EVENT_TOLERANCE = {4: math.sqrt(np.finfo(np.float32).eps), 8: math.sqrt(np.finfo(np.float64).eps)}


def run_program(
    program: Program, arrays: SolveArrays, *, row_major: bool = False
) -> jact.ModelResult[Any]:
    """Solve with numbers. The result holds float64 NumPy arrays.

    They are the engine's own arrays in Fortran order, or copies in C order if `row_major`.
    """
    masses, totals = _unit_masses(program, arrays.masses)
    durations = [_snap_duration(program, duration) for duration in arrays.durations]
    events = [_snap_event(program, event) for event in arrays.events]
    native = _native_functions(program, arrays.inputs)
    grid = program.grid
    arguments = (
        (program.states, tuple((a, b, native(rate)) for a, b, rate in program.transitions)),
        (
            grid.horizon,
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
        program.threads,
        program.kernel != "generic",
        "cpu" if program.kernel == "compiled" else program.device,
        _kernels.program_directory(os.environ.get("SMKOV_CACHE_DIR")),
        row_major,
    )
    states, outputs, missing, gpu_failure = _core.solve(*arguments)
    if gpu_failure is not None:
        warnings.warn(
            f"The GPU did not finish a solve, so it ran on the CPU. {gpu_failure}",
            RuntimeWarning,
            stacklevel=2,
        )
    if missing and program.kernel == "compiled":
        for structure in dict(missing):
            _kernels.compile_kernel(structure)
        states, outputs, missing, _ = _core.solve(*arguments)
        if missing:
            raise _kernels.KernelError("internal: the engine did not use the compiled kernel.")
    for structure, seconds in missing:
        _kernels.note_solve(structure, seconds)
    return _collect(program, states, outputs, totals, "C" if row_major else "F")


# ---- inputs ---------------------------------------------------------------------


def _native_functions(program: Program, inputs: tuple[Any, ...]) -> Callable[[Amount], Any]:
    columns: dict[tuple[int, tuple[int, ...], bool], np.ndarray] = {}

    def column(position: int, index: tuple[int, ...], allow_missing: bool = False) -> np.ndarray:
        key = (position, index, allow_missing)
        if key not in columns:
            values = np.asarray(inputs[position])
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
    values = np.clip(values, -1.0, program.grid.horizon + 1.0)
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


def result_structure(program: Program, dtype: Any) -> jact.ModelResult[Any]:
    """The shapes of a result, for callers that need them before the solve."""
    grid = program.grid
    marginal = (grid.intervals + 1, program.individuals, len(program.reachable))
    stream = (grid.intervals, program.individuals)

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
