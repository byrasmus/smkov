"""smkov.check(): everything a solve does before the engine runs, and the sizes it would return."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jact
import jax
import numpy as np
from jact.cashflows import CashflowDeclaration, CashflowView
from jact.probability import StateProbability

from ._devices import SolveDevice
from ._execution import result_structure
from ._program import Program, lower_solve
from ._program_cache import cached_program, inputs_key
from ._solve import (
    _concrete_field_value,
    _individuals,
    _is_traced,
    checked_settings,
    concrete_start,
)

# The engine returns float64 arrays, whatever the precision of JAX.
_BYTES_PER_VALUE = np.dtype(np.float64).itemsize


@dataclass(frozen=True)
class OutputSize:
    """One array that a solve returns.

    Attributes
    ----------
    name
        Where the array is in the result, such as ``"probability"``,
        ``"probability.point_mass.ill"`` or ``"cashflows.yearly"``.
    shape
        The shape of the array: (time, person, state) for state probabilities,
        (interval, person) for a streamed view and (person,) for a terminal one.
    bytes
        The memory of the array in float64.
    """

    name: str
    shape: tuple[int, ...]
    bytes: int


@dataclass(frozen=True)
class SolveCheck:
    """The grid and the outputs of a solve, from ``smkov.check()``.

    Attributes
    ----------
    individuals
        People in the solve.
    states
        The states reachable from the initial states, in the order of the probability axis.
    steps
        Time steps of the grid, up to the longest horizon.
    times
        The recorded times, the first axis of the probabilities. With individual horizons the
        last one is the longest horizon.
    duration_limits
        The intensity, payment and probability duration limits, or None where none is set.
    outputs
        One entry per array of the result: the probabilities, then the cashflow views.
    """

    individuals: int
    states: tuple[str, ...]
    steps: int
    times: np.ndarray
    duration_limits: Mapping[str, float | None]
    outputs: tuple[OutputSize, ...]

    @property
    def bytes(self) -> int:
        """The memory of all outputs together, in bytes."""
        return sum(output.bytes for output in self.outputs)

    def __str__(self) -> str:
        limits = ", ".join(
            f"{name} {'none' if limit is None else limit}"
            for name, limit in self.duration_limits.items()
        )
        lines = [
            f"{self.individuals} individuals, {self.steps} steps, {self.times.size} recorded times",
            f"states: {', '.join(self.states)}",
            f"duration limits: {limits}",
        ]
        width = max((len(output.name) for output in self.outputs), default=0)
        for output in self.outputs:
            shape = " x ".join(map(str, output.shape)) or "scalar"
            lines.append(f"  {output.name:<{width}}  {shape:<28} {_size(output.bytes)}")
        lines.append(f"total: {_size(self.bytes)}")
        return "\n".join(lines)


def check(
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
    kernel: str = "auto",
    device: str = "auto",
    gpu_device: int | None = None,
    gpu_precision: str = "float64",
    gpu_max_chunk: int = 0,
    gpu_fallback: bool = True,
    aggregate: bool = False,
    portfolio_weights: float | Sequence[float] | np.ndarray | jax.Array | None = None,
    **inputs: Any,
) -> SolveCheck:
    """Check a solve without running it.

    Takes the arguments of ``smkov.solve()`` and does everything a solve does before the
    engine starts: it validates the options, the initial distribution and the inputs, and
    translates every function of the model, the cashflows and the views. Instead of solving,
    it returns the grid and the shape and memory of every array of the result, so that a
    mistake or a result too large for memory shows up first. The translation is kept for the
    solve that follows with the same model and inputs.

    Parameters
    ----------
    model, initial, horizon, steps_per_unit, initial_duration, probability, cashflows
        As in ``smkov.solve()``.
    cashflow_views, record_every, intensity_duration_limit, payment_duration_limit
        As in ``smkov.solve()``.
    probability_duration_limit, derived, threads, kernel, device, gpu_device
        As in ``smkov.solve()``.
    engine
        Checked as in ``smkov.solve()``. The check describes the native solve, so a function
        that cannot be translated raises ``UnsupportedFunctionError`` with either value; with
        ``engine="auto"`` the solve would run that model in JACT.
    gpu_precision, gpu_max_chunk, gpu_fallback, aggregate, portfolio_weights, **inputs
        As in ``smkov.solve()``. Inputs must be concrete values, not JAX tracers.

    Returns
    -------
    SolveCheck
        The people, the reachable states, the steps, the recorded times, the duration limits
        and one ``OutputSize`` per array of the result. ``print()`` shows a table.

    Raises
    ------
    ValueError, TypeError
        For the options and inputs that ``smkov.solve()`` rejects, and for traced inputs.
    UnsupportedFunctionError
        When a function cannot be translated, as in ``smkov.solve()``.

    Examples
    --------
    >>> import jact, jax.numpy as jnp
    >>> from jact import cashflows as cf
    >>> import smkov
    >>> space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    >>> def mortality(t, d, *, age):
    ...     return 1e-3 * jnp.exp(0.1 * (age[:, None] + t - 40))
    >>> model = space.build(transitions={("alive", "dead"): mortality})
    >>> pension = space.cashflows({"pension": cf.StateRate({"alive": lambda t, d, **_: 1000.0})})
    >>> plan = smkov.check(
    ...     model, "alive", horizon=40, steps_per_unit=12, record_every=12,
    ...     cashflows=pension, cashflow_views={"yearly": cf.Total()},
    ...     age=jnp.array([40.0, 50.0, 60.0]),
    ... )
    >>> [(output.name, output.shape) for output in plan.outputs]
    [('probability', (41, 3, 2)), ('cashflows.yearly', (40, 3))]
    >>> plan.bytes
    2928
    """
    if engine not in ("auto", "smkov"):
        raise ValueError(f"engine must be 'auto' or 'smkov', got {engine!r}.")
    backend = SolveDevice.checked(device, gpu_device, gpu_precision, gpu_max_chunk, gpu_fallback)
    limits = (probability_duration_limit, intensity_duration_limit, payment_duration_limit)
    settings = checked_settings(
        model,
        horizon,
        steps_per_unit,
        record_every,
        limits,
        probability,
        cashflows,
        cashflow_views,
        derived,
        threads,
        kernel,
        backend,
        aggregate,
        portfolio_weights,
        inputs,
    )
    grid, horizons, _, threads, backend, fields = settings
    if _is_traced((inputs, initial, initial_duration, portfolio_weights)):
        raise ValueError("smkov.check() needs concrete inputs. Call it outside jax.jit.")
    with jax.enable_x64(True), jax.ensure_compile_time_eval():
        states = tuple(model.state_space.states)
        distribution, start = concrete_start(states, initial, initial_duration)
        values = {name: _concrete_field_value(value, name) for name, value in inputs.items()}
        distribution.validate_for_model(states)
        initial_states = tuple(distribution.active_initial_states(states))
        individuals = _individuals(start, values, horizons)
        static = (probability, cashflows, cashflow_views, grid, threads, kernel, backend)

        def lower() -> Program:
            return lower_solve(model, initial_states, values, individuals, fields, *static)[0]

        known = (initial_states, individuals, fields.nodes, *static)
        program = cached_program(model, inputs_key(values), known, lower)
        structure = result_structure(program, np.float64, aggregate=aggregate)
    return SolveCheck(
        individuals=program.individuals,
        states=program.reachable,
        steps=grid.steps,
        times=grid.recorded_times,
        duration_limits={
            "intensity": grid.intensity_limit,
            "payment": grid.payment_limit,
            "probability": grid.probability_limit,
        },
        outputs=_outputs(structure),
    )


def _outputs(structure: jact.ModelResult[Any]) -> tuple[OutputSize, ...]:
    # Probabilities first, as in the result; flattening a dict would sort them after.
    leaves = [
        leaf
        for part in ({"probability": structure.probability}, {"cashflows": structure.cashflows})
        for leaf in jax.tree_util.tree_flatten_with_path(part)[0]
    ]
    return tuple(
        OutputSize(_name(path), tuple(leaf.shape), _BYTES_PER_VALUE * math.prod(leaf.shape))
        for path, leaf in leaves
    )


def _name(path: tuple[Any, ...]) -> str:
    keys = []
    for entry in path:
        key = getattr(entry, "key", getattr(entry, "name", getattr(entry, "idx", entry)))
        keys.append(str(key))
    return ".".join(keys)


def _size(count: int) -> str:
    if count < 1000:
        return f"{count} bytes"
    value = float(count)
    for unit in ("KB", "MB", "GB"):
        value /= 1000
        if round(value, 1) < 1000 or unit == "GB":
            break
    return f"{value:.1f} {unit}"
