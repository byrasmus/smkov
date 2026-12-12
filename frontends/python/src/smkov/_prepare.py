"""Prepare repeated projections on a fixed model, grid and input schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import jact
import jax
from jact.cashflows import CashflowDeclaration, CashflowView
from jact.probability import StateProbability

from ._devices import SolveDevice
from ._execution import prepare_program, run_program
from ._jact import FieldGraph, check_positive_integer
from ._program import EventSource, Program, event_sources, lower_solve
from ._program_cache import inputs_key
from ._solve import (
    _arrays,
    _concrete_field_value,
    _individuals,
    _is_traced,
    _portfolio_weights,
    checked_settings,
    concrete_start,
)


@dataclass(frozen=True, repr=False, eq=False)
class PreparedProjection:
    """An in-process projection made by :func:`smkov.prepare`. Call ``solve`` with fresh inputs."""

    _program: Program
    _plan: Any = field(repr=False)
    _fields: FieldGraph
    _events: tuple[EventSource, ...]
    _schema: Any
    _initial: str | None
    _aggregate: bool

    def solve(
        self,
        *,
        initial: Any = None,
        initial_duration: Any = 0.0,
        portfolio_weights: Any = None,
        **inputs: Any,
    ) -> jact.ModelResult[Any]:
        """Project fresh inputs with the prepared names, shapes, types and starting states.

        If preparation used a state name, it is the default ``initial``. Supply
        ``initial`` on each call when preparation used an initial distribution
        or state indices. Initial durations default to zero. Portfolio weights
        can be supplied when ``aggregate=True`` was used at preparation.
        """
        if initial is None:
            initial = self._initial
        if initial is None:
            raise ValueError("Pass initial= with the starting distribution for this projection.")
        if _is_traced((inputs, initial, initial_duration, portfolio_weights)):
            raise ValueError(
                "A prepared projection takes concrete inputs. Use smkov.solve() in JAX traces."
            )
        program = self._program
        with jax.enable_x64(True), jax.ensure_compile_time_eval():
            values = {name: _concrete_field_value(value, name) for name, value in inputs.items()}
            if inputs_key(values) != self._schema:
                raise ValueError("Inputs must have the names, shapes and types given to prepare().")
            if isinstance(initial, str) and initial == self._initial:
                _, start = concrete_start(program.states, initial, initial_duration)
            else:
                distribution, start = concrete_start(program.states, initial, initial_duration)
                distribution.validate_for_model(program.states)
                if (
                    tuple(distribution.active_initial_states(program.states))
                    != program.initial_states
                ):
                    raise ValueError("Starting states must match the states given to prepare().")
            if start.batch_size not in (None, program.individuals):
                raise ValueError(
                    f"The initial distribution must match the {program.individuals} "
                    "individuals in prepare()."
                )
            return run_program(
                program,
                _arrays(start, values, self._fields, self._events),
                portfolio_weights=_portfolio_weights(self._aggregate, portfolio_weights),
                prepared_plan=self._plan,
            )


def prepare(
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
    kernel: str = "auto",
    device: str = "auto",
    gpu_device: int | None = None,
    gpu_precision: str = "float64",
    gpu_max_chunk: int = 0,
    gpu_fallback: bool = True,
    aggregate: bool = False,
    **inputs: Any,
) -> PreparedProjection:
    """Plan a projection without solving it, then use ``prepared.solve(**inputs)``.

    Options have the meanings of :func:`smkov.solve`. Pass a shared integer horizon
    and representative inputs to define their names, shapes and types. The initial
    distribution defines the starting states and can also define the batch size.
    Pass fresh data, initial durations and (if applicable) initial masses to
    ``prepared.solve()``. Use :func:`smkov.solve` for JAX transformations.

    The returned object is reusable in this process. Kernel selection and caching
    follow the same rules as for :func:`smkov.solve` when the projection runs.
    """
    check_positive_integer("horizon", horizon)
    if _is_traced((inputs, initial, initial_duration)):
        raise ValueError("prepare() takes concrete inputs outside JAX traces.")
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
        kernel,
        SolveDevice.checked(device, gpu_device, gpu_precision, gpu_max_chunk, gpu_fallback),
        aggregate,
        None,
        inputs,
    )
    with jax.enable_x64(True), jax.ensure_compile_time_eval():
        states = tuple(model.state_space.states)
        distribution, start = concrete_start(states, initial, initial_duration)
        distribution.validate_for_model(states)
        values = {name: _concrete_field_value(value, name) for name, value in inputs.items()}
        program, _ = lower_solve(
            model,
            tuple(distribution.active_initial_states(states)),
            values,
            _individuals(start, values, None),
            settings.fields,
            probability,
            cashflows,
            cashflow_views,
            settings.grid,
            settings.threads,
            kernel,
            settings.backend,
        )
        events = event_sources(program, cashflows)
        plan = prepare_program(program, _arrays(start, values, settings.fields, events))
        return PreparedProjection(
            program,
            plan,
            settings.fields,
            events,
            inputs_key(values),
            initial if isinstance(initial, str) else None,
            aggregate,
        )
