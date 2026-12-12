"""Lowering of a JACT solve to a program for the native engine."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

import jact
import jax
import jax.numpy as jnp
import numpy as np
from jact import cashflows as cf
from jact import probability as prob

from ._devices import SolveDevice
from ._interpreter import Captured, UnsupportedFunctionError, check_captured
from ._jact import FieldGraph, FieldRuntime, duration_width, normalise_views
from ._lowering import InputLayout, LoweredFunction, lower_function
from ._native import DURATION, INDIVIDUAL, TIME, BoundNative, NativeFunction, bind_native
from ._predict import BoundPredictor, bind_predictor
from ._probability_callback import callback_output
from ._table_input import Table
from ._xgboost import BoundForest

# Values of smkov::plan::Output, smkov::model::Kind and smkov::model::ViewType.
PROBABILITY_TYPES = {
    prob.StateProbability: 0,
    prob.DensityProbability: 1,
    prob.Density: 2,
    prob.PointMass: 3,
    prob.MarginalComponents: 4,
    prob.Tail: 5,
    prob.Full: 6,
}
COMPONENT_KINDS = {cf.StateRate: 0, cf.TransitionLump: 1, cf.ScheduledEvent: 2, cf.DurationEvent: 3}
VIEW_RAW_ALL, VIEW_RAW_ONE, VIEW_GROUP, VIEW_TOTAL, VIEW_BY_STATE, VIEW_BY_KIND = range(6)

Amount = float | LoweredFunction | BoundForest | BoundPredictor | BoundNative
EventSource = Callable[..., Any] | float


@dataclass(frozen=True)
class Grid:
    """The time and duration grid of a solve."""

    steps: int
    steps_per_unit: int
    record_every: int
    probability_limit: float | None
    intensity_limit: float | None
    payment_limit: float | None

    @property
    def intervals(self) -> int:
        return (self.steps - 1) // self.record_every + 1

    @property
    def recorded_times(self) -> np.ndarray:
        """The times of the probability records; the last one is the longest horizon."""
        steps = np.minimum(np.arange(self.intervals + 1) * self.record_every, self.steps)
        return steps / self.steps_per_unit

    @property
    def durations(self) -> int:
        return duration_width(self.probability_limit, self.steps_per_unit, self.steps)


@dataclass(frozen=True)
class Payment:
    state: str
    target: str | None
    amount: Amount
    event: int | None  # position in SolveArrays.events
    core: str | None
    weight: Amount


@dataclass(frozen=True)
class View:
    name: str
    type: int
    members: tuple[str, ...]
    terminal: bool
    weight: Amount


@dataclass(frozen=True)
class Program:
    """A solve whose functions are expressions; only the arrays are missing."""

    states: tuple[str, ...]
    reachable: tuple[str, ...]
    initial_states: tuple[str, ...]
    transitions: tuple[tuple[str, str, Amount], ...]
    components: tuple[tuple[str, int, tuple[Payment, ...]], ...]
    cores: tuple[tuple[str, Amount], ...]
    views: tuple[View, ...] | None
    probability: int | None
    callback: Callable[..., Any] | None  # a probability callback, run on `probability`
    events: tuple[tuple[int, str | None], ...]  # component and state, see event_sources()
    grid: Grid
    individuals: int
    input_names: tuple[str, ...]
    captured: int  # values of an outer trace, the last solve inputs
    threads: int
    kernel: str
    device: SolveDevice


@dataclass(frozen=True)
class SolveArrays:
    """The run-time values of a solve. Any of them may be traced by JAX.

    `inputs` are the leaves of the solve inputs, then the captured values, flattened.
    """

    inputs: tuple[Any, ...]
    masses: tuple[Any, ...]
    durations: tuple[Any, ...]
    events: tuple[Any, ...]


def event_sources(
    program: Program, cashflows: cf.CashflowDeclaration | None
) -> tuple[EventSource, ...]:
    """The event times and durations of a solve, in the order of SolveArrays.events.

    They come from the solve's own cashflows, because JAX calls them at every solve and a
    program can come from an earlier one.
    """
    if cashflows is None:
        return ()
    components = [component for _, component in cashflows.components]
    return tuple(_event_source(components[position], state) for position, state in program.events)


def _event_source(component: Any, state: str | None) -> EventSource:
    """The event time of a scheduled event, or the event duration of one in `state`."""
    # JACT types a number as any array-like value. An event time or duration is a real scalar.
    if state is None:
        assert isinstance(component, cf.ScheduledEvent)
        return cast(EventSource, component.when)
    assert isinstance(component, cf.DurationEvent)
    return cast(EventSource, component.at_durations[state])


# ---- lowering -------------------------------------------------------------------


class _Lowering:
    """Lowers the callables of one solve. Equal callables are traced once."""

    def __init__(
        self,
        inputs: dict[str, Any],
        layout: InputLayout,
        fields: FieldGraph,
        initial_states: tuple[str, ...],
        threads: int,
        grid: Grid,
    ) -> None:
        self.layout = layout
        self._grid = grid
        self._initial_states = initial_states
        self._inputs = inputs
        self._tree = jax.tree.structure(inputs)
        self._fields = fields
        self._threads = threads
        self._done: dict[tuple[int, str, bool], list[LoweredFunction]] = {}
        self.events: list[tuple[int, str | None]] = []
        self._event_ids: dict[Any, int] = {}
        self.captured = Captured(len(layout.shapes))

    def rate(self, function: Callable[..., Any], states: Iterable[str], label: str) -> Amount:
        """An intensity or payment that returns one value per individual and duration."""
        forest = getattr(function, "_smkov_forest", None)
        if forest is not None:
            model, baseline = forest
            try:
                return model._bind(self._inputs, self.layout.individuals, self._threads, baseline)
            except UnsupportedFunctionError as error:
                raise UnsupportedFunctionError(f"{label} {error}") from None
        if isinstance(function, NativeFunction):
            try:
                grid = (self._grid.steps / self._grid.steps_per_unit, 1 / self._grid.steps_per_unit)
                return bind_native(function, self._inputs, self.layout.individuals, grid)
            except UnsupportedFunctionError as error:
                raise UnsupportedFunctionError(f"{label} {error}") from None
        predictor = getattr(function, "_smkov_predictor", None)
        if predictor is not None:
            try:
                return bind_predictor(predictor, self._inputs, self.layout.individuals)
            except UnsupportedFunctionError as error:
                raise UnsupportedFunctionError(f"{label} {error}") from None

        def call(t, d, *leaves):
            return jnp.asarray(function(t, d, **self._fields_at(leaves, t, d)))[None]

        return self._lower(call, function, "rate", states, label)[0]

    def grouped_rate(
        self, function: Callable[..., Any], index: int, state: str, label: str
    ) -> Amount:
        """One transition of an intensity whose leading axis lists transitions."""

        def call(t, d, *leaves):
            return jnp.asarray(function(t, d, **self._fields_at(leaves, t, d)))

        rates = self._lower(call, function, "grouped", (state,), label)
        if index >= len(rates):
            raise ValueError(f"{label} needs output {index + 1}, but got {len(rates)} outputs.")
        return rates[index]

    def weight(self, value: Any, label: str) -> Amount:
        """A weight that depends on time and individual only."""
        if value is None:
            return 1.0
        if not callable(value):
            return float(value)

        def call(t, *leaves):
            return jnp.asarray(value(t, **self._fields_at(leaves, t)))[None]

        return self._lower(call, value, "weight", (), label)[0]

    def event(self, source: EventSource, where: tuple[int, str | None], label: str) -> int:
        key = id(source) if callable(source) else ("number", float(source))
        if key not in self._event_ids:
            if callable(source):
                self._check_event(source, label)
            self._event_ids[key] = len(self.events)
            self.events.append(where)
        return self._event_ids[key]

    def _check_event(self, source: Callable[..., Any], label: str) -> None:
        """JAX evaluates event times itself, but only of values that solve() received."""
        traced = jax.make_jaxpr(lambda inputs: source(**self._fields.input_only(inputs)))
        try:
            check_captured(traced(self._inputs).consts)
        except UnsupportedFunctionError as error:
            raise UnsupportedFunctionError(f"{label} {error}") from None

    def _fields_at(self, leaves: tuple[Any, ...], t: Any, d: Any = None) -> dict[str, Any]:
        inputs = jax.tree.unflatten(self._tree, leaves)
        context = ("time", "mid") if d is None else ("grid", "mid", None)
        return FieldRuntime(self._fields, inputs).resolve(context, t, d)

    def _lower(
        self,
        call: Callable[..., Any],
        function: Callable[..., Any],
        form: str,
        states: Iterable[str],
        label: str,
    ) -> list[LoweredFunction]:
        # The mass that starts in a state has a duration per individual.
        point_mass = any(state in self._initial_states for state in states)
        key = (id(function), form, point_mass)
        if key not in self._done:
            try:
                self._done[key] = lower_function(
                    call,
                    self.layout,
                    uses_duration=form != "weight",
                    point_mass=point_mass,
                    captured=self.captured,
                )
            except UnsupportedFunctionError as error:
                raise UnsupportedFunctionError(f"{label} {error}") from error.__cause__
        return self._done[key]


def lower_solve(
    model: jact.Model,
    initial_states: tuple[str, ...],
    inputs: dict[str, Any],
    individuals: int,
    fields: FieldGraph,
    probability: Any,
    cashflows: cf.CashflowDeclaration | None,
    cashflow_views: Mapping[str, cf.CashflowView] | None,
    grid: Grid,
    threads: int,
    kernel: str,
    device: SolveDevice,
) -> tuple[Program, tuple[Any, ...]]:
    """Lower every function of a solve, or raise UnsupportedFunctionError.

    Also returns the floats of an outer trace that the functions closed over. A solve
    passes them after its inputs, flattened.
    """
    reachable = model.reduce(initial_states).reachable_states
    callback = None
    if probability is not None and type(probability) not in PROBABILITY_TYPES:
        callback = probability
        limited = grid.probability_limit is not None
        probability = callback_output(callback, reachable, initial_states, limited, grid.durations)
    paths = jax.tree_util.tree_flatten_with_path(inputs)[0]
    leaves = [leaf for _, leaf in paths]
    layout = InputLayout(
        tuple(jnp.shape(leaf) for leaf in leaves),
        tuple(jnp.result_type(leaf) for leaf in leaves),
        individuals,
        grid.durations,
        frozenset(
            position
            for position, (path, _) in enumerate(paths)
            if isinstance(inputs[path[0].key], Table)
        ),
    )
    lowering = _Lowering(inputs, layout, fields, initial_states, threads, grid)
    program = Program(
        states=tuple(model.state_space.states),
        reachable=reachable,
        initial_states=initial_states,
        transitions=_lower_transitions(lowering, model, reachable),
        components=(),
        cores=(),
        views=None,
        probability=None if probability is None else PROBABILITY_TYPES[type(probability)],
        callback=callback,
        events=(),
        grid=grid,
        individuals=individuals,
        input_names=tuple(_input_name(path) for path, _ in paths),
        captured=0,
        threads=threads,
        kernel=kernel,
        device=device,
    )
    if cashflows is not None:
        program = _lower_cashflows(lowering, program, cashflows, cashflow_views)
    captured = tuple(lowering.captured.values)
    names = (f"captured value {index}" for index in range(1, len(captured) + 1))
    program = replace(program, input_names=(*program.input_names, *names), captured=len(captured))
    return program, captured


def _lower_cashflows(
    lowering: _Lowering,
    program: Program,
    cashflows: cf.CashflowDeclaration,
    cashflow_views: Mapping[str, cf.CashflowView] | None,
) -> Program:
    components = tuple(
        (
            name,
            COMPONENT_KINDS[type(component)],
            _lower_payments(lowering, position, name, component, program),
        )
        for position, (name, component) in enumerate(cashflows.components)
    )
    used: dict[str | None, set[str]] = {}
    for _, _, payments in components:
        for payment in payments:
            used.setdefault(payment.core, set()).add(payment.state)
    cores = tuple(
        (name, lowering.rate(function, used[name], f"The payment core '{name}'"))
        for name, function in cashflows.cores.items()
        if name in used
    )
    views = tuple(
        _lower_view(lowering, name, view)
        for name, view in normalise_views(cashflows, cashflow_views)
    )
    return replace(
        program,
        components=components,
        cores=cores,
        views=views,
        events=tuple(lowering.events),
    )


# The axes of a leaf of a lowered function.
LEAF_AXES = {"column": "individual", "t": "time", "d": "duration"}


def function_reports(program: Program) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Each function of a solve: its name, how it is evaluated and the axes it varies over.

    Numbers are not functions and are left out.
    """
    amounts: list[tuple[str, Amount]] = [
        (f"{source} -> {target}", rate) for source, target, rate in program.transitions
    ]
    for name, _, payments in program.components:
        for payment in payments:
            where = payment.state
            if payment.target is not None:
                where += f" -> {payment.target}"
            amounts.append((f"{name} in {where}", payment.amount))
            amounts.append((f"weight of {name} in {where}", payment.weight))
    amounts += [(f"core {name}", amount) for name, amount in program.cores]
    amounts += [(f"weight of view {view.name}", view.weight) for view in program.views or ()]
    return tuple(
        (name, *_evaluation(amount)) for name, amount in amounts if not isinstance(amount, float)
    )


def _evaluation(amount: Amount) -> tuple[str, tuple[str, ...]]:
    if isinstance(amount, BoundPredictor):
        return "predict", ("individual", "time", "duration")
    if isinstance(amount, BoundForest):
        return "xgboost", ("individual",)
    if isinstance(amount, BoundNative):
        names = {INDIVIDUAL: "individual", TIME: "time", DURATION: "duration"}
        evaluation = "c++ in parts" if amount.parts else "c++"
        return evaluation, tuple(name for bit, name in names.items() if amount.axes & bit)
    assert isinstance(amount, LoweredFunction)
    found = {LEAF_AXES.get(node.leaf[0]) for node in amount.nodes if node.op == "leaf"}
    axes = tuple(axis for axis in LEAF_AXES.values() if axis in found)
    if amount.nodes[-1].op == "const":
        return "constant", axes
    return ("machine code" if amount.is_machine_code else "bytecode"), axes


def _input_name(path: tuple[Any, ...]) -> str:
    return f"{path[0].key}{jax.tree_util.keystr(path[1:])}"


def _lower_transitions(
    lowering: _Lowering, model: jact.Model, reachable: tuple[str, ...]
) -> tuple[tuple[str, str, Amount], ...]:
    transitions = []
    for source, target in sorted(model.state_space.transitions):
        rate: Amount = 0.0
        if source in reachable:
            info = model.info(source, target)
            label = f"The intensity '{source} -> {target}'"
            if info.index is None:
                rate = lowering.rate(info.callable, (source,), label)
            else:
                rate = lowering.grouped_rate(info.callable, info.index, source, label)
        transitions.append((source, target, rate))
    return tuple(transitions)


def _lower_payments(
    lowering: _Lowering,
    position: int,
    name: str,
    component: cf.CashflowComponent,
    program: Program,
) -> tuple[Payment, ...]:
    payments = []
    for where, amount in component.payments.items():
        state, target = where if isinstance(where, tuple) else (where, None)
        label = f"The payment of '{name}' in '{state}'"
        event = None
        if isinstance(component, cf.ScheduledEvent):
            source = _event_source(component, None)
            event = lowering.event(source, (position, None), f"The event time of '{name}'")
        elif isinstance(component, cf.DurationEvent):
            event = lowering.event(
                _event_source(component, state),
                (position, state),
                f"The event duration of '{name}' in '{state}'",
            )
        value: Amount = 0.0
        weight: Amount = 1.0
        core = None
        if isinstance(amount, cf.Scaled):
            core = amount.core
            weight = lowering.weight(amount.weight, f"{label} has a weight that")
        elif state in program.reachable:
            value = lowering.rate(amount, (state,), label)
        payments.append(Payment(state, target, value, event, core, weight))
    return tuple(payments)


def _lower_view(lowering: _Lowering, name: str, view: cf.CashflowView) -> View:
    members: tuple[str, ...] = ()
    if isinstance(view, cf.Raw):
        view_type = VIEW_RAW_ALL if view.name is None else VIEW_RAW_ONE
        members = () if view.name is None else (view.name,)
    elif isinstance(view, cf.Group):
        view_type = VIEW_GROUP
        members = tuple(view.members)
    else:
        types = {cf.Total: VIEW_TOTAL, cf.ByState: VIEW_BY_STATE, cf.ByKind: VIEW_BY_KIND}
        view_type = types[type(view)]
    weight = lowering.weight(view.weight, f"The weight of the view '{name}'")
    return View(name, view_type, members, view.terminal, weight)
