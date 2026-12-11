"""smkov.to_frame(): the arrays of a solve as one long Polars table."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from numbers import Integral, Real
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

import jact
import numpy as np
from jact import probability as prob

from . import _core
from ._execution import ResultGrid, result_grid
from ._program import PROBABILITY_TYPES

if TYPE_CHECKING:
    import polars as pl


def to_frame(
    result: jact.ModelResult[Any],
    what: Literal["probability", "cashflows"] | None = None,
    *,
    view: str | Iterable[str] | None = None,
    component: str | Iterable[str] | None = None,
    time: float | Iterable[float] | None = None,
    duration: float | Iterable[float] | None = None,
    state: str | Iterable[str] | None = None,
    person: int | Iterable[int] | None = None,
    start: float | None = None,
    end: float | None = None,
    portfolio: bool | None = None,
    weights: float | Iterable[float] | np.ndarray | None = None,
) -> pl.DataFrame:
    """A result of ``smkov.solve()`` as one long table, per person or summed over the portfolio.

    This is the usual way to export a projection, plot it or join it to other tables. The
    native engine writes the columns, so selections never copy the whole result. It needs
    Polars: ``pip install "smkov[polars]"``.

    Parameters
    ----------
    result
        A result of ``smkov.solve()`` that ran outside ``jax.jit``. The table reads its
        recording times and horizons, which a JACT result does not carry.
    what
        ``"probability"`` or ``"cashflows"``. By default the probabilities when the solve
        recorded them, otherwise the cashflows.
    view
        With ``what="cashflows"``: the names of the views to include. By default all.
    component
        With ``what="cashflows"``: the names of the components to include. A view with one
        array, such as ``Total()``, is one component with the name of the view.
    time
        With ``what="probability"``: recording times to include, compared in grid steps.
    duration
        With ``Density()``, ``PointMass()``, ``Tail()`` or ``Full()``: durations to include,
        compared in grid steps. By default all nonzero entries are returned.
    state
        With ``what="probability"``: names of the states to include.
    person
        Zero-based positions of the people to include. By default everyone.
    start, end
        With ``what="cashflows"``: keep the intervals that begin at ``start`` or later and end
        at ``end`` or earlier, compared in grid steps. A terminal view covers 0 to the horizon.
    portfolio
        Sum over the people. The default is True when ``weights`` are given.
    weights
        A finite weight, or one per person. Each person's values are multiplied by it.

    Returns
    -------
    polars.DataFrame
        Probabilities: ``time``, ``person``, ``state`` and ``probability``, or ``time``,
        ``state`` and ``expected`` for the portfolio. Probabilities after a person's horizon
        are NaN and add nothing to a portfolio. Duration outputs add a ``duration`` column
        and omit zero probabilities and rows past each person's horizon.
        ``MarginalComponents()`` gives separate ``density`` and ``point_mass`` columns.
        Cashflows: ``view``, ``component``, ``start``,
        ``end``, ``person`` and ``value``, without ``person`` for the portfolio. ``person`` is
        the zero-based position, and ``state``, ``view`` and ``component`` are categorical.

    Raises
    ------
    ImportError
        Without Polars.
    ValueError
        For a result that ``smkov.solve()`` did not return outside ``jax.jit``, an unknown view,
        component or state, a time that is not recorded, an invalid person, duration, interval
        or weight, a selection that does not belong to ``what``, or aggregated point masses
        with several initial durations in the same state. For those masses, solve per person
        and pass ``portfolio=True`` to combine the table by duration.

    Examples
    --------
    >>> import jact
    >>> from jact import cashflows as cf
    >>> import smkov
    >>> space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    >>> model = space.build(transitions={("alive", "dead"): lambda t, d, **_: 0.1})
    >>> pension = space.cashflows({"pension": cf.StateRate({"alive": lambda t, d, **_: 1000.0})})
    >>> result = smkov.solve(
    ...     model, "alive", horizon=2, steps_per_unit=12, record_every=12,
    ...     cashflows=pension, cashflow_views={"yearly": cf.Total()},
    ... )
    >>> smkov.to_frame(result, state="alive")["probability"].round(6).to_list()
    [1.0, 0.904837, 0.818731]
    >>> smkov.to_frame(result, "cashflows", weights=10)["value"].round(2).to_list()
    [9516.23, 8610.64]
    """
    pl = require_polars("smkov.to_frame()")
    if not isinstance(result, jact.ModelResult):
        raise TypeError("to_frame() takes a result of smkov.solve().")
    grid = result_grid(result)
    if grid is None:
        raise ValueError(
            "to_frame() needs a result of smkov.solve() that ran outside jax.jit; "
            "this result has no recording times."
        )
    if what is None:
        what = "probability" if result.probability is not None else "cashflows"
    if what not in ("probability", "cashflows"):
        raise ValueError(f"what must be 'probability' or 'cashflows', got {what!r}.")
    if portfolio is None:
        portfolio = weights is not None
    if type(portfolio) is not bool:
        raise ValueError("portfolio must be True or False.")
    count = _people_count(result)
    chosen_weights = _weights(weights, count)
    chosen_people = _people(person, count, grid)
    if what == "probability":
        for name, value in (("view", view), ("component", component)):
            if value is not None:
                raise ValueError(f"{name} selects cashflows; use it with what='cashflows'.")
        if start is not None or end is not None:
            raise ValueError("start and end select cashflow intervals; use time= instead.")
        for_duration = grid.probability in (
            PROBABILITY_TYPES[prob.Density],
            PROBABILITY_TYPES[prob.PointMass],
            PROBABILITY_TYPES[prob.Tail],
            PROBABILITY_TYPES[prob.Full],
        )
        states = tuple(result.states)
        selected = _state_codes(_names(state, "state"), states)
        times = np.empty(0) if time is None else _finite_values(time, "time")
        axes = (
            np.ascontiguousarray(grid.times, dtype=np.float64),
            times,
            float(grid.steps_per_unit),
            count,
            len(states),
        )
        if for_duration:
            wanted = np.empty(0) if duration is None else _finite_values(duration, "duration")
            return _duration_frame(
                pl, result, grid, axes, wanted, chosen_people, selected, portfolio, chosen_weights
            )
        if duration is not None:
            raise ValueError("duration requires Density(), PointMass(), Tail() or Full().")
        return _probability_frame(
            pl, result, grid, axes, chosen_people, selected, portfolio, chosen_weights
        )
    for name, value in (("time", time), ("state", state), ("duration", duration)):
        if value is not None:
            raise ValueError(f"{name} selects probabilities; use it with what='probability'.")
    return _cashflow_frame(
        pl,
        result,
        grid,
        _names(view, "view"),
        _names(component, "component"),
        (_bound(start, "start"), _bound(end, "end")),
        chosen_people,
        portfolio,
        chosen_weights,
    )


def _probability_frame(
    pl: Any,
    result: jact.ModelResult[Any],
    grid: ResultGrid,
    axes: tuple[np.ndarray, np.ndarray, float, int, int],
    people: np.ndarray,
    selected: np.ndarray,
    portfolio: bool,
    weights: np.ndarray | None,
) -> pl.DataFrame:
    values = result.probability
    has_components = grid.probability == PROBABILITY_TYPES[prob.MarginalComponents]
    points = ()
    if has_components:
        points = _point_columns(values["point_mass"], result.states)
        values = values["density"]
    if not isinstance(values, np.ndarray) or values.ndim != 3:
        raise ValueError(
            "to_frame() needs a (time, person, state) probability array, as from "
            "StateProbability() or DensityProbability(). Read custom outputs from the result."
        )
    states = tuple(result.states)
    native_total = portfolio and not has_components
    times, person, codes, value, point = _core.state_frame(
        *axes, _fortran(values), weights, native_total, people, selected, points
    )
    columns: dict[str, Any] = {"time": np.asarray(times)}
    if person is not None:
        columns["person"] = np.frombuffer(person, dtype=np.int32).astype(np.intp)
    columns["state"] = _enum(pl, "state", states, np.frombuffer(codes, np.int32))
    if has_components:
        columns.update({"density": np.asarray(value), "point_mass": np.asarray(point)})
        frame = pl.DataFrame(columns)
        if portfolio:
            return frame.group_by("time", "state", maintain_order=True).agg(
                pl.col("density", "point_mass").fill_nan(0).sum()
            )
        return frame
    columns["expected" if native_total else "probability"] = np.asarray(value)
    return pl.DataFrame(columns)


def _point_columns(points: Mapping[str, np.ndarray], states: Iterable[str]) -> tuple[Any, ...]:
    return tuple(_fortran(points[state]) if state in points else None for state in states)


def _duration_frame(
    pl: Any,
    result: jact.ModelResult[Any],
    grid: ResultGrid,
    axes: tuple[np.ndarray, np.ndarray, float, int, int],
    wanted: np.ndarray,
    people: np.ndarray,
    selected: np.ndarray,
    portfolio: bool,
    weights: np.ndarray | None,
) -> pl.DataFrame:
    kind = grid.probability
    values = result.probability
    density = tail = points = None
    if kind == PROBABILITY_TYPES[prob.Density]:
        density = values
    elif kind == PROBABILITY_TYPES[prob.PointMass]:
        points = values
    elif kind == PROBABILITY_TYPES[prob.Tail]:
        if grid.tail_duration is not None:
            tail = values["mass"]
    else:
        density, points = values["density"], values["point_mass"]
        if "tail" in values:
            tail = values["tail"]["mass"]
    states = tuple(result.states)
    point_columns = starts = ()
    if points is not None:
        chosen = set(states if selected.size == 0 else (states[index] for index in selected))
        starts = tuple(grid.point_starts.get(state) for state in states)
        for state in points.keys() & chosen:
            if grid.point_starts[state] is None:
                raise ValueError(
                    f"State {state!r} has several initial durations in the aggregated solve. "
                    "Solve per person and use to_frame(portfolio=True)."
                )
        point_columns = _point_columns(
            {state: array for state, array in points.items() if state in chosen}, states
        )
    time, person, codes, duration, value = _core.duration_frame(
        *axes[:2],
        wanted,
        *axes[2:],
        0 if density is None else density.shape[3],
        None if density is None else _fortran(density),
        None if tail is None else _fortran(tail),
        grid.tail_duration,
        point_columns,
        starts,
        people,
        selected,
    )
    person = np.frombuffer(person, dtype=np.int32)
    values = np.asarray(value)
    if weights is not None:
        values = values * (weights[0] if weights.size == 1 else weights[person])
    columns: dict[str, np.ndarray | pl.Series] = {
        "time": np.asarray(time),
        "duration": np.asarray(duration),
    }
    if not grid.aggregated and not portfolio:
        columns["person"] = person.astype(np.intp)
    columns["state"] = _enum(pl, "state", states, np.frombuffer(codes, np.int32))
    columns["expected" if portfolio else "probability"] = values
    frame = pl.DataFrame(columns)
    if portfolio and not grid.aggregated:
        return frame.group_by("time", "duration", "state", maintain_order=True).agg(
            pl.col("expected").sum()
        )
    return frame


def _cashflow_frame(
    pl: Any,
    result: jact.ModelResult[Any],
    grid: ResultGrid,
    views: tuple[str, ...] | None,
    components: tuple[str, ...] | None,
    bounds: tuple[float | None, float | None],
    people: np.ndarray,
    portfolio: bool,
    weights: np.ndarray | None,
) -> pl.DataFrame:
    if not result.cashflows:
        raise ValueError("The solve has no cashflows; pass cashflows= to smkov.solve().")
    available = tuple(result.cashflows)
    for name in views or ():
        if name not in available:
            raise ValueError(f"Unknown view {name!r}; the solve has {', '.join(available)}.")
    leaves: list[tuple[str, str, np.ndarray]] = []
    known: list[str] = []
    for view_name in views or available:
        value = result.cashflows[view_name]
        parts = value.items() if isinstance(value, Mapping) else ((view_name, value),)
        for component_name, array in parts:
            known.append(component_name)
            if components is None or component_name in components:
                leaves.append((view_name, component_name, np.asarray(array)))
    for name in components or ():
        if name not in known:
            raise ValueError(
                f"Unknown component {name!r}; the views have {', '.join(dict.fromkeys(known))}."
            )
    horizons = grid.horizons
    if grid.aggregated and horizons.size > 1:
        horizons = horizons.max(keepdims=True)
    codes, person, start, end, value = _core.cashflow_frame(
        np.ascontiguousarray(grid.times, dtype=np.float64),
        np.ascontiguousarray(horizons, dtype=np.float64),
        float(grid.steps_per_unit),
        _people_count(result),
        tuple(_fortran(array) for _, _, array in leaves),
        tuple(array.ndim == 2 for _, _, array in leaves),
        weights,
        portfolio,
        *bounds,
        people,
    )
    leaf = np.frombuffer(codes, dtype=np.int32)
    view_names = tuple(dict.fromkeys(view for view, _, _ in leaves))
    component_names = tuple(dict.fromkeys(component for _, component, _ in leaves))
    view_codes = np.array([view_names.index(view) for view, _, _ in leaves], dtype=np.int32)
    component_codes = np.array(
        [component_names.index(component) for _, component, _ in leaves], dtype=np.int32
    )
    columns: dict[str, Any] = {
        "view": _enum(pl, "view", view_names, view_codes[leaf]),
        "component": _enum(pl, "component", component_names, component_codes[leaf]),
        "start": np.asarray(start),
        "end": np.asarray(end),
    }
    if person is not None:
        columns["person"] = np.frombuffer(person, dtype=np.int32).astype(np.intp)
    columns["value"] = np.asarray(value)
    return pl.DataFrame(columns)


def _enum(pl: Any, name: str, levels: tuple[str, ...], codes: np.ndarray) -> pl.Series:
    return pl.Series(name, levels, dtype=pl.Enum(levels)).gather(codes)


# ---- arguments ------------------------------------------------------------------


def require_polars(caller: str) -> ModuleType:
    """Load Polars when a caller needs tabular input or output."""
    try:
        import polars
    except ImportError as error:
        raise ImportError(
            f'{caller} needs Polars. Install it with pip install "smkov[polars]".'
        ) from error
    return polars


def _people_count(result: jact.ModelResult[Any]) -> int:
    # Cashflows end on the person axis, probabilities have it second.
    for leaf in _arrays(result.cashflows):
        return leaf.shape[-1]
    for leaf in _arrays(result.probability):
        if leaf.ndim >= 2:
            return leaf.shape[1]
    raise ValueError("The result has no arrays to tabulate.")


def _arrays(tree: Any) -> list[np.ndarray]:
    if tree is None:
        return []
    if isinstance(tree, Mapping):
        return [array for value in tree.values() for array in _arrays(value)]
    return [np.asarray(tree)]


def _fortran(array: np.ndarray) -> np.ndarray:
    """The values in the column-major order of the engine; no copy for its own arrays."""
    return np.ravel(np.asarray(array, dtype=np.float64), order="F")


def _names(value: Any, name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    names = (value,) if isinstance(value, str) else tuple(value)
    if not names or not all(isinstance(item, str) for item in names):
        raise ValueError(f"{name} must be a name or names.")
    return tuple(dict.fromkeys(names))


def _state_codes(names: tuple[str, ...] | None, states: tuple[str, ...]) -> np.ndarray:
    if names is None:
        return np.empty(0, dtype=np.int32)
    for name in names:
        if name not in states:
            raise ValueError(f"Unknown state {name!r}; the result has {', '.join(states)}.")
    return np.array([states.index(name) for name in names], dtype=np.int32)


def _finite_values(value: Any, name: str) -> np.ndarray:
    if isinstance(value, Iterator):
        value = tuple(value)
    values = np.atleast_1d(np.asarray(value))
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be one or more finite numbers.")
    with np.errstate(over="ignore"):
        values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be one or more finite numbers.")
    if name == "duration" and (values < 0).any():
        raise ValueError("duration must be non-negative.")
    return values


def _people(person: Any, count: int, grid: ResultGrid) -> np.ndarray:
    if person is None:
        return np.empty(0, dtype=np.int32)
    values = np.atleast_1d(np.asarray(person))
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu":
        raise ValueError("person must be one or more zero-based integer positions.")
    if np.any(values < 0) or np.any(values >= count):
        note = ", the one column of an aggregated result" if grid.aggregated else ""
        raise ValueError(f"person must be positions from 0 to {count - 1}{note}.")
    return np.array(list(dict.fromkeys(values.tolist())), dtype=np.int32)


def _weights(weights: Any, count: int) -> np.ndarray | None:
    if weights is None:
        return None
    if isinstance(weights, bool):
        raise ValueError("weights must be numbers, not True or False.")
    values = np.atleast_1d(np.asarray(weights))
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError("weights must be a number or one number per person.")
    if values.size not in (1, count):
        raise ValueError(f"weights must have length 1 or {count} (one per person).")
    values = values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("weights must be finite.")
    return np.ascontiguousarray(values)


def _bound(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (Integral, Real)):
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return float(value)
