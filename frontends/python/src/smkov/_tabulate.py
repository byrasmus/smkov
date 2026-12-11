"""Rates tabulated on a grid: any fitted model, evaluated once, as a native intensity."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ._frame import require_polars

Method = Literal["linear", "step"]
Extrapolate = Literal["error", "clamp", "linear"]
_METHODS = ("linear", "step")
_EXTRAPOLATE = ("error", "clamp", "linear")
_REPEATED_ROWS = 5  # rows evaluated twice to see that the model is deterministic


@dataclass(frozen=True)
class TableCheck:
    """How far a table is from its model between the knots, from ``smkov.tabulate()``.

    Attributes
    ----------
    points
        Number of points compared: midpoints between the knots of every number axis,
        combined with the levels of the factors.
    max_abs_error, max_rel_error, rmse
        The largest absolute and relative difference and the root mean square difference
        between the table and the model. The relative difference of a point where the model
        gives 0 is 0 if the table also gives 0, else infinity.
    worst
        The point with the largest absolute difference: its columns, ``model`` and ``table``.
    """

    points: int
    max_abs_error: float
    max_rel_error: float
    rmse: float
    worst: dict[str, Any]

    def __str__(self) -> str:
        where = ", ".join(f"{name}={value}" for name, value in self.worst.items())
        return (
            f"{self.points} midpoints: max abs error {self.max_abs_error:.3g}, "
            f"max rel error {self.max_rel_error:.3g}, rmse {self.rmse:.3g}\nworst: {where}"
        )


@dataclass(frozen=True, eq=False)
class RateTable:
    """Values on a grid, read as an intensity or payment that runs natively.

    Usually made by ``smkov.tabulate()``. Each column of ``grid`` is an axis of
    ``values``: numbers are knots that the table interpolates between, and text, booleans
    and Polars ``Enum`` columns are factors whose levels the table looks up.

    Parameters
    ----------
    grid
        Column name to knots or levels, in the order of the axes of ``values``. Knots are
        at least two finite, increasing numbers.
    values
        The value at every combination of the grid, with one axis per column.
    method
        ``"linear"`` interpolates between knots, ``"step"`` keeps the value of the knot at
        or below the point.
    extrapolate
        Outside the knots: ``"error"`` makes the value NaN, so a solve stops with the person,
        time and duration where it happened; ``"clamp"`` keeps the value at the nearest knot;
        ``"linear"`` extends the first and last segment.

    Attributes
    ----------
    check
        A ``TableCheck`` from ``smkov.tabulate()``, else None.

    Examples
    --------
    >>> import numpy as np, smkov
    >>> table = smkov.RateTable(
    ...     {"age": [20.0, 60.0, 100.0], "sex": ["female", "male"]},
    ...     np.array([[0.001, 0.002], [0.01, 0.02], [0.3, 0.4]]),
    ... )
    >>> def columns(t, d, *, age, sex):
    ...     return {"age": age[:, None] + t, "sex": sex[:, None]}
    >>> rate = table.intensity(columns)
    >>> male = table.encode("sex", ["male"])
    >>> round(float(rate(0.0, np.zeros((1, 1)), age=np.array([40.0]), sex=male)[0, 0]), 9)
    0.011
    """

    grid: Mapping[str, Any]
    values: np.ndarray
    method: Method = "linear"
    extrapolate: Extrapolate = "error"
    check: TableCheck | None = field(default=None, compare=False)
    _axes: tuple[_Axis, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"method must be 'linear' or 'step', got {self.method!r}.")
        if self.extrapolate not in _EXTRAPOLATE:
            raise ValueError(
                f"extrapolate must be 'error', 'clamp' or 'linear', got {self.extrapolate!r}."
            )
        if not isinstance(self.grid, Mapping) or not self.grid:
            raise ValueError("grid must map each column name to its knots or levels.")
        axes = tuple(_axis(name, knots) for name, knots in self.grid.items())
        values = np.array(self.values, dtype=np.float64, order="C")
        shape = tuple(len(axis.points) for axis in axes)
        if values.shape != shape:
            raise ValueError(
                f"values must have shape {shape}, one axis per grid column, got {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("values must be finite.")
        values.setflags(write=False)
        object.__setattr__(self, "grid", {axis.name: axis.points for axis in axes})
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_axes", axes)

    def encode(self, name: str, values: Any) -> np.ndarray:
        """The codes of a factor's values, for use as a solve input.

        ``intensity()`` reads a factor as these integer codes.

        Raises
        ------
        ValueError
            If ``name`` is not a factor of the table, or a value is not one of its levels.
        """
        for axis in self._axes:
            if axis.name == name and axis.factor:
                return axis.codes(values)
        raise ValueError(f"'{name}' is not a factor of this table.")

    def intensity(self, columns: Callable[..., Mapping[str, Any]]) -> Callable[..., jax.Array]:
        """The table as an intensity or payment of a JACT model.

        ``columns(t, d, **inputs)`` returns the value of every grid column, shaped like any
        other intensity: numbers for the number axes and the codes from ``encode()`` for
        the factors. A factor code that is not a level gives NaN. The engine translates
        the lookup to native code, and the same function also runs in JACT.
        """
        axes = self._axes
        values = self.values.ravel()
        strides = np.cumprod((1,) + tuple(len(axis.points) for axis in axes[:0:-1]))[::-1]
        method = self.method
        extrapolate = self.extrapolate

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            # Constants become arrays here, in the precision of the trace: the engine
            # traces in float64, whatever JAX's default is when intensity() is called.
            flat = jnp.asarray(values)
            given = columns(t, d, **inputs)
            missing = [axis.name for axis in axes if axis.name not in given]
            if missing:
                raise ValueError(f"columns() must return a value for {missing}.")
            index: Any = 0
            weights: list[tuple[Any, int]] = []  # weight of the upper knot, and its stride
            valid: Any = True
            for axis, stride in zip(axes, strides, strict=True):
                value = jnp.asarray(given[axis.name])
                if axis.factor:
                    code = jnp.floor(value)
                    valid = valid & (code == value) & (code >= 0) & (code < len(axis.points))
                    index = index + jnp.clip(code, 0, len(axis.points) - 1).astype(int) * stride
                    continue
                knots = axis.knots
                if extrapolate == "error":
                    valid = valid & (value >= knots[0]) & (value <= knots[-1])
                if method == "step":
                    lower = jnp.searchsorted(knots, value, side="right") - 1
                    index = index + jnp.clip(lower, 0, len(knots) - 1) * stride
                    continue
                lower = jnp.clip(
                    jnp.searchsorted(knots, value, side="right") - 1, 0, len(knots) - 2
                )
                left = knots[lower]
                upper = (value - left) / (knots[lower + 1] - left)
                if extrapolate != "linear":
                    upper = jnp.clip(upper, 0.0, 1.0)
                index = index + lower * stride
                weights.append((upper, stride))
            result: Any = 0.0
            for corner in itertools.product((0, 1), repeat=len(weights)):
                weight: Any = 1.0
                offset: Any = index
                for high, (upper, stride) in zip(corner, weights, strict=True):
                    weight = weight * (upper if high else 1.0 - upper)
                    offset = offset + high * stride
                result = result + weight * flat[offset]
            return jnp.where(valid, result, jnp.nan)

        return intensity


@dataclass(frozen=True)
class _Axis:
    name: str
    points: np.ndarray
    factor: bool

    @property
    def knots(self) -> jax.Array:
        return jnp.asarray(self.points)

    def codes(self, values: Any) -> np.ndarray:
        values = np.asarray(values, dtype=object).ravel()
        position = {level: code for code, level in enumerate(self.points.tolist())}
        unknown = [value for value in values.tolist() if value not in position]
        if unknown:
            raise ValueError(
                f"{self.name} has the levels {self.points.tolist()}, not {unknown[:3]}."
            )
        return np.array([position[value] for value in values.tolist()], dtype=np.int32)


def _axis(name: Any, points: Any) -> _Axis:
    if not isinstance(name, str) or not name:
        raise ValueError(f"grid column names must be text, got {name!r}.")
    categories = getattr(getattr(points, "dtype", None), "categories", None)
    if categories is not None:
        levels = np.asarray(categories, dtype=object)
        return _Axis(name, levels, factor=True)
    array = np.asarray(points)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"grid column '{name}' must be a non-empty list of knots or levels.")
    if array.dtype.kind in "OUSb":
        levels = np.asarray(list(dict.fromkeys(array.tolist())), dtype=object)
        if len(levels) != array.size:
            raise ValueError(f"grid column '{name}' repeats a level.")
        return _Axis(name, levels, factor=True)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"grid column '{name}' must hold numbers, text or categories.")
    knots = array.astype(np.float64)
    if knots.size < 2 or not np.isfinite(knots).all() or not (np.diff(knots) > 0).all():
        raise ValueError(f"grid column '{name}' must have at least two finite, increasing knots.")
    knots.setflags(write=False)
    return _Axis(name, knots, factor=False)


def tabulate(
    model: Any,
    grid: Mapping[str, Any],
    *,
    constants: Mapping[str, Any] | None = None,
    method: Method = "linear",
    extrapolate: Extrapolate = "error",
    nonnegative: bool = False,
    check: bool | int = True,
    tolerance: float | None = None,
) -> RateTable:
    """Evaluate any fitted model once on a grid, as a table that runs natively.

    Use it for a model that the engine cannot translate, such as a scikit-learn,
    LightGBM or XGBoost estimator in a pipeline or a function of a Polars table. The model
    is called once, on every combination of the grid, and never during a solve.

    Parameters
    ----------
    model
        An object with ``predict(frame)``, such as a fitted scikit-learn estimator, or a
        function of a Polars ``DataFrame``. Either returns one number per row.
    grid
        Column name to knots or levels; see ``RateTable``. The frame has these columns in
        this order, unless the model has ``feature_names_in_``, which sets the order.
    constants
        Columns with one value for every row, such as an exposure of 1.
    method, extrapolate
        As in ``RateTable``.
    nonnegative
        Replace negative predictions by 0, as for an intensity.
    check
        Compare the table with the model at up to 200 midpoints between the knots, or at
        the given number of them, and keep the result in ``RateTable.check``. ``False``
        skips the comparison.
    tolerance
        Raise if a midpoint differs from the model by more than this, both absolutely and
        relatively. Needs ``check``.

    Returns
    -------
    RateTable

    Raises
    ------
    ValueError
        For an invalid grid, a prediction that is not one finite number per row, a model
        that gives other predictions for the same rows, or a difference above
        ``tolerance``.

    Examples
    --------
    >>> import numpy as np, smkov
    >>> def mortality(frame):
    ...     male = np.where(frame["sex"] == "male", 1.2, 1.0)
    ...     return 1e-4 * np.exp(0.09 * frame["age"]) * male
    >>> grid = {"age": np.arange(20.0, 101.0), "sex": ["female", "male"]}
    >>> table = smkov.tabulate(mortality, grid)
    >>> table.check.points, round(table.check.max_rel_error, 5)  # cosh(0.09 / 2) - 1
    (160, 0.00101)
    """
    if type(nonnegative) is not bool:
        raise ValueError("nonnegative must be True or False.")
    if type(check) is not bool and (type(check) is not int or check < 1):
        raise ValueError("check must be True, False or a positive number of points.")
    if tolerance is not None:
        if not isinstance(tolerance, (int, float)) or not tolerance > 0 or math.isinf(tolerance):
            raise ValueError(f"tolerance must be a positive number, got {tolerance!r}.")
        if check is False:
            raise ValueError("tolerance needs check=True.")
    axes = tuple(_axis(name, points) for name, points in grid.items()) if grid else ()
    if not axes:
        raise ValueError("grid must map each column name to its knots or levels.")
    constants = dict(constants or {})
    clash = sorted(set(constants) & {axis.name for axis in axes})
    if clash:
        raise ValueError(f"{clash} are both grid columns and constants.")
    shape = tuple(len(axis.points) for axis in axes)
    rows = np.indices(shape).reshape(len(axes), -1)
    predict = _predictor(model, axes, constants)
    values = predict([axis.points[row] for axis, row in zip(axes, rows, strict=True)])
    repeated = rows[:, : min(_REPEATED_ROWS, rows.shape[1])]
    again = predict([axis.points[row] for axis, row in zip(axes, repeated, strict=True)])
    if not np.array_equal(again, values[: again.size]):
        raise ValueError(
            "The model gave other predictions for the same rows. smkov.tabulate() needs a "
            "deterministic model; fix its random state."
        )
    if nonnegative:
        values = np.maximum(values, 0.0)
    table = RateTable(
        {axis.name: axis.points for axis in axes},
        values.reshape(shape),
        method=method,
        extrapolate=extrapolate,
    )
    if check is False:
        return table
    result = _check(table, predict, 200 if check is True else check, nonnegative, tolerance)
    return RateTable(table.grid, table.values, method, extrapolate, check=result)


def _predictor(
    model: Any, axes: tuple[_Axis, ...], constants: dict[str, Any]
) -> Callable[[list[np.ndarray]], np.ndarray]:
    pl = require_polars("smkov.tabulate()")
    call = model.predict if hasattr(model, "predict") else model
    if not callable(call):
        raise ValueError("model must have predict() or be a function of a Polars DataFrame.")
    order = getattr(model, "feature_names_in_", None)

    def predict(columns: list[np.ndarray]) -> np.ndarray:
        data = {}
        for axis, column in zip(axes, columns, strict=True):
            if axis.factor:
                levels = axis.points.tolist()
                dtype = pl.Enum(levels) if all(isinstance(level, str) for level in levels) else None
                data[axis.name] = pl.Series(axis.name, column.tolist(), dtype=dtype)
            else:
                data[axis.name] = column
        frame = pl.DataFrame(data)
        if constants:
            frame = frame.with_columns(**{name: pl.lit(value) for name, value in constants.items()})
        if order is not None:
            missing = [name for name in order if name not in frame.columns]
            if missing:
                raise ValueError(
                    f"The model needs the columns {missing}; add them to grid or constants."
                )
            frame = frame.select(list(order))
        result = np.asarray(call(frame), dtype=np.float64).reshape(-1)
        if result.size != len(frame):
            raise ValueError(
                f"The model returned {result.size} values for {len(frame)} rows; it must "
                "return one number per row."
            )
        bad = np.flatnonzero(~np.isfinite(result))
        if bad.size:
            raise ValueError(
                f"The model returned {result[bad[0]]} at {frame.row(int(bad[0]), named=True)}."
            )
        return result

    return predict


def _check(
    table: RateTable,
    predict: Callable[[list[np.ndarray]], np.ndarray],
    limit: int,
    clip: bool,
    tolerance: float | None,
) -> TableCheck:
    axes = table._axes
    # The midpoints of every number axis with the levels of every factor. At a midpoint a
    # linear table is the mean of the corner values, and a step table the lower corner.
    sizes = tuple(len(axis.points) if axis.factor else len(axis.points) - 1 for axis in axes)
    total = math.prod(sizes)
    chosen = np.unique(np.linspace(0, total - 1, min(limit, total)).round().astype(np.int64))
    cells = np.unravel_index(chosen, sizes)
    columns = []
    corners: list[list[tuple[np.ndarray, float]]] = [[(np.zeros_like(chosen), 1.0)]]
    for axis, cell in zip(axes, cells, strict=True):
        if axis.factor:
            columns.append(axis.points[cell])
            corners.append([(cell, 1.0)])
        else:
            columns.append((axis.points[cell] + axis.points[cell + 1]) / 2)
            corner = [(cell, 1.0)] if table.method == "step" else [(cell, 0.5), (cell + 1, 0.5)]
            corners.append(corner)
    want = predict(columns)
    if clip:
        want = np.maximum(want, 0.0)
    got = np.zeros(chosen.size)
    for combination in itertools.product(*corners[1:]):
        weight = math.prod(part[1] for part in combination)
        got += weight * table.values[tuple(part[0] for part in combination)]
    error = np.abs(got - want)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(error == 0, 0.0, error / np.abs(want))

    def point(row: int) -> dict[str, Any]:
        where: dict[str, Any] = {
            axis.name: column[row].item() if hasattr(column[row], "item") else column[row]
            for axis, column in zip(axes, columns, strict=True)
        }
        return {**where, "model": float(want[row]), "table": float(got[row])}

    if tolerance is not None:
        far = np.flatnonzero((error > tolerance) & (relative > tolerance))
        if far.size:
            raise ValueError(
                f"The table differs from the model by more than tolerance={tolerance:g} at "
                f"{far.size} of {chosen.size} midpoints, such as {point(int(far[0]))}. Add "
                "knots there."
            )
    worst = point(int(np.argmax(error)))
    return TableCheck(
        points=int(chosen.size),
        max_abs_error=float(error.max()),
        max_rel_error=float(relative.max()),
        rmse=float(np.sqrt(np.mean(error**2))),
        worst=worst,
    )
