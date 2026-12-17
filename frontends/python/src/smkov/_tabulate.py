"""Rates tabulated on a grid: any fitted model, evaluated once, as a native intensity."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from . import _core
from ._frame import require_polars

if TYPE_CHECKING:
    import polars as pl

Method = Literal["linear", "step"]
Continuity = Literal["right", "left"]
Extrapolate = Literal["error", "clamp", "linear", "zero"]
_METHODS = ("linear", "step")
_CONTINUITY = ("right", "left")
_EXTRAPOLATE = ("error", "clamp", "linear", "zero")
_REPEATED_ROWS = 5  # rows evaluated twice to see that the model is deterministic


@dataclass(frozen=True)
class TableCheck:
    """How far a table is from its model, from ``tabulate()`` or ``RateTable.compare()``.

    Attributes
    ----------
    points
        Number of points compared.
    max_abs_error, max_rel_error, rmse
        The largest absolute and relative difference and the root mean square difference
        between the table and the model. Relative error divides by the absolute model
        prediction with a minimum denominator of 1e-12.
    max_combined_error
        The largest of the per-point minima of absolute and relative error.
    worst
        The point with the largest absolute difference: its columns, ``model`` and ``table``.
    """

    points: int
    max_abs_error: float
    max_rel_error: float
    rmse: float
    worst: dict[str, Any]
    max_combined_error: float = math.nan

    def __str__(self) -> str:
        where = ", ".join(f"{name}={value}" for name, value in self.worst.items())
        return (
            f"{self.points} points: max abs error {self.max_abs_error:.3g}, "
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
        or below the point by default.
    extrapolate
        Outside the knots: ``"error"`` makes the value NaN, so a solve stops with the person,
        time and duration where it happened; ``"clamp"`` keeps the value at the nearest knot;
        ``"linear"`` extends the first and last segment; ``"zero"`` returns zero.
    continuity
        For ``"step"``, ``"right"`` uses the lower knot and ``"left"`` the upper knot
        between knots. Both use the value at an exact knot. Each of ``method``,
        ``extrapolate`` and ``continuity`` can be a string for all numeric axes or a
        mapping from numeric axis names to options, with defaults on unspecified axes.
    missing
        Optional finite numeric fallback returned when a factor level or code is not
        present in the table. When ``None`` (default), unknown factor levels raise in
        ``encode()`` / ``predict()`` and invalid codes evaluate to NaN.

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
    method: Method | Mapping[str, Method] = "linear"
    extrapolate: Extrapolate | Mapping[str, Extrapolate] = "error"
    check: TableCheck | None = field(default=None, compare=False)
    continuity: Continuity | Mapping[str, Continuity] = field(default="right", kw_only=True)
    missing: float | None = field(default=None, kw_only=True)
    _axes: tuple[_Axis, ...] = field(init=False, repr=False, compare=False)
    _options: tuple[tuple[str, str, str], ...] = field(init=False, repr=False)
    _constants: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _nonnegative: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.grid, Mapping) or not self.grid:
            raise ValueError("grid must map each column name to its knots or levels.")
        axes = tuple(_axis(name, knots) for name, knots in self.grid.items())
        names = {axis.name for axis in axes if not axis.factor}
        methods = _axis_options(self.method, "method", _METHODS, names)
        boundaries = _axis_options(self.extrapolate, "extrapolate", _EXTRAPOLATE, names)
        sides = _axis_options(self.continuity, "continuity", _CONTINUITY, names)
        options = tuple(
            (
                methods.get(axis.name, _METHODS[0]),
                boundaries.get(axis.name, _EXTRAPOLATE[0]),
                sides.get(axis.name, _CONTINUITY[0]),
            )
            for axis in axes
        )
        values = np.array(self.values, dtype=np.float64, order="C")
        shape = tuple(len(axis.points) for axis in axes)
        if values.shape != shape:
            raise ValueError(
                f"values must have shape {shape}, one axis per grid column, got {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("values must be finite.")
        if self.missing is not None:
            if isinstance(self.missing, bool) or not isinstance(
                self.missing, (int, float, np.number)
            ):
                raise ValueError("missing must be a finite number or None.")
            missing_val = float(self.missing)
            if not math.isfinite(missing_val):
                raise ValueError("missing must be a finite number or None.")
            object.__setattr__(self, "missing", missing_val)
        values.setflags(write=False)
        object.__setattr__(self, "grid", {axis.name: axis.points for axis in axes})
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_axes", axes)
        object.__setattr__(self, "_options", options)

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
                return axis.codes(values, allow_unknown=self.missing is not None)
        raise ValueError(f"'{name}' is not a factor of this table.")

    def predict(self, points: pl.DataFrame) -> np.ndarray:
        """Evaluate the table at one point per row of a Polars DataFrame.

        Supply every grid column by name. Use the original levels for a factor
        and finite numbers for a numeric axis. Extra columns are ignored.
        The result is a one-dimensional float64 array in input order.

        Raises
        ------
        ValueError
            If the frame is empty, a grid column is missing or invalid, or the
            table produces a non-finite result at a point. With ``extrapolate="error"``
            this includes points outside the knots.
        """
        pl = require_polars("RateTable.predict()")
        if not isinstance(points, pl.DataFrame) or points.is_empty():
            raise ValueError("points must be a non-empty Polars DataFrame.")
        missing = [axis.name for axis in self._axes if axis.name not in points.columns]
        if missing:
            raise ValueError(f"points is missing grid columns {missing}.")
        columns = {}
        for axis in self._axes:
            column = points[axis.name]
            if axis.factor:
                columns[axis.name] = axis.codes(column, allow_unknown=self.missing is not None)
            else:
                values = (
                    column.cast(pl.Float64, strict=False) if column.dtype.is_numeric() else None
                )
                if values is None or not values.is_finite().fill_null(False).all():
                    raise ValueError(f"'{axis.name}' must contain finite numbers.")
                columns[axis.name] = values.to_numpy()
        return self._predict_columns(columns)

    def _predict_columns(self, columns: Mapping[str, np.ndarray]) -> np.ndarray:
        # A finite coordinate can still overflow when extrapolated by a large amount.
        with np.errstate(over="ignore", invalid="ignore"):
            values = self._interpolator(np)(columns)
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ValueError(f"The table gave a non-finite prediction at row {bad[0]}.")
        return values

    def compare(
        self,
        model: Any,
        *,
        points: pl.DataFrame | None = None,
        max_points: int = 200,
        constants: Mapping[str, Any] | None = None,
        nonnegative: bool | None = None,
        tolerance: float | None = None,
    ) -> TableCheck:
        """Compare a table with ``model.predict(frame)`` or a function of a Polars DataFrame.

        Pass a non-empty Polars DataFrame as ``points`` to check explicit rows. Extra
        columns go to the model. If ``points`` is omitted, sample up to ``max_points``
        evenly spaced rows of the grid of numeric midpoints and factor levels.
        ``constants`` supplies extra scalar model columns and ``nonnegative`` clips
        model predictions at zero. Both default to the options used for ``tabulate()``.
        With inherited constants, columns in ``points`` take precedence.

        The returned ``TableCheck`` records the errors at these points. If ``tolerance``
        is given, raise ``ValueError`` if a point exceeds it in both absolute and relative
        error. Invalid inputs and non-finite predictions also raise ``ValueError``.
        """
        _check_tolerance(tolerance)
        if nonnegative is not None and type(nonnegative) is not bool:
            raise ValueError("nonnegative must be True, False or None.")
        label = "test points"
        if points is None:
            if type(max_points) is not int or max_points < 1:
                raise ValueError("max_points must be a positive integer.")
            points, columns = _midpoints(self._axes, max_points)
            got = self._predict_columns(columns)
            label = "midpoints"
        else:
            got = self.predict(points)
        if constants is None:
            constants = {
                name: value for name, value in self._constants.items() if name not in points.columns
            }
        want = _predictor(model)(points, constants)
        clip = self._nonnegative if nonnegative is None else nonnegative
        if clip:
            want = np.maximum(want, 0.0)
        return _compare(points, got, want, tolerance, label)

    def intensity(self, columns: Callable[..., Mapping[str, Any]]) -> Callable[..., jax.Array]:
        """The table as an intensity or payment of a JACT model.

        ``columns(t, d, **inputs)`` returns the value of every grid column, shaped like any
        other intensity: numbers for the number axes and the codes from ``encode()`` for
        the factors. A factor code that is not a level gives NaN. The engine translates
        the lookup to native code, and the same function also runs in JACT.
        """
        lookup = self._interpolator(jnp)

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            return lookup(columns(t, d, **inputs))

        return intensity

    def _interpolator(self, arrays: ModuleType) -> Callable[[Mapping[str, Any]], Any]:
        axes, options = self._axes, self._options
        values = self.values.ravel()
        strides = np.cumprod((1,) + tuple(len(axis.points) for axis in axes[:0:-1]))[::-1]

        def lookup(given: Mapping[str, Any]) -> Any:
            # Constants become arrays here, in the precision of the trace: the engine
            # traces in float64, whatever JAX's default is when intensity() is called.
            flat = arrays.asarray(values)
            missing = [axis.name for axis in axes if axis.name not in given]
            if missing:
                raise ValueError(f"columns() must return a value for {missing}.")
            index: Any = 0
            weights: list[tuple[Any, int]] = []  # weight of the upper knot, and its stride
            valid_factor: Any = True
            valid_numeric: Any = True
            zero: Any = False
            for axis, stride, (method, extrapolate, continuity) in zip(
                axes, strides, options, strict=True
            ):
                value = arrays.asarray(given[axis.name])
                if axis.factor:
                    code = arrays.floor(value)
                    valid_factor = (
                        valid_factor & (code == value) & (code >= 0) & (code < len(axis.points))
                    )
                    index = index + arrays.clip(code, 0, len(axis.points) - 1).astype(int) * stride
                    continue
                knots = arrays.asarray(axis.points)
                if extrapolate == "error":
                    valid_numeric = valid_numeric & (value >= knots[0]) & (value <= knots[-1])
                elif extrapolate == "zero":
                    zero = zero | (value < knots[0]) | (value > knots[-1])
                if method == "step":
                    knot = arrays.searchsorted(knots, value, side=continuity)
                    if continuity == "right":
                        knot -= 1
                    index = index + arrays.clip(knot, 0, len(knots) - 1) * stride
                    continue
                lower = arrays.clip(
                    arrays.searchsorted(knots, value, side="right") - 1, 0, len(knots) - 2
                )
                left = knots[lower]
                upper = (value - left) / (knots[lower + 1] - left)
                if extrapolate != "linear":
                    upper = arrays.clip(upper, 0.0, 1.0)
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
            if zero is not False:
                result = arrays.where(zero, 0.0, result)
            if self.missing is not None:
                if valid_numeric is not True:
                    result = arrays.where(valid_numeric, result, arrays.nan)
                return arrays.where(valid_factor, result, self.missing)
            return arrays.where(valid_factor & valid_numeric, result, arrays.nan)

        return lookup


@dataclass(frozen=True)
class _Axis:
    name: str
    points: np.ndarray
    factor: bool

    def codes(self, values: Any, *, allow_unknown: bool = False) -> np.ndarray:
        values = np.asarray(values, dtype=object).ravel()
        position = {level: code for code, level in enumerate(self.points.tolist())}
        if allow_unknown:
            return np.array([position.get(value, -1) for value in values.tolist()], dtype=np.int32)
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


def _axis_options(
    setting: str | Mapping[str, str], name: str, choices: tuple[str, ...], axes: set[str]
) -> Mapping[str, str]:
    if isinstance(setting, Mapping):
        for axis, option in setting.items():
            if axis not in axes:
                raise ValueError(f"{name} names unknown numeric axis {axis!r}.")
            if option not in choices:
                raise ValueError(f"{name} for '{axis}' must be one of {choices}, got {option!r}.")
        return setting
    if setting not in choices:
        allowed = " or ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be {allowed}, got {setting!r}.")
    return dict.fromkeys(axes, setting)


def tabulate(
    model: Any,
    grid: Mapping[str, Any],
    *,
    constants: Mapping[str, Any] | None = None,
    method: Method | Mapping[str, Method] = "linear",
    extrapolate: Extrapolate | Mapping[str, Extrapolate] = "error",
    continuity: Continuity | Mapping[str, Continuity] = "right",
    missing: float | None = None,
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
    method, extrapolate, continuity, missing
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
    _check_tolerance(tolerance)
    if tolerance is not None and check is False:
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
    predict = _predictor(model)
    frame = _grid_frame(axes, [axis.points[row] for axis, row in zip(axes, rows, strict=True)])
    values = predict(frame, constants)
    again = predict(frame.head(_REPEATED_ROWS), constants)
    if not _core.check_deterministic(
        np.ascontiguousarray(values[: again.size]), np.ascontiguousarray(again), 0.0
    ):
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
        continuity=continuity,
        missing=missing,
    )
    object.__setattr__(table, "_constants", constants)
    object.__setattr__(table, "_nonnegative", nonnegative)
    if check is not False:
        result = table.compare(
            model, max_points=200 if check is True else check, tolerance=tolerance
        )
        object.__setattr__(table, "check", result)
    return table


def _check_tolerance(tolerance: float | None) -> None:
    if tolerance is None:
        return
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not 0 < tolerance < math.inf
    ):
        raise ValueError(f"tolerance must be a positive finite number, got {tolerance!r}.")


def _grid_frame(axes: tuple[_Axis, ...], columns: list[np.ndarray]) -> pl.DataFrame:
    pl = require_polars("smkov.tabulate()")
    data = {}
    for axis, column in zip(axes, columns, strict=True):
        if axis.factor:
            levels = axis.points.tolist()
            dtype = pl.Enum(levels) if all(isinstance(level, str) for level in levels) else None
            data[axis.name] = pl.Series(axis.name, column.tolist(), dtype=dtype)
        else:
            data[axis.name] = column
    return pl.DataFrame(data)


def _predictor(model: Any) -> Callable[[pl.DataFrame, Mapping[str, Any]], np.ndarray]:
    pl = require_polars("RateTable model predictions")
    call = getattr(model, "predict", model)
    if not callable(call):
        raise ValueError("model must have predict() or be a function of a Polars DataFrame.")
    order = getattr(model, "feature_names_in_", None)

    def predict(frame: pl.DataFrame, constants: Mapping[str, Any]) -> np.ndarray:
        if constants:
            clash = sorted(set(constants) & set(frame.columns))
            if clash:
                raise ValueError(f"{clash} are both data columns and constants.")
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


def _midpoints(axes: tuple[_Axis, ...], limit: int) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    sizes = tuple(len(axis.points) if axis.factor else len(axis.points) - 1 for axis in axes)
    cells = tuple(np.asarray(col, dtype=np.int64) for col in _core.sample_table_grid(sizes, limit))
    decoded = []
    encoded = {}
    for axis, cell in zip(axes, cells, strict=True):
        if axis.factor:
            decoded.append(axis.points[cell])
            encoded[axis.name] = cell
        else:
            mid = axis.points[cell] / 2 + axis.points[cell + 1] / 2
            decoded.append(mid)
            encoded[axis.name] = mid
    return _grid_frame(axes, decoded), encoded


def _compare(
    points: pl.DataFrame, got: np.ndarray, want: np.ndarray, tolerance: float | None, label: str
) -> TableCheck:
    worst, first, above, max_abs, max_rel, max_combined, rmse = _core.compare_table(
        np.ascontiguousarray(got),
        np.ascontiguousarray(want),
        math.inf if tolerance is None else tolerance,
    )

    def point(row: int) -> dict[str, Any]:
        return {**points.row(row, named=True), "model": float(want[row]), "table": float(got[row])}

    if above and tolerance is not None:
        raise ValueError(
            f"The table differs from the model by more than tolerance={tolerance:g} at "
            f"{above} of {points.height} {label}, such as {point(first)}. Add knots there."
        )
    return TableCheck(
        points=points.height,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        rmse=rmse,
        worst=point(worst),
        max_combined_error=max_combined,
    )
