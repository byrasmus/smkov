"""Explanatory variables of a GLM: their columns in a fit and their form in a JAX rate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core


@dataclass(frozen=True)
class Factor:
    """A categorical term.

    ``levels`` fixes the levels and their order; the default is the sorted values.
    ``reference`` is the level that the others are compared with; the default is the first.
    The fit has one column per level other than the reference, named ``term[level]``.
    Text in ``terms`` becomes a factor without this class; use it for numeric codes or
    another reference.

    Examples
    --------
    >>> import smkov
    >>> fit = smkov.glm(
    ...     [1.0, 2.0, 3.0, 4.0],
    ...     {"region": smkov.Factor(["north", "south", "north", "south"], reference="south")},
    ...     threads=1,
    ... )
    >>> list(fit.coefficients)
    ['(Intercept)', 'region[north]']
    """

    values: Any
    levels: Sequence[Any] | None = None
    reference: Any = None


@dataclass(frozen=True)
class Bins:
    """A factor of intervals of a number, such as age groups.

    ``edges`` are the limits in increasing order. An interval contains its upper limit,
    or its lower limit with ``right=False``. The first interval is the reference. The
    model has no prediction for numbers outside the limits. In ``GLMFit.intensity()`` the
    term takes the numbers themselves, so a rate can depend on intervals of ``d``.

    Examples
    --------
    >>> import smkov
    >>> fit = smkov.glm(
    ...     [1.0, 2.0, 3.0, 5.0], {"years": smkov.Bins([0.5, 1.5, 2.5, 4.0], [0, 1, 3, 5])},
    ...     threads=1,
    ... )
    >>> list(fit.coefficients)
    ['(Intercept)', 'years[(1, 3]]', 'years[(3, 5]]']
    """

    values: Any
    edges: Sequence[float]
    right: bool = True


@dataclass(frozen=True)
class Spline:
    """A smooth function of a number: a piecewise polynomial of the given degree.

    Give the number of columns ``df``, which places the inner knots at quantiles of the
    values, or the inner ``knots``. ``natural=True`` makes a cubic spline linear outside
    ``boundary``, which is the range of the values by default. The columns form a
    B-spline basis or, for a natural spline, a natural cubic basis. A fit with spline
    terms can be exported with ``export_rate()`` and read in every frontend.

    Examples
    --------
    >>> import numpy as np, smkov
    >>> age = np.linspace(30, 80, 200)
    >>> fit = smkov.glm(np.log(age), {"age": smkov.Spline(age, df=3, natural=True)}, threads=1)
    >>> len(fit.coefficients)
    4
    """

    values: Any
    df: int | None = None
    knots: Sequence[float] | None = None
    degree: int = 3
    natural: bool = False
    boundary: tuple[float, float] | None = None


def one_dimensional(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"'{name}' must have one value per observation, got an array of shape {array.shape}."
        )
    return array


def numbers(values: Any, name: str, rows: int | None = None) -> np.ndarray:
    """Finite numbers as a contiguous float64 array."""
    array = one_dimensional(values, name)
    if array.dtype.kind not in "biuf":
        raise TypeError(f"'{name}' must be numeric, got an array of type {array.dtype}.")
    if rows is not None and len(array) != rows:
        raise ValueError(f"'{name}' has {len(array)} values, but there are {rows} observations.")
    wide = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(wide).all():
        raise ValueError(f"'{name}' must be finite. Remove rows with NaN or infinite values.")
    return wide


@dataclass(frozen=True)
class Term:
    """An explanatory variable. `data` holds its values in the rows of a design.

    In a JAX rate the variable selects a row of `basis` and gives some numbers. The sum of
    these numbers times the selected row are the columns of the design. So `basis` has the
    shape (rows to select, numbers, columns).
    """

    name: str
    columns: tuple[str, ...]
    basis: np.ndarray = field(repr=False)
    data: tuple[np.ndarray, ...] | None = field(repr=False)

    def encode(self, values: Any, *, threads: int | None = None) -> Term:
        """This term for other observations."""
        raise NotImplementedError

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        """The selected row and the numbers for a JAX value. No numbers stand for one 1."""
        raise NotImplementedError

    def without_data(self) -> Term:
        return replace(self, data=None)

    @property
    def rows(self) -> int:
        assert self.data is not None
        return len(self.data[0])


class Number(Term):
    def encode(self, values: Any, *, threads: int | None = None) -> Term:
        return replace(self, data=(numbers(values, self.name),))

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        return None, (value,)


class Columns(Term):
    """Several numbers per observation, in the last axis of the values."""

    def encode(self, values: Any, *, threads: int | None = None) -> Term:
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[1] != len(self.columns):
            raise ValueError(
                f"'{self.name}' must have {len(self.columns)} columns, "
                f"got an array of shape {array.shape}."
            )
        return replace(self, data=tuple(numbers(column, self.name) for column in array.T))

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        return None, tuple(value[..., column] for column in range(len(self.columns)))


@dataclass(frozen=True)
class SplineTerm(Term):
    # The knots, bounds, degree and naturalness that the native spline functions take.
    shape: tuple[Any, float, float, int, bool] = field(repr=False)
    breaks: np.ndarray = field(repr=False)
    pivots: np.ndarray = field(repr=False)

    def encode(self, values: Any, *, threads: int | None = None) -> Term:
        x = numbers(values, self.name)
        n_threads = _core.default_threads() if threads is None else threads
        basis = np.frombuffer(_core.spline_basis(x, *self.shape, n_threads))
        return replace(self, data=tuple(basis.reshape(len(self.columns), len(x))))

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        piece = jnp.searchsorted(jnp.asarray(self.breaks), value, side="right")
        distance = value - jnp.asarray(self.pivots)[piece]
        powers = [jnp.ones_like(distance)]
        while len(powers) < self.basis.shape[1]:
            powers.append(powers[-1] * distance)
        return piece, tuple(powers)


@dataclass(frozen=True)
class FactorTerm(Term):
    levels: tuple[Any, ...]
    reference: int  # 1-based, as in the native design; 0 gives every level a column
    _sorted_levels: np.ndarray | None = field(init=False, repr=False, compare=False, default=None)
    _sorted_codes: np.ndarray | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if not self.levels:
            return
        # Guard against mixed bool/int/float/str tuples: only enable the vectorized
        # searchsorted path when every level shares the same scalar Python type family
        # and produces a non-object NumPy array.
        if any(isinstance(lv, bool) for lv in self.levels) and not all(
            isinstance(lv, bool) for lv in self.levels
        ):
            return
        levels_arr = np.asarray(self.levels)
        if levels_arr.ndim != 1 or levels_arr.dtype.kind not in ("b", "i", "u", "f", "U", "S"):
            return
        if levels_arr.dtype.kind == "f" and np.isnan(levels_arr).any():
            return
        order = np.argsort(levels_arr, kind="mergesort")
        object.__setattr__(self, "_sorted_levels", np.ascontiguousarray(levels_arr[order]))
        object.__setattr__(self, "_sorted_codes", (order + 1).astype(np.int32))

    @property
    def native(self) -> tuple[Any, int, int]:
        assert self.data is not None
        return (self.data[0], len(self.levels), self.reference)

    def with_every_level(self) -> FactorTerm:
        columns, basis = _factor_columns(self.name, self.levels, 0)
        return replace(self, columns=columns, basis=self._extended(basis), reference=0)

    def codes(self, values: Any) -> np.ndarray:
        """The 1-based codes of the values."""
        if isinstance(values, Factor):
            values = values.values
        arr = one_dimensional(values, self.name)
        sorted_levels = self._sorted_levels
        sorted_codes = self._sorted_codes
        if (
            sorted_levels is not None
            and sorted_codes is not None
            and arr.dtype.kind == sorted_levels.dtype.kind
        ):
            if arr.size == 0:
                return np.empty(0, dtype=np.int32)
            pos = np.searchsorted(sorted_levels, arr)
            in_bounds = pos < len(sorted_levels)
            clamped = np.minimum(pos, len(sorted_levels) - 1)
            bad = ~in_bounds | (sorted_levels[clamped] != arr)
            if bad.any():
                first = arr[int(np.argmax(bad))].item()
                raise ValueError(
                    f"'{self.name}' has the value {first!r}, which is not one of its levels: "
                    f"{', '.join(map(str, self.levels))}."
                )
            return sorted_codes[pos]
        codes = {level: code for code, level in enumerate(self.levels, start=1)}
        items = arr.tolist()
        unknown = [item for item in items if item not in codes]
        if unknown:
            raise ValueError(
                f"'{self.name}' has the value {unknown[0]!r}, which is not one of its levels: "
                f"{', '.join(map(str, self.levels))}."
            )
        return np.asarray([codes[item] for item in items], dtype=np.int32)

    def encode(self, values: Any, *, threads: int | None = None) -> Term:
        return replace(self, data=(self.codes(values),))

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        return value, ()

    def _extended(self, basis: np.ndarray) -> np.ndarray:
        return basis


@dataclass(frozen=True)
class BinsTerm(FactorTerm):
    edges: np.ndarray = field(repr=False)
    side: Any = "left"

    def codes(self, values: Any) -> np.ndarray:
        if isinstance(values, Bins):
            values = values.values
        x = numbers(values, self.name)
        codes = np.searchsorted(self.edges, x, side=self.side)
        outside = (codes == 0) | (codes == len(self.edges))
        if outside.any():
            raise ValueError(
                f"'{self.name}' has the value {x[outside][0]:g}, which is outside its bins "
                f"from {self.edges[0]:g} to {self.edges[-1]:g}."
            )
        return codes.astype(np.int32)

    def evaluate(self, value: Any) -> tuple[Any, tuple[Any, ...]]:
        return jnp.searchsorted(jnp.asarray(self.edges), value, side=self.side), ()

    def _extended(self, basis: np.ndarray) -> np.ndarray:
        """Rows of NaN for the numbers below and above the bins."""
        outside = np.full((1, *basis.shape[1:]), math.nan)
        return np.concatenate([outside, basis, outside])


def make_term(name: str, values: Any, rows: int, *, threads: int | None = None) -> Term:
    """A term of the data that the model is fitted to."""
    if isinstance(values, Spline):
        term = _make_spline(name, values, threads=threads)
    elif isinstance(values, Bins):
        term = _make_bins(name, values)
    else:
        column = values.values if isinstance(values, Factor) else values
        categories = getattr(getattr(column, "dtype", None), "categories", None)
        array = np.asarray(column)
        if categories is not None:
            # Keep declared category order, dropping levels without observations.
            if not isinstance(values, Factor) or values.levels is None:
                observed = set(array.tolist())
                levels = [level for level in np.asarray(categories).tolist() if level in observed]
                reference = values.reference if isinstance(values, Factor) else None
                values = Factor(array, levels=levels, reference=reference)
        if isinstance(values, Factor) or array.dtype.kind not in "biuf":
            factor = values if isinstance(values, Factor) else Factor(array)
            term = _make_factor(name, factor, one_dimensional(array, name))
        elif array.ndim == 2 and array.shape[1] > 0:
            width = array.shape[1]
            names = tuple(f"{name}[{column}]" for column in range(width))
            term = Columns(name, names, np.eye(width)[None], None).encode(array)
        else:
            term = Number(name, (name,), np.ones((1, 1, 1)), None).encode(array)
    if term.rows != rows:
        raise ValueError(f"'{name}' has {term.rows} values, but there are {rows} observations.")
    if isinstance(term, FactorTerm):
        assert term.data is not None
        counts = np.bincount(term.data[0], minlength=len(term.levels) + 1)[1:]
        if (counts == 0).any():
            raise ValueError(
                f"The level {term.levels[int(np.argmin(counts))]} of '{name}' has no observations, "
                "so it has no estimate. Remove or merge it."
            )
    return term


def _factor_columns(
    name: str, levels: Sequence[Any], reference: int
) -> tuple[tuple[str, ...], np.ndarray]:
    coded = [code for code in range(len(levels)) if code + 1 != reference]
    return tuple(f"{name}[{levels[code]}]" for code in coded), np.eye(len(levels))[:, None, coded]


def _make_factor(name: str, factor: Factor, array: np.ndarray) -> Term:
    kind = array.dtype.kind
    if kind in ("b", "i", "u", "f", "U", "S"):
        if kind == "f" and np.isnan(array).any():
            raise ValueError(f"The factor '{name}' has missing values. Remove those rows.")
        given = np.unique(array).tolist() if factor.levels is None else list(factor.levels)
    else:
        items = array.tolist()
        if any(item is None or item != item for item in items):
            raise ValueError(f"The factor '{name}' has missing values. Remove those rows.")
        given = sorted(set(items)) if factor.levels is None else list(factor.levels)
    levels = tuple(np.asarray(given).tolist())
    if len(set(levels)) != len(levels) or len(levels) < 2:
        raise ValueError(f"The factor '{name}' must have at least two different levels.")
    reference = levels[0] if factor.reference is None else factor.reference
    if reference not in levels:
        raise ValueError(f"The reference level {reference!r} is not a level of '{name}'.")
    position = levels.index(reference) + 1
    columns, basis = _factor_columns(name, levels, position)
    return FactorTerm(name, columns, basis, None, levels, position).encode(array)


def _make_bins(name: str, bins: Bins) -> Term:
    edges = numbers(bins.edges, f"the edges of {name}")
    if len(edges) < 3 or (np.diff(edges) <= 0).any():
        raise ValueError(f"The bins of '{name}' need at least three increasing edges.")
    opening, closing = ("(", "]") if bins.right else ("[", ")")
    levels = tuple(
        f"{opening}{low:.12g}, {high:.12g}{closing}"
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    )
    columns, basis = _factor_columns(name, levels, 1)
    side = "left" if bins.right else "right"
    term = BinsTerm(name, columns, basis, None, levels, 1, edges, side)
    return replace(term, basis=term._extended(basis)).encode(bins.values)


def _make_spline(name: str, spline: Spline, *, threads: int | None = None) -> Term:
    x = numbers(spline.values, name)
    degree, natural = int(spline.degree), bool(spline.natural)
    if degree < 1 or (natural and degree != 3):
        raise ValueError(
            f"The spline '{name}' must have a degree of at least 1, and 3 if it is natural."
        )
    low, high = (x.min(), x.max()) if spline.boundary is None else map(float, spline.boundary)
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"The spline '{name}' needs a lower boundary below its upper boundary.")
    if (spline.df is None) == (spline.knots is None):
        raise ValueError(f"The spline '{name}' needs either df or knots.")
    if spline.knots is not None:
        knots = (
            np.sort(numbers(spline.knots, f"the knots of {name}")) if len(spline.knots) else x[:0]
        )
        if len(knots) and not (low < knots[0] and knots[-1] < high):
            raise ValueError(f"The knots of '{name}' must lie between its boundaries.")
    else:
        smallest = 1 if natural else degree
        assert spline.df is not None
        if spline.df < smallest:
            raise ValueError(f"The spline '{name}' needs df of at least {smallest}.")
        inside = x[(x >= low) & (x <= high)]
        if not inside.size:
            raise ValueError(f"The spline '{name}' has no values between its boundaries.")
        knots = np.quantile(inside, np.linspace(0, 1, spline.df - smallest + 2)[1:-1])
        if len(knots) and not (low < knots[0] and knots[-1] < high):
            raise ValueError(
                f"The quantile knots of '{name}' coincide with its boundaries; "
                "pass explicit knots or a smaller df."
            )
    shape = (np.ascontiguousarray(knots), float(low), float(high), degree, natural)
    breaks, width, pieces = _core.spline_polynomial(*shape)
    powers = np.zeros((len(pieces), degree + 1, width))
    for piece, (_, coefficients) in enumerate(pieces):
        rows = np.frombuffer(coefficients).reshape(-1, width)
        powers[piece, : len(rows)] = rows
    return SplineTerm(
        name,
        tuple(f"{name}[{column}]" for column in range(width)),
        powers,
        None,
        shape,
        np.frombuffer(breaks),
        np.asarray([pivot for pivot, _ in pieces]),
    ).encode(x, threads=threads)


def contribution(terms: Sequence[Term], estimates: np.ndarray, values: Sequence[Any]) -> jax.Array:
    """The columns of an interaction times their coefficients. The first term varies fastest."""
    table = estimates.reshape([len(term.columns) for term in reversed(terms)]).T
    for term in terms:
        # Move the first columns axis to a row axis and a numbers axis at the end.
        table = np.tensordot(table, term.basis, axes=(0, 2))
    size = len(terms)
    table = table.transpose(*range(0, 2 * size, 2), *range(1, 2 * size, 2))
    evaluated = [term.evaluate(value) for term, value in zip(terms, values, strict=True)]
    selected = tuple(0 if row is None else row for row, _ in evaluated)
    fixed = all(row is None for row, _ in evaluated)
    chosen = table[selected] if fixed else jnp.asarray(table)[selected]
    total: Any = 0.0
    for cell in np.ndindex(*table.shape[size:]):
        product = chosen[(..., *cell)]
        for (_, factors), number in zip(evaluated, cell, strict=True):
            if factors:
                product = product * factors[number]
        total = total + product
    return total
