"""Terms of a GLM and their columns in the native design matrix."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import jax.numpy as jnp
import numpy as np

# Values of smkov::glm::BlockKind.
INTERCEPT, DENSE, CATEGORICAL, CAT_NUM, CAT_CAT, NUM_NUM = range(6)


@dataclass(frozen=True)
class Factor:
    """A categorical term.

    ``levels`` fixes the levels and their order; the default is the sorted values.
    ``reference`` is the level that the others are compared with; the default is the first.
    """

    values: Any
    levels: Sequence[Any] | None = None
    reference: Any = None


@dataclass(frozen=True)
class Term:
    """A numeric term, or a factor when it has levels."""

    name: str
    levels: tuple[Any, ...] | None
    reference: int  # 1-based, as in the native design; 0 gives every level a column
    values: np.ndarray | None

    def without_values(self) -> Term:
        return replace(self, values=None)

    def encode(self, values: Any) -> Term:
        """This term for other observations."""
        if self.levels is None:
            return replace(self, values=numbers(values, self.name))
        if isinstance(values, Factor):
            values = values.values
        codes = {level: code for code, level in enumerate(self.levels, start=1)}
        items = _one_dimensional(values, self.name).tolist()
        unknown = [item for item in items if item not in codes]
        if unknown:
            raise ValueError(
                f"'{self.name}' has the value {unknown[0]!r}, which is not one of its levels: "
                f"{', '.join(map(str, self.levels))}."
            )
        return replace(self, values=np.asarray([codes[item] for item in items], dtype=np.int32))

    @property
    def coded_levels(self) -> list[Any]:
        """The levels that have a column."""
        assert self.levels is not None
        return [x for code, x in enumerate(self.levels, start=1) if code != self.reference]

    @property
    def columns(self) -> list[str]:
        if self.levels is None:
            return [self.name]
        return [f"{self.name}[{level}]" for level in self.coded_levels]

    @property
    def native_factor(self) -> tuple[Any, int, int]:
        assert self.levels is not None
        return (self.values, len(self.levels), self.reference)


@dataclass(frozen=True)
class Design:
    columns: tuple[str, ...]
    native: tuple[Any, ...]


def _one_dimensional(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"'{name}' must have one value per observation, got an array of shape {array.shape}."
        )
    return array


def numbers(values: Any, name: str, rows: int | None = None) -> np.ndarray:
    """Finite numbers as a contiguous float64 array."""
    array = _one_dimensional(values, name)
    if array.dtype.kind not in "biuf":
        raise TypeError(f"'{name}' must be numeric, got an array of type {array.dtype}.")
    if rows is not None and len(array) != rows:
        raise ValueError(f"'{name}' has {len(array)} values, but there are {rows} observations.")
    wide = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(wide).all():
        raise ValueError(f"'{name}' must be finite. Remove rows with NaN or infinite values.")
    return wide


def make_term(name: str, values: Any, rows: int) -> Term:
    """A term of the data that the model is fitted to."""
    factor = values if isinstance(values, Factor) else None
    array = _one_dimensional(values if factor is None else factor.values, name)
    if len(array) != rows:
        raise ValueError(f"'{name}' has {len(array)} values, but there are {rows} observations.")
    if factor is None and array.dtype.kind in "biuf":
        return Term(name, None, 0, numbers(array, name))
    if any(item is None or item != item for item in array.tolist()):
        raise ValueError(f"The factor '{name}' has missing values. Remove those rows.")
    factor = factor or Factor(array)
    given = sorted(set(array.tolist())) if factor.levels is None else list(factor.levels)
    levels = tuple(np.asarray(given).tolist())
    if len(set(levels)) != len(levels) or len(levels) < 2:
        raise ValueError(f"The factor '{name}' must have at least two different levels.")
    reference = levels[0] if factor.reference is None else factor.reference
    if reference not in levels:
        raise ValueError(f"The reference level {reference!r} is not a level of '{name}'.")
    return Term(name, levels, levels.index(reference) + 1, None).encode(array)


def require(values: Mapping[str, Any], name: str) -> Any:
    if name not in values:
        raise ValueError(f"The model needs a value for the term '{name}'.")
    return values[name]


def row_count(terms: Sequence[Term]) -> int:
    lengths = {term.name: len(term.values) for term in terms if term.values is not None}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"The terms must have the same number of values, got {lengths}.")
    return next(iter(lengths.values()))


def check_interactions(
    terms: Sequence[Term], interactions: Sequence[tuple[str, str]]
) -> tuple[tuple[str, str], ...]:
    names = [term.name for term in terms]
    pairs = []
    for pair in interactions:
        if isinstance(pair, str) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"An interaction is a pair of two terms, got {pair!r}.")
        for name in pair:
            require(dict.fromkeys(names), name)
        pairs.append((pair[0], pair[1]))
    if len({frozenset(pair) for pair in pairs}) != len(pairs):
        raise ValueError("interactions has the same pair twice.")
    return tuple(pairs)


def _ordered(first: Term, second: Term) -> tuple[Term, Term]:
    """A factor before a number, as in the native blocks."""
    return (
        (second, first) if first.levels is None and second.levels is not None else (first, second)
    )


def _main_effects(terms: Sequence[Term], intercept: bool) -> list[Term]:
    """The terms as main effects.

    Without an intercept the first factor has a column for every level. Its reference level
    would otherwise have the mean zero. Interactions keep their reference levels.
    """
    first = None if intercept else next((t.name for t in terms if t.levels is not None), None)
    return [replace(term, reference=0) if term.name == first else term for term in terms]


def build(
    terms: Sequence[Term], interactions: Sequence[tuple[str, str]], intercept: bool, rows: int
) -> Design:
    """The design matrix: the intercept, the terms, then the interactions."""
    names: list[str] = []
    blocks: list[tuple[Any, ...]] = []

    def add(kind: int, columns: list[str], first=(), second=(), factors=()) -> None:
        term = len(blocks) + (0 if intercept else 1)
        blocks.append((kind, len(names), len(columns), term, first, second, factors))
        names.extend(columns)

    if intercept:
        add(INTERCEPT, ["(Intercept)"])
    for term in _main_effects(terms, intercept):
        if term.levels is None:
            add(DENSE, term.columns, (term.values,))
        else:
            add(CATEGORICAL, term.columns, factors=(term.native_factor,))
    by_name = {term.name: term for term in terms}
    for pair in interactions:
        a, b = _ordered(*(by_name[name] for name in pair))
        cells = [(x, y) for y in b.columns for x in a.columns]
        columns = [f"{x}:{y}" if pair[0] == a.name else f"{y}:{x}" for x, y in cells]
        if a.levels is None:
            add(NUM_NUM, columns, (a.values,), (b.values,))
        elif b.levels is None:
            add(CAT_NUM, columns, (b.values,), factors=(a.native_factor,))
        else:
            add(CAT_CAT, columns, factors=(a.native_factor, b.native_factor))
    if not names:
        raise ValueError("The model has no terms. Pass terms or keep the intercept.")
    last_term = len(blocks) - (1 if intercept else 0)
    return Design(tuple(names), (rows, len(names), last_term, intercept, tuple(blocks)))


def linear_predictor(
    terms: Sequence[Term],
    interactions: Sequence[tuple[str, str]],
    intercept: bool,
    estimates: np.ndarray,
    values: Mapping[str, Any],
) -> Any:
    """The design times the coefficients, for JAX values with 0-based factor codes."""
    remaining = iter(estimates.tolist())
    total = next(remaining) if intercept else 0.0

    def table(*factors: Term) -> np.ndarray:
        """Coefficients by level, with zeros for the reference levels."""
        shape = [len(factor.levels or ()) for factor in factors]
        coded = [
            [i for i in range(n) if i + 1 != f.reference]
            for f, n in zip(factors, shape, strict=True)
        ]
        result = np.zeros(shape)
        # The first factor varies fastest.
        for index in np.ndindex(*(len(codes) for codes in reversed(coded))):
            cell = tuple(codes[i] for codes, i in zip(coded, reversed(index), strict=True))
            result[cell] = next(remaining)
        return result

    for term in _main_effects(terms, intercept):
        if term.levels is None:
            total = total + next(remaining) * values[term.name]
        else:
            total = total + jnp.asarray(table(term))[values[term.name]]
    by_name = {term.name: term for term in terms}
    for pair in interactions:
        a, b = _ordered(*(by_name[name] for name in pair))
        left, right = values[a.name], values[b.name]
        if a.levels is None:
            total = total + next(remaining) * left * right
        elif b.levels is None:
            total = total + jnp.asarray(table(a))[left] * right
        else:
            total = total + jnp.asarray(table(a, b))[left, right]
    return total
