"""The design matrix of a GLM: the intercept, the terms, then the interactions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _core
from ._terms import FactorTerm, Term, contribution

if TYPE_CHECKING:
    import polars as pl

# Values of smkov::glm::BlockKind.
INTERCEPT, DENSE, CATEGORICAL, CAT_NUM, CAT_CAT, NUM_NUM, INTERACTION = range(7)


@dataclass(frozen=True)
class Design:
    columns: tuple[str, ...]
    # One name per block without the intercept.
    blocks: tuple[str, ...]
    native: tuple[Any, ...]


def require(values: Mapping[str, Any] | pl.DataFrame, name: str) -> Any:
    if name not in values:
        raise ValueError(f"The model needs a value for the term '{name}'.")
    return values[name]


def row_count(terms: Sequence[Term]) -> int:
    lengths = {term.name: term.rows for term in terms}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"The terms must have the same number of values, got {lengths}.")
    return next(iter(lengths.values()))


def table_rows(values: Mapping[str, Any] | pl.DataFrame) -> int:
    """The number of rows of `values`, for a fit that reads none of its columns."""
    if not isinstance(values, Mapping):
        return len(values)
    lengths = {name: len(column) for name, column in values.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            "The model has only an intercept. Give a table or columns of one length, "
            f"with a row for each prediction, got {lengths}."
        )
    return next(iter(lengths.values()))


def check_interactions(
    terms: Sequence[Term], interactions: Sequence[Sequence[str]]
) -> tuple[tuple[str, ...], ...]:
    names = dict.fromkeys(term.name for term in terms)
    checked = []
    for names_of_one in interactions:
        if (
            isinstance(names_of_one, str)
            or len(names_of_one) < 2
            or len(set(names_of_one)) != len(names_of_one)
        ):
            raise ValueError(
                f"An interaction is two or more different terms, got {names_of_one!r}."
            )
        for name in names_of_one:
            require(names, name)
        checked.append(tuple(names_of_one))
    if len({frozenset(one) for one in checked}) != len(checked):
        raise ValueError("interactions has the same terms twice.")
    return tuple(checked)


def _blocks(
    terms: Sequence[Term], interactions: Sequence[Sequence[str]], intercept: bool
) -> list[tuple[tuple[str, ...], tuple[Term, ...]]]:
    """The names of each block, and its terms in the order of the native design.

    In the columns of a block the first term varies fastest.
    Without an intercept the first factor has a column for every level. Its reference level
    would otherwise have the mean zero. Interactions keep their reference levels.
    """
    blocks: list[tuple[tuple[str, ...], tuple[Term, ...]]] = []
    every_level = not intercept
    for term in terms:
        if every_level and isinstance(term, FactorTerm):
            blocks.append(((term.name,), (term.with_every_level(),)))
            every_level = False
        else:
            blocks.append(((term.name,), (term,)))
    by_name = {term.name: term for term in terms}
    for names in interactions:
        parts = tuple(by_name[name] for name in names)
        if len(parts) == 2 and not isinstance(parts[0], FactorTerm):
            # The native block of a factor and a number starts with the factor.
            parts = tuple(sorted(parts, key=lambda term: not isinstance(term, FactorTerm)))
        blocks.append((tuple(names), parts))
    return blocks


def _column_names(order: Sequence[str], parts: Sequence[Term]) -> list[str]:
    """Names such as 'sex[male]:age', with the terms in the given order."""
    names = []
    for cell in np.ndindex(*(len(term.columns) for term in reversed(parts))):
        chosen = {
            term.name: term.columns[column]
            for term, column in zip(parts, reversed(cell), strict=True)
        }
        names.append(":".join(chosen[name] for name in order))
    return names


def _native_block(
    parts: Sequence[Term], rows: int, threads: int, *, stream_interactions: bool = False
) -> tuple[int, tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """(kind, numbers, second numbers, factors_or_interaction_parts)"""
    factors = tuple(term.native for term in parts if isinstance(term, FactorTerm))
    numbers = [term.data or () for term in parts if not isinstance(term, FactorTerm)]
    if len(parts) == 1:
        return (CATEGORICAL, (), (), factors) if factors else (DENSE, numbers[0], (), ())
    if len(parts) == 2:
        if not factors:
            first, second = numbers
            pairs = [(x, y) for y in second for x in first]
            return NUM_NUM, tuple(x for x, _ in pairs), tuple(y for _, y in pairs), ()
        return (CAT_CAT, (), (), factors) if not numbers else (CAT_NUM, numbers[0], (), factors)
    interaction_parts = tuple(
        (term.native if isinstance(term, FactorTerm) else None, term.data) for term in parts
    )
    if stream_interactions:
        return INTERACTION, (), (), interaction_parts
    expanded = _core.expand_interaction(interaction_parts, rows, threads)
    width = math.prod(len(term.columns) for term in parts)
    return DENSE, tuple(np.frombuffer(expanded).reshape(width, rows)), (), ()


def build(
    terms: Sequence[Term],
    interactions: Sequence[Sequence[str]],
    intercept: bool,
    rows: int,
    threads: int,
    *,
    stream_interactions: bool = False,
) -> Design:
    names = ["(Intercept)"] if intercept else []
    native: list[tuple[Any, ...]] = [(INTERCEPT, 0, 1, 0, (), (), ())] if intercept else []
    blocks = _blocks(terms, interactions, intercept)
    for number, (order, parts) in enumerate(blocks, start=1):
        kind, *arrays = _native_block(parts, rows, threads, stream_interactions=stream_interactions)
        columns = _column_names(order, parts)
        native.append((kind, len(names), len(columns), number, *arrays))
        names.extend(columns)
    if not names:
        raise ValueError("The model has no terms. Pass terms or keep the intercept.")
    return Design(
        tuple(names),
        tuple(":".join(order) for order, _ in blocks),
        (rows, len(names), len(blocks), intercept, tuple(native)),
    )


def linear_predictor(
    terms: Sequence[Term],
    interactions: Sequence[Sequence[str]],
    intercept: bool,
    estimates: np.ndarray,
    values: Mapping[str, Any],
) -> Any:
    """The design times the coefficients, for JAX values."""
    first = 1 if intercept else 0
    total: Any = float(estimates[0]) if intercept else 0.0
    for _, parts in _blocks(terms, interactions, intercept):
        width = math.prod(len(term.columns) for term in parts)
        block = estimates[first : first + width]
        total = total + contribution(parts, block, [values[term.name] for term in parts])
        first += width
    return total
