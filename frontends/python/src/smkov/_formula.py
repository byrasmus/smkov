"""Model formulas for ``smkov.glm()``, written as `response ~ terms`.

``"deaths ~ bs(age, df=4) + C(sex, reference='male') + bins(duration, [0, 1, 3, 25]) + sex:age"``

A formula only names columns of ``data`` and the terms built from them, so it is parsed
with ``ast`` and ``ast.literal_eval``: nothing in it runs as code.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from ._terms import Bins, Factor, Spline


@dataclass(frozen=True)
class Formula:
    """A parsed formula: the response column, the terms by name and their products."""

    response: str
    terms: Mapping[str, Callable[[Any], Any]]  # the term of a column of data
    interactions: tuple[tuple[str, ...], ...]
    intercept: bool


def parse(formula: str) -> Formula:
    """Parse ``"y ~ a + b + a:b"``. ``a*b`` is ``a + b + a:b``, ``- 1`` or ``+ 0`` drops the
    intercept, ``C()`` makes a factor, ``bs()`` and ``cr()`` a B-spline and a natural cubic
    spline, and ``bins()`` intervals of a number."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise ValueError(f"A formula has the form 'response ~ terms', got {formula!r}.")
    left, right = (part.strip() for part in formula.split("~"))
    if not left.isidentifier():
        raise ValueError(f"The response of a formula must be a column name, got {left!r}.")
    terms: dict[str, Callable[[Any], Any]] = {}
    main: set[str] = set()
    interactions: list[tuple[str, ...]] = []
    intercept = True
    for sign, text in _split_sums(right):
        if text in ("0", "1"):
            if sign == "-" and text == "0":
                raise ValueError("Write '+ 1' or nothing to keep the intercept, not '- 0'.")
            intercept = (sign == "+") == (text == "1")
            continue
        if sign == "-":
            raise ValueError(f"A formula can only remove the intercept, not {text!r}.")
        products = [_split(part, ":") for part in _split(text, "*")]
        factors = [[_factor(item, formula) for item in product] for product in products]
        for name, make in (pair for product in factors for pair in product):
            if terms.get(name, make) != make:
                raise ValueError(f"The column '{name}' has two different terms in {formula!r}.")
            terms[name] = make
        # a*b*c: every product of one or more of its parts, as in patsy.
        names = [tuple(name for name, _ in product) for product in factors]
        main.update(product[0] for product in names if len(product) == 1)
        for size in range(2, len(names) + 1):
            for chosen in combinations(names, size):
                interactions.append(tuple(name for part in chosen for name in part))
        interactions.extend(product for product in names if len(product) > 1)
    for product in interactions:
        alone = [name for name in product if name not in main]
        if alone:
            # The engine fits every term of a product on its own as well.
            raise ValueError(
                f"Add {' + '.join(alone)} to {formula!r}, or write the product with '*': "
                "a product contains the terms it multiplies."
            )
    if not terms and not intercept:
        raise ValueError(f"The formula {formula!r} has no terms.")
    unique = tuple(dict.fromkeys(tuple(dict.fromkeys(product)) for product in interactions))
    return Formula(left, terms, unique, intercept)


def _split_sums(text: str) -> list[tuple[str, str]]:
    """The summands of the right side, each with its sign."""
    parts: list[tuple[str, str]] = []
    depth, sign, start = 0, "+", 0
    for position, char in enumerate(text + "+"):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char in "+-" and depth == 0:
            item = text[start:position].strip()
            if item:
                parts.append((sign, item))
            elif position != 0 and position != len(text):
                raise ValueError(f"A term is missing in {text!r}.")
            sign, start = char, position + 1
    if depth != 0:
        raise ValueError(f"The brackets of {text!r} do not match.")
    return parts


def _split(text: str, separator: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for position, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(text[start:position].strip())
            start = position + 1
    parts.append(text[start:].strip())
    if not all(parts):
        raise ValueError(f"A term is missing in {text!r}.")
    return parts


@dataclass(frozen=True)
class _Make:
    """Builds a term from its column; compares equal for the same call."""

    kind: str
    options: tuple[tuple[str, Any], ...]

    def __call__(self, values: Any) -> Any:
        options = dict(self.options)
        if self.kind == "column":
            return values
        if self.kind == "C":
            return Factor(values, **options)
        if self.kind == "bins":
            return Bins(values, **options)
        return Spline(values, natural=self.kind == "cr", **options)


# The arguments after the column, by position and by name.
_SIGNATURES = {
    "C": ((), ("levels", "reference")),
    "bins": (("edges",), ("edges", "right")),
    "bs": ((), ("df", "knots", "degree", "boundary")),
    "cr": ((), ("df", "knots", "boundary")),
}


def _factor(text: str, formula: str) -> tuple[str, _Make]:
    """The column and the term of one factor of a product."""
    if text.isidentifier():
        return text, _Make("column", ())
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"Cannot read the term {text!r} of {formula!r}.") from error
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        raise ValueError(
            f"The term {text!r} of {formula!r} must be a column or a call of "
            f"{', '.join(_SIGNATURES)}. Compute other expressions as a column of data."
        )
    kind = node.func.id
    if kind not in _SIGNATURES:
        raise ValueError(f"Unknown function {kind}() in {formula!r}; use {', '.join(_SIGNATURES)}.")
    if not node.args or not isinstance(node.args[0], ast.Name):
        raise ValueError(f"The first argument of {kind}() must be a column name in {formula!r}.")
    positional, named = _SIGNATURES[kind]
    if len(node.args) - 1 > len(positional):
        raise ValueError(f"{kind}() takes the column and named options in {formula!r}.")
    arguments = dict(zip(positional, node.args[1:], strict=False))
    for keyword in node.keywords:
        if keyword.arg not in named or keyword.arg in arguments:
            raise ValueError(
                f"{kind}() takes {', '.join(named)}, got {keyword.arg!r} in {formula!r}."
            )
        arguments[keyword.arg] = keyword.value
    try:
        options = {name: ast.literal_eval(value) for name, value in arguments.items()}
    except ValueError as error:
        raise ValueError(f"The options of {kind}() in {formula!r} must be literals.") from error
    if kind == "bins" and "edges" not in options:
        raise ValueError(f"bins() needs the edges of its intervals in {formula!r}.")
    frozen = tuple(sorted((name, _hashable(value)) for name, value in options.items()))
    return node.args[0].id, _Make(kind, frozen)


def _hashable(value: Any) -> Any:
    return tuple(map(_hashable, value)) if isinstance(value, (list, tuple)) else value
