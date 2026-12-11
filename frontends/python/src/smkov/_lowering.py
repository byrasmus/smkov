"""Proof that a JAX function is one scalar expression for the whole portfolio.

JACT calls its functions on whole arrays. smkov evaluates one scalar expression per
individual and duration. `lower_function` traces the function for two small shapes
and accepts it only if every element of every result is the same expression of its
own individual and duration. A trace for the shape of the solve must then be the same
program, because a Python branch on the shape can hide from the small ones.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import jax
import jax.core
import numpy as np

from . import _core
from ._expression import Graph, Node
from ._interpreter import Captured, Interpreter, UnsupportedFunctionError, object_array

# (individuals, durations) of the two traces. A function that mixes individuals or
# durations, or uses their number, gives different expressions in them. Their products differ, so
# a size in a flattened array does too.
TRACE_SHAPES = ((2, 3), (3, 5))

_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
_SYMBOL = re.compile(r"(?<![\w.])\d+(?:\.\d*)?(?:e[+-]?\d+)?|\w+|[^\w\s]")


@dataclass(frozen=True)
class InputLayout:
    """Shapes and types of the flattened solve inputs; the first axis is the individual.

    `individuals` and `durations` are the sizes of the solve.
    """

    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[Any, ...]
    individuals: int
    durations: int
    table_positions: frozenset[int] = frozenset()


@dataclass(frozen=True)
class LoweredFunction:
    """One scalar expression and the numbers it captured."""

    nodes: tuple[Node, ...]
    vectors: tuple[np.ndarray, ...]

    @cached_property
    def _prepared(self) -> tuple[Any, tuple[Any, ...], tuple[tuple[int, bool], ...]]:
        """The native function, and the solve inputs that it reads as columns and scalars."""
        data: dict[str, tuple[int, tuple[int, ...]]] = {}
        runtime: dict[str, tuple[int, bool]] = {}
        nodes = []
        for node in self.nodes:
            name = None
            op = node.op
            if op == "leaf":
                name = _leaf_name(node.leaf, data, runtime)
                if node.leaf[0] == "whole_table":
                    op = "table"
            nodes.append((op, node.arguments, node.value, name))
        parameters = (*(f"p{index}" for index in range(len(self.vectors))), *runtime)
        handle = _core.ir_function(tuple(nodes), len(nodes) - 1, tuple(data), parameters)
        return handle, tuple(data.values()), tuple(runtime.values())

    @property
    def is_machine_code(self) -> bool:
        """Whether the function runs as machine code on this computer."""
        return self.nodes[-1].op == "const" or _core.is_machine_code(self._prepared[0])

    def native(self, column: Callable[[int, tuple[int, ...] | None], np.ndarray]) -> Any:
        """The argument of `_core` for this function.

        `column(position, index)` gives the values of a solve input: one per individual,
        a single value for a scalar input, or the whole parameter table with index=None.
        """
        last = self.nodes[-1]
        if last.op == "const":
            return last.value
        handle, data, runtime = self._prepared
        parameters = (
            *self.vectors,
            *(column(position, None if whole else ()) for position, whole in runtime),
        )
        return handle, tuple(column(*source) for source in data), parameters


def _leaf_name(
    leaf: tuple[Any, ...],
    data: dict[str, tuple[int, tuple[int, ...]]],
    runtime: dict[str, tuple[int, bool]],
) -> str:
    """The IR name of a leaf. Collects the solve inputs that the names refer to."""
    kind = leaf[0]
    if kind == "vector":
        return f"p{leaf[1]}[{leaf[2] + 1}]"
    if kind in ("scalar", "table_entry", "whole_table"):
        table = kind != "scalar"
        name = f"q{leaf[1]}" if table else f"s{leaf[1]}"
        runtime[name] = (leaf[1], table)
        return name if kind == "whole_table" else f"{name}[{leaf[2] + 1}]"
    if kind == "column":
        name = "_".join(map(str, (f"x{leaf[1]}", *leaf[2])))
        data[name] = (leaf[1], leaf[2])
        return name
    return kind


def lower_function(
    function: Callable[..., Any],
    layout: InputLayout,
    *,
    uses_duration: bool,
    point_mass: bool = False,
    captured: Captured | None = None,
) -> list[LoweredFunction]:
    """Lower function(t, d, *inputs), or function(t, *inputs) without a duration.

    The leading axis of its value lists results, which broadcast to (individual,
    duration), or to (individual,) without a duration. JACT passes one row of durations,
    and with `point_mass` also one column with the duration of each individual. Floats of an
    outer trace that the function closed over are added to `captured`.
    """
    interpreter = Interpreter(captured)
    scalars = Graph()
    outputs: list[int] | None = None

    def run(shape: tuple[int, ...], by_individual: bool = False) -> Any:
        nonlocal outputs
        traced = _trace(function, layout, shape, by_individual)
        arrays = _symbolic_inputs(interpreter.graph, layout, shape, by_individual)
        value = interpreter.run(traced.jaxpr, traced.consts, arrays)[0]
        found = [
            _common_expression(interpreter.graph, scalars, part, shape)
            for part in interpreter.lift(value)
        ]
        if outputs is not None and outputs != found:
            raise UnsupportedFunctionError("depends on the number of individuals or durations")
        outputs = found
        return traced

    def sizes(individuals: int, durations: int) -> tuple[int, ...]:
        # A function may rely on there being only one individual.
        individuals = 1 if layout.individuals == 1 else individuals
        return (individuals, durations) if uses_duration else (individuals,)

    with jax.enable_x64(True):
        small = [run(sizes(*shape)) for shape in TRACE_SHAPES]
        if point_mass:
            run(sizes(TRACE_SHAPES[1][0], 1), by_individual=True)
        # An axis of length one broadcasts, which is another program.
        actual = _trace(function, layout, sizes(layout.individuals, max(layout.durations, 2)))
    if not _same_program(small[0], small[1], actual):
        raise UnsupportedFunctionError("depends on the number of individuals or durations")
    assert outputs is not None
    return [_extract(scalars, output, interpreter.vectors) for output in outputs]


def _same_program(first: Any, second: Any, actual: Any) -> bool:
    """Whether a trace is the program of the two small traces, apart from array sizes.

    A number that differs between the small traces is a size, or it has no influence on
    the result, because the two gave the same expression. All else must be equal.
    """
    for constants in zip(first.consts, second.consts, actual.consts, strict=False):
        if any(isinstance(constant, jax.core.Tracer) for constant in constants):
            if not constants[0] is constants[1] is constants[2]:
                return False
            continue
        if not np.array_equal(constants[0], constants[1], equal_nan=True):
            continue
        if not np.array_equal(constants[0], constants[2], equal_nan=True):
            return False
    if not len(first.consts) == len(second.consts) == len(actual.consts):
        return False
    # The printed line breaks depend on the width of the numbers, so compare symbols.
    symbols = [
        _SYMBOL.findall(_ADDRESS.sub("", str(traced.jaxpr))) for traced in (first, second, actual)
    ]
    if not len(symbols[0]) == len(symbols[1]) == len(symbols[2]):
        return False
    return all(c == a or (a[0].isdigit() and a != b) for a, b, c in zip(*symbols, strict=True))


def _trace(
    function: Callable[..., Any],
    layout: InputLayout,
    shape: tuple[int, ...],
    by_individual: bool = False,
) -> Any:
    arguments = [jax.ShapeDtypeStruct((), np.float64)]
    if len(shape) == 2:
        durations = shape if by_individual else (1, shape[1])
        arguments.append(jax.ShapeDtypeStruct(durations, np.float64))
    for position, (input_shape, dtype) in enumerate(zip(layout.shapes, layout.dtypes, strict=True)):
        traced_shape = input_shape
        if input_shape and position not in layout.table_positions:
            traced_shape = (shape[0], *input_shape[1:])
        arguments.append(jax.ShapeDtypeStruct(traced_shape, _wide(dtype)))
    try:
        return jax.make_jaxpr(function)(*arguments)
    except Exception as error:
        reason = str(error).strip().partition("\n")[0]
        raise UnsupportedFunctionError(
            f"does not accept {shape[0]} individuals ({type(error).__name__}: {reason})"
        ) from error


def _wide(dtype: Any) -> Any:
    """The engine computes in 64 bits, whatever precision JAX uses for the inputs."""
    if np.issubdtype(dtype, np.floating):
        return np.float64
    if dtype == np.bool_ or dtype in (np.int32, np.int64):
        return dtype
    raise UnsupportedFunctionError(f"receives an input of type {dtype}")


def _symbolic_inputs(
    graph: Graph, layout: InputLayout, shape: tuple[int, ...], by_individual: bool
) -> list[np.ndarray]:
    arrays = [object_array([graph.leaf(("t",))], ())]
    if len(shape) == 2:
        rows = range(shape[0]) if by_individual else (None,)
        durations = [graph.leaf(("d", row, k)) for row in rows for k in range(shape[1])]
        arrays.append(object_array(durations, (len(rows), shape[1])))
    for position, input_shape in enumerate(layout.shapes):
        if position in layout.table_positions:
            size = int(np.prod(input_shape))
            leaves = [graph.leaf(("table_entry", position, i, size)) for i in range(size)]
            arrays.append(object_array(leaves, input_shape))
            continue
        if not input_shape:
            arrays.append(object_array([graph.leaf(("scalar", position, 0))], ()))
            continue
        traced_shape = (shape[0], *input_shape[1:])
        leaves = [
            graph.leaf(("column", position, index[1:], index[0]))
            for index in np.ndindex(traced_shape)
        ]
        arrays.append(object_array(leaves, traced_shape))
    return arrays


def _common_expression(source: Graph, target: Graph, result: Any, shape: tuple[int, ...]) -> int:
    """The scalar expression that all elements of a result share."""
    try:
        elements = np.broadcast_to(np.asarray(result, dtype=object), shape)
    except ValueError:
        raise UnsupportedFunctionError(
            f"returns shape {np.shape(result)} for {shape[0]} individuals"
            + (f" and {shape[1]} durations" if len(shape) == 2 else "")
        ) from None
    found = {_drop_indices(source, target, int(elements[i]), i) for i in np.ndindex(shape)}
    if len(found) != 1:
        raise UnsupportedFunctionError("treats individuals or durations differently by position")
    return found.pop()


def _drop_indices(source: Graph, target: Graph, output: int, index: tuple[int, ...]) -> int:
    """Copy an expression without the individual and duration index of its leaves."""
    copies: dict[int, int] = {}
    for position in source.reachable(output):
        node = source.nodes[position]
        if node.op == "isnan":
            raise UnsupportedFunctionError("tests for NaN")
        if node.op == "const":
            assert node.value is not None
            copies[position] = target.constant(node.value)
        elif node.op == "leaf":
            copies[position] = target.leaf(_drop_leaf_index(node.leaf, index))
        else:
            copies[position] = target.add(
                node.op, *(copies[a] for a in node.arguments), value=node.value
            )
    return copies[output]


def _drop_leaf_index(leaf: tuple[Any, ...], index: tuple[int, ...]) -> tuple[Any, ...]:
    if leaf[0] == "column":
        if leaf[3] != index[0]:
            raise UnsupportedFunctionError("combines the inputs of several individuals")
        return leaf[:3]
    if leaf[0] == "d":
        if leaf[1] not in (None, index[0]) or leaf[2] != index[1]:
            raise UnsupportedFunctionError("combines several durations")
        return leaf[:1]
    return leaf


def _extract(graph: Graph, output: int, vectors: list[np.ndarray]) -> LoweredFunction:
    """The part of a graph that one output needs, with its vectors renumbered."""
    kept = graph.reachable(output)
    positions = {old: new for new, old in enumerate(kept)}
    used: dict[int, int] = {}
    nodes = []
    for old in kept:
        node = graph.nodes[old]
        leaf = node.leaf
        if node.op == "leaf" and leaf[0] == "vector":
            leaf = ("vector", used.setdefault(leaf[1], len(used)), leaf[2])
        arguments = tuple(positions[argument] for argument in node.arguments)
        nodes.append(Node(node.op, arguments, node.value, leaf))
    return LoweredFunction(tuple(nodes), tuple(vectors[index] for index in used))
