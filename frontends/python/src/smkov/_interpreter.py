"""Evaluation of jaxprs on arrays of numbers and expression nodes."""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jax_core

from . import _core
from ._expression import Graph

# A longer loop makes an expression that takes longer to build than to solve elsewhere.
MAX_SCAN_LENGTH = 256

UNARY = {
    "abs": "abs",
    "ceil": "ceiling",
    "cos": "cos",
    "exp": "exp",
    "expm1": "expm1",
    "floor": "floor",
    "log": "log",
    "log1p": "log1p",
    "neg": "neg",
    "sin": "sin",
    "sqrt": "sqrt",
    "tanh": "tanh",
}
BINARY = {
    "add": "+",
    "add_any": "+",
    "ge": ">=",
    "gt": ">",
    "le": "<=",
    "lt": "<",
    "max": "pmax",
    "min": "pmin",
    "mul": "*",
    "pow": "^",
    "sub": "-",
}
LOGICAL = {"and": "&", "or": "|", "xor": "!="}
REDUCTIONS = {
    "reduce_and": "&",
    "reduce_max": "pmax",
    "reduce_min": "pmin",
    "reduce_or": "|",
    "reduce_prod": "*",
    "reduce_sum": "+",
}
IDENTITIES = {"copy", "copy_p", "optimization_barrier", "stop_gradient"}
NESTED = {"checkpoint", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call"}
NESTED |= {"jit", "pjit", "remat", "remat2"}
# Nested functions of a fitted rate that stand for one IR operation. JAX needs several
# operations for the same numbers, since its comparisons are false for NaN.
RATE_OPERATIONS = {
    "smkov_rate_less": "<",
    "smkov_rate_less_equal": "<=",
    "smkov_rate_greater": ">",
    "smkov_rate_greater_equal": ">=",
    "smkov_rate_equal": "==",
    "smkov_rate_not_equal": "!=",
    "smkov_rate_not": "not",
    "smkov_rate_and": "&",
    "smkov_rate_or": "|",
    "smkov_rate_ifelse": "ifelse",
    "smkov_rate_lookup": "sm_lookup",
}
# Operations that only move elements. They work on numbers and nodes alike.
STRUCTURAL = {"broadcast_in_dim", "reshape", "rev", "slice", "squeeze", "transpose"}
# Operations that return NaN whenever one of their arguments is NaN.
PROPAGATES_NAN = {"*", "+", "-", "/", "dot", "pmax", "pmin", *UNARY.values()}


class UnsupportedFunctionError(Exception):
    """The function cannot run in the smkov engine with the numbers JACT gives.

    Raised by ``solve(engine="smkov")`` and ``solve(device="gpu")`` when a function is not
    one formula per person and duration, for example because it takes a mean over people,
    draws random numbers or uses an operation without a translation. The message names the
    function and the reason. With ``engine="auto"`` the solve runs in JACT instead, with a
    ``FallbackWarning``.
    """


def is_symbolic(array: np.ndarray) -> bool:
    """Whether the elements of an array are graph nodes instead of numbers."""
    return array.dtype == object


def object_array(items: Sequence[int], shape: tuple[int, ...]) -> np.ndarray:
    """An array of graph nodes."""
    array = np.empty(len(items), dtype=object)
    array[:] = items
    return array.reshape(shape)


class Captured:
    """Values of an outer JAX trace that the functions of one solve closed over.

    The engine reads them as solve inputs after the `first` ones that solve() received.
    The list holds the tracers, so their identities stay unique while it lives.
    """

    def __init__(self, first: int) -> None:
        self.first = first
        self.values: list[Any] = []

    def position(self, value: Any) -> int:
        """The solve input that holds a captured value."""
        for index, known in enumerate(self.values):
            if known is value:
                return self.first + index
        self.values.append(value)
        return self.first + len(self.values) - 1


class Interpreter:
    """Builds one expression graph from the jaxprs it evaluates.

    Without `captured`, a function that closed over a value of an outer trace is rejected.
    """

    def __init__(self, captured: Captured | None = None) -> None:
        self.graph = Graph()
        self.vectors: list[np.ndarray] = []
        self._vector_ids: dict[bytes, int] = {}
        self._captured = captured

    # ---- nodes ----------------------------------------------------------------

    def vector(self, values: np.ndarray) -> np.ndarray:
        """Leaves for numbers that the engine keeps as a contiguous parameter block."""
        flat = np.ascontiguousarray(values, dtype=np.float64).ravel()
        index = self._vector_ids.setdefault(flat.tobytes(), len(self.vectors))
        if index == len(self.vectors):
            self.vectors.append(flat)
        leaves = [self.graph.leaf(("vector", index, i)) for i in range(flat.size)]
        return object_array(leaves, values.shape)

    def lift(self, array: np.ndarray) -> np.ndarray:
        """Nodes for an array; numbers become constants of the expression."""
        if is_symbolic(array):
            return array
        constants = [self.graph.constant(float(value)) for value in array.ravel()]
        return object_array(constants, array.shape)

    def map(self, op: str, *arrays: Any) -> np.ndarray:
        """Apply an IR operation elementwise to arrays of nodes and numbers."""
        nodes = (self.lift(np.asarray(array)) for array in arrays)
        return _map(functools.partial(self.graph.add, op), *nodes)

    def select(self, condition: np.ndarray, other: Any, chosen: Any) -> np.ndarray:
        """`chosen` where the condition holds and `other` elsewhere."""
        other, chosen = self.lift(np.asarray(other)), self.lift(np.asarray(chosen))
        if not is_symbolic(condition):
            return np.where(condition, chosen, other)
        return _map(self._select_node, condition, other, chosen)

    def _select_node(self, condition: int, other: int, chosen: int) -> int:
        node = self.graph.nodes[condition]
        if node.op != "isnan":
            return self.graph.add("ifelse", condition, chosen, other)
        # The engine rejects a NaN result. A guard whose normal branch carries the NaN
        # along therefore needs no test. Any other use of the test would change numbers.
        if self._carries_nan(other, node.arguments[0]):
            return other
        raise UnsupportedFunctionError("replaces NaN by a number")

    def _carries_nan(self, output: int, source: int) -> bool:
        pending = [output]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if current == source:
                return True
            node = self.graph.nodes[current]
            if current not in seen and node.op in PROPAGATES_NAN:
                seen.add(current)
                pending.extend(node.arguments)
        return False

    # ---- jaxprs ---------------------------------------------------------------

    def run(
        self, jaxpr: Any, constants: Sequence[Any], inputs: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """Evaluate a jaxpr and return its outputs."""
        values: dict[Any, np.ndarray] = {}

        def read(variable: Any) -> np.ndarray:
            if isinstance(variable, jax_core.Literal):
                return np.asarray(variable.val)
            return values[variable]

        values.update(zip(jaxpr.constvars, map(self._constant, constants), strict=True))
        values.update(zip(jaxpr.invars, inputs, strict=True))
        for equation in jaxpr.eqns:
            outputs = self._evaluate(equation, [read(variable) for variable in equation.invars])
            values.update(zip(equation.outvars, outputs, strict=True))
        return [read(variable) for variable in jaxpr.outvars]

    def _constant(self, value: Any) -> np.ndarray:
        """A constant of a jaxpr. A float that JAX traces becomes a solve input."""
        floating = isinstance(value, jax.core.Tracer) and jnp.issubdtype(value.dtype, jnp.floating)
        if not floating or self._captured is None:
            return _concrete(value)
        position = self._captured.position(value)
        size = math.prod(value.shape)
        leaves = (
            [self.graph.leaf(("table_entry", position, i, size)) for i in range(size)]
            if value.ndim
            else [self.graph.leaf(("scalar", position, 0))]
        )
        return object_array(leaves, value.shape)

    def _evaluate(self, equation: Any, inputs: list[np.ndarray]) -> list[np.ndarray]:
        name = equation.primitive.name
        params = equation.params
        if name in NESTED:
            operation = RATE_OPERATIONS.get(params.get("name", ""))
            if operation is None or not any(map(is_symbolic, inputs)):
                return self._run_nested(params, inputs)
            if operation == "sm_lookup":
                inputs = [inputs[0], *inputs[1]]
            return [self.map(operation, *inputs)]
        if name in IDENTITIES:
            return inputs
        if name == "call_hi_primitive":
            return self._run_expanded(params["_prim"], inputs)
        if name not in STRUCTURAL and not any(map(is_symbolic, inputs)):
            return _evaluate_numbers(equation, inputs)
        if name == "scan":
            return self._run_scan(params, inputs)
        if name == "cond":
            return self._run_cond(params, inputs)
        if name == "split":
            return np.split(inputs[0], np.cumsum(params["sizes"])[:-1], axis=params["axis"])
        if name == "unstack":
            return list(np.moveaxis(inputs[0], params["axis"], 0))
        if name in UNARY:
            return [self.map(UNARY[name], inputs[0])]
        if name in BINARY:
            return [self.map(BINARY[name], *inputs)]
        if name in REDUCTIONS:
            return [self._reduce(REDUCTIONS[name], inputs[0], params["axes"])]
        dtypes = [variable.aval.dtype for variable in equation.invars]
        if name in LOGICAL:
            _require_boolean(dtypes)
            return [self.map(LOGICAL[name], *inputs)]
        handler = getattr(self, f"_lower_{name.lower()}", None)
        if handler is None:
            raise UnsupportedFunctionError(f"uses the JAX operation '{name}'")
        return [np.asarray(handler(params, dtypes, *inputs))]

    def _run_nested(self, params: dict[str, Any], inputs: list[np.ndarray]) -> list[np.ndarray]:
        inner = params["jaxpr"] if "jaxpr" in params else params["call_jaxpr"]
        if hasattr(inner, "consts"):
            return self.run(inner.jaxpr, inner.consts, inputs)
        return self.run(inner, (), inputs)

    def _run_expanded(self, primitive: Any, inputs: list[np.ndarray]) -> list[np.ndarray]:
        """An operation that JAX defines by a function of simpler operations."""
        if (
            type(primitive).__name__ == "SearchSorted"
            and len(inputs) == 2
            and any(map(is_symbolic, inputs))
        ):
            return [self._search(primitive, *inputs)]

        def expand(*leaves: Any) -> Any:
            return primitive.expand(*jax.tree.unflatten(primitive.in_tree, leaves))

        expanded = jax.make_jaxpr(expand)(*primitive.in_avals_flat)
        return self.run(expanded.jaxpr, expanded.consts, inputs)

    def _run_scan(self, params: dict[str, Any], inputs: list[np.ndarray]) -> list[np.ndarray]:
        length = params["length"]
        if length > MAX_SCAN_LENGTH:
            raise UnsupportedFunctionError(f"runs a loop of {length} steps")
        fixed, carry, sequences = map(list, params["ft_in"].update(inputs).unpack())
        collected: list[list[np.ndarray]] = [[]] * length
        for step in reversed(range(length)) if params["reverse"] else range(length):
            slices = [np.asarray(sequence[step]) for sequence in sequences]
            outputs = self._run_nested(params, [*fixed, *carry, *slices])
            carry, collected[step] = outputs[: len(carry)], outputs[len(carry) :]
        if length == 0:
            outputs = params["jaxpr"].out_avals[len(carry) :]
            return [*carry, *(np.zeros((0, *output.shape), output.dtype) for output in outputs)]
        stacked = [
            np.stack([self.lift(array) for array in column])
            for column in zip(*collected, strict=True)
        ]
        return [*carry, *stacked]

    def _run_cond(self, params: dict[str, Any], inputs: list[np.ndarray]) -> list[np.ndarray]:
        branches = [
            self._run_nested({"jaxpr": branch}, inputs[1:]) for branch in params["branches"]
        ]
        if not is_symbolic(inputs[0]):
            return branches[min(max(int(inputs[0]), 0), len(branches) - 1)]
        return [self._choose(inputs[0], outputs) for outputs in zip(*branches, strict=True)]

    def _choose(self, index: np.ndarray, cases: Sequence[np.ndarray]) -> np.ndarray:
        """cases[index], with the index limited to the range of the cases."""
        result = cases[-1]
        for position in reversed(range(len(cases) - 1)):
            result = self.select(self.map("<=", index, position), result, cases[position])
        return result

    def _reduce(self, op: str, array: np.ndarray, axes: Sequence[int]) -> np.ndarray:
        kept = [axis for axis in range(array.ndim) if axis not in axes]
        moved = np.transpose(array, (*axes, *kept))
        rows = moved.reshape(-1, *moved.shape[len(axes) :])
        if len(rows) == 0:
            raise UnsupportedFunctionError("reduces an empty array")
        return np.asarray(functools.reduce(lambda total, row: self.map(op, total, row), rows))

    # ---- elementwise operations -----------------------------------------------

    def _lower_div(self, _params, dtypes, numerator, denominator):
        quotient = self.map("/", numerator, denominator)
        return self.map("trunc", quotient) if np.issubdtype(dtypes[0], np.integer) else quotient

    def _lower_rem(self, _params, _dtypes, numerator, denominator):
        # The IR floors as R does: reduce magnitudes and restore the sign of the numerator.
        size = self.map("%%", self.map("abs", numerator), self.map("abs", denominator))
        return self.select(self.map("<", numerator, 0), size, self.map("neg", size))

    def _lower_not(self, _params, dtypes, array):
        _require_boolean(dtypes)
        return self.map("not", array)

    def _lower_eq(self, _params, dtypes, left, right):
        return self._compare("==", dtypes[0], left, right)

    def _lower_ne(self, _params, dtypes, left, right):
        return self._compare("!=", dtypes[0], left, right)

    def _compare(self, op: str, dtype: Any, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        is_float = np.issubdtype(dtype, np.floating)

        def compare(a: int, b: int) -> int:
            if a != b:
                return self.graph.add(op, a, b)
            if not is_float:
                return self.graph.constant(float(op == "=="))
            if op == "==":
                raise UnsupportedFunctionError("tests for NaN")
            # x != x is how JAX writes isnan(x). _select_node() removes the harmless uses.
            return self.graph.add("isnan", a)

        return _map(compare, self.lift(left), self.lift(right))

    def _lower_integer_pow(self, params, _dtypes, base):
        return self.map("^", base, params["y"])

    def _lower_square(self, _params, _dtypes, array):
        return self.map("*", array, array)

    def _lower_rsqrt(self, _params, _dtypes, array):
        return self.map("/", 1, self.map("sqrt", array))

    def _lower_exp2(self, _params, _dtypes, array):
        return self.map("^", 2, array)

    def _lower_log2(self, _params, _dtypes, array):
        return self.map("/", self.map("log", array), math.log(2))

    def _lower_log10(self, _params, _dtypes, array):
        return self.map("/", self.map("log", array), math.log(10))

    def _lower_tan(self, _params, _dtypes, array):
        return self.map("/", self.map("sin", array), self.map("cos", array))

    def _lower_cosh(self, _params, _dtypes, array):
        both = self.map("+", self.map("exp", array), self.map("exp", self.map("neg", array)))
        return self.map("*", 0.5, both)

    def _lower_sinh(self, _params, dtypes, array):
        # expm1 keeps the digits of small arguments.
        grown = self.map("expm1", self.map("abs", array))
        both = self.map("+", grown, self.map("/", grown, self.map("+", grown, 1)))
        return self.map("*", self._lower_sign(None, dtypes, array), self.map("*", 0.5, both))

    def _lower_is_finite(self, _params, _dtypes, array):
        return self.map("<=", self.map("abs", array), np.finfo(np.float64).max)

    def _lower_polynomial(self, _params, _dtypes, array, *coefficients):
        """Horner's rule. The coefficients start with the constant term."""
        return functools.reduce(
            lambda total, term: self.map("+", self.map("*", total, array), term),
            reversed(coefficients),
        )

    def _lower_argmax(self, params, dtypes, array):
        """The first position of the largest value."""
        if np.issubdtype(dtypes[0], np.floating) or len(params["axes"]) != 1:
            raise UnsupportedFunctionError("uses 'argmax' on numbers that may be NaN")
        first, *others = np.moveaxis(array, params["axes"][0], 0)
        best, position = np.asarray(first), np.zeros(np.shape(first))
        for index, values in enumerate(others, start=1):
            larger = self.map(">", np.asarray(values), best)
            best = self.select(larger, best, np.asarray(values))
            position = self.select(larger, position, index)
        return position

    def _lower_logistic(self, _params, _dtypes, array):
        return self.map("/", 1, self.map("+", 1, self.map("exp", self.map("neg", array))))

    def _lower_sign(self, _params, _dtypes, array):
        return self.map("-", self.map(">", array, 0), self.map("<", array, 0))

    def _lower_round(self, params, _dtypes, array):
        size = self.map("abs", array)
        whole = self.map("floor", size)
        rest = self.map("-", size, whole)
        if params["rounding_method"] == jax.lax.RoundingMethod.TO_NEAREST_EVEN:
            odd = self.map("==", self.map("%%", whole, 2), 1)
            up = self.map(
                "|", self.map(">", rest, 0.5), self.map("&", self.map("==", rest, 0.5), odd)
            )
        else:
            up = self.map(">=", rest, 0.5)
        rounded = self.map("+", whole, up)
        return self.select(self.map("<", array, 0), rounded, self.map("neg", rounded))

    def _lower_clamp(self, _params, _dtypes, low, array, high):
        return self.map("pmin", self.map("pmax", array, low), high)

    def _lower_select_n(self, _params, dtypes, which, *cases):
        return self.select(which, *cases) if dtypes[0] == np.bool_ else self._choose(which, cases)

    def _lower_convert_element_type(self, params, dtypes, array):
        source, target = np.dtype(dtypes[0]), np.dtype(params["new_dtype"])
        if source == target or source == np.bool_:
            return array
        if target == np.bool_:
            return self._compare("!=", source, array, np.asarray(0.0))
        if target not in (np.int32, np.int64, np.float32, np.float64):
            raise UnsupportedFunctionError(f"converts numbers to {target}")
        if np.issubdtype(source, np.floating) and np.issubdtype(target, np.integer):
            return self.map("trunc", array)
        return array

    # ---- array operations -----------------------------------------------------

    def _lower_broadcast_in_dim(self, params, _dtypes, array):
        shape = params["shape"]
        expanded = [1] * len(shape)
        for axis, position in enumerate(params["broadcast_dimensions"]):
            expanded[position] = array.shape[axis]
        return np.broadcast_to(array.reshape(expanded), shape)

    def _lower_reshape(self, params, _dtypes, array):
        if params.get("dimensions") is not None:
            raise UnsupportedFunctionError("reshapes in a permuted order")
        return array.reshape(params["new_sizes"])

    def _lower_squeeze(self, params, _dtypes, array):
        return np.squeeze(array, axis=tuple(params["dimensions"]))

    def _lower_transpose(self, params, _dtypes, array):
        return np.transpose(array, params["permutation"])

    def _lower_rev(self, params, _dtypes, array):
        return np.flip(array, axis=tuple(params["dimensions"]))

    def _lower_slice(self, params, _dtypes, array):
        strides = params["strides"] or (1,) * array.ndim
        bounds = zip(params["start_indices"], params["limit_indices"], strides, strict=True)
        return array[tuple(slice(*bound) for bound in bounds)]

    def _lower_concatenate(self, params, _dtypes, *arrays):
        return np.concatenate([self.lift(array) for array in arrays], axis=params["dimension"])

    def _lower_stack(self, params, _dtypes, *arrays):
        axis = params["dimension"] if "dimension" in params else params["axis"]
        return np.stack([self.lift(array) for array in arrays], axis=axis)

    def _lower_dot_general(self, params, _dtypes, left, right):
        (left_sum, right_sum), (left_batch, right_batch) = params["dimension_numbers"]
        left = _contraction_last(left, left_batch, left_sum)
        right = _contraction_last(right, right_batch, right_sum)
        # Numbers that lie contiguously along the sum become one fast dot product.
        left = left if is_symbolic(left) else self.vector(left)
        right = right if is_symbolic(right) else self.vector(right)
        batch = left.shape[: len(left_batch)]
        free_left = left.shape[len(batch) : -1]
        free_right = right.shape[len(batch) : -1]
        result = np.empty((*batch, *free_left, *free_right), dtype=object)
        for group in np.ndindex(batch):
            for row, column in itertools.product(np.ndindex(free_left), np.ndindex(free_right)):
                result[group + row + column] = self._dot(left[group + row], right[group + column])
        return result

    def _dot(self, left: np.ndarray, right: np.ndarray) -> int:
        if len(left) == 0:
            return self.graph.constant(0.0)
        if len(left) == 1:
            return self.graph.add("*", left[0], right[0])
        return self.graph.add("dot", *left, *right)

    # ---- tables ---------------------------------------------------------------

    def _search(self, primitive: Any, table: np.ndarray, queries: np.ndarray) -> np.ndarray:
        """The insertion index of each query in a shared sorted table."""
        if table.ndim != 1:
            raise UnsupportedFunctionError("searches a table that is not one-dimensional")
        if not len(table):
            return self.lift(np.zeros(queries.shape))
        if is_symbolic(table):
            reference = self._table_reference(table)
            if reference is not None:
                flags = _core.INTERVAL_NAN_LAST
                if primitive.side == "left":
                    flags |= _core.INTERVAL_LOWER_BOUND
                return _map(
                    lambda query: self.graph.add(
                        "sm_find_interval", query, reference, value=float(flags)
                    ),
                    self.lift(queries),
                )
            raise UnsupportedFunctionError("searches a table that depends on the individual")
        # Entries after the end keep every position inside the table.
        steps = [1 << level for level in reversed(range(len(table).bit_length()))]
        unused = np.full(sum(steps) - len(table), np.finfo(np.float64).max)
        padded = tuple(self.vector(np.append(table, unused)))
        # Written as "not at or above", because JAX places NaN after all numbers.
        above = ">" if primitive.side == "right" else ">="

        def search(query: int) -> int:
            count = self.graph.constant(0.0)
            for step in steps:
                position = self._arithmetic("+", count, step - 1)
                entry = self.graph.add("sm_lookup", position, *padded)
                below = self.graph.add("not", self.graph.add(above, entry, query))
                count = self.graph.add("+", count, self._arithmetic("*", below, step))
            return self._arithmetic("pmin", count, len(table))

        return _map(search, queries)

    def _arithmetic(self, op: str, left: int, right: float) -> int:
        return self.graph.add(op, left, self.graph.constant(float(right)))

    def _lower_dynamic_slice(self, params, _dtypes, operand, *starts):
        reference = self._table_reference(operand.ravel()) if is_symbolic(operand) else None
        return self._read_window(operand, starts, params["slice_sizes"], reference)[0]

    def _lower_gather(self, params, dtypes, operand, indices):
        numbers = params["dimension_numbers"]
        sizes = params["slice_sizes"]
        operand_batch = numbers.operand_batching_dims
        index_batch = numbers.start_indices_batching_dims
        dropped = (*numbers.collapsed_slice_dims, *operand_batch)
        window_shape = [size for axis, size in enumerate(sizes) if axis not in dropped]
        batch_shape = indices.shape[:-1]
        result = np.empty((*batch_shape, *window_shape), dtype=object)
        reference = self._table_reference(operand.ravel()) if is_symbolic(operand) else None
        for position in np.ndindex(batch_shape):
            starts = [np.asarray(0)] * operand.ndim
            for axis, source in zip(operand_batch, index_batch, strict=True):
                starts[axis] = np.asarray(position[source])
            for column, axis in enumerate(numbers.start_index_map):
                starts[axis] = np.asarray(indices[(*position, column)], dtype=indices.dtype)
            window, inside = self._read_window(operand, starts, sizes, reference)
            if params["mode"] == jax.lax.GatherScatterMode.FILL_OR_DROP:
                window = self.select(inside, _fill_value(params, dtypes[0]), window)
            result[(*position, ...)] = window.reshape(window_shape)
        window_axes = range(len(batch_shape), result.ndim)
        return np.moveaxis(result, tuple(window_axes), tuple(numbers.offset_dims))

    def _read_window(
        self,
        operand: np.ndarray,
        starts: Sequence[np.ndarray],
        sizes: Sequence[int],
        reference: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """operand[start : start + size] on each axis, with the starts limited to the array.

        Also returns whether the starts were inside the array before that.
        """
        inside = np.asarray(True)
        known: list[slice] = []
        computed: dict[int, np.ndarray] = {}
        for axis, (start, size) in enumerate(zip(starts, sizes, strict=True)):
            last = operand.shape[axis] - size
            if is_symbolic(start):
                within = self.map("&", self.map(">=", start, 0), self.map("<=", start, last))
                inside = self.map("&", inside, within)
                computed[axis] = self.map("pmin", self.map("pmax", start, 0), last)
                known.append(slice(None))
            else:
                if not 0 <= start <= last:
                    inside = self.map("&", inside, 0)
                first = min(max(int(start), 0), last)
                known.append(slice(first, first + size))
        table = operand[tuple(known)]
        if not computed:
            return self.lift(table), inside
        whole = reference if len(computed) == operand.ndim else None
        return self._lookup_window(table, computed, sizes, whole), inside

    def _lookup_window(
        self,
        table: np.ndarray,
        computed: dict[int, np.ndarray],
        sizes: Sequence[int],
        reference: int | None,
    ) -> np.ndarray:
        axes = tuple(computed)
        known = [axis for axis in range(table.ndim) if axis not in computed]
        lengths = [table.shape[axis] for axis in axes]
        rows = None
        if reference is None:
            rows = np.transpose(table, (*known, *axes)).reshape(
                *(table.shape[axis] for axis in known), -1
            )
            # Machine code reads a row from memory only if its numbers are adjacent.
            rows = rows if is_symbolic(rows) else self.vector(rows)
        strides = [math.prod(lengths[position + 1 :]) for position in range(len(axes))]
        terms = [
            self.map("*", start, stride) if stride > 1 else start
            for start, stride in zip(computed.values(), strides, strict=True)
        ]
        first = functools.reduce(lambda total, term: self.map("+", total, term), terms)
        result = np.empty(tuple(sizes), dtype=object)
        for cell in np.ndindex(*sizes):
            step = sum(cell[axis] * stride for axis, stride in zip(axes, strides, strict=True))
            index = self.map("+", first, step) if step else first
            if reference is not None:
                entries = (reference,)
            else:
                assert rows is not None
                entries = rows[tuple(cell[axis] for axis in known)]
            result[cell] = self.graph.add("sm_lookup", index.item(), *entries)
        return result

    def _table_reference(self, row: np.ndarray) -> int | None:
        """A whole solve parameter in its original row-major order."""
        if not len(row):
            return None
        leaf = self.graph.nodes[row[0]].leaf
        if leaf is None or leaf[0] != "table_entry" or leaf[2:] != (0, len(row)):
            return None
        _, position, _, size = leaf
        if all(
            self.graph.nodes[node].leaf == ("table_entry", position, i, size)
            for i, node in enumerate(row)
        ):
            return self.graph.leaf(("whole_table", position))
        return None


def _map(function: Callable[..., int], *arrays: np.ndarray) -> np.ndarray:
    return np.asarray(np.frompyfunc(function, len(arrays), 1)(*arrays), dtype=object)


def check_captured(values: Sequence[Any]) -> None:
    """Reject the values of an outer JAX transformation that a function closed over."""
    if any(isinstance(value, jax.core.Tracer) for value in values):
        raise UnsupportedFunctionError(
            "captures a value that JAX is tracing (pass that value to solve() as an input)"
        )


def _concrete(value: Any) -> np.ndarray:
    check_captured([value])
    if jnp.issubdtype(jnp.result_type(value), jax.dtypes.prng_key):
        raise UnsupportedFunctionError("draws random numbers")
    return np.asarray(value)


def _evaluate_numbers(equation: Any, inputs: list[np.ndarray]) -> list[np.ndarray]:
    """Run an operation on numbers in JAX itself, also inside an outer jit."""
    with jax.ensure_compile_time_eval():
        outputs = equation.primitive.bind(*map(jnp.asarray, inputs), **equation.params)
    return [_concrete(x) for x in (outputs if equation.primitive.multiple_results else [outputs])]


def _require_boolean(dtypes: Sequence[Any]) -> None:
    if any(dtype != np.bool_ for dtype in dtypes):
        raise UnsupportedFunctionError("operates on the bits of integers")


def _contraction_last(array: np.ndarray, batch: Sequence[int], summed: Sequence[int]) -> np.ndarray:
    free = [axis for axis in range(array.ndim) if axis not in (*batch, *summed)]
    moved = np.transpose(array, (*batch, *free, *summed))
    kept = moved.shape[: len(batch) + len(free)]
    return moved.reshape(*kept, math.prod(moved.shape[len(kept) :]))


def _fill_value(params: dict[str, Any], dtype: Any) -> float:
    fill = params["fill_value"]
    if fill is None and not np.issubdtype(dtype, np.floating):
        raise UnsupportedFunctionError("reads an integer table outside its range")
    return math.nan if fill is None else float(fill)
