"""Programs of recent solves, for calls outside `jax.jit`.

Translating a model takes longer than a small solve. A function is recognised by its
identity, or by its code when all that it reads besides its arguments is immutable. A
lambda that is written inside the caller's function is therefore translated once. A
program holds no inputs and no results of a solve.
"""

from __future__ import annotations

import dis
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from functools import lru_cache
from types import CodeType, FunctionType, ModuleType
from typing import Any

import jact
import jax
import jax.numpy as jnp
import numpy as np

from ._program import Program

MAX_PROGRAMS = 32

# What a function may read without its values being part of the key.
_LIBRARIES = ("jax", "jaxlib", "math", "numpy")
_BUILTINS = frozenset(
    "abs bool dict enumerate float int len list map max min pow range sum tuple zip".split()
)
_OPAQUE = ("IMPORT", "LOAD_NAME", "LOAD_FROM_DICT", "STORE_GLOBAL", "DELETE_GLOBAL")

_programs: OrderedDict[Any, Program] = OrderedDict()
_lock = threading.Lock()


class _Same:
    """Equal only for the same object, which it keeps alive so that its id stays unique."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Same) and self.value is other.value


class _MutableError(Exception):
    """A function reads something that can change without the function being defined again."""


@lru_cache(maxsize=1024)
def _global_names(code: CodeType) -> tuple[str, ...] | None:
    """The global names that a function reads, or None if its code does not tell."""
    names: set[str] = set()
    for instruction in dis.get_instructions(code):
        if instruction.opname.startswith(_OPAQUE):
            return None
        if instruction.opname.startswith("LOAD_GLOBAL"):
            names.add(instruction.argval)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            inner = _global_names(constant)
            if inner is None:
                return None
            names.update(inner)
    return tuple(sorted(names))


def _is_library(value: Any) -> bool:
    """Whether a value is a module of a library, or a function that the library defines."""
    if isinstance(value, ModuleType):
        return value.__name__.partition(".")[0] in _LIBRARIES
    module = getattr(value, "__module__", None)
    name = getattr(value, "__name__", None)
    if not (isinstance(module, str) and isinstance(name, str)):
        return False
    known = module.partition(".")[0] in _LIBRARIES
    return known and getattr(sys.modules.get(module), name, None) is value


def _captured_key(value: Any, outer: tuple[FunctionType, ...]) -> Any:
    """The key of an immutable value that a function reads. _MutableError for any other."""
    if value is None or type(value) in (str, bool, int, float):
        return _key(value)
    if type(value) is tuple:
        return tuple([_captured_key(part, outer) for part in value])
    if isinstance(value, np.generic):
        return type(value), value.tobytes()
    if isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
        return _Same(value)
    if _is_library(value):
        return _Same(value)
    if type(value) is FunctionType:
        return _function_key(value, outer)
    raise _MutableError


def _function_key(function: FunctionType, outer: tuple[FunctionType, ...] = ()) -> Any:
    """Equal for functions with the same code that read the same immutable values."""
    names = _global_names(function.__code__)
    if names is None or function.__dict__ or function in outer:
        raise _MutableError
    outer = (*outer, function)
    read = []
    for name in names:
        if name in function.__globals__:
            read.append((name, _captured_key(function.__globals__[name], outer)))
        elif name not in _BUILTINS:
            raise _MutableError
    try:
        cells = tuple(cell.cell_contents for cell in function.__closure__ or ())
    except ValueError:  # a variable without a value yet
        raise _MutableError from None
    defaults = (function.__defaults__ or (), *sorted((function.__kwdefaults__ or {}).items()))
    return (
        function.__code__,
        tuple(read),
        _captured_key(cells, outer),
        _captured_key(defaults, outer),
    )


def _key(value: Any) -> Any:
    """A hashable description of a part of a solve. TypeError for an unknown type."""
    if value is None or isinstance(value, str | bool | int):
        return type(value), value
    if isinstance(value, float):
        return float, value.hex()  # separates -0.0 from 0.0, and NaN equals itself
    if isinstance(value, Mapping):
        return tuple((_key(name), _key(part)) for name, part in value.items())
    if isinstance(value, tuple | list):
        return type(value), tuple(map(_key, value))
    if type(value) is FunctionType:
        try:
            return _function_key(value)
        except _MutableError:
            return _Same(value)
    if callable(value) or isinstance(value, jact.StateSpace):
        return _Same(value)
    if is_dataclass(value):
        return type(value), tuple(_key(getattr(value, field.name)) for field in fields(value))
    raise TypeError(f"internal: no key for {type(value).__name__}.")


def inputs_key(inputs: dict[str, Any]) -> Any:
    """The names, shapes and types of the solve inputs."""
    leaves, tree = jax.tree.flatten(inputs)
    return tree, tuple((jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves)


def cached_program(
    model: Any, inputs: Any, static: tuple[Any, ...], lower: Callable[[], Program]
) -> Program:
    """`lower()`, or its earlier value for the same model, inputs_key() and static arguments.

    A program that reads values of an outer trace is not kept, as the trace ends.
    """
    try:
        key = (_Same(model), inputs, _key(static))
    except TypeError:
        return lower()
    with _lock:
        if key in _programs:
            _programs.move_to_end(key)
            return _programs[key]
    program = lower()
    if program.captured:
        return program
    with _lock:
        _programs[key] = program
        while len(_programs) > MAX_PROGRAMS:
            _programs.popitem(last=False)
    return program
