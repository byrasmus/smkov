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
import jax.core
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


class _Hashed:
    """A key that computes the hash of its nested tuples once."""

    __slots__ = ("hash", "key")

    def __init__(self, key: Any) -> None:
        self.key = key
        self.hash = hash(key)

    def __hash__(self) -> int:
        return self.hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Hashed) and self.hash == other.hash and self.key == other.key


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


_SCALARS = frozenset((type(None), str, bool, int, float))
_ARRAYS: set[type] = set()  # the types of concrete JAX arrays seen so far
_NO_DEFAULTS = ((),)  # _captured_key() of the defaults of a function without any


def is_concrete_array(value: Any) -> bool:
    """Whether a value is a JAX array that no trace of JAX holds."""
    kind = type(value)
    if kind in _ARRAYS:
        return True
    if isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
        _ARRAYS.add(kind)
        return True
    return False


def _captured_key(value: Any, outer: tuple[FunctionType, ...]) -> Any:
    """The key of an immutable value that a function reads. _MutableError for any other."""
    kind = type(value)
    if kind in _SCALARS:
        return _key(value)
    if kind is tuple:
        return tuple([_captured_key(part, outer) for part in value])
    if kind is FunctionType:
        return _Same(value) if _is_library(value) else _function_key(value, outer)
    if is_concrete_array(value):
        return _Same(value)
    if isinstance(value, np.generic):
        return kind, value.tobytes()
    if _is_library(value):
        return _Same(value)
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
        cells = [_captured_key(cell.cell_contents, outer) for cell in function.__closure__ or ()]
    except ValueError:  # a variable without a value yet
        raise _MutableError from None
    if function.__defaults__ is None and not function.__kwdefaults__:
        defaults = _NO_DEFAULTS
    else:
        given = (function.__defaults__ or (), *sorted((function.__kwdefaults__ or {}).items()))
        defaults = _captured_key(given, outer)
    return function.__code__, tuple(read), tuple(cells), defaults


def _number_key(value: Any) -> Any:
    return type(value), value


def _float_key(value: float) -> Any:
    return float, value.hex()  # separates -0.0 from 0.0, and NaN equals itself


def _mapping_key(value: Mapping[Any, Any]) -> Any:
    return tuple([(_key(name), _key(part)) for name, part in value.items()])


def _sequence_key(value: tuple[Any, ...] | list[Any]) -> Any:
    return type(value), tuple([_key(part) for part in value])


def _plain_function_key(value: FunctionType) -> Any:
    try:
        return _function_key(value)
    except _MutableError:
        return _Same(value)


def _dataclass_key(names: tuple[str, ...]) -> Callable[[Any], Any]:
    def key(value: Any) -> Any:
        return type(value), tuple([_key(getattr(value, name)) for name in names])

    return key


def _unknown_key(value: Any) -> Any:
    raise TypeError(f"internal: no key for {type(value).__name__}.")


def _key_of_type(kind: type) -> Callable[[Any], Any]:
    """How `_key()` describes values of a type. It depends on the type alone."""
    if kind is type(None) or issubclass(kind, str | bool | int):
        return _number_key
    if issubclass(kind, float):
        return _float_key
    if issubclass(kind, Mapping):
        return _mapping_key
    if issubclass(kind, tuple | list):
        return _sequence_key
    if kind is FunctionType:
        return _plain_function_key
    # callable() of a value asks its type, as here, and not the value.
    if any("__call__" in vars(base) for base in kind.__mro__) or issubclass(kind, jact.StateSpace):
        return _Same
    if is_dataclass(kind):
        return _dataclass_key(tuple(field.name for field in fields(kind)))
    return _unknown_key


# The way to describe each type that `_key()` has seen. Types are few, but a program can
# make new ones, so the table is emptied when it is full.
_KEYS_OF_TYPES: dict[type, Callable[[Any], Any]] = {}
_MAX_TYPES = 256


def _key(value: Any) -> Any:
    """A hashable description of a part of a solve. TypeError for an unknown type."""
    kind = type(value)
    key = _KEYS_OF_TYPES.get(kind)
    if key is None:
        key = _key_of_type(kind)
        if len(_KEYS_OF_TYPES) >= _MAX_TYPES:
            _KEYS_OF_TYPES.clear()
        _KEYS_OF_TYPES[kind] = key
    return key(value)


def _input_key(leaf: Any) -> Any:
    # With 64-bit numbers enabled, the type of an array that is not weakly typed is its own.
    if is_concrete_array(leaf) and not leaf.weak_type:
        return leaf.shape, leaf.dtype
    return jnp.shape(leaf), jnp.result_type(leaf)


def inputs_key(inputs: dict[str, Any]) -> Any:
    """The names, shapes and types of the solve inputs, with 64-bit numbers enabled."""
    leaves, tree = jax.tree.flatten(inputs)
    return tree, tuple([_input_key(leaf) for leaf in leaves])


def cached_program(
    model: Any, inputs: Any, static: tuple[Any, ...], lower: Callable[[], Program]
) -> Program:
    """`lower()`, or its earlier value for the same model, inputs_key() and static arguments.

    A program that reads values of an outer trace is not kept, as the trace ends.
    """
    try:
        key = _Hashed((_Same(model), inputs, _key(static)))
    except TypeError:
        return lower()
    with _lock:
        found = _programs.get(key)
        if found is not None:
            _programs.move_to_end(key)
            return found
    program = lower()
    if program.captured:
        return program
    with _lock:
        _programs[key] = program
        while len(_programs) > MAX_PROGRAMS:
            _programs.popitem(last=False)
    return program
