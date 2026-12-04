"""Programs of recent solves, for calls outside `jax.jit`.

Translating a model takes longer than a small solve. Like `jax.jit` and JACT, the cache
recognises a function by its identity, so the numbers that a function captured are read
once. A program holds no inputs and no results of a solve.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import jact
import jax
import jax.numpy as jnp

from ._program import Program

MAX_PROGRAMS = 32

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
    """`lower()`, or its earlier value for the same model, inputs_key() and static arguments."""
    try:
        key = (_Same(model), inputs, _key(static))
    except TypeError:
        return lower()
    with _lock:
        if key in _programs:
            _programs.move_to_end(key)
            return _programs[key]
    program = lower()
    with _lock:
        _programs[key] = program
        while len(_programs) > MAX_PROGRAMS:
            _programs.popitem(last=False)
    return program
