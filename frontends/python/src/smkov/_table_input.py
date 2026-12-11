"""Numerical lookup tables shared by every person in a solve."""

from __future__ import annotations

from typing import Any

import jax
import jax.core
import numpy as np


@jax.tree_util.register_pytree_node_class
class Table:
    """Mark a numeric array as a shared lookup table in `solve()` or `check()`.

    Pass `Table(values)` as a named input alongside your per-person arrays. Inside
    the model, use `table.values` with ordinary JAX indexing, `jax.numpy.take()`,
    `jax.numpy.interp()` or `jax.numpy.searchsorted()`. A solve binds the supplied
    values afresh and can reuse the translated function for the same input shapes
    and types.

    Parameters
    ----------
    values
        A one- or two-dimensional numeric array, common to all people. Provide
        finite values. For `searchsorted()`, give a sorted one-dimensional array.

    Raises
    ------
    ValueError
        If the input is not a one- or two-dimensional real numeric array.
    """

    def __init__(self, values: Any) -> None:
        array = values if isinstance(values, (jax.Array, jax.core.Tracer)) else np.asarray(values)
        if array.ndim not in (1, 2) or array.dtype.kind not in "iuf":
            raise ValueError("Table needs a one- or two-dimensional real numeric array.")
        if array.size > np.iinfo(np.int32).max:
            raise ValueError("Table has more than 2^31 - 1 entries.")
        self.values = array

    def tree_flatten(self) -> tuple[tuple[Any], None]:
        return (self.values,), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[Any]) -> Table:
        table = cls.__new__(cls)
        (table.values,) = children
        return table
