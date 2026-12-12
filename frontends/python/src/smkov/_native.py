"""Intensities and payments written in C++, or taken from a compiled function of a library."""

from __future__ import annotations

import ctypes
import re
import shutil
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core, _kernels
from ._interpreter import UnsupportedFunctionError
from ._table_input import Table

# The bits of smkov::model::Function's axes.
TIME, DURATION, INDIVIDUAL = 1, 2, 4
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


class NativeFunction:
    """An intensity or payment that runs as compiled code, from ``smkov.cpp()`` or
    ``smkov.native()``.

    Call it as ``function(t, d, **inputs)`` like any intensity of ``jact.StateSpace.build()``
    or payment of a cash flow. ``smkov.solve()`` calls the compiled code from its parallel
    kernel, many durations at a time, with no Python during the solve. ``jact.solve()``
    calls it through ``jax.pure_callback()``, one point at a time.

    Attributes
    ----------
    data
        The solve inputs with one value per individual that the code reads.
    params
        The solve inputs that the code reads as parameters, shared by all individuals.
    simd
        Whether the code was compiled to evaluate several durations at once.
    parts
        The code of each part when ``smkov.cpp()`` split it by its inputs: a tuple of terms,
        each a tuple of factors (C++ code or a number). None when it runs whole.
    """

    def __init__(
        self,
        module: Any,
        data: tuple[str, ...],
        params: tuple[str, ...],
        axes: int,
        simd: bool,
        terms: tuple[tuple[float | NativeFunction, ...], ...] | None = None,
        code: str = "",
    ) -> None:
        self._module = module
        self.data = data
        self.params = params
        self._axes = axes
        self.simd = simd
        self._terms = terms
        self._code = code

    @property
    def parts(self) -> tuple[tuple[str | float, ...], ...] | None:
        if self._terms is None:
            return None
        return tuple(
            tuple(part._code if isinstance(part, NativeFunction) else part for part in term)
            for term in self._terms
        )

    def __repr__(self) -> str:
        return f"NativeFunction(data={self.data}, params={self.params}, simd={self.simd})"

    def __call__(self, t: Any, d: Any, **inputs: Any) -> jax.Array:
        for name in (*self.data, *self.params):
            if name not in inputs:
                raise ValueError(f"The C++ function needs the solve input '{name}'.")
        # JACT passes one value per person, to be broadcast against the durations.
        columns = [jnp.asarray(inputs[name], float) for name in self.data]
        columns = [value[:, None] if value.ndim == 1 else value for value in columns]
        arrays = jnp.broadcast_arrays(jnp.asarray(t, float), jnp.asarray(d, float), *columns)
        parameters = [jnp.ravel(jnp.asarray(_values(inputs[name]), float)) for name in self.params]
        shape = arrays[0].shape
        # float64 when JAX has 64-bit types enabled, otherwise float32.
        dtype = jnp.result_type(float)

        def host(*values: np.ndarray) -> np.ndarray:
            flat = [np.ascontiguousarray(value, dtype=np.float64).ravel() for value in values]
            points = len(self.data) + 2
            x = np.column_stack(flat[2:points]).ravel() if self.data else np.zeros(0)
            if not np.isfinite(x).all():
                raise ValueError("The data columns of a C++ function must be finite.")
            out = _core.native_points(self._module, flat[0], flat[1], x, tuple(flat[points:]))
            return np.frombuffer(out, dtype=np.float64).reshape(shape).astype(dtype)

        result = jax.ShapeDtypeStruct(shape, dtype)
        return jax.pure_callback(host, result, *arrays, *parameters, vmap_method="sequential")


def cpp(
    code: str,
    *,
    data: Sequence[str] = (),
    params: Sequence[str] = (),
    includes: Sequence[str] = (),
    simd: bool | None = None,
    split: bool = True,
) -> NativeFunction:
    """Write an intensity or payment in C++.

    ``code`` is the body of a C++ function that returns the value at one point: clock time
    ``t`` and duration ``d``. A single expression without ``return`` is allowed. It can use
    each name in ``data`` as a ``double`` with the value of the individual, and each name in
    ``params`` as a solve input shared by all individuals: a number, or a ``smkov.Table``
    whose first value is ``p``, whole array ``p_`` and length ``p_len_``. Use it for a rate that JAX
    cannot express well, such as one with loops or local arrays.

    ``t`` and ``d`` have the type ``real``. The solver evaluates several durations at once
    with SIMD instructions when the code allows it: declare values that depend on ``t`` or
    ``d`` as ``real`` (or ``auto``) and write ``select(condition, a, b)`` instead of
    ``condition ? a : b`` or ``if``. The functions ``exp``, ``log``, ``log1p``, ``expm1``,
    ``sqrt``, ``pow``, ``sin``, ``cos``, ``tanh``, ``sigmoid``, ``softplus``, ``fmin``,
    ``fmax``, ``fabs``, ``floor``, ``ceil``, ``round`` and ``trunc`` work on both ``real`` and
    ``double``. ``sm_lookup(q_, x, n)`` reads a table at ``floor(x)`` and ``sm_interp(q_, x,
    n)`` interpolates it linearly.

    Code that is a single expression is split at its top-level ``+``, ``-`` and ``*`` into
    parts by the inputs they read, and each part is compiled on its own, so that the solver
    evaluates a part of ``d`` alone once per duration and a part of ``t`` and the data once
    per individual and step, not the whole expression at every point. Code with statements,
    and a quotient, comparison or cast outside parentheses, stays whole. Each solve compares
    the parts with the code as written at a few points and stops if they differ, which a
    macro from ``includes`` without parentheses can cause; ``split=False`` keeps the code
    whole.

    The code is compiled when ``cpp()`` is called, so a syntax error raises at once, with the
    compiler's message. The machine code is kept on disk for later sessions, next to the
    model kernels; no results are kept. This needs GCC or Clang (``SMKOV_CXX``).

    Parameters
    ----------
    code
        The function body or a single expression.
    data
        Names of solve inputs with one value per individual.
    params
        Names of solve inputs that the code reads as shared parameters.
    includes
        Extra ``#include`` lines.
    simd
        None (default) compiles SIMD code when the code allows it and scalar code otherwise,
        with a warning; True requires SIMD code; False compiles scalar code.
    split
        True (default) splits code that is a single expression into parts by their inputs.

    Returns
    -------
    NativeFunction
        An intensity or payment ``function(t, d, **inputs)``.

    Raises
    ------
    ValueError
        If a name is not a C++ identifier, is reserved or appears twice, or the code does
        not compile.
    smkov.KernelError
        If no compiler was found.

    Examples
    --------
    >>> import smkov
    >>> mortality = smkov.cpp(
    ...     "0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))", data=["age"]
    ... )  # doctest: +SKIP
    >>> annuity = smkov.cpp(
    ...     "select(d >= waiting, 0.6 * salary, real(0))", data=["salary"], params=["waiting"]
    ... )  # doctest: +SKIP
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string of C++.")
    data, params = _names(data, params)
    includes = tuple(includes)
    if not all(isinstance(line, str) for line in includes):
        raise TypeError("includes must be strings.")
    if simd is not None and not isinstance(simd, bool):
        raise TypeError("simd must be True, False or None.")
    if not isinstance(split, bool):
        raise TypeError("split must be True or False.")
    flags = _kernels._compile_flags()
    wanted = _core.simd_available() if simd is None else simd
    try:
        module = _compile(code, data, params, includes, wanted, flags)
    except ValueError as error:
        if simd is not None or not wanted:
            raise
        module, wanted = _compile(code, data, params, includes, False, flags), False
        warnings.warn(
            "The C++ code does not compile as SIMD code and was compiled as scalar code, "
            "which is typically two to four times slower. Declare values that depend on t or "
            "d as real and use select(condition, a, b) instead of ?: and if; simd=True shows "
            f"what the compiler objected to.\n{error}",
            UserWarning,
            stacklevel=2,
        )
    whole = NativeFunction(module, data, params, _axes(code, data), wanted, code=code)
    if not split:
        return whole
    terms = _split(code, data, params, includes, wanted, flags)
    if terms is None:
        return whole
    return NativeFunction(module, data, params, whole._axes, wanted, terms, code)


def _axes(code: str, data: tuple[str, ...]) -> int:
    """The axes that code reads: t, d and the data of the individual."""
    names = set(_core.cpp_identifiers(code))
    return (
        (TIME if "t" in names else 0)
        | (DURATION if "d" in names else 0)
        | (INDIVIDUAL if names & set(data) else 0)
    )


def _split(
    code: str,
    data: tuple[str, ...],
    params: tuple[str, ...],
    includes: tuple[str, ...],
    simd: bool,
    flags: str,
) -> tuple[tuple[float | NativeFunction, ...], ...] | None:
    """The terms of the sum of products that code is, each part compiled, or None when the
    code stays whole: it is no such expression, or a part does not compile."""
    terms = _core.cpp_split(code, data)
    if terms is None:
        return None
    built = []
    for term in terms:
        parts: list[float | NativeFunction] = []
        for part in term:
            if not isinstance(part, str):
                parts.append(float(part))
                continue
            names = set(_core.cpp_identifiers(part))
            used = tuple(name for name in data if name in names)
            shared = tuple(p for p in params if p in names or f"{p}_" in names)
            try:
                module = _compile(part, used, shared, includes, simd, flags)
            except ValueError:
                return None
            parts.append(NativeFunction(module, used, shared, _axes(part, used), simd, code=part))
        built.append(tuple(parts))
    return tuple(built)


def native(
    row: Any,
    *,
    points: Any = None,
    data: Sequence[str] = (),
    params: Sequence[str] = (),
    uses: Sequence[str] = ("t", "d"),
) -> NativeFunction:
    """Use a compiled intensity or payment of another library.

    Write the value at one point with ``SM_POINT_FUNCTION`` of ``<smkov/cpu/plugin.h>``,
    which ships with this package (``smkov.include_directory()``), and export its row
    function, so that it is compiled once with your own package:

    .. code-block:: cpp

        #include <smkov/cpu/plugin.h>

        // 1 data column (age), 2 parameters (level, slope)
        SM_POINT_FUNCTION(mortality, 1, 2) {
          SM_USING_MATH;
          return in.par<0>() * exp(in.par<1>() * (in.x<0>() + t)) * (1.0 + exp(-d));
        }
        extern "C" smkov::point_fns mortality_functions() {
          return smkov::point_functions<mortality>();
        }

    The header evaluates several durations at once with SIMD instructions and, on x86-64,
    picks an AVX2 version when the CPU has it. Values that depend on ``t`` or ``d`` are
    ``real``, and ``select()`` replaces ``?:``, as in ``smkov.cpp()``.

    Parameters
    ----------
    row
        The row function ``void row(double t, const double* d, int n, const double* x,
        const double* par, double* out)``, which fills ``out[k]`` for the durations
        ``d[0..n)`` of one individual at time ``t``: a ``ctypes`` function pointer or its
        address as an integer.
    points
        The points function of the same interface, which may be None.
    data
        Names of solve inputs with one value per individual, in the order of ``in.x<j>()``.
    params
        Names of solve inputs, numbers or ``smkov.Table``, whose values follow one another
        in ``in.par<i>()``.
    uses
        Which of ``"t"`` and ``"d"`` the function reads.

    Returns
    -------
    NativeFunction
        An intensity or payment ``function(t, d, **inputs)``.

    Examples
    --------
    >>> import ctypes, smkov
    >>> class PointFns(ctypes.Structure):
    ...     _fields_ = [("row", ctypes.c_void_p), ("points", ctypes.c_void_p)]
    >>> library = ctypes.CDLL("./hazards.so")  # doctest: +SKIP
    >>> library.mortality_functions.restype = PointFns  # doctest: +SKIP
    >>> found = library.mortality_functions()  # doctest: +SKIP
    >>> mortality = smkov.native(
    ...     found.row, points=found.points, data=["age"], params=["level", "slope"]
    ... )  # doctest: +SKIP
    """
    data, params = _names(data, params)
    unknown = set(uses) - {"t", "d"}
    if unknown or isinstance(uses, str):
        raise ValueError('uses must list "t", "d" or both.')
    axes = (TIME if "t" in uses else 0) | (DURATION if "d" in uses else 0)
    module = _core.native_pointer(_address(row, "row"), _address(points, "points"))
    return NativeFunction(module, data, params, axes | (INDIVIDUAL if data else 0), False)


def include_directory() -> Path:
    """The directory with the engine's C++ headers, for ``-I`` when you build a function
    for ``smkov.native()``.

    Examples
    --------
    >>> import smkov
    >>> (smkov.include_directory() / "smkov" / "cpu" / "plugin.h").is_file()
    True
    """
    return _kernels._include_directory()


@dataclass(frozen=True)
class BoundNative:
    """A compiled function with the positions of its solve inputs."""

    module: Any
    data: tuple[int, ...]
    params: tuple[tuple[int, ...], ...]
    individuals: int
    axes: int
    parts: tuple[tuple[float | BoundNative, ...], ...] | None = None
    grid: tuple[float, float] = (0.0, 0.0)

    def native(self, column: Callable[..., np.ndarray]) -> tuple[Any, ...]:
        columns = tuple(
            np.ascontiguousarray(np.broadcast_to(column(position, ()), (self.individuals,)))
            for position in self.data
        )
        parameters = tuple(
            np.concatenate([column(position, None) for position in group]) for group in self.params
        )
        whole = ("native", self.module, columns, parameters, self.axes)
        if self.parts is None:
            return whole
        terms = tuple(
            tuple(part.native(column) if isinstance(part, BoundNative) else part for part in term)
            for term in self.parts
        )
        return ("split", whole, terms, *self.grid)


def bind_native(
    function: NativeFunction,
    inputs: Mapping[str, Any],
    individuals: int,
    grid: tuple[float, float] = (0.0, 0.0),
) -> BoundNative:
    """A compiled function, bound to the inputs of one solve. `grid` is the horizon and the
    step, where each solve compares a split function with the code as written."""
    paths = jax.tree_util.tree_flatten_with_path(inputs)[0]
    positions = {path[0].key: i for i, (path, _) in enumerate(paths) if len(path) == 1}
    for name in (*function.data, *function.params):
        if name not in inputs:
            raise UnsupportedFunctionError(f"needs the solve input '{name}', which is missing")
    for name in function.data:
        if name not in positions or np.shape(inputs[name]) not in ((), (individuals,)):
            raise UnsupportedFunctionError(
                f"needs '{name}' as a number or one value per individual"
            )
    groups = []
    for name in function.params:
        group = tuple(i for i, (path, _) in enumerate(paths) if path[0].key == name)
        number = name in positions and np.shape(inputs[name]) == ()
        if not (number or isinstance(inputs[name], Table)) or len(group) != 1:
            raise UnsupportedFunctionError(f"needs '{name}' as a number or a smkov.Table")
        groups.append(group)
    parts = None
    if function._terms is not None:
        parts = tuple(
            tuple(
                bind_native(part, inputs, individuals) if isinstance(part, NativeFunction) else part
                for part in term
            )
            for term in function._terms
        )
    return BoundNative(
        function._module,
        tuple(positions[name] for name in function.data),
        tuple(groups),
        individuals,
        function._axes,
        parts,
        grid,
    )


def _names(data: Sequence[str], params: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if isinstance(data, str) or isinstance(params, str):
        raise TypeError("data and params must be sequences of names, such as ['age'].")
    data, params = tuple(data), tuple(params)
    for name in (*data, *params):
        if not isinstance(name, str) or not IDENTIFIER.match(name):
            raise ValueError(f"'{name}' is not a valid C++ identifier.")
        if _core.reserved_cpp_name(name):
            raise ValueError(f"'{name}' is reserved in C++ functions; use another name.")
    if len(set(data + params)) < len(data + params):
        raise ValueError("The names in data and params must be unique.")
    return data, params


def _address(function: Any, what: str) -> int:
    if function is None:
        if what == "row":
            raise TypeError("row must be a ctypes function pointer or an address.")
        return 0
    if isinstance(function, int) and not isinstance(function, bool):
        return function
    if isinstance(function, str | bytes):
        raise TypeError(f"{what} must be a ctypes function pointer or an address.")
    try:
        return ctypes.cast(function, ctypes.c_void_p).value or 0
    except (TypeError, ctypes.ArgumentError):
        raise TypeError(f"{what} must be a ctypes function pointer or an address.") from None


def _values(value: Any) -> Any:
    return value.values if isinstance(value, Table) else value


def _compile(
    code: str,
    data: tuple[str, ...],
    params: tuple[str, ...],
    includes: tuple[str, ...],
    simd: bool,
    flags: str,
) -> Any:
    compiler = _kernels._compiler()
    return _core.cpp_module(
        code,
        data,
        params,
        includes,
        simd,
        flags,
        str(_kernels._include_directory()),
        str(_kernels._cache_directory()),
        str(Path(_core.__file__)),
        _kernels._compile,
        shutil.which(compiler[0]) or compiler[0],
    )
