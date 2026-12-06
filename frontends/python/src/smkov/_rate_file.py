"""Use a portable fitted rate in Python, JACT and the native solver."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core
from ._expression import Graph
from ._glm import GLMFit
from ._interpreter import UNARY, Interpreter, UnsupportedFunctionError, object_array
from ._terms import Number, SplineTerm
from ._xgboost import XGBoostModel, _read_xgboost_stream

if TYPE_CHECKING:
    from torch import nn  # pyright: ignore[reportMissingImports]  # the optional `torch` extra
    from xgboost import Booster, XGBModel

# These are bindings of scalar IR operations to JAX primitives. The native
# reader checks the operations and their operand counts before JAX sees them.
_OPERATIONS = {
    **{op: getattr(jnp, name) for name, op in UNARY.items() if name != "neg"},
    "neg": jnp.negative,
    "+": jnp.add,
    "-": jnp.subtract,
    "*": jnp.multiply,
    "/": jnp.divide,
    "^": jnp.power,
    "<": jnp.less,
    "<=": jnp.less_equal,
    ">": jnp.greater,
    ">=": jnp.greater_equal,
    "==": jnp.equal,
    "!=": jnp.not_equal,
    "not": jnp.logical_not,
    "&": jnp.logical_and,
    "|": jnp.logical_or,
    "pmin": jnp.minimum,
    "pmax": jnp.maximum,
    "trunc": jnp.trunc,
    "ifelse": jnp.where,
}

_Node = tuple[str, tuple[int, ...], float | None, str | None]


class FittedRate:
    """A portable fitted rate with named numeric inputs."""

    def __init__(self, nodes: tuple[_Node, ...], output: int) -> None:
        self._nodes = nodes
        self._output = output
        self._inputs = tuple(dict.fromkeys(name for _, _, _, name in nodes if name is not None))

    @property
    def inputs(self) -> tuple[str, ...]:
        """The names of the features the fitted rate reads."""
        return self._inputs

    def predict(self, **features: Any) -> jax.Array:
        """Evaluate the fitted rate on broadcastable named numeric features."""
        missing = [name for name in self.inputs if name not in features]
        if missing:
            raise ValueError(f"Fitted rate needs the feature(s) {', '.join(missing)}.")
        values = []
        for op, args, value, name in self._nodes:
            if op == "leaf":
                assert name is not None
                found = features[name]
            elif op == "const":
                found = value
            elif op == "sm_lookup":
                table = jnp.asarray([self._nodes[index][2] for index in args[1:]], dtype=float)
                found = jnp.take(table, values[args[0]].astype(jnp.int32), mode="clip")
            else:
                found = _OPERATIONS[op](*(values[index] for index in args))
            values.append(jnp.asarray(found, dtype=float))
        return values[self._output]

    def intensity(self, features: Callable[..., Mapping[str, Any]]) -> Callable[..., jax.Array]:
        """Build a transition intensity from `features(t, d, **inputs)` for JACT or smkov."""

        @wraps(features)
        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            return self.predict(**features(t, d, **inputs))

        return intensity


def read_rate(
    file: str | Path, *, features: Sequence[str] | None = None
) -> FittedRate | XGBoostModel:
    """Read a portable scalar rate or an XGBoost JSON model from any language."""
    with Path(file).open("rb") as stream:
        prefix = stream.read(64)
        stream.seek(0)
        if prefix.lstrip().startswith(b"{"):
            return _read_xgboost_stream(stream, features, f"XGBoost model '{file}'")
        if features is not None:
            raise ValueError("Use features= when reading an XGBoost model.")
        limit, _ = _core.rate_limits()
        nodes, output = _core.decode_rate(stream.read(limit + 1))
    return FittedRate(nodes, output)


def export_rate(
    fit: GLMFit | nn.Sequential | Booster | XGBModel,
    file: str | Path,
    *,
    inputs: Sequence[str] | None = None,
    log_rate: bool = False,
) -> Path:
    """Write a fitted smkov GLM, PyTorch network, or XGBoost booster.

    Numeric and spline terms and their interactions are included. The file
    gives the fitted response per unit exposure, as `fit.intensity()` does.
    For PyTorch, set `inputs` to the fitted feature names in column order.
    Set `log_rate=True` to exponentiate a network's log-rate output.
    Use a `.json` path to save a fitted XGBoost booster in its standard format.
    """
    if not isinstance(fit, GLMFit):
        if inputs is None and Path(file).suffix.lower() == ".json":
            from xgboost import Booster, XGBModel

            if isinstance(fit, XGBModel):
                fit = fit.get_booster()
            if not isinstance(fit, Booster) or log_rate:
                raise TypeError("Pass a fitted XGBoost booster and a .json path.")
            return _write_rate(bytes(fit.save_raw(raw_format="json")), file)
        if inputs is None:
            raise TypeError(
                "Pass a fitted GLM, a PyTorch network with inputs=, or an XGBoost booster."
            )
        from ._torch_rate import export_torch_rate

        return export_torch_rate(fit, file, inputs=inputs, log_rate=log_rate)
    if inputs is not None or log_rate:
        raise ValueError("Use inputs= and log_rate= with a fitted neural network.")
    if not fit.converged:
        raise ValueError("Refit the model before exporting a GLM that did not converge.")
    if any(not isinstance(term, (Number, SplineTerm)) for term in fit._terms):
        raise ValueError("Export requires scalar numeric or spline terms without fitted levels.")
    names = tuple(term.name for term in fit._terms)
    intensity = fit.intensity(lambda t, d, *, features: features)

    def prediction(*features: Any) -> Any:
        return intensity(None, None, features=dict(zip(names, features, strict=True)))

    interpreter = Interpreter()
    leaves = [object_array([interpreter.graph.leaf(name)], ()) for name in names]
    with jax.enable_x64(True):
        shapes = [jax.ShapeDtypeStruct((), np.float64) for _ in names]
        traced = jax.make_jaxpr(prediction)(*shapes)
        try:
            (output,) = interpreter.run(traced.jaxpr, traced.consts, leaves)
        except UnsupportedFunctionError as error:
            raise ValueError(f"Cannot export this fitted rate: {error}.") from error
    graph, root = _freeze_rate(interpreter, int(interpreter.lift(output).item()))
    return _write_rate(_core.encode_rate(tuple(graph.nodes), root), file)


def _freeze_rate(interpreter: Interpreter, output: int) -> tuple[Graph, int]:
    """Replace captured JAX coefficient arrays with their frozen scalar entries."""
    source = interpreter.graph
    frozen = Graph()
    remap: dict[int, int] = {}
    for index in source.reachable(output):
        op, args, value, leaf = source.nodes[index]
        if op == "const":
            assert value is not None
            remap[index] = frozen.constant(value)
        elif op == "leaf" and isinstance(leaf, tuple):
            _, vector, position = leaf
            remap[index] = frozen.constant(float(interpreter.vectors[vector][position]))
        elif op == "leaf":
            remap[index] = frozen.leaf(leaf)
        else:
            remap[index] = frozen.add(op, *(remap[arg] for arg in args))
    return frozen, remap[output]


def _write_rate(bytes_out: bytes, file: str | Path) -> Path:
    target = Path(file)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".smkov-rate-", delete=False
        ) as out:
            temporary = Path(out.name)
            out.write(bytes_out)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
