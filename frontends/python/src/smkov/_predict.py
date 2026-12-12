"""Exact predictions of any fitted model at the points that a native solve needs."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._interpreter import UnsupportedFunctionError
from ._table_input import Table

# The value of smkov::model::Function::all: the callback may vary over time, duration and person.
ALL_AXES = 7


class Predictor:
    """Use the predictions of any fitted model as an intensity or payment.

    The native solver asks the model for its predictions at every time step, duration cell
    and person of the projection grid, many thousand points per call, and then solves on
    CPU or OpenCL. It skips duration cells that no mass can reach yet, so the model need not
    be defined at durations longer than the time elapsed. The predictions must be finite at
    every point it is asked for. The predictions are exact: nothing is interpolated
    or tabulated on a coarser grid. Use it for models that JAX cannot trace, such as
    scikit-learn estimators, statsmodels results or gradient-boosted trees from other
    libraries. A model that JAX can trace, a fitted ``smkov.glm()`` or a saved XGBoost
    model runs faster through its own path.

    Parameters
    ----------
    model
        An object with a ``predict()`` method, or a function that takes the features and
        returns one prediction per row.

    Raises
    ------
    TypeError
        If ``model`` has no ``predict()`` method and is not callable.

    Examples
    --------
    >>> import numpy as np
    >>> import smkov
    >>> class Gompertz:
    ...     def predict(self, x):
    ...         return 0.0005 * np.exp(0.08 * (x[:, 0] - 40))
    >>> mortality = smkov.Predictor(Gompertz()).intensity(
    ...     lambda t, d, *, age: np.column_stack([age + t])
    ... )
    """

    def __init__(self, model: Any) -> None:
        predict = getattr(model, "predict", None)
        if predict is None and callable(model):
            predict = model
        if not callable(predict):
            raise TypeError("Predictor needs an object with a predict() method or a function.")
        self.predict: Callable[[Any], Any] = predict

    def __repr__(self) -> str:
        return f"Predictor({self.predict!r})"

    def intensity(self, features: Callable[..., Any]) -> Callable[..., jax.Array]:
        """The predictions as an intensity or payment of a JACT model.

        Parameters
        ----------
        features
            ``features(t, d, **inputs)`` returns what ``predict()`` takes, such as a 2-D
            array with one row per point or a Polars or pandas table. Its arguments are
            one-dimensional NumPy arrays with one entry per point: the time ``t``, the
            duration ``d`` and each solve input that it names, at the person of the point.
            Name the inputs as keyword arguments, or take ``**inputs`` for all of them. A
            solve input must be a number or have one value per person.

        Returns
        -------
        callable
            ``intensity(t, d, **inputs)`` for ``jact.StateSpace.build()`` or a cash flow.
            ``smkov.solve()`` evaluates it natively in blocks of points. ``jact.solve()`` and
            ``engine="auto"`` call the model through ``jax.pure_callback()``.

        Raises
        ------
        ValueError
            From a solve, if a prediction is not finite or there is not one per point.
        """
        if not callable(features):
            raise TypeError("features must be a function of t, d and the named solve inputs.")
        wanted = _input_names(features)

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            names = tuple(inputs) if wanted is None else wanted
            missing = [name for name in names if name not in inputs]
            if missing:
                raise ValueError(f"The features need the solve input '{missing[0]}'.")
            # JACT passes one value per person, to be broadcast against the durations.
            values = [jnp.asarray(inputs[name]) for name in names]
            values = [value[:, None] if value.ndim == 1 else value for value in values]
            arrays = jnp.broadcast_arrays(jnp.asarray(t, float), jnp.asarray(d, float), *values)
            shape = arrays[0].shape
            # float64 when JAX has 64-bit types enabled, otherwise float32.
            dtype = jnp.result_type(float)

            def host(*columns: np.ndarray) -> np.ndarray:
                flat = [np.asarray(column).ravel() for column in columns]
                points = dict(zip(names, flat[2:], strict=True))
                values = _predictions(self.predict, features, flat[0], flat[1], points)
                return values.reshape(shape).astype(dtype)

            result = jax.ShapeDtypeStruct(shape, dtype)
            return jax.pure_callback(host, result, *arrays, vmap_method="sequential")

        intensity._smkov_predictor = (self, features, wanted)  # type: ignore[attr-defined]
        return intensity


@dataclass(frozen=True)
class BoundPredictor:
    """A predictor with the positions of the solve inputs that its features read."""

    predict: Callable[[Any], Any]
    features: Callable[..., Any]
    names: tuple[str, ...]
    positions: tuple[int, ...]
    individuals: int

    def native(self, column: Callable[..., np.ndarray]) -> tuple[Any, ...]:
        per_person = [
            np.broadcast_to(column(position, (), True), (self.individuals,))
            for position in self.positions
        ]

        def evaluate(t: memoryview, d: memoryview, person: memoryview, out: memoryview) -> None:
            people = np.frombuffer(person, dtype=np.int32)
            points = {
                name: values[people] for name, values in zip(self.names, per_person, strict=True)
            }
            # Copies, because the engine reuses its buffers after the call and a model may
            # keep or change its input.
            times = np.frombuffer(t, dtype=np.float64).copy()
            durations = np.frombuffer(d, dtype=np.float64).copy()
            values = _predictions(self.predict, self.features, times, durations, points)
            np.frombuffer(out, dtype=np.float64)[:] = values

        return ("callback", evaluate, ALL_AXES)


def bind_predictor(
    predictor: tuple[Predictor, Callable[..., Any], tuple[str, ...] | None],
    inputs: Mapping[str, Any],
    individuals: int,
) -> BoundPredictor:
    """The predictor of an intensity, bound to the inputs of one solve."""
    model, features, wanted = predictor
    paths = jax.tree_util.tree_flatten_with_path(inputs)[0]
    positions = {path[0].key: i for i, (path, _) in enumerate(paths) if len(path) == 1}
    names = tuple(inputs) if wanted is None else wanted
    for name in names:
        if name not in inputs:
            raise UnsupportedFunctionError(f"needs the solve input '{name}', which is missing")
        value = inputs[name]
        if (
            isinstance(value, Table)
            or name not in positions
            or np.shape(value) not in ((), (individuals,))
        ):
            raise UnsupportedFunctionError(
                f"needs '{name}' as a number or one value per individual in a Predictor"
            )
    return BoundPredictor(
        model.predict, features, names, tuple(positions[name] for name in names), individuals
    )


def _input_names(features: Callable[..., Any]) -> tuple[str, ...] | None:
    """The solve inputs that `features` names, or None if it takes all of them."""
    try:
        parameters = list(inspect.signature(features).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return None
    named = [
        parameter.name
        for parameter in parameters[2:]
        if parameter.kind
        in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return tuple(named)


def _predictions(
    predict: Callable[[Any], Any],
    features: Callable[..., Any],
    t: np.ndarray,
    d: np.ndarray,
    inputs: Mapping[str, np.ndarray],
) -> np.ndarray:
    """One float64 prediction per point. The engine reports a prediction that is not finite."""
    values = np.asarray(predict(features(t, d, **inputs)), dtype=np.float64)
    values = values.reshape(-1) if values.ndim == 2 and 1 in values.shape else values
    if values.shape != t.shape:
        raise ValueError(
            f"The model returned {values.size} predictions for {t.size} points. Return one "
            "prediction per row of the features."
        )
    return values
