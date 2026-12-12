"""Saved XGBoost models as intensities."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from os import PathLike, fspath
from typing import IO, Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core
from ._interpreter import UnsupportedFunctionError

# The scores of this many nodes are held at once. More makes tracing faster and, when JAX runs
# the function, uses more memory.
BATCH_NODES = 512


@dataclass(frozen=True)
class _Level:
    """Splits whose children are leaves or splits of earlier levels."""

    feature: np.ndarray
    threshold: np.ndarray
    default_left: np.ndarray
    left: np.ndarray  # positions among all earlier scores
    right: np.ndarray


@dataclass(frozen=True)
class _Trees:
    """Trees that are evaluated together: the scores of their leaves, then levels of splits."""

    leaves: np.ndarray
    levels: tuple[_Level, ...]
    roots: np.ndarray  # positions among all scores, one per tree

    def tree_scores(self, features: jax.Array) -> Any:
        scores: Any = self.leaves
        for level in self.levels:
            value = features[..., level.feature]
            # A missing value is below no threshold, and at or above none.
            goes_left = jnp.where(
                level.default_left, ~(value >= level.threshold), value < level.threshold
            )
            new = jnp.where(goes_left, scores[..., level.left], scores[..., level.right])
            earlier = jnp.broadcast_to(scores, (*new.shape[:-1], scores.shape[-1]))
            scores = jnp.concatenate([earlier, new], axis=-1)
        return scores[..., self.roots]


@dataclass(frozen=True)
class BoundForest:
    """A native fitted forest with positions of its solve covariates."""

    handle: Any
    columns: tuple[int, ...]
    individuals: int
    baseline: float
    threads: int

    def native(self, column: Callable[..., np.ndarray]) -> tuple[Any, ...]:
        data = tuple(
            np.ascontiguousarray(np.broadcast_to(column(position, (), True), (self.individuals,)))
            for position in self.columns
        )
        return self.handle, data, (self.baseline, self.threads)


@dataclass(frozen=True)
class XGBoostModel:
    """A saved XGBoost model. Read one with ``read_xgboost()`` or ``read_rate()``.

    Attributes
    ----------
    objective
        ``"count:poisson"``, ``"reg:squarederror"`` or ``"survival:cox"``.
    features
        The names of its inputs in model order.
    """

    objective: str
    features: tuple[str, ...]
    _handle: Any = field(repr=False)
    _columns: tuple[str, ...] = field(repr=False)
    _log_link: bool = field(repr=False)
    _needs_baseline: bool = field(repr=False)
    _nodes: tuple[Any, ...] = field(repr=False)

    @cached_property
    def _batches(self) -> tuple[_Trees, ...]:
        _, roots, *nodes = self._nodes
        feature, left, right = (np.frombuffer(part).astype(int) for part in nodes[:3])
        default_left = np.frombuffer(nodes[3]) != 0
        return _Forest(feature, left, right, default_left, np.frombuffer(nodes[4])).batches(
            np.frombuffer(roots)
        )

    def intensity(
        self,
        features: Callable[..., Mapping[str, Any]] | None = None,
        baseline: float | Callable[..., Any] | None = None,
    ) -> Callable[..., jax.Array]:
        """The predictions as an intensity or payment of a JACT model.

        With no feature callback, names bind to time ``t``, duration ``d`` and named
        individual covariates. smkov uses its native forest evaluator on CPU or OpenCL.
        A callback can provide transformed features as in other JACT intensities.
        A missing value (NaN) follows the default branch of each split.

        A ``survival:cox`` model predicts hazard ratios. It needs the ``baseline`` hazard, as a
        number or as a function like an intensity, on the scale of those ratios. Another model
        is multiplied by the baseline if there is one.

        Parameters
        ----------
        features
            Optional ``features(t, d, **inputs)`` that returns a value for every name in
            ``features``. Without it, each name binds to ``t``, ``d`` or the solve input of
            the same name, and the native evaluator runs.
        baseline
            A non-negative number or a function like an intensity.

        Raises
        ------
        ValueError
            For a Cox model without a baseline, or a negative or infinite baseline.

        Examples
        --------
        >>> from importlib.resources import files
        >>> import smkov
        >>> forest = smkov.read_xgboost(files("smkov.examples") / "xgboost-cox.json")
        >>> forest.objective, forest.features
        ('survival:cox', ('age',))
        >>> mortality = forest.intensity(baseline=0.02)
        """
        if baseline is None and self._needs_baseline:
            raise ValueError(
                "A survival:cox model predicts hazard ratios. Give the baseline hazard."
            )

        if baseline is not None and not callable(baseline):
            baseline = float(baseline)
            if not np.isfinite(baseline) or baseline < 0:
                raise ValueError("The baseline must be finite and non-negative.")

        direct = features is None

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            values = (
                {
                    **{name: jnp.asarray(value)[..., None] for name, value in inputs.items()},
                    "t": t,
                    "d": d,
                }
                if features is None
                else features(t, d, **inputs)
            )
            required = self._columns if direct else self.features
            missing = [name for name in required if name not in values]
            if missing:
                raise ValueError(f"The model needs a value for the feature '{missing[0]}'.")
            columns = [jnp.asarray(values.get(name, 0.0)) for name in self.features]
            stacked = jnp.stack(jnp.broadcast_arrays(*columns), axis=-1)
            dtype = jnp.float32 if direct else float
            score = jnp.full(stacked.shape[:-1], self._nodes[0], dtype=dtype)
            for trees in self._batches:
                contributions = trees.tree_scores(stacked)
                if direct:
                    score, _ = jax.lax.scan(
                        lambda total, leaf: (total + leaf, None),
                        score,
                        jnp.moveaxis(contributions.astype(jnp.float32), -1, 0),
                    )
                else:
                    score = score + contributions.sum(axis=-1)
            score = score.astype(float)
            rate = jnp.exp(score) if self._log_link else score
            if baseline is None:
                return rate
            return rate * (baseline(t, d, **inputs) if callable(baseline) else baseline)

        if direct and not callable(baseline):
            scale = 1.0 if baseline is None else baseline
            intensity._smkov_forest = (self, scale)  # pyright: ignore[reportFunctionMemberAccess]
        return intensity

    def _bind(
        self, inputs: Mapping[str, Any], individuals: int, threads: int, scale: float
    ) -> BoundForest:
        names = {
            path[0].key: i
            for i, (path, _) in enumerate(jax.tree_util.tree_flatten_with_path(inputs)[0])
            if len(path) == 1
        }
        columns = []
        for name in self._columns:
            if name not in names or np.shape(inputs[name]) not in ((), (individuals,)):
                raise UnsupportedFunctionError(
                    f"needs '{name}' as a numeric scalar or one value per individual"
                )
            columns.append(names[name])
        return BoundForest(self._handle, tuple(columns), individuals, scale, threads)


def read_xgboost(file: str | PathLike[str], features: Sequence[str] | None = None) -> XGBoostModel:
    """Read an XGBoost model that ``Booster.save_model("model.json")`` saved.

    The ``xgboost`` package is not needed. The model must be a ``gbtree`` booster with one
    output, numeric splits and the objective ``count:poisson``, ``reg:squarederror`` or
    ``survival:cox``. Train it so that its response is a rate per unit of the solver's time.

    The native evaluator and the direct JACT intensity use float32 splits and
    add the trees in saved order. A custom feature callback uses the general JAX expression path.

    ``features`` names the inputs in model order. It is needed only if the file has no names.

    Raises
    ------
    ValueError
        For an unsupported booster, objective or split, or a damaged file.
    """
    label = f"XGBoost model '{fspath(file)}'"
    with open(file, "rb") as stream:
        return _read_xgboost_stream(stream, features, label)


def _read_xgboost_stream(
    stream: IO[bytes], features: Sequence[str] | None, label: str
) -> XGBoostModel:
    if isinstance(features, str) or (features is not None and not len(features)):
        raise ValueError("Give fitted feature names in model column order.")
    names = () if features is None else tuple(features)
    return XGBoostModel(
        *_core.read_xgboost(stream.read(_core.xgboost_json_limit() + 1), names, label)
    )


@dataclass(frozen=True)
class _Forest:
    """The distinct nodes of a model. A child is listed before its parents."""

    feature: np.ndarray  # -1 for a leaf
    left: np.ndarray
    right: np.ndarray
    default_left: np.ndarray
    value: np.ndarray

    def batches(self, roots: np.ndarray) -> tuple[_Trees, ...]:
        """The trees in model order, a number of them at a time."""
        batches = []
        members: list[int] = []
        nodes: set[int] = set()
        for root in roots.astype(int).tolist():
            tree = self._below(root)
            if members and len(nodes | tree) > BATCH_NODES:
                batches.append(self._arrange(members, nodes))
                members, nodes = [], set()
            members.append(root)
            nodes |= tree
        return (*batches, self._arrange(members, nodes)) if members else ()

    def _below(self, root: int) -> set[int]:
        found: set[int] = set()
        pending = [root]
        while pending:
            node = pending.pop()
            if node not in found:
                found.add(node)
                if self.feature[node] >= 0:
                    pending += [int(self.left[node]), int(self.right[node])]
        return found

    def _arrange(self, roots: list[int], nodes: set[int]) -> _Trees:
        height: dict[int, int] = {}
        for node in sorted(nodes):
            children = [self.left[node], self.right[node]] if self.feature[node] >= 0 else []
            height[node] = 1 + max((height[child] for child in children), default=-1)
        ordered = sorted(nodes, key=lambda node: (height[node], node))
        position = np.zeros(len(self.feature), dtype=int)
        position[ordered] = np.arange(len(ordered))
        ranks = [
            [node for node in ordered if height[node] == rank]
            for rank in range(max(height.values()) + 1)
        ]
        levels = tuple(
            _Level(
                self.feature[rank],
                self.value[rank],
                self.default_left[rank],
                position[self.left[rank]],
                position[self.right[rank]],
            )
            for rank in ranks[1:]
        )
        return _Trees(self.value[ranks[0]], levels, position[roots])
