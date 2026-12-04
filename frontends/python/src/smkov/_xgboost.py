"""Saved XGBoost models as intensities."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike, fspath
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _core

# Whether each supported objective has a log link.
OBJECTIVES = {"count:poisson": True, "reg:squarederror": False, "survival:cox": True}
NODE_ARRAYS = ("left_children", "right_children", "split_indices", "default_left")
# The scores of this many nodes are held at once. More makes tracing faster and, when JAX runs
# the function, uses more memory.
BATCH_NODES = 512
FLOAT_LIMIT = float(np.finfo(np.float32).max)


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

    def score(self, features: jax.Array) -> Any:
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
        return scores[..., self.roots].sum(axis=-1)


@dataclass(frozen=True)
class XGBoostModel:
    """A saved XGBoost model. Read one with ``read_xgboost()``.

    ``features`` are the names of its inputs in model order.
    """

    objective: str
    features: tuple[str, ...]
    _initial: float = field(repr=False)
    _batches: tuple[_Trees, ...] = field(repr=False)

    def intensity(
        self,
        features: Callable[..., Mapping[str, Any]],
        baseline: float | Callable[..., Any] | None = None,
    ) -> Callable[..., jax.Array]:
        """The predictions as an intensity or payment of a JACT model.

        ``features(t, d, **inputs)`` returns the value of each feature, shaped like any
        other intensity. A missing value (NaN) follows the default branch of each split.

        A ``survival:cox`` model predicts hazard ratios. It needs the ``baseline`` hazard, as a
        number or as a function like an intensity, on the scale of those ratios. Another model
        is multiplied by the baseline if there is one.
        """
        if baseline is None and self.objective == "survival:cox":
            raise ValueError(
                "A survival:cox model predicts hazard ratios. Give the baseline hazard."
            )

        def intensity(t: Any, d: Any, **inputs: Any) -> jax.Array:
            values = features(t, d, **inputs)
            missing = [name for name in self.features if name not in values]
            if missing:
                raise ValueError(f"The model needs a value for the feature '{missing[0]}'.")
            columns = [jnp.asarray(values[name]) for name in self.features]
            stacked = jnp.stack(jnp.broadcast_arrays(*columns), axis=-1)
            score = jnp.full(stacked.shape[:-1], self._initial)
            for trees in self._batches:
                score = score + trees.score(stacked)
            rate = jnp.exp(score) if OBJECTIVES[self.objective] else score
            if baseline is None:
                return rate
            return rate * (baseline(t, d, **inputs) if callable(baseline) else baseline)

        return intensity


def read_xgboost(file: str | PathLike[str], features: Sequence[str] | None = None) -> XGBoostModel:
    """Read an XGBoost model that ``Booster.save_model("model.json")`` saved.

    The ``xgboost`` package is not needed. The model must be a ``gbtree`` booster with one
    output, numeric splits and the objective ``count:poisson``, ``reg:squarederror`` or
    ``survival:cox``. Train it so that its response is a rate per unit of the solver's time.

    Splits decide as in XGBoost, which compares in single precision. The scores of the trees are
    added in double precision. XGBoost adds them in single precision, so its own predictions can
    differ in about the seventh digit.

    ``features`` names the inputs in model order. It is needed only if the file has no names.
    """
    label = f"XGBoost model '{fspath(file)}'"
    with open(file, encoding="utf-8") as stream:
        try:
            document = json.load(stream)
        except ValueError as error:
            raise ValueError(f"{label}: could not read JSON. {error}") from None
    try:
        return _read(document, features, label)
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(
            f"{label}: expected a model saved by Booster.save_model() as JSON "
            f"({type(error).__name__}: {error})."
        ) from error


def _read(document: Any, names: Sequence[str] | None, label: str) -> XGBoostModel:
    learner = document["learner"]
    booster = learner["gradient_booster"]
    if booster["name"] != "gbtree":
        raise ValueError(f"{label}: the booster must be 'gbtree', not {booster['name']!r}.")
    objective = learner["objective"]["name"]
    if objective not in OBJECTIVES:
        raise ValueError(
            f"{label}: the objective {objective!r} is not supported. Use one of "
            f"{', '.join(OBJECTIVES)}."
        )
    parameters = learner["learner_model_param"]
    if int(parameters["num_class"]) != 0 or int(parameters.get("num_target", 1)) != 1:
        raise ValueError(f"{label}: only models with one output are supported.")
    count = int(parameters["num_feature"])
    features = tuple(learner.get("feature_names") or ()) if names is None else tuple(names)
    if len(features) != count or not all(isinstance(name, str) and name for name in features):
        raise ValueError(f"{label}: give the names of its {count} features in model order.")
    # XGBoost 3.1 writes the intercept as a vector.
    base = float(str(parameters["base_score"]).strip("[]"))
    model = booster["model"]
    if len(model["trees"]) != int(model["gbtree_model_param"]["num_trees"]):
        raise ValueError(f"{label}: the number of trees differs from num_trees.")
    if any(model["tree_info"]):
        raise ValueError(f"{label}: only models with one output are supported.")
    trees = tuple(
        _node_arrays(tree, f"{label}: tree {index}") for index, tree in enumerate(model["trees"])
    )
    initial, roots, *nodes = _core.pack_forest(trees, count, base, OBJECTIVES[objective], label)
    feature, left, right = (np.frombuffer(part).astype(int) for part in nodes[:3])
    default_left = np.frombuffer(nodes[3]) != 0
    forest = _Forest(feature, left, right, default_left, np.frombuffer(nodes[4]))
    return XGBoostModel(objective, features, initial, forest.batches(np.frombuffer(roots)))


def _node_arrays(tree: Mapping[str, Any], label: str) -> tuple[Any, ...]:
    """The arguments of ``pack_forest`` for a tree."""
    parameters = tree["tree_param"]
    size = int(parameters["num_nodes"])
    if int(parameters.get("size_leaf_vector", 1)) > 1:
        raise ValueError(f"{label}: only leaves with one score are supported.")
    if tree.get("categories") or any(tree.get("split_type") or ()):
        raise ValueError(f"{label}: categorical splits are not supported.")
    arrays = [
        np.asarray(tree[name], dtype=np.float64) for name in (*NODE_ARRAYS, "split_conditions")
    ]
    if any(array.shape != (size,) for array in arrays):
        raise ValueError(f"{label}: each array must have {size} nodes.")
    if not (np.isfinite(arrays[:4]).all() and (np.abs(arrays[4]) < FLOAT_LIMIT).all()):
        raise ValueError(f"{label}: the numbers of the nodes must be finite.")
    return (*arrays, int(parameters["num_deleted"]))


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
