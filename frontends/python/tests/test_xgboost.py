"""Saved XGBoost models as intensities."""

import json
import math
from pathlib import Path

import jact
import jax.numpy as jnp
import numpy as np
import pytest

import smkov
from smkov._lowering import InputLayout, lower_function

COX = Path(__file__).parents[1] / "examples" / "xgboost-cox.json"
SPACE = jact.StateSpace(["active", "disabled"], [("active", "disabled"), ("disabled", "active")])


def make_tree(left, right, feature, value, default_left):
    size = len(left)
    return {
        "tree_param": {"num_nodes": str(size), "num_deleted": "0", "size_leaf_vector": "1"},
        "left_children": left,
        "right_children": right,
        "split_indices": feature,
        "split_conditions": value,
        "default_left": default_left,
        "split_type": [0] * size,
    }


def make_model(trees, features, objective="reg:squarederror", base="0.25"):
    return {
        "learner": {
            "feature_names": features,
            "learner_model_param": {
                "num_class": "0",
                "num_target": "1",
                "num_feature": str(len(features)),
                "base_score": base,
            },
            "objective": {"name": objective},
            "gradient_booster": {
                "name": "gbtree",
                "model": {
                    "gbtree_model_param": {"num_trees": str(len(trees))},
                    "tree_info": [0] * len(trees),
                    "trees": trees,
                },
            },
        }
    }


# Splits on salary, time, age and duration, in this order.
TREE = make_tree(
    [1, 3, -1, 5, -1, 7, -1, -1, -1],
    [2, 4, -1, 6, -1, 8, -1, -1, -1],
    [0, 1, 0, 2, 0, 3, 0, 0, 0],
    [50, 0.5, 0.25, 60, 0.75, 0.75, 0.5, 0.125, 0.375],
    [0, 0, 0, 1, 0, 0, 0, 0, 0],
)
REDUNDANT = make_tree([1, -1, -1], [2, -1, -1], [4, 0, 0], [1, 0.125, 0.125], [1, 0, 0])
NAMES = ["salary", "t", "age", "d", "unused"]
MODEL = make_model([TREE, TREE, REDUNDANT], NAMES)


def read(tmp_path, model, **options):
    file = tmp_path / "model.json"
    file.write_text(json.dumps(model), encoding="utf-8")
    return smkov.read_xgboost(file, **options)


def test_a_cox_model_gives_the_hazard_ratios_of_xgboost():
    model = smkov.read_xgboost(COX)
    assert (model.objective, model.features) == ("survival:cox", ("age",))
    with pytest.raises(ValueError, match="baseline"):
        model.intensity(lambda t, d, *, age: {"age": age[:, None]})
    age = jnp.asarray([45.0, 60.0, 65.0, jnp.nan])
    ratio = model.intensity(lambda t, d, *, age: {"age": age[:, None]}, baseline=1.0)
    # From predict() in XGBoost 3.1.3, which computes in single precision.
    expected = [0.4068605601787567, 0.6451597809791565, 2.3960206508636475, 2.3960206508636475]
    np.testing.assert_allclose(ratio(0.0, jnp.zeros((1, 1)), age=age)[:, 0], expected, rtol=3e-7)


@pytest.mark.parametrize("baseline", [-0.02, np.nan, np.inf])
@pytest.mark.parametrize("features", [None, lambda t, d, *, age: {"age": age[:, None]}])
def test_a_number_that_is_no_baseline_is_rejected(features, baseline):
    with pytest.raises(ValueError, match="The baseline must be finite and non-negative"):
        smkov.read_xgboost(COX).intensity(features, baseline=baseline)


def test_a_baseline_can_be_a_function():
    model = smkov.read_xgboost(COX)

    def features(t, d, *, age):
        return {"age": age[:, None]}

    ratio = model.intensity(features, baseline=1.0)
    rate = model.intensity(features, baseline=lambda t, d, *, age: 0.02 * t + d)
    t, d, age = 3.0, jnp.asarray([[0.0, 1.0]]), jnp.asarray([45.0, 70.0])
    np.testing.assert_allclose(
        rate(t, d, age=age), ratio(t, d, age=age) * (0.06 + np.asarray(d)), rtol=1e-15
    )


def test_a_model_of_time_and_duration_runs_in_the_engine(tmp_path, same_result, has_machine_code):
    forest = read(tmp_path, MODEL)

    def features(t, d, *, age, salary):
        return {"salary": salary[:, None], "t": t, "age": age[:, None], "d": d, "unused": 0.0}

    def by_hand(t, d, *, age, salary):
        by_age = jnp.where(age[:, None] >= 60, 0.5, jnp.where(d < 0.75, 0.125, 0.375))
        low = jnp.where(t >= 0.5, 0.75, by_age)
        return 0.25 + 2 * jnp.where(salary[:, None] >= 50, 0.25, low) + 0.125

    def solve(rate, solver=smkov.solve, **options):
        transitions = {
            ("active", "disabled"): lambda t, d, **_: 0.2,
            ("disabled", "active"): rate,
        }
        return solver(
            SPACE.build(transitions=transitions),
            "disabled",
            2,
            4,
            initial_duration=0.5,
            age=jnp.asarray([52.0, 60.0, 50.0, 72.0, 59.0]),
            salary=jnp.asarray([40.0, 40.0, 50.0, 49.0, 0.0]),
            **options,
        )

    rate = forest.intensity(features)
    layout = InputLayout(((5,), (5,)), (np.float64, np.float64), 5, 9)
    (lowered,) = lower_function(
        lambda t, d, age, salary: rate(t, d, age=age, salary=salary)[None],
        layout,
        uses_duration=True,
    )
    assert lowered.is_machine_code or not has_machine_code
    result = solve(rate, engine="smkov")
    same_result(result, solve(by_hand, jact.solve))
    same_result(result, solve(rate, jact.solve))

    direct = forest.intensity(baseline=0.25)
    exact = solve(direct, engine="smkov", device="cpu", kernel="generic")
    same_result(exact, solve(direct, jact.solve))
    try:
        gpu = solve(direct, engine="smkov", device="gpu", gpu_fallback=False, kernel="generic")
    except ValueError as error:
        if "GPU execution unavailable" not in str(error):
            raise
    else:
        same_result(gpu, exact)


def test_named_forest_bypasses_jax_lowering_and_reads_missing_values(same_result):
    forest = smkov.read_rate(COX)
    rate = forest.intensity(baseline=0.02)
    space = jact.StateSpace(["healthy", "dead"], [("healthy", "dead")])
    model = space.build(transitions={("healthy", "dead"): rate})
    options = dict(initial="healthy", horizon=2, steps_per_unit=4, age=[45.0, 60.0, np.nan])
    native = smkov.solve(model, engine="smkov", device="cpu", **options)
    assert "_batches" not in vars(forest)
    same_result(native, jact.solve(model, **options))


def random_tree(random, depth, features):
    """A tree whose branches end at different depths, with splits at single-precision numbers."""
    nodes = []

    def add(remaining):
        node = len(nodes)
        nodes.append([-1, -1, 0, float(np.float32(random.normal())), 0])
        if remaining > 0 and (remaining == depth or random.random() < 0.8):
            left, right = add(remaining - 1), add(remaining - 1)
            threshold = float(np.float32(random.normal()))
            nodes[node] = [left, right, int(random.integers(features)), threshold]
            nodes[node].append(int(random.integers(2)))
        return node

    add(depth)
    return make_tree(*map(list, zip(*nodes, strict=True)))


def walk(tree, row):
    node = 0
    while tree["left_children"][node] >= 0:
        value = np.float32(row[tree["split_indices"][node]])
        left = value < np.float32(tree["split_conditions"][node])
        if np.isnan(value):
            left = tree["default_left"][node]
        node = tree["left_children" if left else "right_children"][node]
    return tree["split_conditions"][node]


@pytest.mark.parametrize("batch_nodes", [1, 100, 10000])
def test_random_forests_against_a_walk_through_each_tree(tmp_path, monkeypatch, batch_nodes):
    monkeypatch.setattr("smkov._xgboost.BATCH_NODES", batch_nodes)
    random = np.random.default_rng(3)
    trees = [random_tree(random, depth, 3) for depth in (1, 2, 5, 6, 3, 4, 5, 2)]
    model = read(tmp_path, make_model(trees, ["a", "b", "c"], "count:poisson", "[5E-1]"))
    rows = random.normal(size=(300, 3))
    rows[random.random(rows.shape) < 0.1] = np.nan
    # Doubles on both sides of thresholds, some of which round to the threshold.
    splits = np.asarray([tree["split_conditions"][0] for tree in trees])
    steps = np.asarray([-1e-7, -3e-8, -1e-9, 0.0, 1e-9, 3e-8])
    rows[:48, trees[0]["split_indices"][0]] = (splits[:, None] * (1 + steps)).ravel()
    rows = np.concatenate([rows, np.full((1, 3), np.nan)])
    rate = model.intensity(lambda t, d, *, x: dict(zip("abc", x.T[:, :, None], strict=True)))
    actual = rate(0.0, jnp.zeros((1, 1)), x=jnp.asarray(rows))[:, 0]
    start = float(np.log(np.float32(0.5)))
    expected = [math.exp(start + sum(walk(tree, row) for tree in trees)) for row in rows]
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_the_names_of_the_features_can_be_given(tmp_path):
    model = json.loads(json.dumps(MODEL))
    model["learner"]["feature_names"] = []
    with pytest.raises(ValueError, match="names of its 5 features"):
        read(tmp_path, model)
    with pytest.raises(ValueError, match="names of its 5 features"):
        read(tmp_path, model, features=["salary"])
    named = read(tmp_path, model, features=["s", "t", "a", "d", "u"])
    assert named.features == ("s", "t", "a", "d", "u")
    with pytest.raises(ValueError, match="value for the feature 't'"):
        named.intensity(lambda t, d: {"s": 1.0})(0.0, jnp.zeros((1, 1)))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("gradient_booster", "name"), "dart", "must be 'gbtree'"),
        (("objective", "name"), "binary:logistic", "'binary:logistic' is not supported"),
        (("objective",), None, "expected a saved model"),
        (("learner_model_param", "num_class"), "3", "one output"),
        (("learner_model_param", "num_target"), "2", "one output"),
        (("learner_model_param", "base_score"), "[1E-1,2E-1]", "base_score"),
        (("learner_model_param", "base_score"), "nan", "base_score"),
        (("gradient_booster", "model", "tree_info"), [0, 1, 0], "one output"),
        (("gradient_booster", "model", "gbtree_model_param", "num_trees"), "4", "num_trees"),
    ],
)
def test_unsupported_models_are_rejected(tmp_path, path, value, message):
    model = json.loads(json.dumps(MODEL))
    part = model["learner"]
    for name in path[:-1]:
        part = part[name]
    part[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        read(tmp_path, model)


@pytest.mark.parametrize(
    ("name", "node", "value", "message"),
    [
        ("split_type", 0, 1, "tree 1: categorical splits"),
        ("left_children", 0, 0, "tree 1: a node is visited twice"),
        ("left_children", 0, 9, "tree 1: invalid child"),
        ("right_children", 0, 1.5, "tree 1: invalid child"),
        ("split_indices", 0, 5, "tree 1: invalid child or feature"),
        ("split_conditions", 2, float("nan"), "could not read JSON"),
        ("split_conditions", 2, 1e39, "tree 1: the numbers"),
        ("left_children", 0, float("inf"), "could not read JSON"),
    ],
)
def test_invalid_trees_are_rejected(tmp_path, name, node, value, message):
    model = json.loads(json.dumps(MODEL))
    model["learner"]["gradient_booster"]["model"]["trees"][1][name][node] = value
    with pytest.raises(ValueError, match=message):
        read(tmp_path, model)


def test_files_that_are_not_models_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="expected a saved model"):
        read(tmp_path, [{"nodeid": 0, "leaf": 0.1}])
    file = tmp_path / "model.json"
    file.write_text("not JSON", encoding="utf-8")
    with pytest.raises(ValueError, match="could not read JSON"):
        smkov.read_xgboost(file)


def test_sequential_same_shape_models_do_not_reuse_stale_cache(tmp_path, same_result):
    space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
    age = np.asarray([40.0, 50.0, np.nan])
    for leaf_left, leaf_right in ((0.125, 0.375), (0.625, 1.125), (0.25, 0.875)):
        tree = make_tree(
            [1, -1, -1], [2, -1, -1], [0, 0, 0], [50.0, leaf_left, leaf_right], [1, 0, 0]
        )
        forest = read(tmp_path, make_model([tree], ["age"], base="0.125"))
        model = space.build(transitions={("alive", "dead"): forest.intensity(baseline=0.5)})
        expected = jact.solve(model, initial="alive", horizon=1, steps_per_unit=1, age=age)
        for threads in (1, 2):
            result = smkov.solve(
                model,
                initial="alive",
                horizon=1,
                steps_per_unit=1,
                age=age,
                engine="smkov",
                device="cpu",
                kernel="generic",
                threads=threads,
            )
            same_result(result, expected)
        del model, forest
