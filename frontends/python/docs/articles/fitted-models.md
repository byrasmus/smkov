# Fitted models across languages

Train a rate once and use it in every frontend. smkov reads and writes two formats:

| Format | Holds | Write in Python | Read in Python | Read in R |
|---|---|---|---|---|
| `.smrate` | a GLM with numeric or spline terms, or a single-output network | [`export_rate()`][smkov.export_rate], [`export_torch_rate()`][smkov.export_torch_rate] | [`read_rate()`][smkov.read_rate] | `sm_read_rate()` |
| XGBoost JSON | a `gbtree` booster | `export_rate(booster, "model.json")` or `Booster.save_model()` | [`read_rate()`][smkov.read_rate], [`read_xgboost()`][smkov.read_xgboost] | `sm_read_rate()` |

The same native reader and evaluator serve Python, R, C++ and C, so a file gives the same
predictions in every language. The format and the guarantees are described in
[fitted model exchange](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md).

```python exec="on" source="above" session="exchange"
from pathlib import Path
from tempfile import TemporaryDirectory

import jact
import jax.numpy as jnp
import numpy as np

import smkov

folder = TemporaryDirectory()
directory = Path(folder.name)
```

## A GLM

Export a converged fit with numeric or spline terms and their interactions. The file gives
the response per unit of exposure, as `fit.intensity()` does. Factors and bins are not
exported; give them as numeric columns.

```python exec="on" source="above" result="text" session="exchange"
rng = np.random.default_rng(11)
age = rng.uniform(30, 80, 20000)
exposure = rng.uniform(0.5, 1.0, 20000)
deaths = rng.poisson(exposure * np.exp(-9.5 + 0.09 * age))

fit = smkov.glm(
    deaths, {"age": smkov.Spline(age, df=3, natural=True)}, "poisson", offset=np.log(exposure)
)
file = smkov.export_rate(fit, directory / "mortality.smrate")
rate = smkov.read_rate(file)
print("inputs:", rate.inputs)
print("predictions:", np.asarray(rate.predict(age=jnp.asarray([40.0, 60.0, 80.0]))).round(6))
print(
    "same as the fit:",
    np.allclose(
        rate.predict(age=jnp.asarray([40.0, 60.0, 80.0])),
        fit.predict({"age": np.asarray([40.0, 60.0, 80.0])}),
    ),
)
```

`rate.intensity(features)` maps the projection to the feature names of the file:

```python exec="on" source="above" result="text" session="exchange"
def features(t, d, *, age):
    return {"age": age[:, None] + t}


space = jact.StateSpace(["alive", "dead"], [("alive", "dead")])
model = space.build(transitions={("alive", "dead"): rate.intensity(features)})
result = smkov.solve(model, "alive", 20, 12, record_every=60, age=jnp.asarray([50.0, 65.0]))
print(result.probability[:, :, 0].round(4))
```

Read the same file in R and project it there:

```r
rate <- sm_read_rate("mortality.smrate")
```

## A PyTorch network

`export_rate(net, file, inputs=[...])` writes a fitted float64 `nn.Sequential` with `Linear`,
`Tanh`, `ReLU`, `Sigmoid` or `Identity` layers and one output per row. List the feature names
in the order used in training, and switch the network to evaluation mode. Set
`log_rate=True` if the network returns a log-rate. PyTorch is needed only for training and
export.

```python
import torch

net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).double()
# ... train net on (age, duration) -> log-rate ...
smkov.export_rate(net.eval(), "network.smrate", inputs=["age", "d"], log_rate=True)

rate = smkov.read_rate("network.smrate")
intensity = rate.intensity(lambda t, d, *, age: {"age": age[:, None] + t, "d": d})
```

Supply the same feature transformations as in training. The
[portable rate example](https://github.com/byrasmus/smkov/blob/main/frontends/python/examples/portable_rate.py)
trains a GLM or a network and projects it in R, C++ and C.

## XGBoost

Save a fitted booster as standard XGBoost JSON with `smkov.export_rate(booster, "model.json")`,
`Booster.save_model()` in Python, or `xgb.save()` in R. Reading the file needs only smkov.
Supported models are single-output `gbtree` boosters with numeric splits and objective
`count:poisson`, `reg:squarederror` or `survival:cox`. Train them so that the response is a
rate per unit of the solver's time.

`forest.intensity()` binds the saved feature names to `t`, `d` and individual covariates of
the same name. In this form the native forest evaluator runs on CPU and OpenCL during
`smkov.solve()`, and the function also works in JACT. A Cox booster predicts hazard ratios,
so it needs a `baseline` hazard, a number or a function like an intensity.

```python exec="on" source="above" result="text" session="exchange"
from importlib.resources import files

# A small Cox model in age that ships with the package.
forest = smkov.read_rate(files("smkov.examples") / "xgboost-cox.json")
print(forest.objective, forest.features)
model = space.build(transitions={("alive", "dead"): forest.intensity(baseline=0.02)})
result = smkov.solve(model, "alive", 10, 12, record_every=60, age=jnp.asarray([45.0, 60.0, 65.0]))
print("alive after 10 years:", result.probability[-1, :, 0].round(4))
```

A custom feature function, `forest.intensity(features)`, uses Python's general JAX path.
Pass `features=` to `read_xgboost()` in fitted column order to name or rename the inputs. A
missing value (NaN) follows the default branch of each split.

## Checks across languages

The repository verifies every exchange with files from real training runs: Python to R, C++
and C, and back, against predictions of the training library. An incompatible file is
rejected by every reader. See
[`tests/integration/cross_language`](https://github.com/byrasmus/smkov/tree/main/tests/integration/cross_language).
