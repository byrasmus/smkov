# Exchange fitted models

Fit once and move the model file between interfaces. Keep the names, units,
and transformations of the fitted inputs. For transition rates estimated from
event counts, use the fitted response per unit of exposure in the projection.

| Model | Write | Read in R | Read in Python / JACT |
|---|---|---|---|
| Supported numeric GLM | R `sm_export_rate()` or Python `smkov.export_rate()`, using `.smrate` | `sm_read_rate()` | `smkov.read_rate()` |
| Supported single-output network | R `sm_export_rate()` for `nnet`, or Python `smkov.export_rate()` for PyTorch, using `.smrate` | `sm_read_rate()` | `smkov.read_rate()` |
| Supported XGBoost booster | Save standard model JSON using XGBoost in the training language or the R/Python export functions | `sm_read_rate()` or `sm_xgboost()` | `smkov.read_rate()` or `smkov.read_xgboost()` |

For `.smrate` models, pass fitted feature values to the imported rate. In
Python, use `rate.predict(**features)` for a prediction or pass a feature
function to `rate.intensity()` for a JACT model. In R, supply the named inputs
to the imported function or bind it directly as a transition. Apply the same
mapping at projection time when a fitted feature uses a different name or a
transformation such as attained age.

For XGBoost, `t` and `d` name projection time and state duration. Other names
match individual covariates. Python's `forest.intensity()` uses this binding
on the native CPU and OpenCL paths. A Cox model needs the corresponding
baseline hazard. Supported boosters use numeric splits and one output with
`count:poisson`, `reg:squarederror`, or `survival:cox`.

The C++ API reads scalar rates with `smkov::ir::decode_rate()` and tree models
with `smkov::xgboost::read_saved_json()` and `smkov::model::bind_xgboost()`.
The C ABI provides `smkov_v1_ir_decode_rate()` and the
`smkov_v1_xgboost_read()` / `smkov_v1_bind_xgboost()` pair. See the
[frontend coverage table](architecture.md#frontend-coverage) for device support.

## Project one fit in every frontend

The [synthetic observations](../frontends/cpp/examples/fitted-rate/mortality.csv) contain
deaths and person-years at risk by age. Python and R both hold out ages 43,
55, and 67. The predictor uses the age at entry, with `age_score` given by
$(\text{age} - 55) / 15$. Keep that score fixed over the two-year projection.
The GLM uses log exposure during fitting. The PyTorch network fits the log of
the annual rate using the same count likelihood. Each trainer writes
`mortality.smrate` and `reference.csv`. The reference records annual rates
from the original fitted model for the held-out ages.

From the repository root, fit a PyTorch network and read it in R and
Python/JACT. Use `train glm` for the Python GLM. Install PyTorch in the
training environment for `train torch`.

```sh
python frontends/python/examples/portable_rate.py train torch frontends/cpp/examples/fitted-rate/mortality.csv build-exchange/demo
Rscript --vanilla frontends/r/inst/examples/portable-rate.R project build-exchange/demo/mortality.smrate build-exchange/demo/reference.csv
python frontends/python/examples/portable_rate.py project build-exchange/demo/mortality.smrate build-exchange/demo/reference.csv
```

R can produce the same kind of artifact. The two native examples both bind
the imported rate directly to the shared solver. Use the same `project`
commands on either producer's files.

```sh
Rscript --vanilla frontends/r/inst/examples/portable-rate.R train glm frontends/cpp/examples/fitted-rate/mortality.csv build-exchange/r-glm
cmake -S . -B build-exchange -DBUILD_TESTING=OFF -DSMKOV_BUILD_C_API=ON
cmake --build build-exchange --target smkov_project_rate smkov_project_rate_c
build-exchange/smkov_project_rate build-exchange/r-glm/mortality.smrate build-exchange/r-glm/reference.csv
build-exchange/smkov_project_rate_c build-exchange/r-glm/mortality.smrate build-exchange/r-glm/reference.csv
```

C and C++ also fit this Poisson GLM. The fit includes log exposure, and the
exported rate predicts per unit exposure. Both commands take the paths of
the rate file and reference CSV.

```sh
cmake --build build-exchange --target smkov_fit_rate smkov_fit_rate_c
mkdir -p build-exchange/c-glm build-exchange/cpp-glm
build-exchange/smkov_fit_rate_c frontends/cpp/examples/fitted-rate/mortality.csv build-exchange/c-glm/mortality.smrate build-exchange/c-glm/reference.csv
build-exchange/smkov_fit_rate frontends/cpp/examples/fitted-rate/mortality.csv build-exchange/cpp-glm/mortality.smrate build-exchange/cpp-glm/reference.csv
```

Each consumer prints two-year survival and death probabilities for all three
people. In the example run with PyTorch training and R projection, the
two-year survival estimates were 98.27%, 97.32%, and 95.34% at ages 43, 55,
and 67. The benchmark for correctness is the constant-hazard identity
$S(t) = \exp(-t\lambda)$, where $\lambda$ comes from the original fitted
model. The examples compare both states at every quarterly recording. The
held-out rate check uses 15% relative tolerance for the synthetic fit. The
projection checks use tolerances around $10^{-12}$ for numerical agreement.
The [cross-language suite](../tests/integration/cross_language/README.md)
runs the eight CPU training paths and their consumers and checks format rejection.
With `--gpu`, it also requires OpenCL for the C and C++ fits and for every consumer.
Append `--gpu` to a native example above to require its OpenCL path.

[Python exchange examples](../frontends/python/README.md#exchange-fitted-rates) ·
[R exchange reference](https://byrasmus.github.io/smkov/r/reference/sm_export_rate.html) ·
[Native examples](../frontends/cpp/examples/README.md)
