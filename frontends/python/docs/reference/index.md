# API reference

Every public name of the `smkov` package, grouped by topic as in the
[R reference](https://byrasmus.github.io/smkov/r/reference/). Models, cashflows and
probability outputs come from [JACT](https://github.com/stojl/jact): `jact.StateSpace`,
`jact.cashflows` and `jact.probability`.

| Topic | Names | In R |
|---|---|---|
| [Solving](solving.md) | [`solve()`][smkov.solve] | `solve_model()` |
| [GLMs](glm.md) | [`glm()`][smkov.glm], [`GLMFit`][smkov.GLMFit] | `sm_glm()`, `predict.sm_glm()`, `glm_to_r()` |
| [GLM terms](terms.md) | [`Factor`][smkov.Factor], [`Bins`][smkov.Bins], [`Spline`][smkov.Spline] | formula terms, `cut()`, `splines::bs()`, `splines::ns()` |
| [Fitted rates](rates.md) | [`export_rate()`][smkov.export_rate], [`export_torch_rate()`][smkov.export_torch_rate], [`read_rate()`][smkov.read_rate], [`read_xgboost()`][smkov.read_xgboost], [`FittedRate`][smkov.FittedRate], [`XGBoostModel`][smkov.XGBoostModel] | `sm_export_rate()`, `sm_read_rate()`, `sm_xgboost()` |
| [Compiled kernels](kernels.md) | [`kernels()`][smkov.kernels], [`KernelStatus`][smkov.KernelStatus] | `sm_report()`, `sm_warm()` |
| [Errors and warnings](errors.md) | [`FallbackWarning`][smkov.FallbackWarning], [`UnsupportedFunctionError`][smkov.UnsupportedFunctionError], [`KernelError`][smkov.KernelError] | conditions of class `smkov_*` |

`smkov.__version__` is the version of the installed package.
