# API reference

The Python API groups projection, fitting and diagnostics by topic. The model comes from
`jact.StateSpace`. Cashflows and probability outputs use types from `jact.cashflows` and
`jact.probability`. [JACT](https://github.com/stojl/jact)

| Topic | Names |
|---|---|
| [Solving](solving.md) | [`read_state_space()`][smkov.read_state_space], [`solve()`][smkov.solve], [`prepare()`][smkov.prepare], [`PreparedProjection`][smkov.PreparedProjection], [`devices()`][smkov.devices], [`available_threads()`][smkov.available_threads], [`Device`][smkov.Device] |
| [Results](results.md) | [`check()`][smkov.check], [`to_frame()`][smkov.to_frame], [`report()`][smkov.report], [`SolveCheck`][smkov.SolveCheck], [`OutputSize`][smkov.OutputSize], [`SolveReport`][smkov.SolveReport], [`FunctionReport`][smkov.FunctionReport] |
| [GLMs](glm.md) | [`glm()`][smkov.glm], [`GLMFit`][smkov.GLMFit] |
| [GLM terms](terms.md) | [`Factor`][smkov.Factor], [`Bins`][smkov.Bins], [`Spline`][smkov.Spline] |
| [Rate tables](tables.md) | [`tabulate()`][smkov.tabulate], [`RateTable`][smkov.RateTable], [`TableCheck`][smkov.TableCheck] |
| [Fitted rates](rates.md) | [`export_rate()`][smkov.export_rate], [`export_torch_rate()`][smkov.export_torch_rate], [`read_rate()`][smkov.read_rate], [`read_xgboost()`][smkov.read_xgboost], [`FittedRate`][smkov.FittedRate], [`XGBoostModel`][smkov.XGBoostModel], [`Predictor`][smkov.Predictor] |
| [Compiled kernels](kernels.md) | [`kernels()`][smkov.kernels], [`KernelStatus`][smkov.KernelStatus] |
| [Agent skill](agents.md) | [`agent_skill()`][smkov.agent_skill], [`setup_skill()`][smkov.setup_skill] |
| [Errors and warnings](errors.md) | [`FallbackWarning`][smkov.FallbackWarning], [`UnsupportedFunctionError`][smkov.UnsupportedFunctionError], [`KernelError`][smkov.KernelError] |

`smkov.__version__` is the version of the installed package.
