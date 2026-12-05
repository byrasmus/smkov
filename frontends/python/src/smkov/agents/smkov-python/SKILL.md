---
name: smkov-python
description: Use smkov from Python to fit transition rates, project JACT models, exchange fitted rates, or diagnose native CPU and OpenCL execution.
---

# smkov in Python

- Define the states, transition callables, and cashflows with JACT. A rate
  receives `t` for elapsed time, `d` for time in the current state, and named
  covariates. Keep exposure, rates, and the projection grid in the same units.
- Fit count data with `smkov.glm(..., "poisson", offset=np.log(exposure))`.
  Map fitted inputs with `fit.intensity(features)` and use the fit's encoding
  for categorical predictors. Request occupancy and named cashflow views in
  the same `smkov.solve()` call.
- Transfer compatible fits with `smkov.export_rate()` and `smkov.read_rate()`.
  For standard XGBoost JSON, `forest.intensity()` binds fitted names to `t`,
  `d`, and covariates and reaches the native evaluator. Supply a baseline
  hazard for a Cox booster.
- Use `engine="smkov"` to require native execution when testing a model.
  Compare float64 results against a closed form or JACT. Test `device="gpu"`
  explicitly on compatible hardware. Use `smkov.kernels()` to inspect
  runtime compilation. `kernel="generic"` works without a runtime compiler.

Run the shared portfolio from an installed wheel with
`python -m smkov.examples.portfolio`. In a checkout, run
`python frontends/python/examples/portfolio.py`.

- [Python quickstart and API guide](https://github.com/byrasmus/smkov/blob/main/frontends/python/README.md)
- [Fitted model exchange](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md)
- [Fit and verify one model across all frontends](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
- [Frontend coverage](https://github.com/byrasmus/smkov/blob/main/docs/architecture.md#frontend-coverage)
- [Build a wheel and verify the installed package](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#python-distribution)
