---
name: smkov-python
description: Use smkov from Python to fit transition rates, project JACT models, exchange fitted rates, or diagnose native CPU and OpenCL execution.
---

# smkov in Python

- Define the states, transition callables, and cashflows with JACT. A rate
  receives `t` for elapsed time, `d` for time in the current state, and named
  covariates. Keep exposure, rates, and the projection grid in the same units.
- Exchange a topology with `space.to_json(path)` and `smkov.read_state_space(path)`.
  The UTF-8 JSON carries state names and allowed transitions. Bind rates after loading it.
- Fit count data from a Polars table with a formula:
  `smkov.glm("events ~ cr(age, df=4) + C(sex) + bins(duration, [0, 1, 3])", data=table,
  family="poisson", exposure="years")`. `a*b` adds the product, `- 1` drops the
  intercept, and options are literals; compute other expressions as columns.
  `fit.to_frame()` gives estimates, standard errors, p-values and intervals as a table. Without a
  table, pass arrays with `smkov.Spline`, `smkov.Bins` and `smkov.Factor` terms.
  Map fitted inputs with `fit.intensity(features)` and use the fit's encoding
  for categorical predictors. Request occupancy and named cashflow views in
  the same `smkov.solve()` call.
  Use `gpu_device` to select an OpenCL GPU for fitting and `gpu_fallback=False`
  to require it with `device="gpu"`. Check `fit.device` and `fit.device_reason`.
- For an elastic-net fit, use `penalty_factor` in fitted coefficient order to
  weight the penalty per column. `scale_penalty_by_weight=False` applies the
  given penalty directly.
- Use `start`, `etastart` or `mustart` to initialise a GLM and `compress` to control
  exact row compression. Request `keep_fitted=True` to inspect the fitted values
  and working arrays in input order. Read `fit.effective_rows` to check compression.
- Pass one horizon per person as `horizon=[2.5, 1.0, 0.25]` with `steps_per_unit=4`.
  Each horizon must span a whole number of steps. Probability entries after an
  individual's horizon are `NaN`. Cashflow views include that person's partial
  final interval and terminal totals through their own horizon.
- Use `aggregate=True` with optional `portfolio_weights` for portfolio totals.
  The shared engine groups equivalent profiles before solving. Results have one
  person column, and expired profiles contribute zero to probability totals.
  Run `python -m smkov.examples.portfolio --aggregate` for the shared example.
- Transfer compatible fits with `smkov.export_rate()` and `smkov.read_rate()`.
  For standard XGBoost JSON, `forest.intensity()` binds fitted names to `t`,
  `d`, and covariates and reaches the native evaluator. Supply a baseline
  hazard for a Cox booster.
- Native execution is required by default. Pass `engine="auto"` when a JACT
  solve with a `FallbackWarning` is acceptable. Check both the execution path
  and the numerical result:
  - Analyze each expensive term's dependencies on `(profile, time, duration)`
    and separate `(t)`-only or `(d)`-only factors from `(profile, time, duration)`
    terms so `smkov` tabulates them on smaller grids.
  - Check element-wise maximum deviation per output stream and profile against a
    closed form or JACT (not only a global summary), and test `A -> B -> A`
    input reuse on identical model objects.
  - Report input preparation, cold vs cached JIT compilation, first solve, and warm
    interleaved A/B median and spread separately; do not use fixed wall-clock
    thresholds in CI. Test `device="gpu", gpu_fallback=False` on compatible hardware.
    Use `gpu_device` to choose an index from `smkov.devices()`, or select a layout
    with `device="gpu:1d"`, `"gpu:2d"` or `"gpu:cohort"`. The default GPU precision
    is float64. `gpu_precision` and `gpu_max_chunk` control precision and chunk size.
    Projections always run on the unified compiled kernel with in-process JIT
    and require no external C++ compiler. Cold IR compilation, small-table
    batching, row-group preparation, portfolio planning/scattering, aggregation,
    row-major NumPy output transposition, state-frame extraction, and GLM column
    centering/scaling parallelize automatically across `threads` with
    bit-identical results across thread counts.
  - Pass runtime-bound lookup curves or matrices as `smkov.Table` inputs so
    `jnp.interp()`, `jnp.searchsorted()`, `jnp.take()`, and indexing lower to
    O(1) IR `"table"` and O(log M) `sm_find_interval` nodes without recompiling
    when table values change.
- For a model JAX cannot trace (scikit-learn, LightGBM, a pipeline), use
  `table = smkov.tabulate(model, {"age": np.arange(20.0, 121.0), "sex": ["female", "male"]})`,
  read `table.check` (raise with `tolerance=`). For a Polars DataFrame of held-out
  rows, use `table.predict(points)` and `table.compare(model, points=points)`.
  Set `method={"duration": "step"}` or `extrapolate={"age": "zero"}` to give one
  numeric axis its own setting, and `missing=0.0` for a numeric fallback on unseen
  factor levels. Pass
  `table.intensity(lambda t, d, *, age, sex: {"age": age[:, None] + t, "sex": sex[:, None]})`
  with `sex=table.encode("sex", values)` as solve input. For exact predictions without a
  grid, pass `smkov.Predictor(model).intensity(lambda t, d, *, age: np.column_stack([age + t, d]))`;
  its arguments are 1-D arrays with one entry per point, and the solver calls `predict()`
  with blocks of up to 65,536 rows.
- For a rate that is clearer in C++ (loops, local arrays), use
  `smkov.cpp("select(d >= waiting, 0.6 * salary, real(0))", data=["salary"], params=["waiting"])`:
  the body returns the value at one point `t`, `d`; `data` names inputs with one value per
  person, `params` numbers or `smkov.Table` (read as `p`, `p_`, `p_len_`). Values of `t` and
  `d` are `real`; use `select()` instead of `?:`. `smkov.native(row, data=..., params=...)`
  takes a row function built with `SM_POINT_FUNCTION` of `<smkov/cpu/plugin.h>`
  (`smkov.include_directory()`). Both need GCC or Clang and run on the CPU only. A single
  expression is split into parts by their inputs (`rate.parts`; `split=False` keeps it whole).
- Use `smkov.prepare(model, "alive", horizon=2, steps_per_unit=12, ...)` for a fixed
  shared-horizon projection. Run `prepared.solve(**inputs)` with fresh values of the same
  shapes and types. `smkov.report(result).prepared_plan` confirms that the native plan ran.
- Call `smkov.check()` with the arguments of `smkov.solve()` to see the shape and memory
  of every output before a large solve. Turn a result into a long Polars table with
  `smkov.to_frame(result)` or `smkov.to_frame(result, "cashflows", weights=policies)`;
  pass `time=`, `state=`, `person=`, `view=`, `component=`, `start=` and `end=` to
  select rows. Record `probability=prob.Full()` and use `duration=` to select probabilities
  by time since entry. Pass `progress=True` or a `progress=callback` (receiving
  `smkov.ProgressEvent`) to `smkov.solve()` or `prepared.solve()` for per-batch
  progress; `smkov.report(result)` tells which kernel and device ran, its `batches`
  per-batch summaries, and its `functions` how each intensity, payment and weight was
  evaluated and over which axes.
- Use `smkov.devices()` to list the CPU and OpenCL GPUs and inspect each device's
  precision support and driver diagnostics. `smkov.available_threads()` is the default
  number of CPU threads of a solve.

Run the shared portfolio from an installed wheel with
`python -m smkov.examples.portfolio`. In a checkout, run
`python frontends/python/examples/portfolio.py`.

- [Python quickstart and API guide](https://github.com/byrasmus/smkov/blob/main/frontends/python/README.md)
- [Fitted model exchange](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md)
- [Fit and verify one model across all frontends](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
- [Frontend coverage](https://github.com/byrasmus/smkov/blob/main/docs/architecture.md#frontend-coverage)
- [Build a wheel and verify the installed package](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#python-distribution)
