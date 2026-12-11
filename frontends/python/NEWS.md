# smkov (development version)

First release of the Python package.

- `smkov.solve()` keeps time and duration coordinates valid when staging part
  of a rate, fixing intermittent incorrect or non-finite CPU and GPU results.
- The shared native IR lowering, CPU fused solver, and OpenCL GPU backend now
  factor separable multi-axis `exp()` expressions into 1D axis tables and hoist
  shared positive constants from `ifelse(cond, c, 0)` indicators, widen
  SIMD/polynomial survival fast paths (`kPolyMax = 0.25`) with active-support
  tracking and hoisted duration-invariant exits, reduce register pressure in
  the 1D GPU solver, pack `float32` GPU tables directly via cache-tiled SoA
  transposition, and evaluate `mixed`-precision survival and half-survival
  polynomials in FP32 with FP64 state and cashflow accumulation.
- The shared native IR and JIT/OpenCL engine now support runtime-bound O(1)
  table references (`table`/`ext_table`, `sm_table_len`), native O(log M)
  binary-search `sm_find_interval`, dynamic parameter-group lengths, and
  automatic staging of reusable `(profile, duration)` lookup subexpressions.
- `smkov.solve()` projects JACT models on the native C++ engine of smkov. It takes the
  arguments of `jact.solve()` and returns the same results within 1e-12. Unsupported
  functions raise `smkov.UnsupportedFunctionError` by default. Pass `engine="auto"`
  to allow a JACT solve with a `smkov.FallbackWarning` naming the function and reason.
- `smkov.solve()` selects CPU threads and OpenCL layout, device, precision, and chunk
  limits. GPU failure warns and uses the CPU by default. Pass `gpu_fallback=False`
  to require OpenCL with an explicit GPU request. `kernel=` chooses the generic or
  model-specific CPU kernel. `smkov.kernels()` reports background compilations.
- `solve(horizon=...)` accepts one projection length per person, including fractional
  time units on the grid. The shared planner groups the projections, masks probabilities
  after each person's horizon, and accumulates their cashflows up to that horizon.
- `smkov.glm()` takes a formula on a Polars `DataFrame`: `smkov.glm("deaths ~ cr(age, df=4) + C(sex) + bins(duration, [0, 1, 3]) + age:sex",
  data=table, family="poisson", exposure="years")`. `exposure=` adds the log of the
  exposure to the offset, and `weights=`, `offset=` and `exposure=` may name columns.
  The formula builds the same native terms as `smkov.Spline`, `smkov.Bins` and
  `smkov.Factor`, runs no code, and gives the fit of the explicit terms to the last bit.
  A Polars `Enum` becomes a factor in the order of its categories, and
  `GLMFit.predict()` takes the table.
- `smkov.tabulate(model, grid)` evaluates a fitted model or callable that accepts a Polars
  table on a grid of knots and factor levels and returns a
  `RateTable` whose `intensity()` runs natively on CPU and GPU. It checks the table
  against the model between the knots (`table.check`, `tolerance=`), checks that the
  model is deterministic, and by default stops a solve outside the knots.
  `smkov.RateTable(grid, values)` makes the same rate from given values.
- `GLMFit.to_frame(level=0.95)` returns the coefficients as a Polars table with standard
  errors, test statistics, p-values and Wald intervals.
- `smkov.check()` takes the arguments of `smkov.solve()`, validates them, translates
  every function and returns the grid and the shape and memory of every output without
  solving.
- `smkov.to_frame()` turns a result into one long Polars table, per person or summed over
  the portfolio with weights, with selections of times, states, people, views, components
  and intervals. The native table writer that R also uses builds the columns. Install Polars
  with `pip install "smkov[polars]"`.
- `smkov.to_frame()` supports `Density()`, `PointMass()`, `Tail()` and `Full()` with a
  `duration=` selector, and returns separate columns for `MarginalComponents()`.
  Live solve results retain their recording metadata for as long as they are held.
- `smkov.agent_skill()` gives the path of the shipped agent skill, and
  `smkov.setup_skill(".claude")` copies it to `skills/smkov-python/SKILL.md` under an
  agent's folder.
- `smkov.report(result)` returns `None` for a result that smkov did not solve, instead of
  the report of the most recent solve, and documents every field of `SolveReport`.
- With `engine="auto"`, a function that cannot be translated runs in JACT with a
  `FallbackWarning` again; an undefined name made it raise `NameError`.
- `solve(aggregate=True, portfolio_weights=...)` returns weighted probability and
  cashflow totals. The engine coalesces equivalent people before projecting them
  and returns a singleton person axis.
- `smkov.devices()` lists the CPU and detected OpenCL GPUs with precision support,
  compute units, memory, and reasons a precision is unavailable.
- Rates and payments that compute the same expression of time, duration and person
  evaluate it once per person and step in compiled and generic CPU kernels (both
  machine code and portable SIMD bytecode on ARM64 / non-JIT builds) and in OpenCL
  GPU kernels (`1D`, `2D`, and `cohort`).
- `smkov.glm()` fits generalised linear models for intensities, with `Factor`, `Bins`
  and `Spline` terms, weights and offsets, exact power-of-2 column scaling for extreme
  predictor magnitudes (including sparse extremes and multi-way interactions),
  left-to-right QR aliasing (`dqrdc2_cholesky` and TSQR), Björck iterative refinement on
  moderately ill-conditioned normal equations, and `aic = inf` for non-integer
  Poisson responses.
- `smkov.glm(penalty_factor=..., scale_penalty_by_weight=...)` controls which design
  columns are penalised and whether the penalty is scaled by the total prior weight.
- `smkov.glm(gpu_device=..., gpu_fallback=...)` selects an OpenCL device and controls
  CPU fallback. A failed explicit GPU request warns and uses the CPU by default.
  `GLMFit.device_reason` and `GLMFit.fell_back_to_cpu` describe the decision.
- `smkov.glm()` accepts initial coefficients, linear predictors or means, and controls
  for rank tolerance, row compression and retention of fitted values and working quantities.
  Use `family="quasi", quasi_variance=...` to select the variance function of a quasi GLM.
- `smkov.export_rate()` and `smkov.read_rate()` exchange fitted GLMs and single-output
  networks with R, C++ and C. `smkov.export_torch_rate()` writes a PyTorch network.
  `smkov.read_xgboost()` reads the JSON model file of an XGBoost booster.
- The shared C++17 engine now uses a flat `smkov/` header layout and a single
  `smkov` CMake target (replacing `smkov::core`, `smkov::compiler`,
  `smkov::runtime`, and `smkov::gpu`), with C and C++ frontends under
  `frontends/c/` and `frontends/cpp/`. Upgrading invalidates existing on-disk
  compiled-kernel and OpenCL binary caches once because the header fingerprint
  includes the new paths.
- Wheels for Linux (x86-64 and ARM64), macOS 11 and later, and Windows x86-64 serve
  CPython 3.12 and later and install without a compiler. Without one, solves use the
  generic kernel. The package ships type information for its public API.
- The [Python documentation site](https://byrasmus.github.io/smkov/python/) now has
  executed guides (from data, getting started, cashflows and views, GLMs, writing
  intensities, fitted model exchange, performance, and validation) alongside the topic-grouped
  API reference.
