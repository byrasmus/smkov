# smkov (development version)

First release of the Python package.

- `smkov.solve()` and `PreparedProjection.solve()` accept `progress=True` (prints per-batch
  progress to stderr) or a `progress=callback` receiving a `smkov.ProgressEvent` after each
  solved batch; `smkov.report(result).batches` retains the per-batch summaries.
- `smkov.RateTable` and `smkov.tabulate()` accept `missing=` (a finite numeric fallback
  returned for unseen factor levels or invalid group codes across `encode()`, `predict()`,
  `intensity()`, and native solves).
- `smkov.solve()` now always runs one unified compiled CPU solver with in-process JIT
  expression evaluation (or OpenCL GPU when requested/selected) without background C++
  model compilation. The `kernel=` option, `smkov.kernels()`, and `smkov.KernelStatus`
  have been removed; `smkov.cpp()` continues to support explicit user C++ functions.
- Cold IR compilation, deferred small-table batching, row-group preparation,
  covariate packing, portfolio classification/planning/scattering, equivalence-class
  aggregation, row-major NumPy output transposition (2D cache-tiled), state-frame
  extraction, and GLM column centering/scaling now run in parallel across `threads`
  with bit-identical results across thread counts, and Poisson log-offset GLM row
  compression computes its reference deviance in a single pass.
- CPU solves can reuse the last value of a rate or payment when its expression
  proves that longer durations give the same value.
  Within a batch, states with the same starting durations share their grid.
  Long tables on a common grid evaluate repeated data rows once.
- Models without cycles, with 192 to 383 steps and at least four people whose intensities
  differ now use the FFT solver in the unified compiled CPU engine, up to 3.9 times as fast
  in the measured models.
- Workstation and laptop GPUs such as the Quadro P1000 and the RTX A1000 are no longer taken
  for datacenter GPUs when the device is chosen automatically.
- Fixed wrong results without a message:
  - A rate from `smkov.read_rate()` gave a plausible number for a missing input, such as the
    rate of the first group or the lowest age. It now gives NaN, as in the native evaluator.
  - With a duration limit, the generic kernel used a wrong hazard for arrivals after a
    pause in which everybody in the state had passed the limit. The probabilities then
    added up to more than one.
  - The shared compiled kernel could use the amount of one person for a whole group when a
    duration event has both an amount and a waiting time for each person.
  - The AIC of a weighted binomial `smkov.glm()` fit with proportions had the wrong sign in
    one term when fitted values were not kept.
  - The remainder of a division by infinity is the numerator, as in JAX, and not NaN.
  - `XGBoostModel.intensity(features, baseline=...)` rejects a negative or infinite
    baseline. Before, a negative one gave an intensity of zero.
  - A formula that ends with an operator, such as `"y ~ x +"`, is an error. So is
    `quasi_variance=""`, which meant a constant variance.
- `predict()` works for a fit with only an intercept and gives a value for each row.
- A `jax.lax.scan()` without steps runs in the native solver.
- A long compiler or driver message is no longer cut off after 1,023 characters, and a
  background compilation stops at its time limit also while the compiler writes output.
- A damaged OpenCL program in the disk cache is replaced on Windows. Before, the program was
  built again in each session.
- Functions can convert numbers to booleans with `astype(bool)`.
- `sin` and `cos` are accurate to the last digits close to their zeros.
- `smkov.prepare()` prepares a shared-horizon projection for repeated solves on changing
  inputs of the same shapes and types. `smkov.report(result).prepared_plan` shows whether
  the native solver reused the plan.
- `smkov.Predictor(model).intensity(features)` uses the exact predictions of any fitted
  model that JAX cannot trace, such as a scikit-learn estimator, as an intensity or payment.
  The native solver calls `predict()` with blocks of up to 65,536 points of the projection
  grid, skips duration cells that no mass can reach yet, and keeps the people of a batch few
  enough that each table of predictions fits in 64 MB. `jact.solve()` evaluates the same
  intensity through `jax.pure_callback()`.
- `smkov.cpp(code, data=..., params=...)` compiles an intensity or payment written in C++,
  and `smkov.native(row, ...)` uses one that another library compiled with
  `SM_POINT_FUNCTION` of `<smkov/cpu/plugin.h>` (`smkov.include_directory()`). The solver
  calls the machine code from its parallel kernel, several durations at a time with SIMD
  instructions; `jact.solve()` calls it through `jax.pure_callback()`. Code that is one
  expression is split into parts by the inputs they read, and each solve checks the parts
  against the code as written (`split=False` keeps it whole). Modules are kept on
  disk with the model kernels, and the wheel now ships the headers they are compiled from.
- `smkov.available_threads()` returns the default number of CPU threads of a solve.
- `smkov.read_state_space(path)` loads an exchanged UTF-8 topology as a JACT
  `StateSpace` and validates its state array and transition pairs.
- `RateTable.predict(points)` interpolates rates on a Polars DataFrame, with float64 output.
  `RateTable.compare(model, points=...)` checks a table against a fitted model on held-out
  rows or on sampled midpoints and reports the worst point and interpolation errors. Relative
  error uses a minimum denominator of `1e-12` for predictions close to zero.
- `RateTable` and `smkov.tabulate()` accept per-axis interpolation, continuity and
  extrapolation settings. A step table can hold the upper knot between knots, and
  `extrapolate="zero"` returns zero beyond the knots.
- `smkov.report(result).functions` lists how each intensity, payment and weight was
  evaluated (machine code, bytecode, constant, XGBoost, C++ or `predict`) and the axes it
  varies over, as a tuple of `smkov.FunctionReport`. It is made only when it is read.
- `smkov.SolveReport` documents the device names that `report()` returns (`"gpu-1d"`,
  `"gpu-2d-coop"`, `"gpu-cohort"`) and that `row_groups` counts compiled rows that share a
  subexpression.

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
  to require OpenCL with an explicit GPU request.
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
