# smkov Architecture

`smkov` has one header-only C++17 engine under `smkov/` shared by R, Python, the
native C++ API, and the optional C ABI library under `frontends/c/`.

## 1. Execution pipeline

Start with observed transitions and exposure, an imported model, or supplied
rates. R `sm_glm()` and Python `smkov.glm()` build designs for the shared GLM
engine. R `glm_to_r()` and Python `fit.intensity()` map fitted inputs to
projection time, state duration, and population covariates. Each frontend
binds rates to transitions and passes a model and output request to `smkov/solve/`.
See the [Python fit-and-project example](../frontends/python/README.md#from-data-to-a-projection),
[R from-data vignette](../frontends/r/vignettes/from-data.Rmd), and
[native examples](../frontends/cpp/examples/README.md).

[Fitted rates](fitted-models.md) can cross frontend boundaries as scalar IR expressions.
`smkov/ir/rate_file.h` owns versioning and validation. The bindings
translate their fitted predictors on export and reconstruct ordinary R or JAX
expressions on import. Those expressions use the usual CPU and OpenCL
projection paths. The artifact freezes the fitted constants and names its
numeric inputs. Training state stays with the training frontend.

XGBoost uses its standard JSON model format in the same workflow.
`smkov/xgboost/json.h` owns the bounded decoder, validation, and feature and
objective metadata. R, Python, C++ and C pass the loaded tree graph to the
shared forest evaluator. Python and C++ bind named covariates with
`smkov/solve/xgboost.h`. The named Python path and R can evaluate the
packed forest on CPU and OpenCL.

`smkov/ir/rate_network.h` lowers fitted feed-forward networks from an ordered list of
weighted connections and activations. The R
`nnet` and Python PyTorch adapters translate their own model layouts into
that representation. The resulting file uses the same operations as a
portable GLM, including when a network has skip connections.

Version 1 writes ASCII text with the header `smkov-rate 1`, a node count,
and one node per line. The final row is the scalar result. A node is a named
input, a finite binary64 constant written with round-trip precision, or an IR
operation that references earlier rows by their one-based indices. A lookup
references an index and a table of constant rows. Readers cap the size at
1 MiB and the node count at 4096.

```mermaid
flowchart LR
  Observed["Events, exposure, covariates"] --> Fit["Native GLM (glm.h)<br/>CPU or OpenCL FP64"]
  Fit --> Rate["Fitted rate or portable model file"]
  Supplied["Supplied rates, functions, or tables"] --> Model["Model & Cashflow Plan (model.h, plan.h)"]
  Rate --> Model
  Model --> IR["IR Axis Split & Tabulation (ir.h, tabulate.h)"]
  IR --> Batch["Batch & ModelSpec (batch.h, answer.h)"]
  Batch --> Dispatch{"Solver & Device Selection"}
  Dispatch --> Generic["Generic / Fused CPU (solver.h, fused.h)"]
  Dispatch --> Special["Exact Fast Paths (fft_volterra.h, time_scan.h, cohort_cpu.h)"]
  Dispatch --> GPU["Optional OpenCL GPU (gpu/runner.h, gpu/kernel_gen.h)"]
  Generic --> Result["Output arrays"]
  Special --> Result
  GPU --> Result
  Result --> Report["R data frames, Python arrays, and native buffers"]
```

## 2. Repository layout

| Folder | Role | Shipped as |
|---|---|---|
| [`smkov/`](../smkov/CMakeLists.txt) | Flat header-only C++17 engine (`base/`, `model/`, `cpu/`, `ir/`, `jit/`, `module/`, `table/`, `xgboost/`, `gpu/`, `glm/`, `solve/`) and umbrella header [`smkov/smkov.h`](../smkov/smkov.h). | `smkov` CMake INTERFACE target |
| [`frontends/c/`](../frontends/c/CMakeLists.txt) | Versioned C ABI (`smkov/c_api.h`, `c_api.cpp`), C examples, and C agent skill. | Optional `smkov_c` shared library |
| [`frontends/cpp/`](../frontends/cpp/README.md) | C++ quickstarts, standalone examples, engine README, and C++ agent skill. | Standalone executables |
| [`frontends/r/`](../frontends/r/README.md) | R API and tracing, thin native adapters, CRAN build, examples and package tests. | `R CMD build frontends/r` |
| [`frontends/python/`](../frontends/python/README.md) | Python API, translation of JAX functions to the IR, CPython extension, build backend, example and tests. | `pip wheel frontends/python` |
| [`tests/`](../tests/CMakeLists.txt) | Native contracts, layer checks (`tests/release/check-layers.R`), a check that the R tests use existing options (`tests/release/check-test-options.R`), cross-language integration and documentation rendering. | CTest and the [render check](../tests/docs/render.R) |
| [`benchmarks/`](../benchmarks/) | Reproducible README benchmark runner, scenarios and published measurements. | [Benchmark protocol](benchmark.md) |
| `docs/` | Mathematical method, architecture and benchmark protocol. | Repository documentation |

The [root CMake project](../CMakeLists.txt) builds and tests the engine and
examples. All C++ headers live at most two levels deep under
`smkov/<topic>/<file>.h` with the repository root as the include path (e.g.
`<smkov/smkov.h>`, `<smkov/solve/solve.h>`, `<smkov/glm/glm.h>`). C clients
include `<smkov/c_api.h>` from `frontends/c/`. The R package ships a
byte-identical copy of `smkov/` in `frontends/r/inst/include/smkov/`.
The Python source archive includes the native headers it needs to build, and the wheel
includes the headers for runtime kernel compilation. Each distribution has its own
language adapter and toolchain. R traces R expressions and provides its own model,
formula, and reporting APIs. Python uses JACT's models, cashflow declarations, and
derived fields, and translates JAX programs. These package and dependency choices
account for part of the difference in source size. The coverage table records
differences in user-facing capabilities.

## 3. Native modules

Engine headers are grouped by topic directly under `smkov/<topic>/<file>.h`
with no `include/` or `detail/` subdirectories and no facade wrappers. Internal
helpers remain inside `namespace smkov::detail`.

### Model planning and solve orchestration (`smkov/model/`, `smkov/solve/`)
- `smkov/model/model.h`, `topology.h`: State-space validation from named endpoint pairs, exit ordering,
  cashflow deduplication, and `plan_model()`.
- `smkov/model/plan.h`, `grid.h`: Time/duration grid construction, event placement, reachability
  reduction, exit/attachment pruning, view grouping, and initial mass normalisation shared across execution backends.
  Validates dimensions and computes compact factor strides from ordered solver axes.
- `smkov/solve/batch.h`, `answer.h`: Evaluation contexts, request generation, and assembly
  of `ModelSpec` from host-provided or engine-computed factors.
- `smkov/solve/solve.h`, `types.h`, `engine.h`, `native.h`, `portfolio.h`, `ir_function.h`, `gpu.h`, `xgboost.h`: High-level C++ entry point `smkov::model::solve()` taking named
  transitions, initial conditions, cashflows, and output requests, with direct
  support for constants, `smkov::ir::Graph` expressions (axis splitting +
  in-process JIT/bytecode), compile-time `SM_POINT_FUNCTION` / `sm_row_fn`
  evaluators, scalar callbacks, optional fused-kernel providers, XGBoost bindings (`solve/xgboost.h`), and OpenCL GPU dispatch (`solve/gpu.h`).
- `smkov/model/view_frame.h`, `prob_frame.h`: Long cashflow and probability tables with native C++ filtering.
- `smkov/model/portfolio.h`: Dynamic-programming portfolio planner, descending-horizon bucketing,
  column-major bucket assembly, post-horizon masking, and per-individual `stop_step` execution.
- `smkov/cpu/aggregate.h`: Pre-solve exact equivalence-class portfolio aggregation,
  weighted/NA-ignoring individual-axis reductions, and batch concatenation.

### Intermediate representation, JIT, tables, GLM, and XGBoost (`smkov/ir/`, `jit/`, `table/`, `glm/`, `xgboost/`)
- `smkov/ir/` (`graph.h`, `axes.h`, `opt.h`, `lowering.h`, `table.h`, `lane_ops.h`, `emit_cpp.h`, `emit_opencl.h`, `cpp_split.h`, `r_ops.h`, `rate_file.h`, `rate_network.h`): Axis-aware IR graph, optimization passes preserving operand order and signed zeros, axis splitting, C++ and OpenCL C emitters, and portable `.smrate` serialization.
- `smkov/jit/` (`jit.h`, `program.h`, `eval.h`, `x86_64_asm.h`, `x86_64.h`): In-process IR lowering, portable SIMD bytecode evaluator, and W^X x86-64 AVX2+FMA machine-code emitter.
- `smkov/table/` (`table.h`, `tabulate.h`, `opencl.h`): Packed grouped 1D/2D lookup/interpolation tables, IR tabulation, and inline OpenCL GPU table lowering.
- `smkov/xgboost/` (`forest.h`, `json.h`, `codegen.h`, `opencl.h`, `leaf_cache.h`): Bounded XGBoost JSON decoding, compact forest packing, CPU/OpenCL evaluators, C++ specialization, and leaf-table caching.
- `smkov/glm/` (`glm.h`, `family.h`, `prep.h`, `design.h`, `factor_gram.h`, `linalg.h`, `irls_sweep.h`, `irls.h`, `predict.h`, `opencl_source.h`, `opencl.h`): Structured GLM design blocks (including streaming `BlockKind::kInteraction`), L1-blocked SIMD + OpenMP IRLS with power-of-2 column scaling and LINPACK QR pivoting, streaming prediction, and OpenCL FP64 execution.

### Module compilation and caching (`smkov/module/`)
- `smkov/module/` (`module_runtime.h`, `compiled_module_cache.h`, `module_artifacts.h`, `module_source.h`, `background_compiler.h`, `compiler_diagnostics.h`, `header_dependencies.h`, `ir_cache.h`, `shared_library.h`, `calibration.h`, `thread_calibration.h`): Language-agnostic module build/cache/prune orchestration, non-blocking background kernel compilation, bounded session and disk LRU caches, dynamic library loading, transitive header fingerprinting, and host thread/device calibration.

### CPU solvers and base primitives (`smkov/base/`, `smkov/cpu/`)
- `smkov/base/` (`error.h`, `simd.h`, `fastmath.h`, `parallel.h`, `row_major.h`, `md5.h`): Strict IEEE-754 SIMD packs with runtime x86-64 ISA dispatch and `-DSMKOV_NO_DISPATCH` fallback, OpenMP/`std::thread` parallelism, and MD5 hashing.
- `smkov/cpu/` (`kernel.h`, `plugin.h`, `aggregate.h`, `solver_common.h`, `solver_model.h`, `solver.h`, `fused.h`, `builtin_kernels.h`, `markov.h`, `time_scan.h`, `volterra.h`, `cohort.h`): Generic, compiled fused, built-in fused, sparse Markov, parallel-in-time scan, FFT Volterra, and 4-cohort CPU solvers.

### Optional OpenCL GPU backend (`smkov/gpu/`)
- `opencl_loader.h`, `device.h`, `planner.h`, `binary_cache.h`, `kernel_types.h`, `kernel_pack.h`, `kernel_source.h`, `runner_state.h`, `runner.h`, `gpu.h`: Runtime dynamic OpenCL 1.2+ loader (`cl_khr_fp64`), adaptive 1D/2D/cohort layout planner, bounded `.clbin` binary cache, OpenCL kernel generator, pinned-host double-buffered runner, and transparent CPU fallback.

## 4. Dependency direction

Each topic under `smkov/` may only include headers in itself or strictly earlier
topics in the acyclic order below, enforced in CI by `tests/release/check-layers.R`:

```mermaid
flowchart LR
  base --> model --> cpu --> ir --> jit --> module --> table --> xgboost --> gpu --> glm --> solve --> frontends
```

`smkov/smkov.h` is the top-level umbrella header. All native C++ tests and
examples link the single `smkov` CMake target; C clients link `smkov_c`, which
exports only `<smkov/c_api.h>`.

## 5. R package adapter (`frontends/r/`)

- **`frontends/r/R/`:** Flat directory (CRAN rule) grouped by filename prefix (all files `<= 600` lines):
  - Core API: `topology.R`, `build_model.R`, `outputs.R`, `views.R`, `view_formula.R`, `view_table.R`, `output_hint.R`, `solve.R`, `prepare.R`, `check.R`, `result_methods.R`, `plot.R`, `device.R`, `report.R`, `report_diagnostics.R`, `agents.R`.
  - Solve pipeline: `solve_plan.R`, `solve_plan_cache.R`, `batch_solver.R`, `solve_batch.R`, `solve_result.R`, `solve_aggregate.R`, `prepare_run.R`, `portfolio.R`, `portfolio_inputs.R`, `portfolio_results.R`.
  - Symbolic tracing & IR: `trace.R`, `trace_symbolic.R`, `trace_mask*.R`, `ir.R`, `ir_axis.R`, `ir_lower.R`, `rcompile*.R`.
  - Compiled functions & packaging: `native.R`, `native_*.R`, `cpp_split.R`, `kernel_cache.R`, `precompile.R`, `precompile_registry.R`.
  - Tabulation & predictors: `evaluate*.R`, `table.R`, `table_layout.R`, `table_model.R`, `table_model_grid.R`, `batch_predict.R`, `batch_predict_eval.R`, `fitted_intensities.R`, `xgboost.R`.
  - Structured GLM: `glm.R` (formula fitting), `glm_fit.R` (matrix fitting and shared fit inputs), `glm_formula_rows.R` (shared row selection for formula variables and supplemental inputs), `glm_methods.R`, `glm_convert.R` (conversion of `stats::glm()` fits), `glm_family.R`, `glm_design.R`, `glm_design_blocks.R`, `glm_design_predict.R`, `glm_predict.R`, `glm_to_r.R`, `glm_to_r_emit.R`.
- **`frontends/r/src/`:** Thin Rcpp/C-API adapters that include public `smkov/` headers:
  - Solvers & planning: `kernel.cpp`, `plan.cpp`, `structure.cpp`, `builtin_kernels.cpp`, `blocks.cpp`.
  - IR, math & predictors: `ir.cpp`, `fastmath.cpp`, `table.cpp`, `xgboost.cpp`, `glm.cpp`.
  - Runtime & plugins: `plugin.cpp`, `module_cache.cpp`, `thread_calibration.cpp`, `report.cpp`.
- **`frontends/r/inst/include/`:** `smkov/` (byte-identical copy of `smkov/`) and
  `smkov_plugin.h` (R external-pointer wrapper for `LinkingTo: smkov`
  packages).

## 6. Python package (`frontends/python/`)

- **`native/`:** CPython extension `smkov._core` against the stable ABI. It reads
  tuples and buffers, releases the interpreter lock during a solve or fit, and turns
  `smkov::error` into `ValueError`. It includes only public `smkov/` headers.
- **`src/smkov/`:**
  - `_solve.py` is the entry point: validation, the choice between the engine and
    the modelling library's own solver, and the callback with derivative rules for use
    inside `jax.jit`.
  - `_lowering.py` proves that a function is one formula per individual and duration.
    It evaluates the function's jaxpr for two shapes with `_interpreter.py` and requires
    the same expression (`_expression.py`) for every element. A trace for the shape of
    the solve must be the same program.
  - `_program.py` lowers all functions of a solve, and `_program_cache.py` keeps the programs of
    recent solves. A function is recognised by its code and the immutable values it reads, else
    by its identity. `_execution.py` runs a program with numbers and shapes the result as the
    modelling library does. One module holds all imports of that library's internal functions.
  - `_kernels.py` compiles fused kernels in a background thread and keeps them on disk.
  - `_glm.py`, `_design.py` and `_terms.py` fit and evaluate GLMs. `_rate_file.py` provides
    fitted model exchange. `_xgboost.py` binds saved tree models to the native evaluator.
    Its JAX callable also runs in JACT. `_predict.py` binds any fitted model's `predict()`
    as a block callback that the engine calls with the points of each table.
- **`build_backend/`:** PEP 517 backend without dependencies. A checkout compiles against
  the native trees, and a source archive contains a copy of their headers. Wheels ship the
  extension, runtime kernel headers, agent skill, and examples. The
  [release checks](releasing.md#python-distribution) exercise the installed artifact.

## 7. Contracts between engine and bindings

1. **Zero-copy hot path:** `ModelSpec` points directly into binding-owned
   arrays via strides `(individual, step, duration)`. Results are written in
   column-major order directly into binding-allocated buffers.
2. **Validate at the boundary, trust inside:** Dimensions, strides, lengths,
   finite bounds, and overflow checks run once before parallel execution; hot
   loops perform zero heap allocations and zero boundary checks.
3. **Thread safety:** No language-runtime API is ever invoked inside a parallel
   region. Exceptions never cross OpenMP or `extern "C"` boundaries.
4. **Cross-platform & equal CPU/GPU support:** All engine code must build and
   pass across Windows, Linux, and macOS on both x86-64 and ARM64 (with and
   without runtime SIMD dispatch or OpenMP). CPU and OpenCL GPU are equal
   first-class backends sharing the same model, IR, and strict IEEE-754 float64
   contract (with zero build-time GPU SDK and transparent CPU fallback).
5. **Versioned internal interfaces:**
   - **Kernel ABI (version 5, `smkov/cpu/kernel.h`):** C function
     pointer contract shared by generic, runtime-fused, and precompiled kernels
     (including optional per-individual `stop_step` for heterogeneous horizon
     buckets).
   - **IR contract (version 2, `smkov/ir/graph.h`):** Axis-aware
     expression graph lowered to SIMD `IrTable`, compiled C++, and OpenCL C.
   - **Device interface (version 1, `smkov/gpu/`):** Hardware
     discovery, adaptive CPU/GPU layout planner, VRAM chunking, and fallback.
   - **C ABI (version 1, `frontends/c/smkov/c_api.h`):** Stable shared-library
     handles, status codes, borrowed output buffers, and cancellation.
6. **Prepared execution:** Runtime stores the structural plan, binds
   current factors and assembles the model specification. Bindings own host
   objects and keep borrowed buffers and the expression graph alive for the
   duration of the solve.
7. **Execution reports:** `sm_check()` estimates numeric output storage with
   double-precision sizes using `plan::describe_grid()`. Preflight derives the
   grid sizes without allocating the solver's time and duration arrays. The
   runtime classifies the overall execution path and
   identifies its first diagnosed limitation. Bindings provide observations
   from their runtime and render the result with language-specific advice.
8. **R binding boundary:** The R package owns the R API, R types, plotting,
   R function evaluation, tracing into `smkov::ir`, buffer views, object
   lifetimes, error translation, interrupt callbacks, and CRAN packaging.
   The native layers own numerics, planning, IR passes, code generation, kernel
   caches, hardware calibration and report classification.
9. **Python binding boundary:** The JAX modelling library that the package builds
   on owns the model description, cashflow declarations and derived fields. The
   Python package owns the translation of JAX functions into `smkov::ir`, factor
   coding of GLM terms and JAX integration.

### Frontend coverage

Every frontend should support the same functionality. All of them have the cashflow
types, shared payment cores, probability outputs, views and duration limits, and all of them run
rates given as `smkov::ir` graphs through the same JIT and bytecode. The table shows each
frontend's entry points and remaining gaps.

| Capability | R | Python | C++ | C |
|---|---|---|---|---|
| State-space JSON exchange | `ss_to_json()` and `ss_from_json()` | `jact.StateSpace.to_json()` and `smkov.read_state_space()` preserve UTF-8 state names. | Topology declaration from names and edges. A JSON API is pending. | Model declaration takes arrays of states and transitions. A JSON API is pending. |
| Compiled C++ rate functions | `sm_cpp()`, `sm_native()` | `smkov.cpp()`, `smkov.native()` | `Function::from_point()`, `Function::sum_of_products()`, `split_mismatch()` | `smkov_v1_bind_native()` |
| GLM fits and predictions | `sm_glm()`, `predict()` | `smkov.glm()`, `GLMFit.predict()` | `glm::fit_glm()`, `glm::predict_glm()` | `smkov_v1_fit_glm()`, `smkov_v1_predict_glm()` on numeric design columns |
| Compressed GLM factor and interaction designs | Formula terms and contrasts | Formulas on a Polars `DataFrame` (`C()`, `bs()`, `cr()`, `bins()`, `a:b`, `a*b`) or `Factor`, `Bins` and `Spline` terms; explicit columns for custom contrasts | `glm::DesignMatrix` | callers supply expanded numeric columns |
| GLM initial values, rank tolerance, row compression and working quantities | `start`, `etastart`, `mustart`, `control$rank_tol`, `compress`, `keep_fitted` | `start=`, `etastart=`, `mustart=`, `rank_tolerance=`, `compress=`, `keep_fitted=` | `glm::FitOptions`, `glm::FitResult` | `smkov_v1_glm_control`, `smkov_v1_get_glm_diagnostics()` |
| Quasi GLM with selectable variance | `quasi()` | `glm(family="quasi", quasi_variance=...)` | `glm::FamilySpec` | `smkov_v1_glm_family` |
| Elastic-net weights and scaling | `penalty_factor`, `scale_penalty_by_n` | `penalty_factor`, `scale_penalty_by_weight` | `glm::FitOptions` | `smkov_v1_glm_options` |
| GLM device index and CPU fallback | `device =`, `smkov.gpu_device`, `smkov.gpu_fallback` | `device=`, `gpu_device=`, `gpu_fallback=` | `gpu::GlmGpuOptions` | `smkov_v1_glm_options` |
| Export numeric GLM rates | `sm_export_rate()` | `smkov.export_rate()` | `glm::encode_linear_rate()` | `smkov_v1_export_glm_rate()` |
| Read portable fitted rates | `sm_read_rate()` | `smkov.read_rate()` | `smkov::ir::decode_rate()` | `smkov_v1_ir_decode_rate()` |
| Saved XGBoost models | `sm_read_rate()`, `sm_xgboost()` | `smkov.read_rate()`, `smkov.read_xgboost()` | `xgboost::read_saved_json()`, `model::bind_xgboost()` | `smkov_v1_xgboost_read()`, `smkov_v1_bind_xgboost()` |
| Projections on an OpenCL GPU | `device =` | `device=` | `gpu::use_device()` | `smkov_v1_solve_with_options()` |
| GPU layout, device index, precision, chunk size and CPU fallback settings | `device =`, `smkov.gpu_*` options | `device=`, `gpu_*` arguments | `gpu::SolveOptions` | `smkov_v1_execution_options` |
| List of devices | `sm_devices()` | `smkov.devices()` | `threading::num_procs()`, `gpu::available_devices()` | `smkov_v1_list_devices()` |
| CPU threads a solve uses by default | `sm_threads_available()` | `smkov.available_threads()` | `threading::max_threads()` | `smkov_v1_available_threads()` |
| Kernels compiled for a model | automatic | automatic | with a kernel provider | built-in kernels only |
| Kernel modes `auto` (default) and `generic`, reported as `"generic"` or `"compiled"` | `options(smkov.kernel = )`; `sm_kernels(wait = TRUE)`; `sm_report()$kernel` | `kernel=`; `smkov.kernels(wait=True)`; `smkov.report()` | `model::KernelMode`; `model::ExecutionReport::kernel` | `smkov_v1_execution_options.kernel`; `smkov_v1_get_execution()` |
| Runtime-bound O(1) IR tables & `findInterval` | `sm_lookup()`, `sm_interp()`, `tbl[idx]`, `tbl[i, j]`, `findInterval()`, `approx()`, `approxfun()` | `smkov.Table` inputs become runtime `"table"` nodes that a solve binds afresh; `jnp.searchsorted()` on one becomes `sm_find_interval`. Indexing, `jnp.take()` and `jnp.interp()` read them. A table that the function closes over is a constant of the program | `smkov::ir::Graph` (`"table"`, `"sm_find_interval"`) | `smkov_v1_bind_ir()` |
| Reject unintended slow host fallbacks by default | default (`options(smkov.allow_fallback = FALSE)`), opt-out `TRUE` | `engine="smkov"` (default), optional `"auto"` warns | native only | native only |
| One horizon per person | `solve_model(horizon = )` | `solve(horizon=...)` | `SolveRequest::horizons` | `smkov_v1_solve_portfolio()` |
| Weighted totals and exact aggregation before solving | `solve_model(aggregate = , weights = )` | `solve(aggregate=True, portfolio_weights=...)` | `SolveRequest::aggregation` | `smkov_v1_solve_aggregate()` |
| Prepare a projection and reuse its plan | `sm_prepare()`, `solve_model(prepared, ...)` | `prepare()` and `PreparedProjection.solve()` reuse the lowered program and native routing for a shared integer horizon with concrete inputs. Use `solve()` for per-individual horizons and JAX transformations. | `model::prepare_projection()` and `model::solve_prepared()` reuse native routing. | `smkov_v1_prepare_projection()` and `smkov_v1_solve_prepared()` reuse native routing. `smkov_v1_used_projection_plan()` reports reuse. |
| Preflight output sizes and execution diagnostics | `sm_check()` | `smkov.check()` | `plan::describe_grid()` (grid sizes) | missing |
| Results as tables with keys | `as.data.frame()`, `summary()`, `view_table()`, `prob_full(as_df = TRUE)` and the other probability output constructors | `smkov.to_frame()` returns Polars tables of state and duration probabilities, marginal components, or cashflows, with selections and portfolio totals. | `smkov/model/prob_frame.h`, `smkov/model/view_frame.h` | Missing a table ABI. |
| Report on how a solve ran | `sm_report()` | `smkov.report()` (kernel, device, precision, fallback, row groups) and `.functions`, one `FunctionReport` per function with its evaluation and axes. Python raises for a function it cannot translate, so R's tiers for functions evaluated in R, and their evaluation counts, timings and rewrite advice, do not occur | `gpu::SolveReport` only | `smkov_v1_get_execution()` device report |
| Custom probability functions | `solve_model(probability = )` | `solve(probability=)` | missing | missing |
| Derivatives | missing | `jax.grad` | missing | missing |
| Rates built from separable parts | `sm_sum()`, `sm_product()`, `sm_loglinear()`, `sm_exp()`, `sm_discount()` | plain JAX expressions; the lowering finds the axes of each factor | `smkov::ir::Graph` | `smkov_v1_bind_ir()` |
| Translate a plain function before the first solve | `sm_r()`, `sm_warm()` | `smkov.check()` lowers the model and populates the same program cache as `solve()` for matching input shapes and settings. | `smkov::ir::Graph` | `smkov_v1_bind_ir()` |
| Interpolation tables of rates | `sm_table()`, `tbl[idx]`, `approx()` | `smkov.RateTable` supports per-axis linear and step interpolation, continuity and extrapolation. A numeric fallback for a missing group is pending. | `interp_table::` and IR `"table"` nodes | `smkov_v1_bind_ir()` |
| Tabulate any fitted model on a grid and check interpolation on selected points | `sm_table_from_model()`, `predict()`, `sm_table_check()` | `smkov.tabulate()`, `RateTable.predict()`, `RateTable.compare()` | Packed interpolation tables and `table::compare()`. An estimator-to-grid convenience API is pending. | `smkov_v1_compare_table()` checks evaluated rates. A public table construction and evaluation API is pending. |
| Exact evaluation of any model's `predict()` | `sm_predict()` evaluates it on every active point before a native solve | `smkov.Predictor(model).intensity(features)` calls `predict()` natively on every active point, in blocks of up to 65,536 points | `Function::from_block()` | `smkov_v1_function.evaluate`, one point per call |
| Import an externally fitted rate | `as_sm_glm()` converts R GLMs in memory. `sm_read_rate()` loads portable files. | `read_rate()` loads portable files. `Predictor` calls a fitted estimator. In-memory GLM conversion with native prediction and fit diagnostics is pending. | Portable rate decoder | Portable rate decoder |
| A fitted GLM as a function of the language | `glm_to_r()` | `GLMFit.intensity()` | `glm::predict_glm()` | `smkov_v1_predict_glm()` |
| Compile model code when a dependent package is built | `sm_precompile()`, `sm_package_flags()` | not applicable: wheels ship the engine and kernels compile at run time | not applicable | not applicable |
| Plot a solve | `plot()` | Polars tables from `smkov.to_frame()` support plotting with Altair. | not applicable | not applicable |
| Install the agent skill | `sm_agent_skill()`, `sm_setup_skill()` | `smkov.agent_skill()`, `smkov.setup_skill()` | `frontends/cpp/SKILL.md` in the repository | `frontends/c/SKILL.md` in the repository |

Portfolio aggregation uses the native equivalence classes in every frontend. The high-level
native runtime also sums each finished batch directly into the result. A callback that can
read the original person index keeps its original rows. Python's program cache stores
translations. `prepare()` also keeps the native routing plan for repeated projections.
With `kernel="auto"`, R and Python use a built-in or cached kernel as soon as it is available.
They start background compilation after 0.5 seconds of solves for a new structure. Python
returns JACT result arrays, and the C ABI exposes arrays with axis names.
Keyed views still need typed table interfaces in the C++ and C bindings. Derivatives use the JACT
derivative rule for a shared integer horizon. Individual horizons have static output shapes
under `jax.jit` and currently have no derivative rule.

The package trees include different amounts of source. R ships a byte-identical engine
header mirror for standalone CRAN builds. Counting handwritten implementation lines
in the R and Python bindings gives roughly 28,600 and 7,700 respectively. This count excludes
the engine mirror, generated bindings, documentation and tests. JACT defines the state spaces,
cash flows, views and initial distributions that R defines itself, and JAX traces Python
functions to expressions. R parses and traces its own closures and evaluates the functions
it cannot trace. R also owns S3
methods, compiles user C++ code and builds packages that ship it. Compare the coverage and
contract tests to identify missing features. Count the engine mirror only once when auditing
duplicated code.

The R formula interface retains GLM working quantities by default for up to 10,000 rows.
The R matrix interface, Python, C++ and C omit working arrays by default. Select
automatic retention in Python or C to use the same
threshold as the R formula interface.

## 8. Runtime options (`frontends/r/`)

| Option | Default | Effect |
|---|---|---|
| `smkov.threads` | all cores | OpenMP thread count, a whole number of at least 1 (`solve_model(..., threads = )` overrides). |
| `smkov.device` | `"auto"` | Default execution device (`"auto"`, `"cpu"`, `"gpu"`, `"gpu:1d"`, `"gpu:2d"`, `"gpu:cohort"`). |
| `smkov.gpu_device` | `-1L` | Whole-number OpenCL GPU index as shown by `sm_devices()`. `-1` selects the strongest FP64 GPU. |
| `smkov.gpu_fallback` | `TRUE` | Fall back transparently to CPU with one warning on GPU failure (`FALSE` raises an error). |
| `smkov.gpu_max_chunk` | `0L` | Non-negative whole-number upper bound on GPU batch chunk size (`0` = automatic VRAM-safe chunking). |
| `smkov.gpu_precision` | `"float64"` | OpenCL floating-point mode: `"float64"` (strict IEEE-754 double), `"mixed"` (FP32 IR/hazard evaluation with FP64 state/PV accumulation), or `"float32"` (full single precision; runs on consumer GPUs and devices without `cl_khr_fp64`). |
| `smkov.kernel` | `"auto"` | `"auto"` (default) loads built-in or cached kernels immediately and compiles unseen structures in a background thread without blocking `sm_prepare()` or the first solve (`sm_kernels(wait = TRUE)` waits); `"generic"` never compiles. |
| `smkov.auto_r` | `TRUE` | Automatically split and compile eligible plain R functions via IR / `sm_r()`. |
| `smkov.allow_fallback` | `FALSE` | `FALSE` (default) rejects unintended slow multi-axis or per-step R fallbacks with the failing expression, diagnostic code, rewrite advice, and opt-out; `TRUE` allows R fallback with hints/report. Explicit `intensity_from_model()`, `sm_predict()`, custom `probability = fn`, and `options(smkov.auto_r = FALSE)` remain allowed. |
| `smkov.ir_jit` | `"auto"` | In-process IR execution: `"auto"` / `"jit"` emits AVX2+FMA machine code on x86-64 with portable SIMD bytecode fallback; `"interpret"` forces portable SIMD bytecode (no W^X pages); `"off"` uses `R CMD SHLIB`. |
| `smkov.cpp_cache` | user cache dir | Directory for cached compiled kernels and `sm_cpp()` modules. |
| `smkov.cpp_cache_limit` | `1e9` | Positive, finite compile-cache size in bytes (LRU eviction after writes). |
| `smkov.cpp_native_isa` | `TRUE` | `FALSE` builds runtime modules with baseline flags only (no host-specific ISA). |
| `smkov.hints` | `TRUE` | `FALSE` silences one-time session hints about slow paths or kernel compilation. |
| `smkov.timing` | `FALSE` | `TRUE` attaches phase timings (`attr(res, "timing")`). |
| `smkov.reuse` | `TRUE` | `FALSE` disables intra-call evaluation reuse (for diagnostic checks). |
| `smkov.eval_block` | package default | Vector block size per R callback when tabulating plain R functions. |
| `smkov.fast_math`, `smkov.fast_exp` | `TRUE` | Use dispatched SIMD math during R-side tabulation. |

## 9. Where to make a change

For user workflows, see the [R guide](../frontends/r/README.md). The table below maps
implementation changes to their source files and relevant checks. See the
[contribution guide](../CONTRIBUTING.md) for the development and test workflow.

| Task | Key files and tests |
|---|---|
| Change an exported function's documented usage | Update the Roxygen source in `frontends/r/R/` and regenerate `frontends/r/man/`. Use `frontends/r/_pkgdown.yml` for reference navigation and the relevant article in `frontends/r/vignettes/` for a worked workflow. |
| Add a cashflow primitive | `frontends/r/R/outputs.R`, `views.R`, `smkov/model/plan.h`, `model.h`, `smkov/cpu/solver.h`, `fused.h`, `smkov/gpu/kernel_source.h`, `frontends/r/src/kernel.cpp`; tests in `test-edge-cashflows.R`, `test-engine.R`, `test-gpu.R`. |
| Add a probability output | `frontends/r/R/outputs.R`, `smkov/model/plan.h`, `smkov/cpu/solver.h`, `fused.h`, `smkov/gpu/kernel_source.h`; tests in `test-result.R`, `test-engine.R`. |
| Change grid or event snapping | `smkov/model/plan.h`, `grid.h` (+ `frontends/r/tools/sync-core.R`), `frontends/r/src/plan.cpp`; verify `tests/integration/planning.cpp`, `test-oracle.R`, `test-golden.R`. |
| Change IR passes or lowering | `smkov/ir/` (`graph.h`, `axes.h`, `opt.h`, `lowering.h`, `emit_opencl.h`) or R tracing in `frontends/r/R/`; verify `tests/compiler/ir.cpp`, `tests/compiler/random_programs.cpp`, `test-trace.R`, `test-ir.R`, `test-gpu.R`. |
| Optimize a solver hot loop | Evaluate CPU (`smkov/cpu/solver.h`, `fused.h`, fast paths) and GPU (`smkov/gpu/kernel_source.h`, `planner.h`, `runner.h`); verify `tests/runtime/random_portfolios.cpp`, `test-fused.R`, `test-engine.R`, `test-gpu.R`, `test-golden.R`. |
| Change heterogeneous portfolios | `smkov/model/portfolio.h` for grouping borrowed mass columns or initial indices by reachability and bucketing horizons, `frontends/r/R/portfolio_inputs.R` for horizon normalization, `frontends/r/R/portfolio.R` for solve execution, and `frontends/r/R/portfolio_results.R` for R output assembly. Verify `test-portfolio.R` and `test-gpu.R`. |
| Validate solve inputs in R | `frontends/r/R/solve_plan.R` checks data columns and input names for ordinary, heterogeneous, and prepared solves. Validate columns before slicing policy rows. Verify `test-validation.R`. |
| Validate custom probability results | `frontends/r/R/solve_result.R` checks the shape and names of an R callback's output before stacking recordings and concatenating batches. Verify `test-analytic.R`. |
| Change SIMD packs or their storage | `smkov/base/simd.h`; verify `tests/core/simd.cpp`, `tests/compiler/random_programs.cpp`, `test-fused-simd.R`, `test-engine.R`. |
| Change table or batched predictor support | `smkov/table/table.h` and `smkov/table/opencl.h` for interpolation, `frontends/r/R/table*.R` for R table inputs and model conversion, `frontends/r/R/batch_predict*.R` for batched R callbacks; verify `tests/core/table.cpp`, `test-table.R`, `test-predict.R`, `test-gpu.R`. |
| Change structured GLM engine or R export | `smkov/glm/` (`glm.h`, `design.h`, `irls.h`, `predict.h`, `opencl.h`), `frontends/r/src/glm.cpp`, `frontends/r/R/glm*.R`; verify `tests/core/glm.cpp` and the `test-glm*.R` files. |
| Change runtime cache, calibration, or reporting | `smkov/module/*.h`, `smkov/solve/*.h`, `frontends/r/src/{module_cache,thread_calibration,report}.cpp`, `frontends/r/R/{native_modules,kernel_cache,report*}.R`; verify `tests/integration/planning.cpp`, `test-engine-cache.R`, `test-report-execution.R`. |
| Change runtime compilation / flags | `frontends/r/src/fastmath.cpp`, `frontends/r/R/native*.R`, `frontends/r/R/precompile*.R`, `frontends/r/src/Makevars*`; verify `test-fastmath.R`, `test-compile-cpp.R`, `test-precompile.R`, and `-DSMKOV_NO_DISPATCH`. |
| Translate another JAX operation | `frontends/python/src/smkov/_interpreter.py`; add it to `FUNCTIONS` in `frontends/python/tests/test_functions.py`. |
| Support another version of the Python modelling library | The pin in `frontends/python/pyproject.toml` and the module in `frontends/python/src/smkov/` that imports its internals; verify `frontends/python/tests/test_solve.py`. |
| Add an exported R function | Roxygen in `frontends/r/R/`, `roxygen2::roxygenise("frontends/r")`, runnable `@examples`, tests, `frontends/r/NEWS.md`, and `frontends/r/inst/agents/smkov/SKILL.md`. |
