# smkov Architecture

`smkov` has one header-only C++17 implementation shared by R, Python, the
native C++ API, and the optional C ABI library. Core supplies numerics,
the compiler lowers expressions, and runtime assembles and executes solves.

## 1. Execution pipeline

Start with observed transitions and exposure, an imported model, or supplied
rates. R `sm_glm()` and Python `smkov.glm()` build designs for the shared GLM
engine. R `glm_to_r()` and Python `fit.intensity()` map fitted inputs to
projection time, state duration, and population covariates. Each frontend
binds rates to transitions and passes a model and output request to runtime.
See the [Python fit-and-project example](../frontends/python/README.md#from-data-to-a-projection),
[R from-data vignette](../frontends/r/vignettes/from-data.Rmd), and
[native examples](../examples/README.md).

[Fitted rates](fitted-models.md) can cross frontend boundaries as scalar IR expressions. The
compiler owns versioning and validation in `smkov/rate_file.h`. The bindings
translate their fitted predictors on export and reconstruct ordinary R or JAX
expressions on import. Those expressions use the usual CPU and OpenCL
projection paths. The artifact freezes the fitted constants and names its
numeric inputs. Training state stays with the training frontend.

XGBoost uses its standard JSON model format in the same workflow.
`smkov/xgboost_json.h` owns the bounded decoder, validation, and feature and
objective metadata. R, Python, C++ and C pass the loaded tree graph to the
shared forest evaluator. Python and C++ bind named covariates with
`smkov/runtime/xgboost_model.h`. The named Python path and R can evaluate the
packed forest on CPU and OpenCL.

The compiler lowers fitted feed-forward networks from an ordered list of
weighted connections and activations in `smkov/rate_network.h`. The R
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
| [`core/`](../core/README.md) | Model topology and grids, buffer layouts, solvers, SIMD math, GLMs and table evaluation. | `smkov::numerics` |
| [`compiler/`](../compiler/CMakeLists.txt) | IR, axis analysis, optimization, tabulation, bytecode, machine code and C++/OpenCL emitters. | `smkov::compiler` |
| [`runtime/`](../runtime/CMakeLists.txt) | Named-model solve pipeline, prepared solves, artifact caching and loading, device selection, hardware calibration, OpenCL execution and CPU fallback. | `smkov::runtime` and the public aliases `smkov::core` and `smkov::gpu` |
| [`abi/`](../abi/CMakeLists.txt) | Versioned C entry points, status codes, handle lifetimes and borrowed results for the CPU solve pipeline. | Optional `smkov_c` shared library |
| [`frontends/r/`](../frontends/r/README.md) | R API and tracing, thin native adapters, CRAN build, examples and package tests. | `R CMD build frontends/r` |
| [`frontends/python/`](../frontends/python/README.md) | Python API, translation of JAX functions to the IR, CPython extension, build backend, example and tests. | `pip wheel frontends/python` |
| [`tests/`](../tests/CMakeLists.txt) | Native contracts, cross-layer integration and documentation rendering. | CTest and the [render check](../tests/docs/render.R) |
| [`examples/`](../examples/README.md) | C and C++ quickstarts. CTest also runs them when built. | Standalone executables |
| [`benchmarks/`](../benchmarks/) | Reproducible README benchmark runner, scenarios and published measurements. | [Benchmark protocol](benchmark.md) |
| `docs/` | Mathematical method, architecture and benchmark protocol. | Repository documentation |

The [root CMake project](../CMakeLists.txt) builds and tests the native layers.
Each native layer contributes its own `include/smkov/` tree to the same
public namespace. Include spellings such as `<smkov/solve.h>` and
`<smkov/c_api.h>` follow that namespace. The R package ships a byte-identical
merge of the four trees in `frontends/r/inst/include/smkov/`.

## 3. Native modules

Public headers expose inline implementations from domain-specific `detail/`
headers. Consumers include the public facades. For the recommended header size,
see the [C++ style guidance](../CONTRIBUTING.md).

### Model planning and runtime assembly
- `model.h` (`plan/detail/model_topology.h`): State-space validation from named endpoint pairs, exit ordering,
  cashflow deduplication, and `plan_model()`.
- `plan.h` (`plan/detail/plan_grid.h`, `plan/detail/initial_mass.h`): Time/duration grid construction, event placement, reachability
  reduction, exit/attachment pruning, view grouping, and initial mass normalisation shared across execution backends.
  Validates dimensions and computes compact factor strides from ordered solver axes.
  Planning and the language bindings share the cashflow kind codes defined by the engine.
- Runtime's `batch.h` (`plan/detail/batch_model.h`) and `answer.h`: Evaluation contexts, request generation, and assembly
  of `ModelSpec` from host-provided or engine-computed factors. The engine
  owns computed tables for the solve and fills their storage before reading it.
- Runtime's `solve.h` (`runtime/detail/model_solve_types.h`, `runtime/detail/model_solve_engine.h`, `runtime/detail/model_solve_native.h`): High-level C++ entry point `smkov::model::solve()` taking named
  transitions, initial conditions, cashflows, and output requests, with direct
  support for constants, `smkov::ir::Graph` expressions (axis splitting +
  in-process JIT/bytecode), compile-time `SM_POINT_FUNCTION` / `sm_row_fn`
  evaluators, scalar callbacks, and optional fused-kernel providers. `gpu/model.h` lets it choose
  between the CPU and an OpenCL GPU, where `smkov::ir::Graph` functions of three axes run as OpenCL C.
- `view_frame.h`: Defines the row order and keys of cashflow tables. It selects
  intervals and individuals from the native view buffers and extracts the
  requested components for long tables.
- `prob_frame.h`: Builds long probability tables with optional recording,
  state, and individual filters. Duration outputs also support duration
  selection and combine density cells, tail mass, and initial point masses
  where they share a duration. Time and duration comparisons use grid steps.
- `portfolio_plan.h` (`plan/detail/portfolio_grouping.h`, `plan/detail/portfolio_assemble.h`): Dynamic-programming portfolio planner that partitions
  heterogeneous policies by structural initial-state reachability and optimal
  horizon buckets (including descending-horizon solve ordering, column-major
  bucket assembly, post-horizon masking, and in-horizon finiteness checks) with
  exact per-individual `stop_step` execution on CPU and OpenCL GPU.
  Per-individual starts enter planning as compact state indices. The shared
  solver setup forms mass columns for the current batch. Portfolio grouping
  reuses the validated state graph across start states. The CPU and OpenCL
  cohort planners share the topology classification over solver exits and
  check the supported factor layouts for each backend.
- `aggregate.h`: Pre-solve exact equivalence-class portfolio aggregation,
  weighted/NA-ignoring individual-axis reductions, and zero-copy-layout batch
  concatenation. Floating-point group keys preserve the sign of zero.

### Intermediate representation and factor evaluation
- `ir.h` (`ir/detail/ir_graph.h`, `ir/detail/ir_axes.h`, `ir/detail/ir_lowering.h`, `ir/detail/ir_cpp_emit.h`): Axis-aware expression graph, axis splitting, common-subexpression
  hoisting, tiled `dot` lowering, lazy uniform-condition `ifelse` emission, and on-demand C++ source generation.
- `ir_opt.h`: Shared IR optimization pass (constant folding, dead-branch
  elimination, short-circuit logic, exact arithmetic identities, common
  subexpression elimination, and dead-code elimination preserving staged
  cuts), consumed by both CPU JIT and OpenCL GPU IR lowering. Arithmetic
  rewrites preserve the operand order, intermediate rounding, and signed zeros.
- `tabulate.h` (`ir/detail/ir_table*.h`, `ir/detail/tabulate_math.h`, `ir/detail/active_grid.h`): Dispatched vector math, SIMD `IrTable` interpreter with
  peephole multiply-add fusion, access to core's compiled row-function tabulation, and active
  `(n, k)` 3D grid mapping, gathering, and scattering for batched predictors.
- `jit.h`, `jit/`: In-process IR lowering (`jit/program.h`, including staged
  subexpressions, multi-output graphs, and 4-output shared-activation dot
  grouping), portable SIMD bytecode row/points evaluator (`jit/eval.h`), and
  W^X x86-64 AVX2+FMA machine-code emitter (`jit/x86_64.h`, with 4-output
  tiled FMA dot loops) producing standard `sm_row_fn`, `sm_points_fn`, and
  `sm_multi_row_fn` pointers without an external compiler. `sm_warm()` freezes
  lowered IR graphs onto `sm_model` / `sm_cashflows` objects and pre-emits JIT
  code for instant warm starts across pure-R packages.
- `plugin.h`: ABI and macros (`SM_POINT_FUNCTION`) for user-compiled and
  package-precompiled row functions (`sm_cpp()`, `sm_native()`).
- Core's `xgboost.h` and `xgboost/detail/xgboost_forest_pack.h` validate, pack and
  evaluate XGBoost ensembles with row hoisting and duration-interval caching.
  The compiler's `xgboost_forest.h` facade also exposes specialized C++ source generation.
- `table.h` (`table/detail/table_layout.h`, `table/detail/table_eval.h`, `table/detail/table_groups.h`): Packed grouped 1D/2D lookup and interpolation tables (`sm_table()`)
  with row grouping by level codes (`group_table_rows()`), direct C++ grouped-row validation/packing (`pack_grouped_rows()`), O(1) regular-grid lookup, monotone cursor search, group-deduplicated
  tabulation, and inline OpenCL GPU lowering (`gpu/detail/table_opencl.h`).
- `glm.h` (`glm/detail/glm_*.h`): Header-only structured GLM engine (zero-copy
  numeric/categorical/interaction design blocks, L1-blocked SIMD + OpenMP IRLS
  with runtime AVX2+FMA dispatch, complete-pivoted Cholesky rank detection,
  backtracking step-halving, exact sufficient-statistics row compression,
  exact factor-grouped Gram reduction, L1/L2 Elastic Net, and low-memory streaming
  prediction with standard errors and centred terms). The private
  `glm/detail/glm_predict.h` owns prediction and validates term and QR indices
  before the parallel row loops. Fitting and prediction share structured design
  validation, including numeric finiteness, categorical levels and block dimensions.
  The design-row traversal also serves streaming QR, term dot products and
  prediction standard errors. Its callers preserve their own accumulation order
  and treatment of explicit zeros.
  `glm/detail/glm_interaction.h` materialises terms of three or more variables
  (`expand_interaction()`) in model-matrix column order; bindings read the block codes
  from `BlockKind` and never repeat them.
  `glm/detail/glm_spline_polynomial.h` shares knot and boundary setup across direct
  spline design evaluation and polynomial lowering. Bindings attach formula metadata
  and emit lowered coefficients in the target expression language.
  The shared IRLS driver reports accepted steps on the calling thread for
  `sm_glm(control = list(trace = TRUE))` on both backends.
  CPU and OpenCL fits share row preparation and assemble diagnostics on the
  original observations, even when IRLS runs on compressed rows.
- `r_ops.h`: Semantics helpers for compiled R expressions (`pmin`, `pmax`,
  modulo, integer division).
- `ir/detail/lane_ops.h`: One definition of each pointwise IR operation for scalars and SIMD
  packs, used by the axis tables and the bytecode evaluator.

### Runtime services for bindings (`runtime/include/smkov/runtime/`)
- `runtime/prepared_plan.h`: Structural plan handle and current-factor binding for prepared solves.
- `runtime/builtin_kernels.h`: Pre-compiled built-in fused kernel definitions and lookup table for common 2- and 3-state structures.
- `runtime/compiled_module_cache.h`: Byte limits and LRU eviction ordering for compiled modules
  (64 entries / 64 MiB per index).
- `runtime/module_artifacts.h`: Disk lookup, compile-failure invalidation and atomic publication
  of compiled modules. Bindings select the compiler and supply its build output.
- `runtime/module_runtime.h`: Language-agnostic build/cache/prune orchestration
  (`build_module_artifact()`, `prune_cache_directory()`), thread-safe bounded
  `SessionModuleCache<T>`, and uniform RAII handles (`LoadedNativeFunction`,
  `LoadedFusedKernel`) across bindings.
- `runtime/ir_cache.h` owns the shared cache keys and the thread-safe bounded LRU caches (256 entries each) for in-process compiled IR modules (`smkov::jit::CompiledIr`, and `smkov::jit::CompiledMultiIr` for row groups).
- `runtime/row_groups.h` merges the IR graphs of the compiled rows on one time and duration grid, unifying equal data columns, parameter values and subexpressions, and compiles rows that share a node of time, duration and person into one module with several outputs (`ModelSpec::groups`). The model solve of Python, C++ and C and R's batch solver call it after assembly; the generic and the fused kernels then evaluate a group once per person and step, through `smkov::scheme::group_rows()` in `kernel.h`. Platforms without machine code keep the rows apart.
- `runtime/native_block.h` owns covariate packing and validation, parameter-block assembly with a trailing NaN guard, staged-IR budgets and parity checks, and allocation-free pre-solve probing. The C ABI and C++ model builder use the same checked parameter packing for compiled IR.
- `runtime/compiler_diagnostics.h` (`runtime/detail/md5.h`): In-memory MD5 hashing, CPU ISA flag discovery, and compiler log classification (errors, missing toolchain, OOM).
- `runtime/shared_library.h`: Platform loading and symbol lookup for compiled modules and OpenCL.
- `runtime/module_paths.h` gives cache eviction and language bindings a common way to identify protected module paths.
- `runtime/header_dependencies.h`: Scans transitive installed-header dependencies and
  fingerprints their original bytes in the order supplied by the binding.
- The compiler supplies the C++ tokenizer and axis splitter (`runtime/cpp_split.h`)
  and C++ module emitters (`runtime/module_source.h`) under their public include paths.
- `runtime/calibration_store.h`: Portable host fingerprinting and atomic text persistence for CPU thread, CPU/GPU planner, and GPU driver probe caches.
- `runtime/thread_calibration.h`: Shared timing policy and bounded session registry for grouped CPU thread counts.
- `runtime/report_classification.h`: Execution-path classification and first diagnosed limitation reporting.

### Solvers, SIMD, and parallelism
- `simd.h` (`math/detail/simd_*.h`), `fastmath.h` (`math/detail/fastmath_constants.h`, `math/detail/fastmath_polynomials.h`): Portable SIMD vector wrappers, runtime x86-64 ISA
  dispatch (SSE4.2 / AVX2+FMA / AVX-512) and ARM64 NEON, with strict IEEE-754
  elementary functions (`exp`, `expm1`, `log`, etc.) and `-DSMKOV_NO_DISPATCH`
  portable fallback.
- `kernel.h`: Shared midpoint scheme formulas and C kernel ABI.
- `solver/detail/view_fold.h`: Shared scalar attachment weighting and cashflow
  accumulation for the generic, cohort, Volterra, and time-scan solvers.
- `solver.h` (`solver/detail/solver_*.h`): `ModelSpec`, `Solver`, active density support tracking, generic
  CPU kernel (`solve_whole()`, `run_steps()`), and result helpers.
- `fused.h` (`solver/detail/fused_model.h`, `solver/detail/fused_kernel.h`): Template-based per-structure fused CPU kernel unfolded at compile
  time for a model's exact topology and factor layout.
- `fft_volterra.h` (`solver/detail/volterra_*.h`): Self-contained radix-2 FFT divide-and-conquer Volterra
  solver ($O(N \log^2 N)$) for time-homogeneous semi-Markov models.
- `time_scan.h` (`solver/detail/time_scan_block.h`): Parallel-in-time SIMD prefix scan for pure point-mass models.
- `cohort_cpu.h` (`solver/detail/cohort_*.h`): Register-resident 4-cohort SIMD characteristic sweep for
  acyclic duration models.
- `parallel.h`, `error.h`: OpenMP parallel-for with portable C++17
  `std::thread` fallback, and `smkov::error`.

### Optional OpenCL GPU backend
- `opencl_loader.h`, `device.h`: Runtime dynamic loader for OpenCL 1.2+ with
  strict `cl_khr_fp64` capability discovery across NVIDIA, AMD, Intel, and
  Apple drivers.
- `planner.h` (`gpu/detail/planner_types.h`): Adaptive CPU vs. GPU layout planner (1D coalesced SoA, 2D
  cooperative duration work-groups, cohort mode) with VRAM chunking and
  timing calibration. CPU estimates use the SIMD width and thread budget
  available to the compiled backend.
  The core tracks changes due for persistence independently of the cache size.
- The compiler emits OpenCL C from three-axis IR graphs and specialized solver
  models in `gpu/ir_opencl.h` and `gpu/kernel_gen.h`. Its kernel layout
  contract is shared with the runtime planner.
- Runtime's `gpu/runner.h` handles device selection, binary caching, timing
  calibration and CPU fallback for standalone and bound callers. Bindings
  supply the CPU kernel and interrupt hook and present API diagnostics.
- `glm_opencl.h` (`gpu/detail/glm_opencl_source.h`, `gpu/detail/glm_opencl_runner.h`): Optional OpenCL FP64
  tiled-SYRK Gram accumulation and IRLS execution for `sm_glm()` with VRAM chunking,
  automatic CPU/GPU crossover, and transparent CPU fallback.
  CPU and GPU share fit input validation before running IRLS.

## 4. Dependency direction

Each arrow points from a dependent layer to a dependency:

```text
frontends/r/src/         → runtime → compiler → core
frontends/python/native/ → runtime
abi                      → runtime
```

CMake exposes each layer's include tree with its transitive dependencies.
Native contract tests build against the owning target. The optional C ABI
exports only its own include tree to C clients.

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
- **`frontends/r/inst/include/`:** `smkov/` (exact merge of the four native header trees) and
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
    Its JAX callable also runs in JACT.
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
   - **Kernel ABI (version 5, `core/include/smkov/kernel.h`):** C function
     pointer contract shared by generic, runtime-fused, and precompiled kernels
     (including optional per-individual `stop_step` for heterogeneous horizon
     buckets).
   - **IR contract (version 2, `compiler/include/smkov/ir.h`):** Axis-aware
     expression graph lowered to SIMD `IrTable`, compiled C++, and OpenCL C.
   - **Device interface (version 1, `runtime/include/smkov/gpu/`):** Hardware
     discovery, adaptive CPU/GPU layout planner, VRAM chunking, and fallback.
   - **C ABI (version 1, `abi/include/smkov/c_api.h`):** Stable shared-library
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
| Compiled C++ rate functions | `sm_cpp()`, `sm_native()` | missing | `Function::from_point()` | `smkov_v1_bind_native()` |
| GLM fits | `sm_glm()` | `smkov.glm()` | `smkov/glm.h` | missing |
| Read portable fitted rates | `sm_read_rate()` | `smkov.read_rate()` | `smkov::ir::decode_rate()` | `smkov_v1_ir_decode_rate()` |
| Saved XGBoost models | `sm_read_rate()`, `sm_xgboost()` | `smkov.read_rate()`, `smkov.read_xgboost()` | `xgboost::read_saved_json()`, `model::bind_xgboost()` | `smkov_v1_xgboost_read()`, `smkov_v1_bind_xgboost()` |
| Projections on an OpenCL GPU | `device =` | `device=` | `gpu::use_device()` | missing |
| List of devices | `sm_devices()` | missing | `gpu::Runner::devices()` | missing |
| Kernels compiled for a model | automatic | automatic | with a kernel provider | built-in kernels only |
| Kernel modes `auto` (default) and `generic` | `options(smkov.kernel = "generic")`; the default `"fused"` compiles at the first solve instead of switching when the kernel is ready | `solve(kernel=)`, which also offers `"compiled"` | missing | missing |
| One horizon per person | `solve_model(horizon = )` | missing | planning only, `smkov/portfolio_plan.h` | missing |
| Totals over the portfolio | `solve_model(aggregate = )` | missing | `smkov/aggregate.h` | missing |
| Results as tables with keys | `as.data.frame()`, `view_table()` | missing | `smkov/prob_frame.h`, `smkov/view_frame.h` | missing |
| Report on how a solve ran | `sm_report()` | `smkov.kernels()` only | `gpu::SolveReport` only | missing |
| Custom probability functions | `solve_model(probability = )` | `solve(probability=)` | missing | missing |
| Derivatives | missing | `jax.grad` | missing | missing |

## 8. Runtime options (`frontends/r/`)

| Option | Default | Effect |
|---|---|---|
| `smkov.threads` | all cores | OpenMP thread count, a whole number of at least 1 (`solve_model(..., threads = )` overrides). |
| `smkov.device` | `"auto"` | Default execution device (`"auto"`, `"cpu"`, `"gpu"`, `"gpu:1d"`, `"gpu:2d"`, `"gpu:cohort"`). |
| `smkov.gpu_device` | `-1L` | Whole-number OpenCL GPU index as shown by `sm_devices()`. `-1` selects the strongest FP64 GPU. |
| `smkov.gpu_fallback` | `TRUE` | Fall back transparently to CPU with one warning on GPU failure (`FALSE` raises an error). |
| `smkov.gpu_max_chunk` | `0L` | Non-negative whole-number upper bound on GPU batch chunk size (`0` = automatic VRAM-safe chunking). |
| `smkov.gpu_precision` | `"float64"` | OpenCL floating-point mode: `"float64"` (strict IEEE-754 double), `"mixed"` (FP32 IR/hazard evaluation with FP64 state/PV accumulation), or `"float32"` (full single precision; runs on consumer GPUs and devices without `cl_khr_fp64`). |
| `smkov.kernel` | `"fused"` | `"fused"` compiles a cached per-structure C++ kernel; `"generic"` uses the built-in kernel. |
| `smkov.auto_r` | `TRUE` | Automatically split and compile eligible plain R functions via IR / `sm_r()`. |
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
| Add a cashflow primitive | `frontends/r/R/outputs.R`, `views.R`, `core/include/smkov/plan.h`, `model.h`, `solver.h`, `fused.h`, `gpu/kernel_gen.h`, `frontends/r/src/kernel.cpp`; tests in `test-edge-cashflows.R`, `test-engine.R`, `test-gpu.R`. |
| Add a probability output | `frontends/r/R/outputs.R`, `core/include/smkov/plan.h`, `solver.h`, `fused.h`, `gpu/kernel_gen.h`; tests in `test-result.R`, `test-engine.R`. |
| Change grid or event snapping | `core/include/smkov/plan.h` (+ `frontends/r/tools/sync-core.R`), `frontends/r/src/plan.cpp`; verify `tests/integration/planning.cpp`, `test-oracle.R`, `test-golden.R`. |
| Change IR passes or lowering | `compiler/include/smkov/` (`ir.h`, `tabulate.h`, `gpu/ir_opencl.h`) or R tracing in `frontends/r/R/`; verify `tests/compiler/ir.cpp`, `tests/compiler/random_programs.cpp`, `test-trace.R`, `test-ir.R`, `test-gpu.R`. |
| Optimize a solver hot loop | Evaluate CPU (`solver.h`, `fused.h`, fast paths) and GPU (`gpu/kernel_gen.h`, `gpu/planner.h`, `gpu/runner.h`); verify `tests/runtime/random_portfolios.cpp`, `test-fused.R`, `test-engine.R`, `test-gpu.R`, `test-golden.R`. |
| Change heterogeneous portfolios | `portfolio_plan.h` for grouping borrowed mass columns or initial indices by reachability and bucketing horizons, `frontends/r/R/portfolio_inputs.R` for horizon normalization, `frontends/r/R/portfolio.R` for solve execution, and `frontends/r/R/portfolio_results.R` for R output assembly. Verify `test-portfolio.R` and `test-gpu.R`. |
| Validate solve inputs in R | `frontends/r/R/solve_plan.R` checks data columns and input names for ordinary, heterogeneous, and prepared solves. Validate columns before slicing policy rows. Verify `test-validation.R`. |
| Validate custom probability results | `frontends/r/R/solve_result.R` checks the shape and names of an R callback's output before stacking recordings and concatenating batches. Verify `test-analytic.R`. |
| Change SIMD packs or their storage | `simd.h` (`math/detail/simd_*.h`); verify `tests/core/simd.cpp`, `tests/compiler/random_programs.cpp`, `test-fused-simd.R`, `test-engine.R`. |
| Change table or batched predictor support | `table.h` (`table/detail/table_eval.h`) and `gpu/detail/table_opencl.h` for interpolation, `frontends/r/R/table*.R` for R table inputs and model conversion, `frontends/r/R/batch_predict*.R` for batched R callbacks; verify `tests/core/table.cpp`, `test-table.R`, `test-predict.R`, `test-gpu.R`. |
| Change structured GLM engine or R export | `glm.h` (`glm/detail/glm_*.h`), `gpu/glm_opencl.h` (`gpu/detail/glm_opencl_*.h`), `frontends/r/src/glm.cpp`, `frontends/r/R/glm*.R`; verify `tests/core/glm.cpp` and the `test-glm*.R` files. |
| Change runtime cache, calibration, or reporting | `runtime/include/smkov/runtime/*.h`, `frontends/r/src/{module_cache,thread_calibration,report}.cpp`, `frontends/r/R/{native_modules,kernel_cache,report*}.R`; verify `tests/integration/planning.cpp`, `test-engine-cache.R`, `test-report-execution.R`. |
| Change runtime compilation / flags | `frontends/r/src/fastmath.cpp`, `frontends/r/R/native*.R`, `frontends/r/R/precompile*.R`, `frontends/r/src/Makevars*`; verify `test-fastmath.R`, `test-compile-cpp.R`, `test-precompile.R`, and `-DSMKOV_NO_DISPATCH`. |
| Translate another JAX operation | `frontends/python/src/smkov/_interpreter.py`; add it to `FUNCTIONS` in `frontends/python/tests/test_functions.py`. |
| Support another version of the Python modelling library | The pin in `frontends/python/pyproject.toml` and the module in `frontends/python/src/smkov/` that imports its internals; verify `frontends/python/tests/test_solve.py`. |
| Add an exported R function | Roxygen in `frontends/r/R/`, `roxygen2::roxygenise("frontends/r")`, runnable `@examples`, tests, `frontends/r/NEWS.md`, and `frontends/r/inst/agents/smkov/SKILL.md`. |
