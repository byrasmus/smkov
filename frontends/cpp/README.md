# smkov C and C++ Engine

The `smkov/` directory owns the header-only C++17 engine in flat topic folders
(`base/`, `model/`, `cpu/`, `ir/`, `jit/`, `module/`, `table/`, `xgboost/`,
`gpu/`, `glm/`, and `solve/`). `frontends/c/` exposes the CPU pipeline in an
optional versioned C shared library (`smkov_c`).

See [docs/method.md](../../docs/method.md) for the mathematical scheme and
[docs/architecture.md](../../docs/architecture.md) for the header layout and
dependency graph. The [C and C++ guide](examples/README.md) shows how to
link the native targets and run the examples. The native agent skills cover
[C++](SKILL.md) and [C](../c/SKILL.md).

The [native GLM interface](../../smkov/glm/glm.h) fits structured designs on
the threaded CPU. The [OpenCL GLM runtime](../../smkov/glm/opencl.h)
adds device dispatch. The [Python quickstart](../python/README.md#from-data-to-a-projection)
and [R fit-to-projection guide](../r/vignettes/from-data.Rmd) show
how each frontend connects fitted rates to the solver.

## Interfaces

| Interface | Build requirements | Entry point |
|---|---|---|
| **C++17 CPU** | C++17 compiler | [`smkov/smkov.h`](../../smkov/smkov.h) · [`smkov/solve/solve.h`](../../smkov/solve/solve.h) · CMake target `smkov` |
| **C++17 OpenCL GPU** | C++17 compiler and an OpenCL FP64 runtime | [`smkov/solve/gpu.h`](../../smkov/solve/gpu.h) · [`smkov/gpu/gpu.h`](../../smkov/gpu/gpu.h) · CMake target `smkov` |
| **Versioned C ABI** | C++17 compiler for `smkov_c` shared library and C compiler for client | [`smkov/c_api.h`](../c/smkov/c_api.h) · CMake target `smkov_c` |

### Header layout (`smkov/`)

All C++ engine headers live directly under `smkov/<topic>/<file>.h` with the
repository root on the include path (`#include <smkov/smkov.h>` or
`#include <smkov/glm/glm.h>`). One CMake INTERFACE target, `smkov`, exposes the
entire header-only C++ API, and `tests/release/check-layers.R` enforces the
acyclic dependency order across topics.

## Planning and aggregation

The [portfolio planner](../../smkov/model/portfolio.h) classifies initial
states from borrowed mass columns and uses those groups to bucket individual
horizons before CPU or OpenCL execution. Each bucket keeps individuals in
ascending horizon order and preserves their input order at equal horizons.
Large groups with a narrow horizon range use stable counting sort. The
[portfolio planning test](../../tests/core/portfolio_plan.cpp) checks state
reachability, merged groups, and horizon partitions. The planner builds the
state graph once for all starting states. The [aggregation API](../../smkov/cpu/aggregate.h)
keeps opposite signed zeros distinct in floating-point group keys, since
model functions can distinguish them.
Portfolio probability assembly reserves the initial time row and caps the
recorded intervals to fit the remaining output extent.
Probability and cashflow assembly check the output size and bucket metadata
before writing. Each individual belongs to at most one contributing bucket.
Pass a buffer of the size returned by `portfolio::probability_assembly_size()`
or `portfolio::cashflow_assembly_size()`.

`plan::describe_grid()` validates the same inputs as `plan::make_grid()` and
returns the grid sizes and limits. Its point arrays are empty. Use it for
planning and use `make_grid()` before evaluating functions on grid points.
`plan::resolve_horizons()` requires at least one individual.

The fused CPU solver reuses one SIMD result within a group when its initial
masses, transition rates, payment inputs, event times, and output weights
are identical. The [fused groups test](../../tests/core/fused_groups.cpp)
checks exact agreement with ordinary SIMD execution.

## Optional OpenCL GPU execution

Add the repository root in CMake and link `smkov`. The GPU runner consumes the
same `ModelSpec`, loads the system OpenCL driver dynamically at run time (zero
build-time GPU SDK), verifies strict IEEE-754 float64 (`cl_khr_fp64`), adapts
CPU vs. GPU kernel layouts automatically, and falls back transparently to CPU
when no compatible device is available. With `DevicePreference::Gpu` and
`allow_cpu_fallback = false`, an unavailable or failed GPU raises `smkov::error`.
An explicit `device_index` must identify an OpenCL GPU.
Within a solve, the OpenCL planner and kernel generator share the table layout.
Repeated uses of a table share one packed offset and use the largest required extent.
The planner lowers each registered IR function once, and the kernel generator uses
the same source.
CPU and GPU use the same recording grid. A partial final interval flushes
streamed cashflows through the policy's final step.
Both cohort planners use the same downstream graph traversal to check for
cycles and identify absorbing states. The
[cohort topology test](../../tests/compiler/cohort_topology.cpp) checks both
planners without an OpenCL device.

The [GPU test](../../tests/runtime/gpu_solve.cpp) tests the device planner and,
when a float64 OpenCL GPU is present, checks elementwise CPU/GPU agreement
to `1e-12` and rejects non-finite results.

## Versioned C ABI

For fitted rate files produced in R or Python, C++ clients can call
`smkov::ir::decode_rate()` from `smkov/ir/rate_file.h`, then pass the returned
graph and output to `smkov::model::IrFunction`. C clients can call
`smkov_v1_ir_decode_rate()` and pass the returned handle and node ID to
`smkov_v1_bind_ir()` or `smkov_v1_ir_compile()`. Bind the file's numeric
covariates by name. The projection supplies `t` and `d` when used.
The compiler's `smkov::ir::encode_rate_network()` can also export a fitted
feed-forward network from C++ using named inputs and ordered connections.

For standard XGBoost JSON, use `smkov::xgboost::read_saved_json()` followed
by `build_forest()` and `smkov::model::bind_xgboost()` in C++. In C, open the JSON
bytes with `smkov_v1_xgboost_read()`, bind the ordered covariate columns with
`smkov_v1_bind_xgboost()`, and pass the result to `smkov_v1_bound_function()`.

[`frontends/c/smkov/c_api.h`](../c/smkov/c_api.h) defines the stable v1
pointer/count descriptors, status codes, cancellation hooks, and handle
lifetimes. Returned array pointers borrow storage from the result handle until
the result is freed. The v1 ABI also exposes language-agnostic IR v2 graph
construction (`smkov_v1_ir_*`), in-process JIT compilation
(`smkov_v1_ir_compile`), and zero-callback IR or native row-function bindings
(`smkov_v1_bind_ir`, `smkov_v1_bind_native`, `smkov_v1_bound_function`),
backed by built-in fused kernels inside `smkov_c`.

Enable `SMKOV_BUILD_C_API` to build `smkov_c`. See the
[C quickstart](examples/README.md#c-abi) for a complete client.

## Portability and build flags

- All public headers compile cleanly with `-std=c++17 -Wall -Wextra -pedantic`.
- `smkov` links OpenMP when available and propagates the platform's C++
  thread dependency otherwise. To exercise the fallback, configure CMake with
  `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON`.
- `smkov/jit/jit.h` compiles `smkov::ir::Graph` expressions in memory to
  `sm_row_fn` / `sm_points_fn` pointers (x86-64 AVX2+FMA with W^X RX pages and
  transparent fallback to a portable SIMD bytecode evaluator on ARM64,
  `-DSMKOV_NO_DISPATCH`, or restricted environments).
- The CPU JIT and OpenCL share IR optimizations that preserve arithmetic
  operand order and intermediate rounding. Write `expm1()` or `log1p()`
  explicitly when the corresponding small-argument formulas are intended.
- `smkov::table::IrTable` evaluates axis-table programs with up to 192
  instructions.
- Define `-DSMKOV_NO_DISPATCH` to build without x86-64 runtime ISA dispatch
  (portable scalar/auto-vectorized path).
- For a SIMD-only OpenMP build, define `SMKOV_OPENMP_SIMD` alongside the
  compiler's SIMD-only flag. Full OpenMP builds enable the directives
  through `_OPENMP`.
- Do not enable `-ffast-math`: the engine relies on strict IEEE-754 handling
  for `NaN`, `±Inf`, and `-0.0`.
- Workers capture an exception within their parallel region and rethrow it on
  the calling thread after the team finishes.
- GLM fitting can report accepted iteration numbers and deviances through
  `FitOptions::report_iteration` on the calling thread, on CPU and OpenCL.
  Both backends share row validation, row compression, and result assembly.
  Fit diagnostics use the original observations.
- CPU group calibration tries each candidate thread count twice and retains
  the count with the fastest observed solve. The calibration stores thread
  counts and elapsed times.
- Device calibration snapshots track new workload timings and changes to the
  preferred GPU layout, including when a full cache replaces an entry.
- The compiled-module cache tries the oldest artifacts first when it exceeds
  its byte limit and stops once it reaches three quarters of the limit.
  The in-memory module policy bounds the index by entry count and bytes.
- `smkov/module/module_artifacts.h` handles disk hits, stale failure markers and
  atomic publication of complete compiler artifacts; `smkov/module/module_runtime.h`
  orchestrates content-addressed module builds, LRU disk pruning,
  `SessionModuleCache`, and uniform `LoadedNativeFunction`/`LoadedFusedKernel`
  handles across language bindings.
- Portfolio planning accepts compact indices into the declared starting states.
  The planner validates strides for compact factors. `smkov/model/` defines
  cashflow codes, and `smkov/solve/` defines parameter-block layouts shared by
  the bindings.
- `smkov/glm/glm.h` uses the same knot and boundary setup to evaluate spline designs and produce
  polynomial pieces for traceable expressions.
- Runtime modules and optional OpenCL use the same platform loader. Binding
  handles retain a module while any resolved symbol is in use.
- Module fingerprints follow literal transitive includes of the installed
  headers and hash their original bytes in the order supplied by the binding.
  A quoted include can resolve beside its containing header.
