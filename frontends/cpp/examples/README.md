# smkov in C and C++

The examples use the [shared native engine](../README.md). Build them
from the repository root with CMake 3.20+ and a C++17 compiler.

The portfolio examples use supplied rates. The fitted-rate examples train and
export a Poisson GLM, then project its rates. [Fitted model exchange guide](../../../docs/fitted-models.md)

## C++ quickstart

The [C++ portfolio example](portfolio.cpp) uses the same three people,
transition rates, and cashflows as the [R example](../../r/inst/examples/portfolio.R)
and the [Python example](../../python/examples/portfolio.py).
It projects healthy, disabled, and dead states over 30 years with monthly
steps and annual recordings. It requests occupancy, yearly cashflows, and
present values at a 2% annual discount rate.

The example builds a `smkov::model::Model`, sets the grid and outputs in a
`SolveRequest`, and calls `smkov::model::solve()`. The program prints each
person's final state probabilities, final-year cashflow, and present value.

```sh
cmake -S . -B build-cpp
cmake --build build-cpp --target smkov_portfolio
ctest --test-dir build-cpp -R "^portfolio$" --verbose
```

With single-config generators (Makefiles, Ninja), configuring from the
repository root defaults to `Release`; pass `-DCMAKE_BUILD_TYPE=Debug` for
unoptimized debug builds. With Visual Studio or Xcode, pass `--config Release`
to `cmake --build` and `-C Release` to `ctest`.

Pass `--aggregate` to the C++ or C portfolio executable for weighted totals
using profile counts 2, 1, and 3. Run `python -m smkov.examples.portfolio --aggregate`
for the same projection in Python or `Rscript frontends/r/inst/examples/portfolio.R --aggregate`
in R. The total occupancy at the final year sums to 6.

## C ABI

The [C portfolio example](../../c/examples/portfolio.c) uses the same scenario and
outputs with the versioned C ABI. It passes arrays and callbacks to
`smkov_v1_prepare()` and `smkov_v1_solve()`, reads the outputs, and frees
the model and result handles. For zero-callback native speed from C or foreign
languages, the [C ABI test](../../../tests/abi/c_api.c) also exercises the v1
IR builder (`smkov_v1_ir_*`), in-process JIT (`smkov_v1_bind_ir`), and native
row-function bindings (`smkov_v1_bind_native`) backed by built-in fused
kernels.

Run `smkov_portfolio_c --prepared` to build a routing plan with
`smkov_v1_prepare_projection()`. The example passes it to `smkov_v1_solve_prepared()`
and checks `smkov_v1_used_projection_plan()`. The output is the same portfolio table.
Free the plan with `smkov_v1_free_projection_plan()` after the last solve.

On Unix, the example and the ABI test link the math library because they
call `exp()` directly.

For individual horizons, pass the time lengths as `smkov_v1_values` to
`smkov_v1_solve_portfolio()`. In C++, set `SolveRequest::horizons` to those lengths.
Both use the same grid and accept lengths spanning whole steps. The C ABI test
projects three people to 2.5, 1, and 0.25 time units and checks missing probabilities
and each person's cashflow total against a closed form.

For weighted totals, call `smkov_v1_solve_aggregate()` with one weight per
person, or use `SolveRequest::aggregation` in C++. The result keeps a singleton
individual axis. The C accessor `smkov_v1_aggregation()` reports the original
count, the group count, and the weight sum.

Use `smkov_v1_list_devices()` to inspect the CPU and OpenCL GPUs. Read each
row with `smkov_v1_get_device()` and use its strings before freeing the
snapshot with `smkov_v1_free_device_list()`. In C++, use
`smkov::gpu::available_devices()` for the OpenCL list and
`smkov::gpu::probe_host()` for CPU capabilities.

For OpenCL, pass a zero-initialized `smkov_v1_execution_options` to
`smkov_v1_solve_with_options()`. Set `device = "gpu"` and `require_device = 1`
to require GPU execution. Read each solved batch's device, precision, chunks
and fallback reason with `smkov_v1_get_execution()`. The `device` string also
accepts `"gpu:1d"`, `"gpu:2d"` and `"gpu:cohort"`. In C++, use
`smkov::gpu::use_device()` with `SolveOptions` and a `SolveReport`.

```sh
cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON
cmake --build build-cpp --target smkov_portfolio_c
ctest --test-dir build-cpp -R "^portfolio_c$" --verbose
```

## Fit a rate

Build `smkov_fit_rate` for C++ or `smkov_fit_rate_c` for C. Each executable
takes the observations CSV, the output `.smrate` path and the output reference
CSV path. Add `--gpu` to require an OpenCL fit. Their predictions are compared
against the held-out mortality counts and used in the fitted-rate projections.
[Training fixture](fitted-rate/mortality.csv)

In C++, use `glm::dense_design()` for borrowed numeric columns and
`gpu::fit_glm_device()` for the CPU or GPU fit. `glm::predict_glm()` returns
the linear predictor or response, with optional standard errors.
`glm::encode_linear_rate()` writes the fitted numeric predictor as portable IR.

In C, pass the row count, pointer/count pairs for numeric design columns, and
intercept flag to `smkov_v1_fit_glm()`. A fit owns its coefficients and diagnostics.
Use `smkov_v1_get_glm_info()` to read them, `smkov_v1_predict_glm()` to write predictions
into caller-owned arrays and `smkov_v1_export_glm_rate()` to serialize the rate by
predictor name. Free the fit with `smkov_v1_free_glm()`.
[C training example](../../c/examples/fitted-rate/fit.c)

Use `smkov_v1_fit_glm_with_control()` to set initial coefficients, predictors or
means, rank tolerance and compression. Set `keep_fitted` in the control and read
the fit's original-order working arrays with `smkov_v1_get_glm_diagnostics()`.
The equivalent C++ controls are fields of `glm::FitOptions`.

## Add smkov to a CMake project

```cmake
add_subdirectory(path/to/smkov smkov)
target_link_libraries(my_app PRIVATE smkov)
```

Include [`smkov/smkov.h`](../../../smkov/smkov.h) (or
[`smkov/solve/solve.h`](../../../smkov/solve/solve.h)) for the named model
API. C clients enable `SMKOV_BUILD_C_API`, link `smkov_c`, and include
[`smkov/c_api.h`](../../c/smkov/c_api.h).

## OpenCL and verification

The [OpenCL verification program](../../../tests/runtime/gpu_solve.cpp) checks the
planner, CPU fallback, and agreement with a compatible float64 GPU. OpenCL
loads at runtime. Enable the program when configuring from the repository root.

```sh
cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON -DSMKOV_BUILD_GPU_EXAMPLES=ON
cmake --build build-cpp --parallel
ctest --test-dir build-cpp --output-on-failure
```

The [native tests](../../../tests/) cover planning, IR, named model outputs,
tables, GLMs and the C ABI. CTest also runs the examples when enabled.

The agent skills cover [C++](../SKILL.md) and
[C](../../c/SKILL.md) separately.

## Project a fitted model from R or Python

The [fitted mortality example](../../../docs/fitted-models.md#project-one-fit-in-every-frontend)
includes [C++](fitted-rate/project.cpp) and [C](../../c/examples/fitted-rate/project.c) consumers.
Run `smkov_project_rate` or `smkov_project_rate_c` with the exported scalar
rate file and the matching `reference.csv` from the creator. Both bind the
rate to native execution and check the same quarterly survival probabilities.
