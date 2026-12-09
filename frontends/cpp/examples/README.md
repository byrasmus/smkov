# smkov in C and C++

The examples use the [shared native engine](../README.md). Build them
from the repository root with CMake 3.20+ and a C++17 compiler.

These projection examples use supplied rates. To fit or import rates, see the
[native GLM interface](../../../smkov/glm/glm.h) and
[fitted model exchange guide](../../../docs/fitted-models.md).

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

## C ABI

The [C portfolio example](../../c/examples/portfolio.c) uses the same scenario and
outputs with the versioned C ABI. It passes arrays and callbacks to
`smkov_v1_prepare()` and `smkov_v1_solve()`, reads the outputs, and frees
the model and result handles. For zero-callback native speed from C or foreign
languages, the [C ABI test](../../../tests/abi/c_api.c) also exercises the v1
IR builder (`smkov_v1_ir_*`), in-process JIT (`smkov_v1_bind_ir`), and native
row-function bindings (`smkov_v1_bind_native`) backed by built-in fused
kernels.

On Unix, the example and the ABI test link the math library because they
call `exp()` directly.

```sh
cmake -S . -B build-cpp -DSMKOV_BUILD_C_API=ON
cmake --build build-cpp --target smkov_portfolio_c
ctest --test-dir build-cpp -R "^portfolio_c$" --verbose
```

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
