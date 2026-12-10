---
name: smkov-cpp
description: Use the native smkov C++17 API to fit transition rates, prepare and solve a model, import fitted rates, or verify CPU and OpenCL execution.
---

# smkov in C++

- Link `smkov` and include `<smkov/smkov.h>` (or `<smkov/solve/solve.h>`). Start with
  `smkov::model::Model` and `SolveRequest`. Name states, transitions, and
  outputs as in `frontends/cpp/examples/portfolio.cpp`. Keep model inputs alive for
  borrowed views and use the result's dimension metadata when reading buffers.
- Use `smkov/glm/glm.h` for native fitting, `smkov/ir/rate_file.h` for scalar fitted
  rates, and `smkov/xgboost/json.h` with `smkov/solve/xgboost.h` for
  saved trees. Match predictors by fitted names and match time units.
- Build rates and payments as `smkov::ir::Graph` expressions when possible so
  axis splitting, `(profile, duration)` staging, O(1) runtime `"table"` lookups,
  and native O(log M) `sm_find_interval` run identically on CPU SIMD/JIT and
  OpenCL GPU. Map `(profile, time, duration)` dependencies before writing a
  function so time-independent terms stay on smaller grids or in runtime tables.
- Verify numerical correctness element by element per stream and profile
  (including `A -> B -> A` reuse with changed inputs and boundary indices) and
  enable the optional OpenCL verification program to compare GPU outputs against
  CPU. When benchmarking formulations, run interleaved A/B pairs on identical
  inputs and report input preparation, plan/compile time, first solve, and warm
  median and spread separately. A CPU check should also pass without an OpenCL
  driver. The existing portfolio is the smallest full workflow covering state
  probabilities, cashflows, and present values.

Build `smkov_portfolio` and run the `portfolio` CTest. See the
[native quickstart](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md)
and [public headers](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/README.md).
Run the [fitted rate example](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
with `smkov_project_rate` to verify a fit produced in Python or R.
See the [verification matrix](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#routine-changes)
for portable compiler and sanitizer checks.
