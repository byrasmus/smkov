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
- Enable the optional OpenCL verification program to compare GPU outputs
  element by element with CPU outputs. A CPU check should also pass without
  an OpenCL driver. The existing portfolio is the smallest full workflow
  covering state probabilities, cashflows, and present values.

Build `smkov_portfolio` and run the `portfolio` CTest. See the
[native quickstart](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md)
and [public headers](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/README.md).
Run the [fitted rate example](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
with `smkov_project_rate` to verify a fit produced in Python or R.
See the [verification matrix](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#routine-changes)
for portable compiler and sanitizer checks.
