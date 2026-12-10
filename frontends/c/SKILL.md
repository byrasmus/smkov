---
name: smkov-c
description: Use the versioned smkov C ABI for semi-Markov projections from C or FFI, including model and result lifetimes, portable rates, and XGBoost import.
---

# smkov C ABI

- Enable `SMKOV_BUILD_C_API`, link `smkov_c`, and include `<smkov/c_api.h>`.
  Check every returned status and show the supplied error message on failure.
  Release owning handles with their matching `smkov_v1_*_free()` functions.
- Use `smkov_v1_prepare()` and `smkov_v1_solve()`. Read the layout from the
  result accessors. `frontends/c/examples/portfolio.c` projects the same scenario and
  outputs as the C++, R, and Python examples.
- To avoid per-cell FFI callbacks, decode a fitted scalar IR rate with
  `smkov_v1_ir_decode_rate()` and bind it with `smkov_v1_bind_ir()`. For a
  saved forest, use `smkov_v1_xgboost_read()` and `smkov_v1_bind_xgboost()`.
  Keep `(profile, time, duration)` dependencies minimal so the engine tabulates
  factors on the smallest grids. Verify prepared-handle reuse with `A -> B -> A`
  inputs against fresh handles, checking element-wise max deviation per stream
  and profile, and separate preparation from warm interleaved A/B timings.
  Check covariate names and their fitted time units before binding. The C ABI
  currently runs on CPU.

Build `smkov_portfolio_c` and run the `portfolio_c` CTest. See the
[C quickstart](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md#c-abi)
and [versioned header](https://github.com/byrasmus/smkov/blob/main/frontends/c/smkov/c_api.h).
Run the [fitted rate example](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
with `smkov_project_rate_c` to verify a fit produced in Python or R.
See the [verification matrix](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#routine-changes)
for portable C ABI and sanitizer checks.
