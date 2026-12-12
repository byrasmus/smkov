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
- For repeated projections, call `smkov_v1_prepare_projection()` with an existing model
  and a representative request. Call `smkov_v1_solve_prepared()` with fresh request values
  and inspect `smkov_v1_used_projection_plan()`. Release the reusable routing with
  `smkov_v1_free_projection_plan()`.
- Pass an `smkov_v1_values` array to `smkov_v1_solve_portfolio()` to set one horizon
  per person. Use time units that span whole grid steps. Probabilities after each
  horizon are `NaN`, and cashflow totals stop at the person's horizon.
- Use `smkov_v1_solve_aggregate()` for portfolio totals with optional person weights.
  The result has one individual column. `smkov_v1_aggregation()` reports the original
  individual count, the number of groups projected, and the total weight.
- Enumerate the CPU and detected OpenCL GPUs with `smkov_v1_list_devices()`.
  Check precision support and reason strings on each `smkov_v1_device` row.
  Free the snapshot with `smkov_v1_free_device_list()`.
  `smkov_v1_available_threads()` gives the CPU thread limit used with `request.threads = 0`.
- Check a table against a fitted model on the same points with
  `smkov_v1_compare_table(actual, reference, tolerance, &comparison, message, sizeof(message))`.
  It reports absolute and relative errors, RMSE, the worst row and the number of rows
  exceeding tolerance in both measures. Pass `INFINITY` to collect statistics without a cutoff.
- Use `smkov_v1_solve_with_options()` for automatic, CPU or OpenCL projections.
  Bind functions through IR or XGBoost for GPU evaluation. Set `require_device = 1`
  when testing a GPU request and check each batch with `smkov_v1_get_execution()`.
- Fit a GLM with `smkov_v1_fit_glm()` on numeric design columns. Supply one offset
  and prior weight per observation when used. Read the coefficients and actual
  device with `smkov_v1_get_glm_info()`. Use `smkov_v1_predict_glm()` for prediction
  and `smkov_v1_export_glm_rate()` for fitted-rate files. Release the fit with
  `smkov_v1_free_glm()`. Build `smkov_fit_rate_c` for the mortality example.
- Pass `smkov_v1_glm_control` to `smkov_v1_fit_glm_with_control()` for starts,
  compression and retention of working arrays. Get their borrowed views with
  `smkov_v1_get_glm_diagnostics()`.
- To avoid per-cell FFI callbacks, decode a fitted scalar IR rate with
  `smkov_v1_ir_decode_rate()` and bind it with `smkov_v1_bind_ir()`. For a
  saved forest, use `smkov_v1_xgboost_read()` and `smkov_v1_bind_xgboost()`.
  Keep `(profile, time, duration)` dependencies minimal so the engine tabulates
  factors on the smallest grids. Verify prepared-handle reuse with `A -> B -> A`
  inputs against fresh handles, checking element-wise max deviation per stream
  and profile, and separate preparation from warm interleaved A/B timings.
  Check covariate names and their fitted time units before binding.

Build `smkov_portfolio_c` and run the `portfolio_c` CTest. See the
[C quickstart](https://github.com/byrasmus/smkov/blob/main/frontends/cpp/examples/README.md#c-abi)
and [versioned header](https://github.com/byrasmus/smkov/blob/main/frontends/c/smkov/c_api.h).
Run the [fitted rate example](https://github.com/byrasmus/smkov/blob/main/docs/fitted-models.md#project-one-fit-in-every-frontend)
with `smkov_project_rate_c` to verify a fit produced in Python or R.
See the [verification matrix](https://github.com/byrasmus/smkov/blob/main/docs/releasing.md#routine-changes)
for portable C ABI and sanitizer checks.
