mixed_horizon_fixture <- function(duration_rows) {
  states <- c("active", "dead")
  transitions <- list(
    "active -> dead" = function(t, age) 0.01 + 0.002 * (age + t)
  )
  if (duration_rows) {
    states <- c("active", "ill", "dead")
    transitions[["active -> ill"]] <- function(t, age) 0.01 + 0.001 * (age + t)
    transitions[["ill -> dead"]] <- function(d) 0.04 + 0.03 * d
  }
  ss <- state_space(states, names(transitions))
  list(
    model = build_model(ss, transitions),
    cashflows = cashflows(
      ss,
      premium = cf_state_rate(active = function(amount) amount),
      bonus = cf_scheduled_event(when = 0.75, active = 9)
    ),
    data = data.frame(age = seq(30, 62, by = 2), amount = seq_len(17L)),
    horizons = ifelse(seq_len(17L) %in% seq(2L, 14L, by = 2L), 0.75, 1.25)
  )
}

run_mixed_horizons <- function(
  fixture,
  rows,
  record_interval,
  batch_size,
  threads,
  device,
  horizon = fixture$horizons[rows],
  steps_per_unit = 4L,
  probability = prob_state()
) {
  solve_model(
    fixture$model,
    "active",
    horizon,
    steps_per_unit = steps_per_unit,
    record_interval = record_interval,
    data = fixture$data[rows, , drop = FALSE],
    probability = probability,
    cashflows = fixture$cashflows,
    views = list(stream = view_total(), terminal = view_total(cumulate = TRUE)),
    batch_size = batch_size,
    threads = threads,
    device = device
  )
}

individual_horizon_results <- function(fixture, steps_per_unit = 4L, probability = prob_state()) {
  with_kernel(
    "generic",
    lapply(seq_along(fixture$horizons), function(row) {
      horizon <- fixture$horizons[row]
      result <- run_mixed_horizons(
        fixture,
        row,
        1 / steps_per_unit,
        1L,
        1L,
        "cpu",
        ceiling(horizon),
        steps_per_unit = steps_per_unit,
        probability = probability
      )
      list(result = result, horizon = horizon)
    })
  )
}

expect_individual_horizons <- function(
  result,
  reference,
  mixed = TRUE,
  steps_per_unit = 4L,
  expected_times = c(0, 1, 2)
) {
  if (mixed) {
    # A mixed bucket gives one kernel call distinct stopping steps.
    expect_true(any(!attr(result, "portfolio_plan")$uniform))
  }
  expect_identical(result$times, expected_times)
  n_rec <- length(expected_times) - 1L
  for (row in seq_along(reference)) {
    ref <- reference[[row]]$result
    horizon <- reference[[row]]$horizon
    if (!is.null(result$probability)) {
      active <- result$times <= horizon
      records <- match(result$times[active], ref$times)
      expect_equal(
        unname(result$probability[active, row, , drop = FALSE]),
        unname(ref$probability[records, , result$states, drop = FALSE]),
        tolerance = 1e-12,
        info = paste("policy", row)
      )
      after <- result$probability[!active, row, ]
      expect_true(all(is.na(after) & !is.nan(after)))
    }
    per_step <- ref$cashflows$stream[seq_len(as.integer(round(horizon * steps_per_unit))), 1L]
    streamed <- vapply(
      seq_len(n_rec),
      function(k) {
        idx <- seq.int((k - 1L) * steps_per_unit + 1L, k * steps_per_unit)
        idx <- idx[idx <= length(per_step)]
        sum(per_step[idx])
      },
      numeric(1)
    )
    expect_equal(
      unname(result$cashflows$stream[, row]),
      streamed,
      tolerance = 1e-12,
      info = paste("streamed payments for policy", row)
    )
    expect_equal(
      unname(result$cashflows$terminal[row]),
      sum(per_step),
      tolerance = 1e-12,
      info = paste("terminal payments for policy", row)
    )
  }
}

test_that("generic portfolios preserve individual horizons across batches and threads", {
  withr::local_options(smkov.kernel = "generic")
  fixture <- mixed_horizon_fixture(TRUE)
  rows <- seq_along(fixture$horizons)
  reference <- individual_horizon_results(fixture)
  for (threads in 1:2) {
    for (batch_size in c(9L, length(rows))) {
      result <- run_mixed_horizons(fixture, rows, 1, batch_size, threads, "cpu")
      expect_identical(attr(result, "kernel"), "generic")
      expect_individual_horizons(result, reference)
    }
  }
  # A 64-step scalar horizon routes an odd batch through cohort_cpu static thread partitioning.
  fixture$horizons[] <- 4
  result <- run_mixed_horizons(
    fixture,
    rows,
    1,
    9L,
    2L,
    "cpu",
    horizon = 4L,
    steps_per_unit = 16L
  )
  expect_individual_horizons(
    result,
    individual_horizon_results(fixture, steps_per_unit = 16L),
    mixed = FALSE,
    steps_per_unit = 16L,
    expected_times = c(0, 1, 2, 3, 4)
  )
})

test_that("fused point, row and scalar paths preserve individual horizons", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.builtin_kernels = FALSE)
  for (path in c("point", "row", "scalar")) {
    # Cashflow-only survival keeps only the initial point state live (kPointOnly).
    prob <- if (path == "point") NULL else prob_state()
    fixture <- mixed_horizon_fixture(path != "point")
    rows <- seq_along(fixture$horizons)
    reference <- individual_horizon_results(fixture, probability = prob)
    before <- n_fused()
    result <- withr::with_options(
      list(smkov.fused_outline = path == "scalar"),
      run_mixed_horizons(fixture, rows, 1, 9L, 2L, "cpu", probability = prob)
    )
    expect_identical(attr(result, "kernel"), "compiled", info = path)
    expect_true(n_fused() > before, info = path)
    if (smkov:::.sm_simd_available()) {
      modules <- sm_env()$fused$values
      lanes <- smkov:::.sm_kernel_lanes(modules[[length(modules)]])
      expect_identical(lanes > 1L, path != "scalar", info = path)
    }
    expect_individual_horizons(result, reference)
  }
})

test_that("OpenCL layouts preserve individual horizons through an uneven final chunk", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(
    smkov.kernel = "generic",
    smkov.gpu_fallback = FALSE,
    smkov.gpu_max_chunk = 6L
  )
  fixture <- mixed_horizon_fixture(TRUE)
  rows <- seq_along(fixture$horizons)
  reference <- individual_horizon_results(fixture)
  devices <- c("gpu:1d" = "gpu-1d", "gpu:2d" = "gpu-2d-coop", "gpu:cohort" = "gpu-cohort")
  for (device in names(devices)) {
    result <- run_mixed_horizons(fixture, rows, 1, length(rows), 1L, device)
    expect_identical(attr(result, "device"), devices[[device]])
    expect_identical(smkov:::.sm_gpu_last_report()$chunks, 3L)
    expect_individual_horizons(result, reference)
  }
})
