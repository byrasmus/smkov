# Heterogeneous portfolios: per-individual horizons, mixed initial states,
# partial final recording intervals, DP batching planner, CPU/GPU parity,
# aggregation, and downstream helpers.

test_that("vector horizons match per-policy solves through their partial final intervals", {
  withr::local_options(smkov.hints = FALSE)
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "disabled -> dead", "healthy -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age) 0.015 * exp(0.03 * (age + t - 40)),
      "disabled -> healthy" = function(d) 0.35 * exp(-0.6 * d) + 0.04,
      "disabled -> dead" = function(t, d, age) {
        0.02 * exp(0.04 * (age + t - 40)) * (1 + 0.4 * exp(-d))
      },
      "healthy -> dead" = function(t, age) 0.004 * exp(0.07 * (age + t - 40))
    )
  )
  cf <- cashflows(
    ss,
    prem = cf_state_rate(healthy = function(salary) -0.05 * salary),
    ben = cf_state_rate(disabled = function(d, salary) ifelse(d >= 0.25, 0.7 * salary, 0)),
    death = cf_transition_lump("healthy -> dead" = 500, "disabled -> dead" = 500),
    bonus = cf_scheduled_event(when = 1.25, healthy = 200)
  )
  views <- list(
    yearly = view_raw(),
    pv = view_pv(0.03),
    tot_undisc = view_total(cumulate = TRUE)
  )
  df <- data.frame(
    age = c(32, 48, 55, 61, 40, 52),
    salary = c(400, 550, 620, 480, 510, 600)
  )
  # Mix integer and fractional horizons (all whole multiples of 1/12) + mixed starting states
  horizons <- c(1, 2.5, 3, 1.25, 2, 3.5)
  init_st <- c("healthy", "disabled", "healthy", "disabled", "healthy", "healthy")
  init_dur <- c(0, 0.5, 0, 1.25, 0, 0)
  ids <- paste0("P", seq_len(nrow(df)))

  res_gen <- withr::with_options(
    list(smkov.kernel = "generic"),
    solve_model(
      m,
      initial = init_st,
      initial_duration = init_dur,
      horizon = horizons,
      steps_per_unit = 12,
      record_interval = 1,
      data = df,
      cashflows = cf,
      views = views,
      id = ids,
      threads = 2,
      device = "cpu"
    )
  )
  res_fus <- with_compiled(
    solve_model(
      m,
      initial = init_st,
      initial_duration = init_dur,
      horizon = horizons,
      steps_per_unit = 12,
      record_interval = 1,
      data = df,
      cashflows = cf,
      views = views,
      id = ids,
      threads = 2,
      device = "cpu"
    )
  )

  # Exact parity between generic and fused kernels
  expect_identical(attr(res_fus, "kernel"), "compiled")
  expect_identical(attr(res_gen, "kernel"), "generic")
  expect_equal(res_fus$probability, res_gen$probability, tolerance = 1e-12)
  expect_equal(res_fus$cashflows, res_gen$cashflows, tolerance = 1e-12)
  expect_identical(res_gen$times, c(0, 1, 2, 3, 4))
  expect_equal(res_gen$horizons, horizons)
  expect_true(is.data.frame(attr(res_gen, "portfolio_plan")))

  # Verify each individual against an independent 1-policy exact solve (record every step)
  for (i in seq_len(nrow(df))) {
    n_i <- as.integer(round(horizons[i] * 12))
    h_ceil <- ceiling(horizons[i])
    ref_full <- withr::with_options(
      list(smkov.kernel = "generic"),
      solve_model(
        m,
        initial = init_st[i],
        initial_duration = init_dur[i],
        horizon = h_ceil,
        steps_per_unit = 12,
        record_interval = 1 / 12,
        data = df[i, , drop = FALSE],
        cashflows = cf,
        views = list(step = view_raw(), step_pv = view_total(weight = sm_discount(0.03))),
        threads = 1,
        device = "cpu"
      )
    )
    expect_stored(ref_full, "portfolio", paste0("policy_", i))
    # Probabilities match through the horizon. Later entries are NA_real_.
    r_full <- n_i %/% 12L
    for (r in 0:4) {
      got_p <- res_gen$probability[r + 1L, i, ]
      if (r <= r_full) {
        expect_false(anyNA(got_p))
        ref_p <- ref_full$probability[r * 12L + 1L, 1L, res_gen$states]
        expect_equal(unname(got_p), unname(ref_p), tolerance = 1e-12)
      } else {
        expect_true(all(is.na(got_p) & !is.nan(got_p)))
      }
    }
    # Terminal PV matches exact sum of discounted per-step cashflows over 1..n_i
    ref_pv <- sum(ref_full$cashflows$step_pv[seq_len(n_i), 1L])
    expect_equal(unname(res_gen$cashflows$pv[i]), ref_pv, tolerance = 1e-12)
    # Streamed flows include any partial final interval and are zero after it.
    for (comp in names(res_gen$cashflows$yearly)) {
      got_s <- unname(res_gen$cashflows$yearly[[comp]][, i])
      step_s <- ref_full$cashflows$step[[comp]][seq_len(n_i), 1L]
      expect_s <- numeric(4L)
      for (iv in 1:4) {
        s_lo <- (iv - 1L) * 12L + 1L
        s_hi <- min(n_i, iv * 12L)
        if (s_lo <= s_hi) {
          expect_s[iv] <- sum(step_s[s_lo:s_hi])
        }
      }
      expect_equal(got_s, expect_s, tolerance = 1e-12)
    }
    # Undiscounted total equals sum of streamed raw cashflows across all components
    stream_tot <- sum(vapply(res_gen$cashflows$yearly, function(mat) sum(mat[, i]), 0))
    expect_equal(unname(res_gen$cashflows$tot_undisc[i]), stream_tot, tolerance = 1e-12)
  }

  # Downstream helpers: summary(), as.data.frame(), print(), plot() handle post-horizon NA cleanly
  expect_output(print(res_gen), "portfolio:")
  s <- summary(res_gen, weights = c(2, 1, 3, 1, 2, 1))
  expect_true(all(is.finite(s$occupancy)))
  expect_true(all(is.finite(s$cashflows$total)))
  # At t = 4 (> max horizon 3.5), active occupancy across expired policies is 0
  expect_equal(unname(rowSums(s$occupancy)[5L]), 0)
  # At t = 0, total occupancy equals sum of weights = 10
  expect_equal(unname(rowSums(s$occupancy)[1L]), 10, tolerance = 1e-12)
  df_port <- as.data.frame(res_gen, what = "probability", portfolio = TRUE)
  expect_true(all(is.finite(df_port$expected)))
  df_cf <- as.data.frame(res_gen, what = "cashflows", view = "yearly", portfolio = TRUE)
  expect_true(all(is.finite(df_cf$value)))
  tf <- tempfile(fileext = ".pdf")
  on.exit(unlink(tf), add = TRUE)
  grDevices::pdf(tf)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_silent(plot(res_gen))
  expect_silent(plot(res_gen, what = "cashflows", view = "yearly"))
})

test_that("heterogeneous initial states prune states and preserve each probability output", {
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  # Acyclic illness-death: disabled cannot reach healthy (reachability pruning triggers!)
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> dead", "healthy -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.04,
      "disabled -> dead" = function(d) 0.1 + 0.05 * exp(-d),
      "healthy -> dead" = 0.01
    )
  )
  cf <- cashflows(
    ss,
    prem = cf_state_rate(healthy = -100),
    ben = cf_state_rate(disabled = 400)
  )
  df <- data.frame(age = c(40, 50, 45, 55))
  init_st <- c("healthy", "disabled", "healthy", "disabled")
  init_dur <- c(0, 0.5, 0, 1.0)
  horizons <- c(2, 3, 2.5, 1.5)

  for (pr in list(
    prob_state(),
    prob_density_marginal(),
    prob_point_mass(),
    prob_components(),
    prob_density(),
    prob_tail(),
    prob_full()
  )) {
    lim <- if (pr$type %in% c("tail", "full")) duration_limits(probability = 1) else NULL
    res <- solve_model(
      m,
      initial = init_st,
      initial_duration = init_dur,
      horizon = horizons,
      steps_per_unit = 4,
      record_interval = 1,
      data = df,
      probability = pr,
      cashflows = cf,
      views = list(by_state = view_by_state(), pv = view_pv(0.02)),
      duration_limits = lim,
      threads = 1,
      device = "cpu"
    )
    # Disabled policies have 0 probability in unreachable 'healthy' while active, NA after horizon
    if (pr$type == "state") {
      expect_equal(unname(res$probability[1:4, 2, "healthy"]), c(0, 0, 0, 0))
      expect_equal(unname(res$probability[1:2, 4, "healthy"]), c(0, 0))
      expect_true(all(is.na(res$probability[3:4, 4, "healthy"])))
      expect_equal(unname(rowSums(res$probability[1:4, 2, ])), c(1, 1, 1, 1), tolerance = 1e-12)
    }
    expect_equal(length(res$cashflows$pv), 4L)
    expect_true(all(is.finite(res$cashflows$pv)))
  }
})

test_that("solve and preflight normalize portfolio inputs once", {
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  ss <- state_space(c("healthy", "dead"), "healthy -> dead")
  model <- build_model(ss, transitions = list("healthy -> dead" = 0.1))
  normalize <- smkov:::portfolio_normalize_inputs
  calls <- 0L
  local_mocked_bindings(
    portfolio_normalize_inputs = function(...) {
      calls <<- calls + 1L
      normalize(...)
    },
    .package = "smkov"
  )

  for (run in list(solve_model, sm_check)) {
    calls <- 0L
    run(model, "healthy", 2, 4, threads = 1, device = "cpu")
    expect_identical(calls, 0L)

    run(model, "healthy", c(1, 2), 4, threads = 1, device = "cpu")
    expect_identical(calls, 1L)

    run(model, c("healthy", "dead"), 2, 4, threads = 1, device = "cpu")
    expect_identical(calls, 2L)
  }
})

test_that("horizon buckets retain aggregation, preflight and OpenCL parity", {
  withr::local_options(smkov.hints = FALSE)
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> dead", "healthy -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age) 0.02 * exp(0.02 * (age + t - 40)),
      "disabled -> dead" = function(d) 0.08 + 0.04 * exp(-0.5 * d),
      "healthy -> dead" = 0.005
    )
  )
  cf <- cashflows(ss, ben = cf_state_rate(disabled = 1000))
  # 40 individuals with 20 distinct horizons and an unused ID column
  df <- data.frame(age = rep(c(35, 50), 20), unused_id = seq_len(40))
  horizons <- rep(seq(1, 5.75, by = 0.25), each = 2)
  init_st <- rep(c("healthy", "disabled"), 20)
  w <- rep(c(3, 5), 20)

  chk <- sm_check(
    m,
    initial = init_st,
    horizon = horizons,
    steps_per_unit = 4,
    record_interval = 1,
    data = df,
    cashflows = cf,
    views = list(yearly = view_raw(), pv = view_pv(0.03))
  )
  expect_s3_class(chk, "sm_check")
  expect_true(is.data.frame(chk$portfolio_plan))
  expect_lt(nrow(chk$portfolio_plan), 20L)

  res_cpu <- solve_model(
    m,
    initial = init_st,
    horizon = horizons,
    steps_per_unit = 4,
    record_interval = 1,
    data = df,
    cashflows = cf,
    views = list(yearly = view_raw(), pv = view_pv(0.03)),
    threads = 2,
    device = "cpu"
  )
  # Multi-bucket template reuse (batch_size = 10 forces multiple buckets per initial_group)
  res_sliced <- solve_model(
    m,
    initial = init_st,
    horizon = horizons,
    steps_per_unit = 4,
    record_interval = 1,
    data = df,
    cashflows = cf,
    views = list(yearly = view_raw(), pv = view_pv(0.03)),
    batch_size = 10,
    threads = 2,
    device = "cpu"
  )
  expect_equal(res_sliced$probability, res_cpu$probability, tolerance = 1e-12)
  expect_equal(res_sliced$cashflows, res_cpu$cashflows, tolerance = 1e-12)

  # aggregate = TRUE ignores unused columns and matches weighted portfolio totals exactly
  res_agg <- solve_model(
    m,
    initial = init_st,
    horizon = horizons,
    steps_per_unit = 4,
    record_interval = 1,
    data = df,
    cashflows = cf,
    views = list(yearly = view_raw(), pv = view_pv(0.03)),
    aggregate = TRUE,
    weights = w,
    threads = 2,
    device = "cpu"
  )
  expect_equal(attr(res_agg, "aggregated")$groups, 40L)
  # Duplicate rows with distinct unused_id must collapse when aggregate = TRUE
  df_dup <- rbind(df, transform(df, unused_id = unused_id + 100L))
  res_agg_dup <- solve_model(
    m,
    initial = rep(init_st, 2L),
    horizon = rep(horizons, 2L),
    steps_per_unit = 4,
    record_interval = 1,
    data = df_dup,
    cashflows = cf,
    views = list(yearly = view_raw(), pv = view_pv(0.03)),
    aggregate = TRUE,
    weights = rep(w, 2L),
    threads = 2,
    device = "cpu"
  )
  expect_equal(attr(res_agg_dup, "aggregated")$groups, 40L)
  expect_equal(
    unname(res_agg_dup$cashflows$pv[1L]),
    2 * sum(res_cpu$cashflows$pv * w),
    tolerance = 1e-12
  )
  expect_equal(
    unname(res_agg$cashflows$pv[1L]),
    sum(res_cpu$cashflows$pv * w),
    tolerance = 1e-12
  )
  expect_equal(
    unname(res_agg$cashflows$yearly$ben[, 1L]),
    as.vector(res_cpu$cashflows$yearly$ben %*% w),
    tolerance = 1e-12
  )
  expect_equal(
    unname(res_agg$probability[, 1L, ]),
    unname(summary(res_cpu, weights = w)$occupancy),
    tolerance = 1e-12
  )

  # Long-horizon acyclic parity (N >= 64 with mixed fractional horizons, generic vs fused)
  res_coh_gen <- withr::with_options(
    list(smkov.kernel = "generic"),
    solve_model(
      m,
      initial = "healthy",
      horizon = c(1.5, 4, 5.25, 6),
      steps_per_unit = 12,
      record_interval = 1,
      data = data.frame(age = c(35, 45, 50, 55)),
      cashflows = cf,
      views = list(yearly = view_raw(), pv = view_pv(0.03)),
      threads = 2,
      device = "cpu"
    )
  )
  res_coh_fus <- with_compiled(
    solve_model(
      m,
      initial = "healthy",
      horizon = c(1.5, 4, 5.25, 6),
      steps_per_unit = 12,
      record_interval = 1,
      data = data.frame(age = c(35, 45, 50, 55)),
      cashflows = cf,
      views = list(yearly = view_raw(), pv = view_pv(0.03)),
      threads = 2,
      device = "cpu"
    )
  )
  expect_equal(res_coh_gen$probability, res_coh_fus$probability, tolerance = 1e-12)
  expect_equal(res_coh_gen$cashflows, res_coh_fus$cashflows, tolerance = 1e-12)

  # OpenCL GPU 1D, 2D & cohort parity on heterogeneous vector horizons (including partial intervals)
  devs <- smkov:::.sm_gpu_devices()
  if (nrow(devs) > 0L && any(devs$fp64_ok)) {
    for (dev_mode in c("gpu:1d", "gpu:2d", "gpu:cohort")) {
      res_gpu <- withr::with_options(
        list(smkov.gpu_fallback = FALSE),
        solve_model(
          m,
          initial = init_st,
          horizon = horizons,
          steps_per_unit = 4,
          record_interval = 1,
          data = df,
          cashflows = cf,
          views = list(yearly = view_raw(), pv = view_pv(0.03)),
          threads = 1,
          device = dev_mode
        )
      )
      expect_equal(res_gpu$probability, res_cpu$probability, tolerance = 1e-12)
      expect_equal(res_gpu$cashflows, res_cpu$cashflows, tolerance = 1e-12)
    }
  }
})

test_that("vector horizons require one positive whole-step value per individual", {
  ss <- state_space(c("a", "b"), "a -> b")
  m <- build_model(ss, list("a -> b" = 0.05))
  df <- data.frame(age = c(30, 40, 50))
  expect_error(solve_model(m, "a", c(1, 2), 4, data = df), "different numbers of individuals")
  expect_error(solve_model(m, "a", c(1, 0, 2), 4, data = df), "strictly positive")
  expect_error(solve_model(m, "a", c(1, NA, 2), 4, data = df), "without NA")
  expect_error(solve_model(m, "a", c(1, 1.3, 2), 4, data = df), "whole positive number of steps")
})

test_that("solve settings reject unindexable steps before converting to integers", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = 0.05))
  int_max <- as.double(.Machine$integer.max)
  run <- function(horizon, steps_per_unit, record_interval = NULL) {
    solve_model(
      model,
      "a",
      horizon,
      steps_per_unit,
      record_interval = record_interval,
      device = "cpu"
    )
  }

  expect_no_warning({
    expect_error(run(Inf, 1), "`horizon` must be a positive number")
    expect_error(run(1, int_max + 1), "`steps_per_unit`.*at most")
    expect_error(run(2, int_max), "`horizon`.*too many steps")
    expect_error(run(c(1, int_max), 2), "`horizon`.*too many steps")
    for (horizon in list(2, c(1, 2))) {
      expect_error(run(horizon, 2, int_max), "`record_interval`.*too many steps")
    }
    result <- run(c(1, 2), 1, int_max)
    expect_equal(result$times, c(0, int_max))
    expect_true(all(is.na(result$probability[2L, , ])))
  })
})

test_that("vector horizons determine portfolio size when the initial state is scalar", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = 0.05))
  run <- function(horizon) {
    solve_model(
      model,
      "a",
      horizon,
      2,
      probability = prob_full(),
      duration_limits = duration_limits(probability = 0.25),
      device = "cpu"
    )
  }
  horizons <- c(1, 2)
  got <- run(horizons)$probability
  for (i in seq_along(horizons)) {
    expected <- run(horizons[i])$probability
    rows <- seq_len(dim(expected$density)[1L])
    cells <- seq_len(dim(expected$density)[4L])
    expect_equal(
      unname(got$density[rows, i, , cells, drop = FALSE]),
      unname(expected$density),
      tolerance = 1e-12
    )
    expect_equal(
      unname(got$point_mass$a[rows, i]),
      unname(drop(expected$point_mass$a)),
      tolerance = 1e-12
    )
    expect_equal(
      unname(got$tail$mass[rows, i, , drop = FALSE]),
      unname(expected$tail$mass),
      tolerance = 1e-12
    )
  }
  expect_true(all(is.na(got$density[4:5, 1L, , ])))
  preflight <- sm_check(model, "a", horizons, 2, device = "cpu")
  expect_equal(preflight$outputs$bytes, 5 * 2 * 2 * 8)
})

test_that("vector horizons reject custom probability callbacks before running them", {
  model <- build_model(state_space("alive", NULL))
  callback <- function(state) stop("callback was called")
  for (run in list(sm_check, solve_model)) {
    expect_error(
      run(model, "alive", c(1, 2), 1, outputs = list(custom = callback)),
      "vector `horizon`.*prob_"
    )
  }
})

test_that("preflight uses the solve's portfolio buckets for factor initial labels", {
  model <- build_model(state_space(c("a", "b", "unused"), NULL))
  initial <- factor(c("b", "a"))
  result <- solve_model(model, initial, 1, 1)
  check <- sm_check(model, initial, 1, 1)
  expect_identical(check$states, result$states)
  expect_equal(check$outputs$bytes, 8 * length(result$probability))
  expect_identical(check$portfolio_plan, attr(result, "portfolio_plan"))
})

test_that("preflight with sparse recordings does not allocate full step grids", {
  skip_if_not(capabilities("profmem"))
  model <- build_model(state_space("alive", NULL))
  profile <- withr::local_tempfile()
  steps <- 100000L

  for (horizon in list(steps, c(steps - 1L, steps))) {
    utils::Rprofmem(profile, threshold = 4L * steps)
    checked <- tryCatch(
      sm_check(model, "alive", horizon, 1L, record_interval = steps),
      finally = utils::Rprofmem(NULL)
    )
    allocations <- grep("^[0-9]+ ", readLines(profile), value = TRUE)
    expect_length(allocations, 0L)
    expect_identical(checked$steps, steps)
    expect_equal(checked$times, c(0, steps))
    expect_equal(checked$outputs$bytes, 8 * 2 * length(horizon))
  }
})

test_that("preflight sizes built-in probability arrays and nested outputs", {
  withr::local_options(smkov.kernel = "generic")
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, list("alive -> dead" = 0.1))
  probabilities <- list(
    prob_density(),
    prob_point_mass(),
    prob_components(),
    prob_tail(),
    prob_full()
  )

  for (horizon in list(2L, c(1, 2))) {
    for (probability in probabilities) {
      opts <- list(
        model = model,
        initial = "alive",
        horizon = horizon,
        steps_per_unit = 2L,
        probability = probability,
        duration_limits = duration_limits(probability = 0.5),
        device = "cpu",
        threads = 1L
      )
      actual <- do.call(solve_model, opts)$probability
      checked <- do.call(sm_check, opts)$outputs
      expect_identical(checked$bytes, 8 * length(unlist(actual, use.names = FALSE)))
    }
  }
})

test_that("a probability duration limit above every portfolio horizon leaves the grid intact", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = function(d) 0.05 + d * 0.01))
  run <- function(limits) {
    solve_model(
      model,
      "a",
      c(1, 2),
      2,
      duration_limits = limits,
      probability = prob_state(),
      device = "cpu"
    )
  }

  expected <- run(NULL)$probability
  expect_no_warning(result <- run(duration_limits(probability = .Machine$double.xmax)))
  expect_identical(result$probability, expected)
})
