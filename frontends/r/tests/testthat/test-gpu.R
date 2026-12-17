test_that("GPU 1D, 2D cooperative, chunked, and fallback paths match CPU within 1e-12", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")

  old <- options(smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)
  smkov:::.sm_gpu_reset_cache()

  # Semi-Markov 3-state model with duration-dependent recovery & mortality + cashflows.
  # Expressions split into (b, n) and (k) tables, so all factors are GPU-eligible.
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> healthy", "disabled -> dead")
  )
  m <- build_model(
    ss,
    list(
      "healthy -> disabled" = function(t, age) 0.02 + 0.0006 * (age + t),
      "healthy -> dead" = function(t, age) 0.005 + 0.0003 * (age + t),
      "disabled -> healthy" = function(d) 0.12 * exp(-0.5 * d),
      "disabled -> dead" = function(t, d, age) (0.015 + 0.0005 * (age + t)) + 0.04 * exp(-0.4 * d)
    )
  )
  cf <- cashflows(
    ss,
    prem = cf_state_rate(healthy = -1200),
    ben = cf_state_rate(disabled = function(d) 24000 * (1 + 0.05 * d)),
    death = cf_transition_lump("healthy -> dead" = 50000, "disabled -> dead" = 50000)
  )
  df <- data.frame(age = seq(30, 65, length.out = 100))

  run_with <- function(...) {
    prev <- options(...)
    on.exit(options(prev), add = TRUE)
    res <- solve_model(
      m,
      "healthy",
      horizon = 4,
      steps_per_unit = 6,
      data = df,
      probability = prob_full(),
      cashflows = cf,
      threads = 1
    )
    list(res = res, rep = smkov:::.sm_gpu_last_report())
  }

  cpu <- run_with(smkov.device = "cpu")
  expect_identical(cpu$rep$mode, "cpu")

  # GPU 1D (coalesced SoA)
  g1d <- run_with(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE)
  expect_identical(g1d$rep$mode, "gpu-1d")
  expect_false(g1d$rep$fell_back)
  expect_equal(g1d$res$probability$density, cpu$res$probability$density, tolerance = 1e-12)
  expect_equal(g1d$res$probability$point_mass, cpu$res$probability$point_mass, tolerance = 1e-12)
  expect_equal(g1d$res$cashflows$raw, cpu$res$cashflows$raw, tolerance = 1e-12)

  # Warm run hits compiled GPU binary cache (0 ms compile time)
  g1d_warm <- run_with(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE)
  expect_equal(g1d_warm$rep$compile_ms, 0)

  # GPU 2D Cooperative (__local duration-cell reduction)
  g2d <- run_with(smkov.device = "gpu:2d", smkov.gpu_fallback = FALSE)
  expect_identical(g2d$rep$mode, "gpu-2d-coop")
  expect_equal(g2d$res$probability$density, cpu$res$probability$density, tolerance = 1e-12)
  expect_equal(g2d$res$probability$point_mass, cpu$res$probability$point_mass, tolerance = 1e-12)
  expect_equal(g2d$res$cashflows$raw, cpu$res$cashflows$raw, tolerance = 1e-12)

  # VRAM-chunked GPU (non-divisible chunk 37 across B = 100 -> 3 chunks)
  gchunk <- run_with(
    smkov.device = "gpu:1d",
    smkov.gpu_max_chunk = 37L,
    smkov.gpu_fallback = FALSE
  )
  expect_identical(gchunk$rep$chunks, 3L)
  expect_equal(gchunk$res$probability$density, cpu$res$probability$density, tolerance = 1e-12)
  expect_equal(gchunk$res$cashflows$raw, cpu$res$cashflows$raw, tolerance = 1e-12)

  # Simulated GPU failure -> transparent CPU fallback (warns once per reason)
  smkov:::gpu_reset_probe_state()
  gfb <- suppressWarnings(run_with(
    smkov.device = "gpu",
    smkov.gpu_simulate_failure = TRUE,
    smkov.gpu_fallback = TRUE
  ))
  expect_identical(gfb$rep$mode, "cpu")
  expect_true(gfb$rep$fell_back)
  expect_true(nzchar(gfb$rep$fallback_reason))
  expect_equal(gfb$res$probability$density, cpu$res$probability$density, tolerance = 0)

  # GPU Cohort layout on acyclic semi-Markov model (via device = "gpu:cohort")
  ss_ac <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
  )
  m_ac <- build_model(
    ss_ac,
    list(
      "healthy -> disabled" = function(t, age) 0.02 + 0.0006 * (age + t),
      "healthy -> dead" = function(t, age) 0.005 + 0.0003 * (age + t),
      "disabled -> dead" = function(t, d, age) (0.015 + 0.0005 * (age + t)) + 0.04 * exp(-0.4 * d)
    )
  )
  r_cpu_ac <- solve_model(
    m_ac,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = df,
    threads = 1,
    device = "cpu"
  )
  r_coh_ac <- solve_model(
    m_ac,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = df,
    threads = 1,
    device = "gpu:cohort"
  )
  expect_identical(attr(r_coh_ac, "device"), "gpu-cohort")
  expect_equal(r_coh_ac$probability, r_cpu_ac$probability, tolerance = 1e-12)
  withr::with_options(list(smkov.report = TRUE), {
    r_rep <- solve_model(
      m_ac,
      "healthy",
      horizon = 4,
      steps_per_unit = 6,
      data = df,
      threads = 1,
      device = "gpu:cohort"
    )
    rep <- sm_report(r_rep)
    expect_identical(rep$device, "gpu-cohort")
    expect_output(print(rep), "device:")
  })

  # Simulated GPU failure with fallback disabled -> explicit R error
  expect_error(
    run_with(
      smkov.device = "gpu",
      smkov.gpu_simulate_failure = TRUE,
      smkov.gpu_fallback = FALSE
    ),
    "simulated GPU execution failure"
  )
})

test_that("multi-output exits and groups lower through IR to Tier A and GPU", {
  old <- options(smkov.hints = FALSE, smkov.report = TRUE, smkov.device = "cpu")
  on.exit(options(old), add = TRUE)

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> healthy", "disabled -> dead")
  )
  # Multi-output neural-net-style exits with shared tanh hidden trunk (3-axis: t, d, age)
  dis_nn <- function(t, d, age, w) {
    h1 <- tanh(w[1] * t + w[2] * d + w[3] * (age - 45) / 20 + w[4])
    h2 <- tanh(w[5] * t + w[6] * d + w[7] * (age - 45) / 20 + w[8])
    cbind(
      exp(w[9] + w[10] * h1 + w[11] * h2),
      exp(w[12] + w[13] * h1 + w[14] * h2)
    )
  }
  grp <- intensity_group(
    function(t, age) cbind(0.02 + 0.0005 * (age + t), 0.004 + 0.0003 * (age + t)),
    c("healthy -> disabled", "healthy -> dead")
  )
  m <- build_model(ss, exits = list(disabled = dis_nn), groups = grp)
  df <- data.frame(age = seq(30, 65, length.out = 64))
  par <- list(w = c(0.15, -0.4, 0.3, -0.1, -0.1, 0.25, -0.2, 0.2, -2.1, 0.4, -0.3, -3.2, -0.3, 0.5))

  options(smkov.auto_r = FALSE)
  ref_r <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = par,
    threads = 1
  )

  options(smkov.auto_r = TRUE)
  cpu_a <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = par,
    threads = 1
  )
  expect_equal(cpu_a$probability, ref_r$probability, tolerance = 1e-12)
  rep_a <- sm_report(cpu_a)
  if (!is.null(rep_a$table) && nrow(rep_a$table) > 0L && identical(rep_a$kernel, "compiled")) {
    expect_identical(unique(rep_a$table$tier), "A")
  }

  # Live GPU execution of 3-axis R neural-net directly from solve_model()
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")

  options(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE)
  gpu_1d <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = par,
    threads = 1
  )
  rep_1d <- smkov:::.sm_gpu_last_report()
  expect_identical(rep_1d$mode, "gpu-1d")
  expect_false(rep_1d$fell_back)
  expect_equal(gpu_1d$probability, cpu_a$probability, tolerance = 1e-12)

  options(smkov.device = "gpu:2d", smkov.gpu_fallback = FALSE)
  gpu_2d <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = par,
    threads = 1
  )
  rep_2d <- smkov:::.sm_gpu_last_report()
  expect_identical(rep_2d$mode, "gpu-2d-coop")
  expect_equal(gpu_2d$probability, cpu_a$probability, tolerance = 1e-12)
})

test_that("GPU interprets multiple functions, stages 3-axis IR, and reports fallback", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(smkov.hints = FALSE, smkov.report = TRUE)

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "disabled -> dead", "healthy -> dead")
  )
  # Two distinct 3-axis functions (including staged subexpressions, negative-base
  # integer power, and survival/distribution helpers) must never collide on GPU
  # even in `interpret` mode where both share smkov::jit::ir_row_eval.
  rec_fn <- function(t, d, age) {
    bn <- 0.004 * exp(0.03 * (age + t - 35)) + 0.001 * log1p(age + t)
    bk <- 0.002 * (sin(cos(d)) + pweibull(d, 1.5, 2.0)) * (age / 50)
    bn + bk + 0.0002 * ((-0.5 - 0.1 * d)^4)
  }
  mort_fn <- function(t, d, age) {
    knots <- c(0.5, 1.0, 2.0)
    opt_t <- ifelse(d < 0, sin(cos(d)), (d + 1)^0.5) +
      (exp(0.1 * d) - 1) +
      log(1 + d) +
      (age + t) / 50 +
      (t + age) / 50
    0.003 *
      plogis((age + t - 55) / 10) +
      0.002 * dnorm(d, 1.0, 0.8) +
      0.001 * findInterval(d, knots) +
      0.0005 * opt_t
  }
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.08,
      "disabled -> healthy" = rec_fn,
      "disabled -> dead" = mort_fn,
      "healthy -> dead" = 0.01
    )
  )
  df <- data.frame(age = seq(35, 65, length.out = 32))

  ref <- withr::with_options(
    list(smkov.device = "cpu", smkov.auto_r = FALSE),
    solve_model(m, "healthy", horizon = 2, steps_per_unit = 10, data = df, threads = 2)
  )

  for (jit_mode in c("jit", "interpret")) {
    gpu_res <- withr::with_options(
      list(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE, smkov.ir_jit = jit_mode),
      solve_model(m, "healthy", horizon = 2, steps_per_unit = 10, data = df, threads = 1)
    )
    rep_g <- smkov:::.sm_gpu_last_report()
    expect_identical(rep_g$mode, "gpu-1d")
    expect_false(rep_g$fell_back)
    expect_equal(gpu_res$probability, ref$probability, tolerance = 1e-12)
  }

  # Simulated GPU failure records gpu_fallback_reason visibly in sm_report()
  smkov:::gpu_reset_probe_state()
  fb_res <- suppressWarnings(withr::with_options(
    list(smkov.device = "gpu", smkov.gpu_simulate_failure = TRUE, smkov.gpu_fallback = TRUE),
    solve_model(m, "healthy", horizon = 2, steps_per_unit = 4, data = df, threads = 1)
  ))
  fb_rep <- sm_report(fb_res)
  expect_true(is.character(fb_rep$gpu_fallback_reason) && nzchar(fb_rep$gpu_fallback_reason))
  expect_output(print(fb_rep), "GPU fallback:")
})

test_that("OpenCL preserves partial cashflows with a recording interval at the integer limit", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(smkov.gpu_fallback = FALSE, smkov.hints = FALSE)

  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  model <- build_model(ss, list("a -> b" = 0.1, "b -> c" = function(d) 0.1 + 0.03 * d))
  payments <- cashflows(ss, payments = cf_state_rate(a = 1, b = 2))
  run <- function(device) {
    solve_model(
      model,
      "a",
      c(1, 2),
      1L,
      cashflows = payments,
      views = list(total = view_total()),
      record_interval = .Machine$integer.max,
      device = device,
      threads = 1L
    )
  }
  cpu <- run("cpu")
  layouts <- c("1d" = "gpu-1d", "2d" = "gpu-2d-coop", "cohort" = "gpu-cohort")
  for (layout in names(layouts)) {
    gpu <- run(paste0("gpu:", layout))
    expect_identical(attr(gpu, "device"), layouts[[layout]])
    expect_equal(gpu$probability, cpu$probability, tolerance = 1e-12)
    expect_equal(gpu$cashflows, cpu$cashflows, tolerance = 1e-12)
  }
})

test_that("OpenCL layouts match CPU with duration tail compression and events", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(
    smkov.gpu_fallback = FALSE,
    smkov.gpu_max_chunk = 6L,
    smkov.hints = FALSE
  )

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
  )
  model <- build_model(
    ss,
    list(
      "healthy -> disabled" = function(t, age) 0.08 + 0.001 * (age + t),
      "healthy -> dead" = function(t, age) 0.01 + 0.0004 * (age + t),
      "disabled -> dead" = function(t, d, age) 0.04 + 0.001 * (age + t) + 0.06 * exp(-0.5 * d)
    )
  )
  h <- 1 / 6
  df <- data.frame(
    age = seq(30, 58, by = 2),
    tau = rep(c(0, 3 * h - 1e-12, 2, 2.5, 3), length.out = 15L)
  )
  cf <- cashflows(
    ss,
    rate = cf_state_rate(healthy = -10, disabled = function(t, d) 20 + 4 * d),
    lump = cf_transition_lump("disabled -> dead" = function(d) 100 + 10 * d),
    sched = cf_scheduled_event(
      when = function(tau) tau,
      healthy = 15,
      disabled = function(t, d) 25 + 5 * d
    ),
    dur = cf_duration_event(
      at = list(healthy = 0.5, disabled = 1),
      healthy = function(t, d) 30 + 2 * d,
      disabled = function(t, d) 50 + 8 * d
    )
  )
  limits <- duration_limits(probability = 1.5, intensity = 1.25, payment = 0.75)

  run <- function(device, probability = prob_full()) {
    solve_model(
      model,
      "healthy",
      horizon = 3,
      steps_per_unit = 6L,
      record_interval = 0.5,
      data = df,
      duration_limits = limits,
      probability = probability,
      cashflows = cf,
      views = list(stream = view_total(), term = view_total(cumulate = TRUE)),
      device = device,
      threads = 1L
    )
  }

  cpu <- run("cpu", prob_full())
  expect_gt(max(cpu$probability$tail$mass), 0)
  for (device in c("gpu:1d", "gpu:2d")) {
    expected <- if (device == "gpu:1d") "gpu-1d" else "gpu-2d-coop"
    gpu <- run(device, prob_full())
    expect_identical(attr(gpu, "device"), expected, info = device)
    expect_identical(smkov:::.sm_gpu_last_report()$chunks, 3L, info = device)
    expect_equal(gpu$probability$density, cpu$probability$density, tolerance = 1e-12, info = device)
    expect_equal(
      gpu$probability$point_mass,
      cpu$probability$point_mass,
      tolerance = 1e-12,
      info = device
    )
    expect_equal(gpu$probability$tail, cpu$probability$tail, tolerance = 1e-12, info = device)
    expect_equal(gpu$cashflows, cpu$cashflows, tolerance = 1e-12, info = device)
  }

  # Cohort layout requires absorbing downstream states to stay scalar (prob_state, not prob_full).
  cpu_state <- run("cpu", prob_state())
  gpu_cohort <- run("gpu:cohort", prob_state())
  expect_identical(attr(gpu_cohort, "device"), "gpu-cohort")
  expect_identical(smkov:::.sm_gpu_last_report()$chunks, 3L)
  expect_equal(gpu_cohort$probability, cpu_state$probability, tolerance = 1e-12)
  expect_equal(gpu_cohort$cashflows, cpu_state$cashflows, tolerance = 1e-12)

  # A cohort state with no downstream states also supports prob_tail() tail-mass collection.
  ss2 <- state_space(c("healthy", "disabled"), "healthy -> disabled")
  m2 <- build_model(ss2, list("healthy -> disabled" = function(t, age) 0.1 + 0.001 * (age + t)))
  cf2 <- cashflows(ss2, ben = cf_state_rate(disabled = function(d) 10 + 2 * d))
  run2 <- function(device) {
    solve_model(
      m2,
      "healthy",
      horizon = 3,
      steps_per_unit = 6L,
      record_interval = 0.5,
      data = df,
      duration_limits = limits,
      probability = prob_tail(),
      cashflows = cf2,
      views = list(term = view_total(cumulate = TRUE)),
      device = device,
      threads = 1L
    )
  }
  cpu2 <- run2("cpu")
  gpu2 <- run2("gpu:cohort")
  expect_identical(attr(gpu2, "device"), "gpu-cohort")
  expect_gt(max(cpu2$probability$mass), 0)
  expect_equal(gpu2$probability, cpu2$probability, tolerance = 1e-12)
  expect_equal(gpu2$cashflows, cpu2$cashflows, tolerance = 1e-12)
})

test_that("overlapping table columns match the CPU on the GPU layouts", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  ss <- ss_id()
  views <- list(
    streamed = view_table(
      a = ~ annuity + death,
      b = ~ a + premium,
      net = ~ 0.5 * a - 2 * premium
    ),
    valued = view_table(
      a = ~ annuity + death,
      b = ~ a + premium,
      net = ~ 0.5 * a - 2 * premium,
      cumulate = TRUE
    ),
    weighted = view_total(
      weight = sm_product(function(age) 1 + age / 100, function(t) exp(-0.02 * t)),
      cumulate = TRUE
    )
  )
  run <- function(device) {
    withr::local_options(smkov.hints = FALSE, smkov.gpu_fallback = FALSE)
    solve_model(
      model_id(ss),
      "healthy",
      3,
      12,
      data = portfolio,
      record_interval = 1,
      cashflows = event_cf(ss),
      views = views,
      device = device
    )$cashflows
  }
  cpu <- run("cpu")
  expect_gt(max(abs(cpu$valued$b - cpu$valued$a)), 1)
  for (device in c("gpu:1d", "gpu:2d")) {
    expect_tree_equal(run(device), cpu, tol = 1e-12)
  }
})

test_that("GPU matches CPU on new IR distributions, hyperbolics, round, and initial_duration", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(smkov.hints = FALSE, smkov.gpu_fallback = FALSE)

  ss <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "disabled -> active", "disabled -> dead", "active -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "active -> disabled" = function(t, d, age, initial_duration) {
        0.015 *
          pnorm((age + t - 50) / 10) +
          0.005 * plnorm(d + 0.5, 0.2, 0.6) +
          0.001 * initial_duration
      },
      "disabled -> active" = function(t, d, initial_duration) {
        p <- pmin(pmax(0.1 + 0.05 * d, 0.01), 0.9)
        0.05 *
          qexp(p, 1.2) +
          0.01 * asinh(d) +
          0.002 * acosh(1.1 + 0.1 * t) +
          0.001 * round(initial_duration * 2)
      },
      "disabled -> dead" = function(t, d) {
        p <- pmin(pmax(0.1 + 0.05 * t, 0.01), 0.9)
        0.01 * qweibull(p, 1.5, 1.0) + 0.005 * abs(atanh(0.5 * tanh(d - t)))
      },
      "active -> dead" = 0.004
    )
  )
  df <- data.frame(age = seq(35, 65, length.out = 16))
  d0 <- seq(0, 3, length.out = 16)
  cpu <- solve_model(
    m,
    "active",
    2,
    6,
    data = df,
    initial_duration = d0,
    device = "cpu",
    threads = 2L
  )
  gpu <- solve_model(
    m,
    "active",
    2,
    6,
    data = df,
    initial_duration = d0,
    device = "gpu:1d",
    threads = 1L
  )
  expect_equal(gpu$probability, cpu$probability, tolerance = 1e-12)
})

test_that("GPU propagates NaN exit hazards to STATE_RATE cashflows matching CPU", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> dead")
  )
  m_nan <- build_model(
    ss,
    list(
      "healthy -> disabled" = function(t) ifelse(t < 1, 0.3, 0),
      "disabled -> dead" = function(t, d) ifelse(t >= 1 & t < 2 & d >= 0.25, log(t - 2), 0.2)
    )
  )
  cf <- cashflows(ss, ben = cf_state_rate(disabled = function(d) 1 + 0 * d))
  run_case <- function(model, device) {
    solve_model(
      model,
      "healthy",
      horizon = 3,
      steps_per_unit = 4L,
      cashflows = cf,
      views = list(stream = view_total()),
      device = device,
      threads = 1L
    )
  }
  expect_error(run_case(m_nan, "cpu"), "non-finite")
  for (dev in c("gpu:1d", "gpu:2d", "gpu:cohort")) {
    expect_error(run_case(m_nan, dev), "non-finite", info = dev)
  }

  m_neg <- build_model(
    ss,
    list(
      "healthy -> disabled" = function(t) ifelse(t < 1, 0.3, 0),
      "disabled -> dead" = function(t, d) -0.5 + 0 * d
    )
  )
  cpu_neg <- run_case(m_neg, "cpu")
  for (dev in c("gpu:1d", "gpu:2d", "gpu:cohort")) {
    gpu_neg <- run_case(m_neg, dev)
    expect_equal(gpu_neg$cashflows, cpu_neg$cashflows, tolerance = 1e-12, info = dev)
  }
})

test_that("GPU lowers captured indexed environment vectors (ext leaves) matching CPU", {
  skip_on_cran()
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(smkov.gpu_fallback = FALSE, smkov.hints = FALSE)

  ss <- state_space(c("a", "b"), "a -> b")
  coeffs <- c(0.03, 0.015)
  rate <- function(t, d, age) coeffs[1L] + coeffs[2L] * exp(-0.5 * d) + 0.0005 * (age + t)
  m <- build_model(ss, list("a -> b" = rate))
  df <- data.frame(age = c(30, 50, 70))

  cpu <- solve_model(m, "a", 2, 4, data = df, device = "cpu", threads = 1L)
  gpu <- solve_model(m, "a", 2, 4, data = df, device = "gpu:1d", threads = 1L)
  expect_identical(attr(gpu, "device"), "gpu-1d")
  expect_equal(gpu$probability, cpu$probability, tolerance = 1e-12)
})
