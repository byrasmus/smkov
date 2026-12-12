test_that("sm_predict matches intensity_from_model elementwise to 1e-12 across CPU paths", {
  set.seed(42)
  train <- data.frame(
    age = runif(400, 30, 70),
    d = runif(400, 0, 5),
    bmi = rnorm(400, 25, 3),
    sex = factor(sample(c("F", "M"), 400, TRUE)),
    exposure = 1
  )
  rate_true <- 0.2 *
    exp(-0.35 * train$d + 0.02 * (train$age - 45) + 0.03 * (train$bmi - 25)) *
    ifelse(train$sex == "M", 1.15, 1.0)
  train$events <- stats::rpois(400, rate_true)
  fit <- stats::glm(
    events ~ age + d + bmi + sex + offset(log(exposure)),
    family = stats::poisson(),
    data = train
  )

  feat_fn <- function(t, d, age, bmi, sex) {
    data.frame(
      age = age + t,
      d = d,
      bmi = bmi,
      sex = factor(sex, levels = levels(train$sex)),
      exposure = 1
    )
  }

  pred_bp <- sm_predict(fit, features = feat_fn, max_memory = 1, block_size = 500L)
  pred_ref <- intensity_from_model(fit, feat_fn)

  # Direct predict() check in R
  nd <- data.frame(
    t = c(0, 1.5),
    d = c(0.2, 2.0),
    age = c(40, 55),
    bmi = c(23, 29),
    sex = c("F", "M")
  )
  expect_equal(
    predict(pred_bp, nd),
    pred_ref(t = nd$t, d = nd$d, age = nd$age, bmi = nd$bmi, sex = nd$sex),
    tolerance = 1e-12
  )
  expect_output(print(pred_bp), "<sm_predict>")

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "healthy -> dead", "disabled -> dead")
  )
  m_bp <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.02,
      "disabled -> healthy" = pred_bp,
      "healthy -> dead" = 0.004,
      "disabled -> dead" = 0.015
    )
  )
  m_ref <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.02,
      "disabled -> healthy" = pred_ref,
      "healthy -> dead" = 0.004,
      "disabled -> dead" = 0.015
    )
  )
  cf <- cashflows(ss, ben = cf_state_rate(disabled = 100))
  views <- list(pv = view_pv(0.02))
  pop <- data.frame(
    age = c(35, 42, 50, 58, 45, 62, 35, 42),
    bmi = c(22, 26, 28, 24, 30, 25, 22, 26),
    sex = c("F", "M", "F", "M", "F", "M", "F", "M")
  )

  old <- options(smkov.kernel = "generic", smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)

  r_ref <- solve_model(
    m_ref,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    record_interval = 2,
    threads = 1
  )
  r_bp <- solve_model(
    m_bp,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    record_interval = 2,
    threads = 1
  )
  expect_equal(r_bp$probability, r_ref$probability, tolerance = 1e-12)
  expect_equal(r_bp$cashflows$pv, r_ref$cashflows$pv, tolerance = 1e-12)

  # Fused kernel + multi-thread + duration_limits (exercises tail & duration dedup!)
  old_f <- options(smkov.kernel = "auto")
  local_compiled()
  r_lim_ref <- solve_model(
    m_ref,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    duration_limits = duration_limits(intensity = 1.5),
    record_interval = 2,
    threads = 1
  )
  r_lim_bp <- solve_model(
    m_bp,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    duration_limits = duration_limits(intensity = 1.5),
    record_interval = 2,
    threads = 2
  )
  options(old_f)
  expect_equal(r_lim_bp$probability, r_lim_ref$probability, tolerance = 1e-12)
  expect_equal(r_lim_bp$cashflows$pv, r_lim_ref$cashflows$pv, tolerance = 1e-12)

  # aggregate = TRUE collapses duplicate rows before predict()
  w <- seq_len(nrow(pop)) * 1.0
  r_agg <- solve_model(
    m_bp,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    record_interval = 2,
    aggregate = TRUE,
    weights = w,
    threads = 1
  )
  expect_equal(
    as.numeric(r_agg$cashflows$pv),
    as.numeric(sum(w * r_ref$cashflows$pv)),
    tolerance = 1e-12
  )

  # sm_prepare() works with fresh data
  prep <- sm_prepare(
    m_bp,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = views,
    record_interval = 2,
    threads = 1
  )
  r_prep <- solve_model(prep, data = pop[1:3, , drop = FALSE])
  expect_equal(r_prep$cashflows$pv, r_ref$cashflows$pv[1:3], tolerance = 1e-12)

  # sm_report() classifies sm_predict as tier C (batch-evaluated), not tier D
  old_rep <- options(smkov.report = TRUE)
  r_rep <- solve_model(
    m_bp,
    "healthy",
    horizon = 4,
    steps_per_unit = 6,
    data = pop[1:3, , drop = FALSE],
    cashflows = cf,
    views = views,
    record_interval = 2,
    threads = 1
  )
  options(old_rep)
  rep_df <- sm_report(r_rep)
  expect_true(all(rep_df$tier != "D"))
})

test_that("sm_predict skips inactive cells with bare feature names and enforces memory limits", {
  # Verify active-cell skipping: N = 12, Kr = 12 -> active triangle = 78 cells/ind (not 144)
  n_eval_rows <- 0L
  test_scope <- environment()
  custom_fn <- function(df) {
    assign("n_eval_rows", n_eval_rows + nrow(df), envir = test_scope)
    0.1 * exp(-0.2 * df$dur) * (1 + 0.05 * df$time) * df$risk
  }
  pred <- sm_predict(
    custom_fn,
    features = "risk",
    t = "time",
    d = "dur",
    check_deterministic = FALSE
  )
  ss <- state_space(c("healthy", "disabled"), c("healthy -> disabled", "disabled -> healthy"))
  m <- build_model(
    ss,
    transitions = list("healthy -> disabled" = 0.03, "disabled -> healthy" = pred)
  )
  old <- options(smkov.kernel = "generic", smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)
  pop <- data.frame(risk = c(1.0, 1.5, 2.0))
  res <- solve_model(
    m,
    "healthy",
    horizon = 2,
    steps_per_unit = 6,
    data = pop,
    record_interval = 1,
    threads = 1
  )
  expect_true(all(is.finite(res$probability)))
  # 3 individuals * (12 * 13 / 2 = 78 active cells) = 234 (strictly less than 3 * 144 = 432)
  expect_equal(n_eval_rows, 234L)

  # Memory budget fail-closed when even 1 individual exceeds max_memory
  tiny_mem <- sm_predict(custom_fn, features = "risk", t = "time", d = "dur", max_memory = 0.0001)
  m_tiny <- build_model(
    ss,
    transitions = list("healthy -> disabled" = 0.03, "disabled -> healthy" = tiny_mem)
  )
  expect_error(
    solve_model(
      m_tiny,
      "healthy",
      horizon = 2,
      steps_per_unit = 6,
      data = pop,
      record_interval = 1,
      threads = 1
    ),
    "exceeding max_memory"
  )

  # Non-deterministic predictor fails closed
  cnt <- 0L
  noisy <- sm_predict(
    function(df) {
      cnt <<- cnt + 1L
      rep(0.05 * cnt, nrow(df))
    },
    features = "risk",
    t = "time"
  )
  m_noisy <- build_model(
    ss,
    transitions = list("healthy -> disabled" = noisy, "disabled -> healthy" = 0.1)
  )
  expect_error(
    solve_model(
      m_noisy,
      "healthy",
      horizon = 1,
      steps_per_unit = 4,
      data = pop,
      record_interval = 1,
      threads = 1
    ),
    "non-deterministic"
  )

  # Scalar-recycling or NA predictor fails closed
  bad_len <- sm_predict(function(df) 0.05, features = "risk", t = "time")
  expect_error(predict(bad_len, data.frame(risk = c(1, 2), t = c(0, 1))), "returned 1 value")

  bad_na <- sm_predict(function(df) rep(NA_real_, nrow(df)), features = "risk", t = "time")
  expect_error(predict(bad_na, data.frame(risk = c(1, 2), t = c(0, 1))), "NA or non-finite")
})

test_that("sm_predict runs on OpenCL GPU with exact FP64 parity when GPU is available", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  pred <- sm_predict(
    function(df) 0.15 * exp(-0.3 * df$d) * (1 + 0.02 * (df$age + df$t - 40)),
    features = function(t, d, age) data.frame(t = t, d = d, age = age)
  )
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "healthy -> dead", "disabled -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.025,
      "disabled -> healthy" = pred,
      "healthy -> dead" = 0.004,
      "disabled -> dead" = 0.015
    )
  )
  cf <- cashflows(ss, ben = cf_state_rate(disabled = 100))
  pop <- data.frame(age = seq(30, 60, length.out = 12))
  old <- options(smkov.kernel = "generic", smkov.gpu_fallback = FALSE, smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)

  r_cpu <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = list(pv = view_pv(0.02)),
    record_interval = 1,
    device = "cpu",
    threads = 1
  )
  r_gpu <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = pop,
    cashflows = cf,
    views = list(pv = view_pv(0.02)),
    record_interval = 1,
    device = "gpu",
    threads = 1
  )
  expect_true(startsWith(attr(r_gpu, "device"), "gpu"))
  expect_equal(r_gpu$probability, r_cpu$probability, tolerance = 1e-12)
  expect_equal(r_gpu$cashflows$pv, r_cpu$cashflows$pv, tolerance = 1e-12)
})

test_that("clamp_nonneg turns negative predictions into zero in a solve", {
  withr::local_options(smkov.kernel = "generic")
  fit <- stats::lm(y ~ d, data.frame(d = c(0, 1, 2), y = c(0.5, 0, -0.5)))
  features <- function(d) data.frame(d = d)
  clamped <- sm_predict(fit, features = features, clamp_nonneg = TRUE)
  points <- data.frame(d = c(0, 0.5, 1.5, 2))
  expect_equal(predict(clamped, points), c(0.5, 0.25, 0, 0), tolerance = 1e-12)
  ss <- state_space(c("a", "b"), "a -> b")
  solve_with <- function(rate) {
    solve_model(build_model(ss, list("a -> b" = rate)), "a", 2, 12, threads = 1)$probability
  }
  expect_equal(
    solve_with(clamped),
    solve_with(function(d) pmax(0.5 - 0.5 * d, 0)),
    tolerance = 1e-12
  )
})
