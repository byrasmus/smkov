test_that("sm_table matches CPU on OpenCL GPU when FP64 GPU is available", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "healthy -> dead", "disabled -> dead")
  )
  # 3-axis inline sm_table (by + t + d) AND tabulated <3-axis sm_table (by + t)
  onset_df <- data.frame(
    sex = rep(c("F", "M"), each = 3),
    t = rep(c(0, 1.5, 3.0), 2),
    rate = c(0.02, 0.04, 0.07, 0.03, 0.06, 0.10)
  )
  rec_df <- expand.grid(
    sex = c("F", "M"),
    t = c(0, 1.0, 2.5, 4.0),
    d = c(0, 0.5, 1.5),
    stringsAsFactors = FALSE
  )
  rec_df$rate <- with(rec_df, ifelse(sex == "F", 0.25, 0.18) * exp(-0.3 * d) * (1 + 0.1 * t))

  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = sm_table(
        onset_df,
        value = "rate",
        t = "t",
        by = "sex",
        method = "linear"
      ),
      "disabled -> healthy" = sm_table(
        rec_df,
        value = "rate",
        t = "t",
        d = "d",
        by = "sex",
        method = c(t = "constant", d = "linear"),
        continuity = "right"
      ),
      "healthy -> dead" = 0.005,
      "disabled -> dead" = 0.015
    )
  )
  cf <- cashflows(ss, ben = cf_state_rate(disabled = 100))
  pop <- data.frame(sex = rep(c("F", "M"), 8))

  old <- options(smkov.kernel = "generic", smkov.gpu_fallback = FALSE, smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)

  res_cpu <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf,
    views = list(pv = view_pv(0.02)),
    record_interval = 1,
    device = "cpu",
    threads = 1
  )
  res_gpu <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf,
    views = list(pv = view_pv(0.02)),
    record_interval = 1,
    device = "gpu",
    threads = 1
  )
  expect_true(startsWith(attr(res_gpu, "device"), "gpu"))
  expect_equal(res_gpu$probability, res_cpu$probability, tolerance = 1e-12)
  expect_equal(res_gpu$cashflows$pv, res_cpu$cashflows$pv, tolerance = 1e-12)
})

test_that("sm_table_from_model tabulates GLM and custom predict functions accurately", {
  set.seed(123)
  train <- data.frame(
    sex = factor(sample(c("F", "M"), 500, TRUE)),
    age = runif(500, 30, 70),
    exposure = 1
  )
  rate_true <- 0.002 * exp(0.05 * (train$age - 30)) * ifelse(train$sex == "M", 1.35, 1.0)
  train$events <- stats::rpois(500, rate_true)
  fit <- stats::glm(
    events ~ age + sex + offset(log(exposure)),
    family = stats::poisson(),
    data = train
  )

  # Dense grid passes strict tol and matches intensity_from_model() closely
  mu_tbl <- sm_table_from_model(
    fit,
    t = seq(30, 75, by = 1),
    by = list(sex = factor(c("F", "M"), levels = levels(train$sex))),
    t_offset = "age",
    constants = list(exposure = 1),
    clamp_nonneg = TRUE,
    tol = 1e-3
  )
  expect_s3_class(mu_tbl, "sm_table")
  expect_output(print(mu_tbl), "accuracy")

  # Check sm_table_check() on midpoints and on explicit newdata (both with and without t)
  chk_mid <- sm_table_check(mu_tbl, fit)
  expect_s3_class(chk_mid, "sm_table_check")
  expect_lt(chk_mid$max_rel_err, 1e-3)
  expect_output(print(chk_mid), "<sm_table_check>")

  nd_with_t <- data.frame(
    sex = factor(c("F", "M"), levels = levels(train$sex)),
    age = c(35, 55),
    t = c(2.5, 4.25)
  )
  chk_nd <- sm_table_check(mu_tbl, fit, newdata = nd_with_t)
  expect_lt(chk_nd$max_rel_err, 1e-3)

  nd_attained <- data.frame(
    sex = factor(c("F", "M"), levels = levels(train$sex)),
    age = c(37.5, 59.25)
  )
  chk_att <- sm_table_check(mu_tbl, fit, newdata = nd_attained)
  expect_equal(chk_att$max_abs_err, chk_nd$max_abs_err, tolerance = 1e-12)

  # predict() rejects ambiguous call when t_col == t_offset and t is omitted
  expect_error(predict(mu_tbl, nd_attained), "Supply `t`")

  # solve_model() matches intensity_from_model(fit, ...) closely
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  m_tbl <- build_model(ss, transitions = list("alive -> dead" = mu_tbl))
  m_glm <- build_model(
    ss,
    transitions = list(
      "alive -> dead" = intensity_from_model(
        fit,
        function(t, age, sex) {
          data.frame(
            age = age + t,
            sex = factor(sex, levels = levels(train$sex)),
            exposure = 1
          )
        }
      )
    )
  )
  pop <- data.frame(sex = c("F", "M", "F"), age = c(35, 45, 60))
  old <- options(smkov.kernel = "generic", smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)
  r_tbl <- solve_model(
    m_tbl,
    "alive",
    horizon = 5,
    steps_per_unit = 12,
    data = pop,
    record_interval = 5,
    threads = 1
  )
  r_glm <- solve_model(
    m_glm,
    "alive",
    horizon = 5,
    steps_per_unit = 12,
    data = pop,
    record_interval = 5,
    threads = 1
  )
  expect_equal(r_tbl$probability, r_glm$probability, tolerance = 1e-4)

  # Custom function(newdata) with 2D (t, d) and data.frame `by` (only present pairs)
  custom_pred <- function(df) {
    (0.08 + 0.02 * df$time_col + 0.04 * df$dur_col) * ifelse(df$seg == "A", 1.0, 1.5)
  }
  by_present <- data.frame(seg = c("A", "B", "A"), tier = c(1L, 2L, 1L), stringsAsFactors = FALSE)
  tbl_2d <- sm_table_from_model(
    custom_pred,
    t = c(0, 2, 5),
    d = c(0, 1, 3),
    by = by_present,
    t_col = "time_col",
    d_col = "dur_col",
    tol = 1e-12
  )
  # Bilinear function is exact on linear interpolation
  chk_2d <- sm_table_check(tbl_2d, custom_pred)
  expect_lt(chk_2d$max_abs_err, 1e-12)
  # Unseen combination (seg="B", tier=1L) fails closed
  expect_error(
    predict(tbl_2d, data.frame(seg = "B", tier = 1L, t = 1, d = 1)),
    "unknown group"
  )
})

test_that("sm_table_from_model fails closed on coarse tol, out-of-range, and bad predictors", {
  # 1. Coarse grid rejected when tol is exceeded
  smooth_fn <- function(df) 0.01 * exp(0.12 * df$t)
  expect_error(
    sm_table_from_model(smooth_fn, t = c(0, 20), tol = 1e-2),
    "exceeds `tol`"
  )

  # 2. Default extrapolate = "error" rejects out-of-range queries in solve_model()
  tbl_strict <- sm_table_from_model(smooth_fn, t = seq(0, 5, by = 0.5))
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  m <- build_model(ss, transitions = list("alive -> dead" = tbl_strict))
  old <- options(smkov.kernel = "generic", smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)
  expect_error(
    solve_model(m, "alive", horizon = 8, steps_per_unit = 4, record_interval = 4, threads = 1),
    "extrapolate"
  )

  # 3. Non-deterministic / stateful predictor rejected during verify
  counter <- 0
  noisy_fn <- function(df) {
    counter <<- counter + 1
    rep(0.01 * counter, nrow(df))
  }
  expect_error(
    sm_table_from_model(noisy_fn, t = c(0, 1, 2)),
    "non-deterministic"
  )

  # 4. Scalar-recycling or NA predictor rejected
  expect_error(
    sm_table_from_model(function(df) 0.05, t = c(0, 1, 2)),
    "returned 1 value"
  )
  expect_error(
    sm_table_from_model(function(df) rep(NA_real_, nrow(df)), t = c(0, 1, 2)),
    "NA or non-finite"
  )
})

test_that("an attained-age table checks midpoints when its column differs from t_offset", {
  # The model reads attained age from its own column; the portfolio column is `age`.
  rate <- function(df) 0.001 * df$attained + 0.01 * df$duration
  tbl <- sm_table_from_model(
    rate,
    t = seq(30, 60, by = 5),
    d = c(0, 2, 4),
    t_offset = "age",
    t_col = "attained",
    d_col = "duration",
    tol = 1e-12
  )
  expect_lt(tbl$terms[[1L]][[1L]]$native$table_meta$accuracy$max_abs_err, 1e-12)
  got <- predict(tbl, data.frame(age = c(40, 50)), t = c(1.5, 3), d = c(1, 3))
  expect_equal(got, 0.001 * c(41.5, 53) + 0.01 * c(1, 3), tolerance = 1e-12)
})

test_that("predict() of a table accepts new data without rows", {
  rates <- data.frame(sex = rep(c("F", "M"), each = 2), t = c(0, 2, 0, 2), value = 1:4 / 100)
  table <- sm_table(rates, t = "t", by = "sex")
  none <- rates[0, ]
  expect_identical(predict(table, none), numeric(0))
  expect_identical(predict(table, none["sex"], t = 1), numeric(0))
  expect_error(predict(table, none["sex"], t = c(1, 2)), "has no rows, but `t` or `d` has 2 values")
})

test_that("table validation keeps a representable RMSE for large differences", {
  table <- sm_table(data.frame(t = c(0, 1), value = c(1e200, 1e200)), t = "t")
  check <- sm_table_check(table, function(data) rep(0, nrow(data)), data.frame(t = 0.5))
  expect_equal(check$rmse, 1e200)
  expect_equal(check$worst$abs_err, 1e200)
})
