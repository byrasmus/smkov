# Formula, serialization, and translated prediction integration.

test_that("GLM formula fits and term predictions match stats::glm", {
  skip_if_not_installed("splines")
  set.seed(202)
  n <- 300L
  df <- data.frame(
    x = stats::runif(n, 0.5, 5.0),
    z = stats::rnorm(n, 2.0, 0.7),
    u = stats::rnorm(n, 0.0, 1.0),
    f1 = factor(sample(c("a", "b", "c"), n, replace = TRUE)),
    f2 = factor(sample(c("u", "v"), n, replace = TRUE))
  )
  df$y <- 1.2 +
    0.4 * df$x -
    0.1 * df$x^2 +
    0.5 * log(df$x) +
    0.3 * df$z +
    ifelse(df$f1 == "b", 0.4, ifelse(df$f1 == "c", -0.3, 0)) * df$u +
    stats::rnorm(n, 0, 0.3)

  form <- y ~ poly(x, 2) + splines::ns(z, df = 3) + f1 * f2 + f1:u + I(x^3) + log(x)
  ref <- stats::glm(form, data = df, contrasts = list(f1 = "contr.sum"))
  fit <- sm_glm(form, data = df, contrasts = list(f1 = "contr.sum"), threads = 1L)
  nd <- df[1:35, ]

  expect_equal(coef(fit), coef(ref), tolerance = 1e-8)
  expect_equal(predict(fit, nd, type = "link"), predict(ref, nd, type = "link"), tolerance = 1e-8)

  # Centred type = "terms" with se.fit = TRUE
  t_ref <- stats::predict(ref, newdata = nd, type = "terms", se.fit = TRUE)
  t_sm <- predict(fit, newdata = nd, type = "terms", se.fit = TRUE)
  expect_equal(t_sm$fit, t_ref$fit, tolerance = 1e-8)
  expect_equal(t_sm$se.fit, t_ref$se.fit, tolerance = 1e-7)
})

test_that("saved sm_glm objects work with stats::predict.glm() when smkov is NOT loaded", {
  set.seed(505)
  n <- 250L
  df <- data.frame(
    age = stats::runif(n, 30, 70),
    sex = factor(sample(c("F", "M"), n, replace = TRUE)),
    expo = stats::runif(n, 0.5, 2.0)
  )
  df$events <- stats::rpois(n, 0.01 * exp(0.04 * (df$age - 40) + 0.3 * (df$sex == "M")) * df$expo)
  fit <- sm_glm(
    events ~ poly(age, 2) + sex + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    keep_fitted = FALSE,
    threads = 1L
  )
  nd <- df[1:25, ]

  # Predictions with smkov loaded (fast low-memory C++ path)
  p_sm_resp <- predict(fit, newdata = nd, type = "response", se.fit = TRUE)
  p_sm_link <- predict(fit, newdata = nd, type = "link")
  p_sm_terms <- predict(fit, newdata = nd, type = "terms")

  rds_fit <- tempfile(fileext = ".rds")
  rds_nd <- tempfile(fileext = ".rds")
  rds_out <- tempfile(fileext = ".rds")
  on.exit(unlink(c(rds_fit, rds_nd, rds_out)), add = TRUE)
  saveRDS(fit, rds_fit)
  saveRDS(nd, rds_nd)

  # Subprocess with --vanilla and WITHOUT loading smkov (and without training data in memory)
  rscript <- file.path(R.home("bin"), "Rscript")
  scr_file <- tempfile(fileext = ".R")
  on.exit(unlink(scr_file), add = TRUE)
  writeLines(
    c(
      "stopifnot(!isNamespaceLoaded('smkov'))",
      sprintf("fit <- readRDS(%s)", deparse1(rds_fit)),
      sprintf("nd <- readRDS(%s)", deparse1(rds_nd)),
      "out <- list(",
      "  loaded = isNamespaceLoaded('smkov'),",
      "  resp = stats::predict(fit, newdata = nd, type = 'response', se.fit = TRUE),",
      "  link = stats::predict(fit, newdata = nd, type = 'link'),",
      "  vcov = stats::vcov(fit)",
      ")",
      sprintf("saveRDS(out, %s)", deparse1(rds_out))
    ),
    scr_file
  )
  status <- system2(rscript, c("--vanilla", shQuote(scr_file)), stdout = TRUE, stderr = TRUE)
  expect_true(is.null(attr(status, "status")), info = paste(status, collapse = "\n"))

  sub <- readRDS(rds_out)
  expect_false(sub$loaded)
  expect_equal(sub$resp$fit, p_sm_resp$fit, tolerance = 1e-11)
  expect_equal(sub$resp$se.fit, p_sm_resp$se.fit, tolerance = 1e-10)
  expect_equal(sub$link, p_sm_link, tolerance = 1e-11)
  # vcov() in base stats returns pivoted order or original order depending on R version
  nm_v <- names(coef(fit))
  expect_equal(sub$vcov[nm_v, nm_v], vcov(fit)[nm_v, nm_v], tolerance = 1e-10)
  # Low-memory predict.sm_glm() also computes centred terms without storing model frame
  expect_equal(dim(p_sm_terms), c(nrow(nd), 2L))
})

test_that("sm_glm() fits large spline designs with the same boundary rules as glm()", {
  x <- seq(-0.25, 1.25, length.out = 4096L)
  train <- data.frame(x = x, y = exp(x))
  points <- data.frame(x = c(-0.3, 0, 0.5, 1, 1.3))
  forms <- list(
    y ~ splines::ns(x, knots = 0.5, Boundary.knots = c(0, 1)),
    y ~ splines::bs(x, knots = 0.5, Boundary.knots = c(0, 1))
  )
  for (form in forms) {
    reference <- suppressWarnings(stats::glm(form, data = train))
    fitted <- suppressWarnings(sm_glm(form, data = train, device = "cpu", threads = 1L))
    expected <- suppressWarnings(stats::predict(reference, points))
    actual <- suppressWarnings(stats::predict(fitted, points))
    expect_equal(actual, expected, tolerance = 1e-11)
  }
})

test_that("glm_to_r() preserves B-spline extrapolation on both sides of the boundary", {
  train <- data.frame(x = seq(0, 1, length.out = 20L))
  fit <- stats::glm(
    exp(x) ~ splines::bs(x, knots = 0.5, Boundary.knots = c(0, 1)),
    data = train
  )
  points <- c(-0.25, 0, 0.5, 1, 1.25)
  expected <- suppressWarnings(stats::predict(fit, data.frame(x = points)))
  expect_equal(glm_to_r(fit)(x = points), unname(expected), tolerance = 1e-12)
})

test_that("glm_to_r() matches predict() and integrates with solve_model() via IR/JIT", {
  skip_if_not_installed("splines")
  set.seed(606)
  n <- 400L
  train <- data.frame(
    age = stats::runif(n, 30, 65),
    d = stats::runif(n, 0, 5),
    sex = factor(sample(c("F", "M"), n, replace = TRUE)),
    expo = stats::runif(n, 0.5, 2.0)
  )
  rate <- 0.08 * exp(0.025 * (train$age - 45) - 0.2 * train$d + 0.3 * (train$sex == "M"))
  train$events <- stats::rpois(n, rate * train$expo)

  fit <- sm_glm(
    events ~ poly(age, 2) + splines::ns(d, df = 3) + age:d + sex + offset(log(expo)),
    family = stats::poisson(),
    data = train,
    threads = 1L
  )

  # 1. Exact elementwise parity including outside ns() boundary knots
  fn_lvl <- glm_to_r(fit, map = list(age = ~ age + t), constants = list(expo = 1))
  expect_equal(names(formals(fn_lvl)), c("t", "d", "age", "sex"))

  t_v <- c(0, 1.5, 3, 5)
  d_v <- c(-0.2, 0.5, 2.5, 6.0)
  age_v <- c(35, 42, 50, 60)
  sex_v <- factor(c("F", "M", "F", "M"), levels = c("F", "M"))
  nd <- data.frame(age = age_v + t_v, d = d_v, sex = sex_v, expo = 1)
  expect_equal(
    fn_lvl(t = t_v, d = d_v, age = age_v, sex = sex_v),
    unname(predict(fit, newdata = nd, type = "response")),
    tolerance = 1e-11
  )

  # 2. Works on plain stats::glm() too
  fit_stats <- stats::glm(
    events ~ age + splines::bs(d, df = 3) + offset(log(expo)),
    family = stats::poisson(),
    data = train
  )
  fn_stats <- glm_to_r(fit_stats, map = list(age = ~ age + t), constants = list(expo = 1))
  nd2 <- data.frame(age = age_v + t_v, d = pmin(pmax(d_v, 0.2), 4.8), expo = 1)
  expect_equal(
    fn_stats(t = t_v, d = nd2$d, age = age_v),
    unname(predict(fit_stats, newdata = nd2, type = "response")),
    tolerance = 1e-11
  )

  # 3. End-to-end solve_model() parity vs sm_predict() with IR compilation
  fn_code <- glm_to_r(
    fit,
    map = list(age = ~ age + t),
    constants = list(expo = 1),
    factor_coding = "code"
  )
  ss <- state_space(c("healthy", "disabled"), c("healthy -> disabled", "disabled -> healthy"))
  port <- data.frame(age = c(38, 48, 58), sex = c(1, 2, 1))
  port_fac <- data.frame(age = c(38, 48, 58), sex = factor(c("F", "M", "F"), levels = c("F", "M")))

  m_ir <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.03,
      "disabled -> healthy" = fn_code
    )
  )
  m_pred <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.03,
      "disabled -> healthy" = sm_predict(
        fit,
        features = function(t, d, age, sex) {
          data.frame(age = age + t, d = d, sex = sex, expo = 1)
        }
      )
    )
  )

  old <- options(smkov.kernel = "generic")
  on.exit(options(old), add = TRUE)
  res_ir <- solve_model(
    m_ir,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = port,
    record_interval = 1,
    threads = 1L
  )
  res_pred <- solve_model(
    m_pred,
    "healthy",
    horizon = 3,
    steps_per_unit = 6,
    data = port_fac,
    record_interval = 1,
    threads = 1L
  )
  expect_equal(res_ir$probability, res_pred$probability, tolerance = 1e-11)
})

test_that("glm_to_r() preserves fitted cut() intervals and labels", {
  train <- data.frame(x = seq(0, 3, by = 0.5), y = c(1, 1, 1, 2, 2, 4, 4))
  fits <- list(
    stats::lm(y ~ cut(x, breaks = c(2, 0, 3, 1), include.lowest = TRUE), data = train),
    stats::lm(
      y ~ cut(x, breaks = c(2, 0, 3, 1), labels = FALSE, include.lowest = TRUE),
      data = train
    ),
    stats::lm(
      y ~ cut(x, breaks = c(0, 1, 2, 3), labels = c("low", "high", "high"), include.lowest = TRUE),
      data = train
    )
  )
  points <- data.frame(x = c(0, 0.5, 1, 1.5, 2, 2.5, 3))
  for (fit in fits) {
    expect_equal(
      glm_to_r(fit)(x = points$x),
      unname(stats::predict(fit, newdata = points)),
      tolerance = 1e-12
    )
  }
  rate <- glm_to_r(fits[[2L]])
  expect_true(all(is.na(rate(x = c(-1, 4)))))
  expect_no_error(sm_r(rate))
})

test_that("a cut() interval discarded by the fit has no fitted rate to project", {
  train <- data.frame(x = c(0.25, 0.5, 2.25, 2.5), y = c(0.1, 0.1, 0.3, 0.3))
  fit <- stats::lm(y ~ cut(x, breaks = c(0, 1, 2, 3)), data = train)
  rate <- glm_to_r(fit)
  points <- data.frame(x = c(0.75, 2.75))
  expect_equal(rate(x = points$x), unname(stats::predict(fit, newdata = points)))

  ss <- state_space(c("active", "dead"), "active -> dead")
  model <- build_model(ss, list("active -> dead" = rate))
  expect_error(
    solve_model(model, "active", 1, 4, data = data.frame(x = 1.5), device = "cpu", threads = 1L),
    "interval absent from the fitted data"
  )
})

test_that("a mapped cut() excludes unfitted intervals and preserves vector inputs", {
  train <- expand.grid(x = c(0.25, 0.5, 2.25, 2.5), age = c(1, 2))
  train$y <- ifelse(train$x < 1, 0.1, 0.3) + 0.01 * train$age
  fit <- stats::lm(y ~ cut(x, breaks = c(0, 1, 2, 3)) + age, data = train)
  rate <- glm_to_r(fit, t = "x")

  points <- data.frame(x = 0.75, age = c(1, 2))
  expect_equal(rate(t = 0.75, age = points$age), unname(stats::predict(fit, newdata = points)))
  expect_true(all(is.na(rate(t = c(1.5, 3.5), age = 1))))
  expect_no_error(sm_r(rate))
})

test_that("glm_to_r() validates unseen levels, out-of-range codes, and cut() bounds per solve", {
  set.seed(11)
  n <- 300
  train <- data.frame(
    age = runif(n, 20, 70),
    sex = factor(sample(c("F", "M"), n, replace = TRUE), levels = c("F", "M")),
    expo = 1
  )
  rate <- 0.02 * exp(0.2 * (train$sex == "M") + 0.15 * (train$age > 45))
  train$events <- stats::rpois(n, rate)
  fit <- sm_glm(
    events ~ sex + cut(age, breaks = c(20, 45, 70), include.lowest = TRUE) + offset(log(expo)),
    family = stats::poisson(),
    data = train,
    threads = 1L
  )
  ss <- state_space(c("a", "b"), "a -> b")

  fn_lvl <- glm_to_r(fit, constants = list(expo = 1), factor_coding = "level")
  m_lvl <- build_model(ss, transitions = list("a -> b" = sm_product(fn_lvl, 1)))
  expect_error(
    solve_model(m_lvl, "a", 2, 4, data = data.frame(age = c(30, 50), sex = c("F", "X"))),
    "unseen level"
  )
  expect_error(
    solve_model(m_lvl, "a", 2, 4, data = data.frame(age = c(15, 50), sex = c("F", "M"))),
    "outside fitted breaks"
  )

  fn_code <- glm_to_r(fit, constants = list(expo = 1), factor_coding = "code")
  m_code <- build_model(ss, transitions = list("a -> b" = fn_code))
  ok_data <- data.frame(age = c(20, 50, 70), sex = c(1, 2, 1))
  res_ok <- solve_model(m_code, "a", 2, 4, data = ok_data)
  expect_true(all(is.finite(res_ok$probability)))
  expect_error(
    solve_model(m_code, "a", 2, 4, data = data.frame(age = c(30, 50), sex = c(1, 3))),
    "whole numbers in 1..2"
  )
  expect_error(
    solve_model(m_code, "a", 2, 4, data = data.frame(age = c(30, 75), sex = c(1, 2))),
    "outside fitted breaks"
  )

  # With one policy per bucket the valid, longer policy sets up the plan.
  # The shorter policy must be checked when it reuses that plan.
  check_portfolio <- function(model, age, sex) {
    solve_model(
      model,
      "a",
      horizon = c(2, 1),
      steps_per_unit = 4,
      data = data.frame(age = age, sex = sex),
      batch_size = 1L,
      threads = 1L,
      device = "cpu"
    )
  }
  expect_error(check_portfolio(m_lvl, c(30, 50), c("F", "X")), "unseen level")
  expect_error(check_portfolio(m_code, c(30, 50), c(1, 3)), "whole numbers in 1..2")
  expect_error(check_portfolio(m_code, c(30, 75), c(1, 2)), "outside fitted breaks")

  prep <- sm_prepare(m_code, "a", 2, 4, data = ok_data)
  expect_error(
    solve_model(prep, data = data.frame(age = c(30, 50), sex = c(0, 2))),
    "whole numbers in 1..2"
  )
})

test_that("out-of-bounds spline knots fall back in sm_glm() and error in glm_to_r()", {
  skip_if_not_installed("splines")
  set.seed(2029L)
  n <- 5000L
  x <- stats::runif(n, 0, 1)
  df <- data.frame(x = x, y = 1.0 + 0.5 * x - 0.3 * x^2 + stats::rnorm(n, 0, 0.05))

  # N >= 4096 exercises the native spline fast path; out-of-bounds knots must
  # fall back cleanly to splines::bs() rather than silently corrupting the basis.
  form_oob <- y ~ splines::bs(x, knots = c(-0.5, 0.5), Boundary.knots = c(0, 1))
  ref_oob <- stats::glm(form_oob, data = df)
  fit_oob <- sm_glm(form_oob, data = df, threads = 2L)
  expect_identical(fit_oob$rank, ref_oob$rank)
  expect_equal(fit_oob$deviance, ref_oob$deviance, tolerance = 1e-10)
  expect_equal(unname(stats::fitted(fit_oob)), unname(stats::fitted(ref_oob)), tolerance = 1e-10)

  # Lowering out-of-bounds knots with glm_to_r() must error instead of dropping them.
  expect_error(glm_to_r(fit_oob), "strictly between boundary knots")

  # Unsorted valid interior knots lower accurately across interior and exterior points.
  form_unsorted <- y ~ splines::bs(x, knots = c(0.6, 0.3), Boundary.knots = c(0, 1))
  fit_u <- sm_glm(form_unsorted, data = df, threads = 2L)
  ref_u <- stats::glm(form_unsorted, data = df)
  expect_equal(coef(fit_u), coef(ref_u), tolerance = 1e-10)
  fn_u <- glm_to_r(fit_u)
  grid_x <- seq(-0.2, 1.2, length.out = 200L)
  expect_equal(
    fn_u(x = grid_x),
    as.numeric(suppressWarnings(stats::predict(ref_u, newdata = data.frame(x = grid_x)))),
    tolerance = 1e-12
  )
})
