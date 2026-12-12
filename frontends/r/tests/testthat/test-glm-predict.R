test_that("GLM predictions retain the requested shape without complete rows", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  ref <- stats::glm(y ~ x, data = data)
  missing_rows <- data.frame(x = c(NA_real_, NA_real_), row.names = c("a", "b"))

  for (newdata in list(data[FALSE, ], missing_rows)) {
    for (na_action in list(stats::na.pass, stats::na.omit, stats::na.exclude)) {
      expect_equal(
        stats::predict(fit, newdata, type = "terms", se.fit = TRUE, na.action = na_action),
        stats::predict(ref, newdata, type = "terms", se.fit = TRUE, na.action = na_action),
        tolerance = 1e-12
      )
    }
  }
  expect_identical(stats::predict(fit, data[FALSE, ], type = "response"), numeric(0))
})

test_that("GLM prediction expressions must match the prediction rows and fitted width", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  fit <- sm_glm(y ~ I(rep_len(x, 4)), data = data, threads = 1L)
  expect_error(
    stats::predict(fit, data[1:2, ]),
    "rep.*4 rows.*2 rows"
  )

  data$m <- I(cbind(data$x, c(0, 2, -1, 1)))
  interaction_fit <- sm_glm(y ~ m:x, data = data, threads = 1L)
  data$m <- I(cbind(data$m, data$x^2))
  expect_error(
    stats::predict(interaction_fit, data),
    "'m'.*2 columns.*3"
  )
})

test_that("GLM term predictions are uncentred in a model without an intercept", {
  # stats::predict.lm() centres the columns only when the model has an
  # intercept; without one the terms sum to the linear predictor.
  # Every level of a factor that replaces the intercept has its own column; a
  # reference-level lookup shifted the levels and read before the term's columns.
  data <- data.frame(
    y = c(1.2, 3.1, 2.4, 5.0, 4.2, 6.3, 2.2, 3.9, 0.7, 4.4, 2.9, 5.1),
    f = factor(rep(c("a", "b", "c"), 4L)),
    g = factor(rep(c("u", "v"), each = 6L)),
    x = c(0.5, 1.5, -1, 2, 0, 1, 3, -0.5, 1.2, -2, 0.3, 0.8)
  )
  for (formula in list(y ~ f + x - 1, y ~ f:x - 1, y ~ f:g - 1)) {
    fit <- sm_glm(formula, data = data, threads = 1L)
    ref <- stats::glm(formula, data = data)
    got <- stats::predict(fit, data, type = "terms", se.fit = TRUE)
    want <- stats::predict(ref, data, type = "terms", se.fit = TRUE)
    expect_equal(got$fit, want$fit, tolerance = 1e-10)
    expect_equal(got$se.fit, want$se.fit, tolerance = 1e-10)
    expect_equal(rowSums(got$fit), stats::predict(fit, data), tolerance = 1e-12)
  }
})

test_that("GLM predictions add the fit's offset argument evaluated in newdata", {
  # stats::predict.lm() evaluates `offset =` of the call in `newdata`; it was
  # dropped, so exposure-rated Poisson predictions lost log(exposure).
  data <- data.frame(y = c(2, 5, 1, 7, 3, 6), x = c(0.1, 1.2, -0.5, 2, 0.4, 1.5), e = 1:6)
  fit <- sm_glm(y ~ x, stats::poisson(), data, offset = log(e), threads = 1L)
  ref <- stats::glm(y ~ x, stats::poisson(), data, offset = log(e))
  newdata <- data.frame(x = c(0, 1, 2), e = c(10, 0.5, 3))
  for (type in c("link", "response")) {
    expect_equal(
      stats::predict(fit, newdata, type = type, se.fit = TRUE),
      stats::predict(ref, newdata, type = type, se.fit = TRUE),
      tolerance = 1e-8
    )
  }
  both <- sm_glm(y ~ x + offset(x / 10), stats::poisson(), data, offset = log(e), threads = 1L)
  ref_both <- stats::glm(y ~ x + offset(x / 10), stats::poisson(), data, offset = log(e))
  expect_equal(stats::predict(both, newdata), stats::predict(ref_both, newdata), tolerance = 1e-8)

  newdata$e[2L] <- NA
  expect_true(is.na(stats::predict(fit, newdata)[[2L]]))
  # A vector from the calling environment cannot follow `newdata`.
  exposure <- log(data$e)
  outside <- sm_glm(y ~ x, stats::poisson(), data, offset = exposure, threads = 1L)
  expect_error(stats::predict(outside, newdata), "`offset` argument.*6 values.*3 rows")
})

test_that("GLM term predictions reject invalid term positions before indexing", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  for (terms in list(0L, -1L, 2L, 1.5, NA_integer_, Inf, TRUE, 1 + 1i)) {
    expect_error(
      stats::predict(fit, data, type = "terms", terms = terms),
      "`terms`.*positions"
    )
  }
})

test_that("GLM prediction checks the fitted coefficient and QR buffer lengths", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  long_coef <- fit
  long_coef$coefficients <- c(fit$coefficients, extra = 42)
  expect_error(
    suppressWarnings(stats::predict(long_coef, data, threads = 1L)),
    "coefficient count.*design columns"
  )

  long_pivot <- fit
  long_pivot$qr$pivot <- c(fit$qr$pivot, 3L)
  expect_error(
    stats::predict(long_pivot, data, type = "terms", se.fit = TRUE, threads = 1L),
    "QR matrix and pivot dimensions.*design columns"
  )
})

test_that("GLM prediction rejects infinite values even for zero-coefficient columns", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  fit$coefficients[["x"]] <- 0
  newdata <- data.frame(x = c(1, Inf))

  expect_error(stats::predict(fit, newdata, threads = 1L), "non-finite value at row 2")
  expect_error(
    stats::predict(fit, newdata, type = "terms", threads = 1L),
    "non-finite value at row 2"
  )
})

test_that("structured SE and terms predictions match stats::predict.glm across interactions", {
  set.seed(101)
  n <- 240L
  df <- data.frame(
    x1 = rnorm(n),
    x2 = runif(n, -2, 2),
    f1 = factor(sample(c("a", "b", "c"), n, replace = TRUE)),
    f2 = factor(sample(c("u", "v"), n, replace = TRUE)),
    expo = exp(rnorm(n, 0, 0.2))
  )
  eta <- -0.4 +
    0.3 * df$x1 +
    0.25 * sin(df$x2) +
    0.2 * (df$f1 == "b") -
    0.15 * (df$f2 == "v") +
    log(df$expo)
  df$y <- stats::rpois(n, exp(eta))

  nd <- df[seq_len(40L), ]
  nd$f1 <- factor(as.character(nd$f1), levels = rev(levels(df$f1)))
  nd$x2[1:2] <- c(-2.4, 2.4)

  form <- y ~ x1 + splines::ns(x2, df = 3) * f2 + f1 * f2 + offset(log(expo))
  ctrl <- list(epsilon = 1e-12)
  fit <- sm_glm(form, family = stats::poisson(), data = df, control = ctrl, threads = 2L)
  ref <- stats::glm(form, family = stats::poisson(), data = df, control = ctrl)

  for (type in c("link", "response")) {
    got <- stats::predict(fit, newdata = nd, type = type, se.fit = TRUE, threads = 2L)
    want <- stats::predict(ref, newdata = nd, type = type, se.fit = TRUE)
    expect_equal(got$fit, want$fit, tolerance = 1e-10)
    expect_equal(got$se.fit, want$se.fit, tolerance = 1e-8)
  }

  got_t <- stats::predict(fit, newdata = nd, type = "terms", se.fit = TRUE, threads = 2L)
  want_t <- stats::predict(ref, newdata = nd, type = "terms", se.fit = TRUE)
  expect_equal(got_t$fit, want_t$fit, tolerance = 1e-10)
  expect_equal(got_t$se.fit, want_t$se.fit, tolerance = 1e-8)
})

test_that("three-variable interactions match stats::glm() in fits and predictions", {
  set.seed(31)
  n <- 400L
  df <- data.frame(
    x = stats::rnorm(n),
    z = stats::runif(n, 1, 3),
    f = factor(sample(c("a", "b", "c"), n, TRUE)),
    g = factor(sample(c("u", "v"), n, TRUE))
  )
  df$y <- stats::rpois(n, exp(0.3 + 0.2 * df$x * (df$f == "b") - 0.1 * df$z))
  nd <- df[seq_len(30L), ]
  nd$x[2L] <- NA
  ctrl <- list(epsilon = 1e-12)

  # A dense term (x:f:z), a full factor term (f:g:x without an intercept)
  # and sum contrasts, each with the fit's own model-matrix column names.
  forms <- list(y ~ x:f:z + g, y ~ 0 + f:g:x, y ~ f * g * z)
  for (form in forms) {
    contrasts <- list(f = "contr.sum")
    fit <- sm_glm(form, family = stats::poisson(), data = df, control = ctrl, contrasts = contrasts)
    ref <- stats::glm(
      form,
      family = stats::poisson(),
      data = df,
      control = ctrl,
      contrasts = contrasts
    )
    expect_identical(names(stats::coef(fit)), names(stats::coef(ref)))
    expect_equal(stats::coef(fit), stats::coef(ref), tolerance = 1e-8)
    got <- stats::predict(fit, newdata = nd, type = "link", na.action = stats::na.exclude)
    want <- stats::predict(ref, newdata = nd, type = "link", na.action = stats::na.exclude)
    expect_equal(got, want, tolerance = 1e-8)
  }
})

test_that("GLM term predictions are centred at unweighted column means", {
  # stats::predict.lm() uses plain column means, also when the fit has weights
  # or rows with zero weight. Weighted means shifted every centred term.
  set.seed(8)
  n <- 90L
  data <- data.frame(
    x = stats::rnorm(n),
    z = stats::runif(n),
    f = factor(sample(c("a", "b", "c"), n, TRUE)),
    g = factor(sample(c("u", "v"), n, TRUE)),
    w = c(0, stats::runif(n - 1L, 0, 4))
  )
  data$y <- data$x + (data$f == "b") + stats::rnorm(n)
  data$hits <- stats::rpois(n, 5)
  data$misses <- stats::rpois(n, 9)
  expect_terms <- function(fit, ref) {
    got <- stats::predict(fit, data, type = "terms", se.fit = TRUE)
    # stats warns that rows with zero weight do not enter the dispersion.
    want <- suppressWarnings(stats::predict(ref, data, type = "terms", se.fit = TRUE))
    expect_equal(got$fit, want$fit, tolerance = 1e-9)
    expect_equal(got$se.fit, want$se.fit, tolerance = 1e-8)
  }
  form <- y ~ x * z + f * x + f * g
  expect_terms(
    sm_glm(form, data = data, weights = w, threads = 1L),
    stats::glm(form, data = data, weights = w)
  )
  # The trials of a two-column response are weights of the fit.
  form <- cbind(hits, misses) ~ x + f
  ctrl <- list(epsilon = 1e-12)
  expect_terms(
    sm_glm(form, stats::binomial(), data, control = ctrl, threads = 1L),
    stats::glm(form, stats::binomial(), data, control = ctrl)
  )
})

test_that("a GLM without residual degrees of freedom has no standard errors", {
  # The dispersion is unknown. It was taken as 1, which gave finite errors.
  data <- data.frame(y = c(1, 4), x = c(0, 1))
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  ref <- stats::glm(y ~ x, data = data)
  for (type in c("link", "response", "terms")) {
    got <- stats::predict(fit, data, type = type, se.fit = TRUE)
    want <- stats::predict(ref, data, type = type, se.fit = TRUE)
    expect_equal(got, want, tolerance = 1e-12)
    expect_true(all(is.nan(got$se.fit)))
  }
  expect_equal(stats::vcov(fit), stats::vcov(ref))
  expect_equal(stats::coef(summary(fit)), stats::coef(summary(ref)), tolerance = 1e-12)
  expect_equal(
    stats::predict(fit, data, se.fit = TRUE, dispersion = 2)$se.fit,
    stats::predict(ref, data, se.fit = TRUE, dispersion = 2)$se.fit,
    tolerance = 1e-12
  )
})

test_that("GLM training predictions keep the rows that na.exclude left out", {
  data <- data.frame(y = c(2, 5, 1, 7, 3, 6), x = c(0.1, NA, -0.5, 2, 0.4, 1.5))
  for (action in list(stats::na.exclude, stats::na.omit)) {
    fit <- sm_glm(y ~ x, stats::poisson(), data, na.action = action, threads = 1L)
    ref <- stats::glm(y ~ x, stats::poisson(), data, na.action = action)
    for (type in c("link", "response")) {
      expect_equal(
        unname(stats::predict(fit, type = type)),
        unname(stats::predict(ref, type = type)),
        tolerance = 1e-7
      )
    }
  }
})

test_that("predictions from a stored model frame use the fitted rows", {
  # The frame holds the column `log(x)`, not `x`. The expression was evaluated
  # again, which failed or read an `x` from the workspace.
  data <- data.frame(
    y = c(2, 5, 1, 7, 3, 6, 4, NA, 2, 8),
    x = c(0.6, 1.2, 0.5, 2, 0.4, 1.5, 3, 1, 2.5, 0.9),
    f = rep(c("a", "b"), 5L),
    e = seq_len(10L)
  )
  formulas <- list(
    y ~ log(x) + f,
    y ~ poly(x, 2) + offset(log(e)),
    y ~ scale(x) * f,
    y ~ f + offset(x / 10) - 1
  )
  for (formula in formulas) {
    fit <- sm_glm(
      formula,
      stats::quasipoisson(),
      data,
      offset = log(e),
      na.action = stats::na.exclude,
      control = list(epsilon = 1e-14, maxit = 50),
      model = TRUE,
      threads = 1L
    )
    ref <- stats::glm(
      formula,
      stats::quasipoisson(),
      data,
      offset = log(e),
      na.action = stats::na.exclude,
      control = list(epsilon = 1e-14, maxit = 50)
    )
    expect_identical(names(stats::coef(fit)), names(stats::coef(ref)))
    for (type in c("link", "response", "terms")) {
      expect_equal(
        stats::predict(fit, type = type, se.fit = TRUE),
        stats::predict(ref, type = type, se.fit = TRUE),
        tolerance = 1e-7
      )
    }
    expect_equal(
      stats::predict(fit, type = "terms", terms = attr(stats::terms(ref), "term.labels")[1L]),
      stats::predict(ref, type = "terms", terms = attr(stats::terms(ref), "term.labels")[1L]),
      tolerance = 1e-7
    )
  }
})

test_that("a matrix predictor with one column is named as in stats::glm()", {
  data <- data.frame(y = c(1, 4, 2, 6, 3, 8), x = c(1, 3, 2, 5, 4, 7), f = rep(c("a", "b"), 3L))
  data$m <- matrix(c(2, 1, 4, 3, 7, 5), 6L, 1L, dimnames = list(NULL, "q"))
  formula <- y ~ scale(x) + m:f
  fit <- sm_glm(formula, data = data, threads = 1L)
  ref <- stats::glm(formula, data = data)
  expect_equal(stats::coef(fit), stats::coef(ref), tolerance = 1e-10)
})

test_that("text for a numeric predictor is an error, as in stats::glm()", {
  train <- data.frame(x = c(1, 2, 3, 4, 5), y = c(2, 3, 5, 4, 8))
  fit <- sm_glm(y ~ x, poisson(), train, threads = 1L)
  reference <- stats::glm(y ~ x, poisson(), train)
  for (x in list(c("10", "20"), factor(c("10", "20")))) {
    expect_error(suppressWarnings(stats::predict(reference, data.frame(x = x))))
    expect_error(predict(fit, data.frame(x = x)), "'x' was numeric in the fit")
  }
  expect_equal(
    unname(predict(fit, data.frame(x = 2:3))),
    unname(predict(reference, data.frame(x = 2:3))),
    tolerance = 1e-8
  )
})

test_that("predict() follows an na.action of the user", {
  train <- data.frame(x = c(1, 2, 3, 4, 5), y = c(2, 3, 5, 4, 8))
  fit <- sm_glm(y ~ x, poisson(), train, threads = 1L)
  reference <- stats::glm(y ~ x, poisson(), train)
  new <- data.frame(x = c(1, NA, 3))
  drop <- function(object, ...) stats::na.omit(object)
  keep <- function(object, ...) object
  for (action in list(drop, keep)) {
    expect_equal(
      unname(predict(fit, new, na.action = action)),
      unname(predict(reference, new, na.action = action)),
      tolerance = 1e-8
    )
  }
  expect_error(
    predict(fit, new, na.action = function(object, ...) object[1:0, , drop = FALSE]),
    "keep or drop all rows"
  )
})

test_that("sm_glm() names an unknown GPU mode instead of ignoring it", {
  train <- data.frame(x = c(1, 2, 3, 4, 5), y = c(2, 3, 5, 4, 8))
  expect_error(sm_glm(y ~ x, poisson(), train, device = "gpu:7"), "gpu:7")
})
