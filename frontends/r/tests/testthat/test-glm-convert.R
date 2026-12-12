# as_sm_glm(): fits from stats::glm() predicted by the engine. The reference is
# stats::predict.glm() on the same fit, so the numbers differ by rounding only.
convert_data <- function(n = 60L, seed = 4L) {
  set.seed(seed)
  data <- data.frame(
    x = runif(n, 1, 5),
    z = rnorm(n),
    f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c", "unused")),
    g = sample(c("u", "v"), n, TRUE),
    o = factor(sample(c("low", "mid", "high"), n, TRUE), c("low", "mid", "high"), ordered = TRUE),
    l = sample(c(TRUE, FALSE), n, TRUE),
    e = runif(n, 0.5, 2),
    w = sample(c(0, 1, 2.5), n, TRUE)
  )
  data$m <- cbind(first = rnorm(n), second = rnorm(n))
  data$y <- rpois(n, exp(0.2 * data$x + 0.1 * data$z)) + 1
  data$p <- rbinom(n, 1, 0.5)
  data
}

expect_same_predictions <- function(fit, newdata, types = c("link", "response", "terms")) {
  label <- deparse1(stats::formula(fit))
  fast <- as_sm_glm(fit, keep_fitted = FALSE)
  quiet <- function(expr) {
    withCallingHandlers(expr, warning = function(w) {
      if (grepl("rank-deficient|zero weight", conditionMessage(w))) {
        invokeRestart("muffleWarning")
      }
    })
  }
  for (type in types) {
    want <- quiet(stats::predict(fit, newdata, type = type, se.fit = TRUE))
    got <- quiet(stats::predict(fast, newdata, type = type, se.fit = TRUE, threads = 2L))
    attr(want$fit, "non-estim") <- NULL
    expect_equal(got, want, tolerance = 1e-9, info = paste(label, type))
    alone <- quiet(stats::predict(fast, newdata, type = type, threads = 1L))
    expect_equal(alone, want$fit, tolerance = 1e-9, info = paste(label, type, "without errors"))
  }
  invisible(fast)
}

test_that("converted fits predict as stats::glm() for every kind of term", {
  data <- convert_data()
  newdata <- convert_data(23L, 9L)
  newdata$f <- factor(as.character(newdata$f), levels = c("c", "a", "b"))
  formulas <- list(
    y ~ x,
    y ~ x + f + g + l,
    y ~ o + z,
    y ~ f - 1,
    y ~ x:f + f:g - 1,
    y ~ x * f + z:x + l:z,
    y ~ f * g * z,
    y ~ o:g:l,
    y ~ m + m:x + m:f,
    y ~ log(x) + I(z^2) + sqrt(e),
    y ~ poly(x, 3) + poly(z, 2, raw = TRUE),
    y ~ splines::ns(x, 3) * g + splines::bs(z, df = 4, Boundary.knots = c(-6, 6)),
    y ~ scale(x) + scale(m),
    y ~ cut(x, c(0, 2, 3, 6)) + factor(l),
    y ~ cbind(x, z) + offset(log(e)),
    y ~ x + offset(e) + offset(z / 10)
  )
  for (formula in formulas) {
    expect_same_predictions(
      stats::glm(formula, stats::quasipoisson(), data, offset = log(e)),
      newdata
    )
  }
  constant <- stats::glm(y ~ 1, stats::poisson(), data)
  expect_equal(
    stats::predict(as_sm_glm(constant), newdata, type = "response"),
    stats::predict(constant, newdata, type = "response"),
    tolerance = 1e-12
  )
})

test_that("a generated rate keeps a constant offset and rejects one per training row", {
  set.seed(1)
  data <- data.frame(x = stats::runif(80))
  data$y <- stats::rpois(80, exp(1 + data$x))
  newdata <- data.frame(x = c(0.1, 0.9))
  rate_of <- function(formula, ...) {
    fit <- stats::glm(formula, stats::poisson(), data)
    list(
      rate = suppressMessages(glm_to_r(fit, ...))(newdata$x),
      expected = exp(stats::coef(fit)[[1L]] + stats::coef(fit)[[2L]] * newdata$x)
    )
  }
  doubled <- rate_of(y ~ x + offset(rep(log(2), 80)))
  expect_equal(doubled$rate, 2 * doubled$expected, tolerance = 1e-14)
  expect_error(rate_of(y ~ x + offset(seq(0, 1, length.out = 80))), "one finite number")
  for (offset in list(NA_real_, NaN, Inf, c(1, 2), numeric())) {
    expect_error(rate_of(y ~ x, offset = offset), "`offset` must be one finite number")
  }
})

test_that("converted fits keep the family, weights, contrasts and dispersion", {
  data <- convert_data()
  newdata <- convert_data(11L, 2L)
  fits <- list(
    stats::glm(y ~ x + f, stats::gaussian(), data, weights = w),
    stats::glm(y ~ x + f, stats::Gamma("log"), data),
    stats::glm(y ~ x, stats::inverse.gaussian("log"), data),
    stats::glm(y ~ x + f, stats::poisson("sqrt"), data),
    stats::glm(y ~ x, stats::quasi(link = "log", variance = "mu"), data),
    stats::glm(cbind(p, 2 - p) ~ x + g, stats::quasibinomial("cloglog"), data),
    stats::glm(p ~ x + g, stats::binomial("probit"), data, subset = x > 1.5),
    stats::glm(
      y ~ f + o + l,
      stats::poisson(),
      data,
      contrasts = list(f = "contr.sum", o = stats::contr.helmert(3), l = "contr.sum")
    )
  )
  for (fit in fits) {
    fast <- expect_same_predictions(fit, newdata)
    # stats warns that rows with zero weight do not count in the dispersion
    expect_equal(stats::vcov(fast), suppressWarnings(stats::vcov(fit)), tolerance = 1e-9)
    expect_equal(
      summary(fast)$coefficients,
      suppressWarnings(summary(fit)$coefficients),
      tolerance = 1e-9
    )
    expect_equal(c(stats::logLik(fast)), c(stats::logLik(fit)), tolerance = 1e-12)
    expect_identical(attr(stats::logLik(fast), "df"), as.integer(attr(stats::logLik(fit), "df")))
    expect_equal(stats::nobs(fast), stats::nobs(fit))
  }
  # the contrasts of the fit count, not those of the session
  withr::with_options(
    list(contrasts = c("contr.sum", "contr.helmert")),
    expect_same_predictions(fits[[2L]], newdata)
  )
})

test_that("converted fits handle aliased, saturated and wide designs", {
  data <- convert_data()
  data$x2 <- 2 * data$x
  newdata <- convert_data(7L, 3L)
  newdata$x2 <- 2 * newdata$x
  expect_same_predictions(stats::glm(y ~ x + x2 + f, data = data), newdata)

  saturated <- stats::glm(y ~ x + z, data = data[1:3, ])
  expect_same_predictions(saturated, newdata)
  expect_true(all(is.nan(stats::predict(as_sm_glm(saturated), newdata, se.fit = TRUE)$se.fit)))
  # fewer rows than coefficients: the stored QR decomposition is not square
  wide <- stats::glm(y ~ x + z + e + w + m, data = data[1:4, ])
  expect_same_predictions(wide, newdata, c("link", "response"))
})

test_that("converted fits treat missing and new values in newdata as stats::glm()", {
  data <- convert_data()
  fit <- stats::glm(y ~ x + f + l, stats::poisson(), data)
  fast <- as_sm_glm(fit)
  newdata <- convert_data(6L, 5L)
  newdata$x[2L] <- NA
  newdata$f[4L] <- NA
  newdata$l[5L] <- NA
  for (na_action in list(stats::na.pass, stats::na.omit, stats::na.exclude)) {
    expect_equal(
      stats::predict(fast, newdata, se.fit = TRUE, na.action = na_action),
      stats::predict(fit, newdata, se.fit = TRUE, na.action = na_action),
      tolerance = 1e-10
    )
  }
  newdata$f <- factor("new")
  expect_error(stats::predict(fast, newdata), "'f' has new level 'new'")
})

test_that("converted fits give training predictions when the vectors are kept", {
  data <- convert_data()
  data$y[7L] <- NA
  fit <- stats::glm(y ~ log(x), stats::poisson(), data, na.action = stats::na.exclude)
  fast <- as_sm_glm(fit)
  expect_equal(stats::predict(fast), stats::predict(fit))
  expect_equal(stats::residuals(fast, "response"), stats::residuals(fit, "response"))
  small <- as_sm_glm(fit, keep_fitted = FALSE)
  expect_error(stats::predict(small), "newdata")
  expect_identical(as_sm_glm(small), small)
})

test_that("the size of a converted fit does not grow with the data", {
  size <- function(n) {
    fit <- stats::glm(y ~ x + f, stats::poisson(), convert_data(n))
    as.numeric(object.size(as_sm_glm(fit, keep_fitted = FALSE)))
  }
  expect_equal(size(5000L), size(50L), tolerance = 0.01)
})

test_that("converted fits work without the model frame except for centred terms", {
  data <- convert_data()
  newdata <- convert_data(9L, 6L)
  fit <- stats::glm(y ~ m + cbind(x, z) + f, stats::poisson(), data, model = FALSE)
  fast <- as_sm_glm(fit)
  expect_equal(
    stats::predict(fast, newdata, se.fit = TRUE),
    stats::predict(fit, newdata, se.fit = TRUE),
    tolerance = 1e-10
  )
  expect_error(stats::predict(fast, newdata, type = "terms"), "model = TRUE")
  expect_same_predictions(stats::glm(y ~ x + f - 1, data = data, model = FALSE), newdata)
  expect_same_predictions(stats::glm(y ~ x + f, data = data, model = FALSE, x = TRUE), newdata)
  # the columns of `m` cannot be named from an interaction alone
  expect_error(
    as_sm_glm(stats::glm(y ~ x:m, data = data, model = FALSE)),
    "match the coefficients.*model = TRUE"
  )
})

test_that("converted fits call functions of the formula's environment", {
  data <- convert_data()
  make <- function() {
    half <- function(v) v / 2
    stats::glm(y ~ half(x), stats::poisson(), data)
  }
  expect_same_predictions(make(), convert_data(5L, 8L))
})

test_that("converted fits predict in the engine without a model matrix", {
  data <- convert_data()
  fast <- as_sm_glm(stats::glm(y ~ x * f, stats::poisson(), data))
  calls <- 0L
  engine <- smkov:::.sm_glm_predict_cpp
  testthat::local_mocked_bindings(
    .sm_glm_predict_cpp = function(...) {
      calls <<- calls + 1L
      engine(...)
    },
    .package = "smkov"
  )
  stats::predict(fast, data)
  expect_identical(calls, 1L)
})

test_that("converted fits project the same rates", {
  data <- convert_data()
  fit <- stats::glm(y ~ x + f + offset(log(e)), stats::poisson(), data)
  expect_identical(
    glm_to_r(as_sm_glm(fit), constants = list(e = 1), source = TRUE),
    glm_to_r(fit, constants = list(e = 1), source = TRUE)
  )
})

test_that("negative binomial fits are converted", {
  skip_if_not_installed("MASS")
  data <- convert_data()
  newdata <- convert_data(9L, 6L)
  fit <- suppressWarnings(MASS::glm.nb(y ~ x + f, data = data))
  fast <- expect_same_predictions(fit, newdata)
  expect_equal(c(stats::logLik(fast)), c(stats::logLik(fit)), tolerance = 1e-10)
  expect_equal(stats::vcov(fast), stats::vcov(fit), tolerance = 1e-9)
  fixed <- stats::glm(y ~ x + f, MASS::negative.binomial(2), data)
  fast <- expect_same_predictions(fixed, newdata)
  expect_equal(summary(fast)$coefficients, summary(fixed)$coefficients, tolerance = 1e-9)
})

test_that("as_sm_glm() names what it cannot convert", {
  data <- convert_data()
  expect_error(as_sm_glm(stats::lm(y ~ x, data)), "glm\\(family = gaussian\\(\\)\\)")
  other <- stats::glm(y ~ x, data = data)
  class(other) <- c("gam", "glm", "lm")
  expect_error(as_sm_glm(other), "class 'gam', 'glm', 'lm'")
  expect_error(as_sm_glm(1), "class 'numeric'")
  data$day <- as.Date("2026-01-01") + seq_len(nrow(data))
  expect_error(as_sm_glm(stats::glm(y ~ day, data = data)), "'day' is of another type")
  expect_error(as_sm_glm(stats::glm(y ~ 0 + offset(x), data = data)), "at least one coefficient")
  stripped <- stats::glm(y ~ x, data = data)
  stripped$qr <- NULL
  expect_error(as_sm_glm(stripped), "no `qr` component")
  expect_error(as_sm_glm(stats::glm(y ~ x, data = data), keep_fitted = NA), "keep_fitted")
})

test_that("column means of a large model matrix are summed over all chunks of rows", {
  # more than 2^20 cells, so the model matrix is built in two parts
  n <- 12000L
  rows <- data.frame(x = (1:n)^2 / n^2, group = factor(rep_len(1:100, n)))
  rows$y <- sin(1:n) + rows$x
  fit <- stats::glm(y ~ x + group, data = rows)
  new <- rows[c(1L, 57L, n), ]
  expected <- stats::predict(fit, new, type = "terms")
  got <- predict(as_sm_glm(fit), new, type = "terms", threads = 1L)
  expect_lt(max(abs(got - expected)), 1e-12)
  expect_equal(attr(got, "constant"), attr(expected, "constant"), tolerance = 1e-12)
})
