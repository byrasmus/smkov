test_that("formula GLM keeps observation starts aligned with selected rows", {
  data <- data.frame(
    x = c(-2, -1.5, -1, NA, 0, 0.5, 1, 2),
    y = c(1, 5, 2, 6, 4, 9, 13, 14),
    initial_eta = c(1, 0.1, 2, 0.2, 3, NA, 4, 0.4)
  )
  data$initial_mu <- exp(data$initial_eta)
  take <- c(8L, 4L, 7L, 2L, 6L, 8L)
  kept <- c(8L, 7L, 2L, 8L)
  control <- list(maxit = 1L)
  manual <- sm_glm.fit(
    cbind(1, data$x[kept]),
    data$y[kept],
    etastart = data$initial_eta[kept],
    family = stats::poisson(),
    control = control,
    compress = "off",
    device = "cpu",
    threads = 1L
  )

  eta <- sm_glm(
    y ~ x,
    data = data,
    subset = take,
    etastart = initial_eta,
    family = stats::poisson(),
    control = control,
    compress = "off",
    device = "cpu",
    threads = 1L,
    na.action = stats::na.exclude,
    model = TRUE,
    x = TRUE
  )
  mu <- sm_glm(
    y ~ x,
    data = data,
    subset = take,
    mustart = initial_mu,
    family = stats::poisson(),
    control = control,
    compress = "off",
    device = "cpu",
    threads = 1L
  )
  expect_equal(unname(coef(eta)), unname(manual$coefficients), tolerance = 1e-12)
  expect_equal(unname(coef(mu)), unname(manual$coefficients), tolerance = 1e-12)
  expect_identical(eta$model$y, data$y[kept])
  expect_identical(unname(eta$x[, "x"]), data$x[kept])
  expect_identical(as.integer(eta$na.action), c(2L, 5L))

  expect_error(
    sm_glm(y ~ x, data = data, subset = take, etastart = 0, threads = 1L),
    "`etastart` must have one value per observation",
    fixed = TRUE
  )
})

test_that("matrix GLM fits require one response, weight, offset, and start per row", {
  design <- cbind(1, c(-1, 0, 1, 2))
  response <- c(2, 5, 8, 11)
  withr::local_options(smkov.gpu_fallback = FALSE)

  for (device in c("cpu", "gpu")) {
    for (argument in c("y", "weights", "offset", "etastart", "mustart")) {
      args <- list(x = design, y = response, threads = 1L, device = device)
      args[[argument]] <- c(response, 99)
      expect_error(do.call(sm_glm.fit, args), sprintf("`%s` must have", argument), fixed = TRUE)
    }
  }

  expect_error(
    sm_glm.fit(
      design,
      cbind(response, 1),
      weights = c(1, 2),
      family = stats::binomial(),
      device = "cpu",
      threads = 1L
    ),
    "`weights` must have",
    fixed = TRUE
  )
})

test_that("matrix GLM diagnoses a missing predictor before fitting", {
  design <- cbind(c(1, NA, 1), c(0, 1, 2))
  expect_error(sm_glm.fit(design, c(2, 5, 8), device = "cpu", threads = 1L), "non-finite")
})

test_that("formula GLM forwards named iteration controls supplied through dots", {
  data <- data.frame(x = seq(-2, 2, length.out = 8), y = c(1, 5, 2, 6, 4, 9, 13, 14))
  expected <- sm_glm(
    y ~ x,
    data = data,
    family = stats::poisson(),
    control = list(epsilon = 1e-9, maxit = 1L),
    device = "cpu",
    threads = 1L
  )
  actual <- sm_glm(
    y ~ x,
    data = data,
    family = stats::poisson(),
    control = list(epsilon = 1e-9),
    maxit = 1L,
    device = "cpu",
    threads = 1L
  )
  expect_identical(actual$iter, 1L)
  expect_identical(coef(actual), coef(expected))
})

test_that("GLM rejects ambiguous or unsupported fitting controls", {
  data <- data.frame(x = c(-1, 0, 1), y = c(2, 5, 8))
  expect_error(sm_glm(y ~ x, data = data, method = "other", threads = 1L), "`method`.*sm_glm.fit")
  expect_error(
    sm_glm(y ~ x, data = data, max_it = 1L, threads = 1L),
    "Unsupported GLM control.*max_it"
  )
  expect_error(
    sm_glm(y ~ x, data = data, control = list(maxit = 2L), maxit = 1L, threads = 1L),
    "Specify GLM control.*maxit.*once"
  )
  expect_error(
    sm_glm.fit(cbind(1, data$x), data$y, control = list(maxit = 1.5), threads = 1L),
    "`control\\$maxit` must be a positive integer"
  )
  # Invalid thread counts were silently clamped to one thread.
  fit <- sm_glm(y ~ x, data = data, threads = 1L)
  for (threads in list(0L, -2, 1.5, NA)) {
    expect_error(sm_glm(y ~ x, data = data, threads = threads), "`threads` must be")
    expect_error(predict(fit, data, threads = threads), "`threads` must be")
  }
})

test_that("GLM trace reports accepted IRLS steps without changing the fit", {
  withr::local_options(smkov.gpu_fallback = FALSE)
  x <- seq(-1, 1, length.out = 32L)
  y <- rep(c(1, 3, 2, 5), times = 8L) + as.integer(x > 0)
  fit <- function(device, trace) {
    sm_glm.fit(
      cbind(1, x),
      y,
      family = stats::poisson(),
      control = list(trace = trace),
      device = device,
      threads = 1L
    )
  }

  devices <- "cpu"
  if (has_fp64_test_gpu()) {
    devices <- c(devices, "gpu")
  }
  for (device in devices) {
    expect_output(quiet <- fit(device, FALSE), NA)
    expect_output(traced <- fit(device, TRUE), "IRLS iteration 1, deviance", fixed = TRUE)
    expect_identical(traced$used_gpu, device == "gpu")
    expect_identical(traced$coefficients, quiet$coefficients)
    expect_identical(traced$deviance, quiet$deviance)
  }
})

test_that("GLM design terms resolve expressions containing integer literals", {
  data <- data.frame(y = c(1, 4, 2, 6), x = seq_len(4L))
  formula <- y ~ I(x^2L)
  fit <- sm_glm(formula, data = data, threads = 1L)
  ref <- stats::glm(formula, data = data)

  expect_equal(stats::coef(fit), stats::coef(ref), tolerance = 1e-12)
  expect_equal(stats::predict(fit, data), stats::predict(ref, data), tolerance = 1e-12)
  for (object in list(fit, ref)) {
    predict_response <- glm_to_r(object)
    expect_equal(
      predict_response(x = data$x),
      unname(stats::predict(ref, data, type = "response")),
      tolerance = 1e-12
    )
  }
})

test_that("GLM fits drop factor levels without rows, like stats::glm()", {
  # An unused level gave an NA coefficient and was accepted by predict().
  data <- data.frame(
    y = c(2, 5, 1, 7, 3, 6, 4, 2),
    f = factor(c("a", "b", "c", "a", "b", "c", "a", "unused")),
    x = c(0.1, 1.2, -0.5, 2, 0.4, 1.5, 0.3, -1)
  )
  rows <- data$f != "unused"
  fit <- sm_glm(y ~ f + x, stats::poisson(), data, subset = rows, threads = 1L)
  ref <- stats::glm(y ~ f + x, stats::poisson(), data, subset = rows)
  expect_equal(coef(fit), coef(ref), tolerance = 1e-10)
  expect_identical(fit$xlevels, ref$xlevels)
  expect_equal(
    stats::predict(fit, data[1:3, ]),
    stats::predict(ref, data[1:3, ]),
    tolerance = 1e-10
  )
  expect_error(stats::predict(fit, data[8L, ]), "new level 'unused'")
})

test_that("GLM coefficients are named after the contrast columns, like stats::glm()", {
  set.seed(71)
  df <- data.frame(
    f = factor(rep(letters[1:4], 15)),
    o = factor(rep(1:4, each = 15), ordered = TRUE),
    x = runif(60)
  )
  df$y <- as.integer(df$f) + 0.5 * as.integer(df$o) + df$x + rnorm(60, sd = 0.1)
  named <- matrix(
    c(1, 0, 0, -1, 0, 1, 0, -1, 0, 0, 1, -1),
    4,
    dimnames = list(NULL, c("A", "B", "C"))
  )
  indicator <- rbind(0, diag(3))
  halves <- matrix(c(-1, -1, 1, 1)) # fewer columns than levels allow
  for (contrast in list(NULL, named, indicator, halves, "contr.SAS", contr.treatment)) {
    contrasts <- if (!is.null(contrast)) list(f = contrast)
    ref <- stats::glm(y ~ f * o + f:x, data = df, contrasts = contrasts)
    fit <- sm_glm(y ~ f * o + f:x, data = df, contrasts = contrasts)
    expect_equal(coef(fit), coef(ref), tolerance = 1e-8)
    expect_equal(fit$contrasts, ref$contrasts)
  }
})

test_that("power links keep the exponent that stats::power() rounds in the link name", {
  x <- seq(1, 2, length.out = 60)
  df <- data.frame(x = x, y = (1 + x)^3 + 0.05 * sin(40 * x))
  family <- stats::gaussian(stats::power(1 / 3))
  ctrl <- list(epsilon = 1e-14, maxit = 100)
  ref <- stats::glm(y ~ x, family, df, start = c(1, 1), control = ctrl)
  fit <- sm_glm(y ~ x, family, df, start = c(1, 1), control = ctrl)
  expect_equal(coef(fit), coef(ref), tolerance = 1e-9)
  expect_equal(predict(fit, df, type = "response"), fitted(ref), tolerance = 1e-9)
  expect_equal(glm_to_r(ref)(x = df$x), unname(fitted(ref)), tolerance = 1e-12)
})
test_that("the native GLM rejects nonfinite observation starts", {
  design <- cbind(1, c(-1, 0, 1))
  response <- c(2, 5, 8)
  expect_error(
    sm_glm.fit(design, response, etastart = c(0, NaN, 1), device = "cpu", threads = 1L),
    "`etastart` must be finite",
    fixed = TRUE
  )
  expect_error(
    sm_glm.fit(design, response, mustart = c(2, 5, Inf), device = "cpu", threads = 1L),
    "`mustart` must be finite",
    fixed = TRUE
  )
})

test_that("an na.action that keeps missing rows is an error, as in stats::glm()", {
  data <- data.frame(x = c(1, 2, NA, 4, 5), y = c(1, 3, 2, 5, 4))
  for (keeps in list(stats::na.pass, "na.pass", function(object, ...) object)) {
    expect_error(
      sm_glm(y ~ x, data = data, na.action = keeps, threads = 1L),
      "`na.action` must be na.omit, na.exclude or na.fail",
      fixed = TRUE
    )
  }
  omitted <- sm_glm(y ~ x, data = data, na.action = "na.omit", threads = 1L)
  expect_equal(coef(omitted), coef(stats::glm(y ~ x, data = data)), tolerance = 1e-12)
  # Without missing values there is nothing to act on.
  complete <- data[-3, ]
  kept <- sm_glm(y ~ x, data = complete, na.action = stats::na.pass, threads = 1L)
  expect_equal(coef(kept), coef(omitted), tolerance = 1e-12)
})

test_that("sm_glm.fit() finds the intercept in every column", {
  x <- c(1, 2, 3, 4, 5)
  y <- c(1, 3, 2, 5, 4)
  for (design in list(cbind(1, x), cbind(x, 1), cbind(x, 1, x^2))) {
    fit <- sm_glm.fit(design, y, threads = 1L, device = "cpu")
    ref <- stats::glm.fit(design, y)
    expect_equal(fit$null.deviance, ref$null.deviance, tolerance = 1e-12)
    expect_identical(as.numeric(fit$df.null), as.numeric(ref$df.null))
    expect_equal(unname(fit$coefficients), unname(ref$coefficients), tolerance = 1e-10)
  }
})

test_that("sm_glm.fit() warns when it does not converge", {
  x <- seq(-2, 2, length.out = 40)
  y <- round(exp(1 + x) + 2)
  expect_warning(
    sm_glm.fit(
      cbind(1, x),
      y,
      family = stats::poisson(),
      control = list(maxit = 2, epsilon = 1e-14),
      threads = 1L,
      device = "cpu"
    ),
    "sm_glm.fit(): algorithm did not converge in 2 iterations",
    fixed = TRUE
  )
})

test_that("a weighted binomial has the AIC of stats::glm() with and without fitted values", {
  n <- 300
  x <- seq(-1, 1, length.out = n)
  size <- rep(1:5, length.out = n)
  events <- pmin(size, floor(size * stats::plogis(0.8 * x) + 0.5 + 0.4 * sin(seq_len(n))))
  df <- data.frame(x = x, share = pmax(events, 0) / size, size = size)
  ref <- stats::glm(share ~ x, stats::binomial(), df, weights = size)
  for (keep in c(TRUE, FALSE)) {
    fit <- sm_glm(
      share ~ x,
      stats::binomial(),
      df,
      weights = size,
      keep_fitted = keep,
      threads = 1L
    )
    expect_equal(fit$aic, ref$aic, tolerance = 1e-9)
  }
})
