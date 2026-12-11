test_that("adaptive streaming TSQR matches stats::glm on severely ill-conditioned designs", {
  set.seed(707)
  n <- 1000L
  a <- stats::rnorm(n)
  u <- stats::rnorm(n)
  eps <- 1e-8
  df <- data.frame(
    x1 = a,
    x2 = a + eps * u,
    xv = stats::runif(n, 0, 1)
  )
  df$y_g <- 1.2 + 0.5 * a + 0.1 * u + stats::rnorm(n, 0, 0.05)
  df$y_p <- stats::rpois(n, exp(-0.3 + 0.4 * a + 0.25 * u))
  df$y_v <- 0.5 + 1.0 * df$xv - 2.0 * df$xv^2 + 0.3 * df$xv^5 - 0.1 * df$xv^10

  # Near-collinear design (kappa(X) ~ 1e8, kappa(H) ~ 1e16): normal equations collapse to rank 2.
  ref_g <- stats::glm(y_g ~ x1 + x2, stats::gaussian(), df)
  fit_g <- sm_glm(y_g ~ x1 + x2, stats::gaussian(), df, threads = 2L)
  expect_identical(fit_g$rank, 3L)
  expect_equal(coef(fit_g), coef(ref_g), tolerance = 1e-5)
  expect_equal(fit_g$deviance, ref_g$deviance, tolerance = 1e-8)
  # Exact kappa = 1 basis-invariant oracle on span(1, a, u) == span(1, x1, x2).
  ref_orth <- stats::glm(y_g ~ a + u, stats::gaussian(), data.frame(y_g = df$y_g, a = a, u = u))
  expect_equal(
    predict(fit_g, df[1:20, ], se.fit = TRUE)$se.fit,
    stats::predict(ref_orth, data.frame(a = a[1:20], u = u[1:20]), se.fit = TRUE)$se.fit,
    tolerance = 1e-5
  )

  ref_p <- stats::glm(y_p ~ x1 + x2, stats::poisson(), df)
  fit_p <- sm_glm(y_p ~ x1 + x2, stats::poisson(), df, threads = 2L)
  expect_true(fit_p$converged)
  expect_identical(fit_p$rank, 3L)
  expect_equal(coef(fit_p), coef(ref_p), tolerance = 1e-5)
  expect_equal(fit_p$deviance, ref_p$deviance, tolerance = 1e-8)

  # Raw degree-10 Vandermonde polynomial (kappa(X) ~ 1e7).
  f_v <- y_v ~ xv +
    I(xv^2) +
    I(xv^3) +
    I(xv^4) +
    I(xv^5) +
    I(xv^6) +
    I(xv^7) +
    I(xv^8) +
    I(xv^9) +
    I(xv^10)
  ref_v <- stats::glm(f_v, stats::gaussian(), df)
  fit_v <- sm_glm(f_v, stats::gaussian(), df, threads = 2L)
  expect_identical(fit_v$rank, 11L)
  expect_equal(coef(fit_v), coef(ref_v), tolerance = 1e-4)
  expect_lt(fit_v$deviance, 1e-16)
})

test_that("quasi() families validate response bounds and match glm() on valid inputs", {
  set.seed(2028L)
  n <- 300L
  x <- seq(-1, 1, length.out = n)
  y_ok <- 0.2 + 0.6 * stats::plogis(x)
  df <- data.frame(x = x, y = y_ok)

  # Out-of-domain responses are rejected naming observation 1.
  df_gt1 <- transform(df, y = replace(y, 1L, 2.0))
  df_neg <- transform(df, y = replace(y, 1L, -1.0))
  df_zero <- transform(df, y = replace(y, 1L, 0.0))

  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "logit", variance = "mu(1-mu)"), data = df_gt1),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "logit", variance = "mu(1-mu)"), data = df_neg),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "log", variance = "mu"), data = df_neg),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "log", variance = "mu^2"), data = df_neg),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "log", variance = "mu^2"), data = df_zero),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "log", variance = "mu^3"), data = df_neg),
    "observation 1"
  )
  expect_error(
    sm_glm(y ~ x, family = stats::quasi(link = "log", variance = "mu^3"), data = df_zero),
    "observation 1"
  )

  # Constant variance accepts negative responses; valid quasi fits match stats::glm().
  fit_c <- sm_glm(y ~ x, family = stats::quasi(variance = "constant"), data = df_neg)
  ref_c <- stats::glm(y ~ x, family = stats::quasi(variance = "constant"), data = df_neg)
  expect_true(fit_c$converged)
  expect_equal(coef(fit_c), coef(ref_c), tolerance = 1e-10)
  expect_equal(fit_c$deviance, ref_c$deviance, tolerance = 1e-10)

  for (fam in list(
    stats::quasi(link = "logit", variance = "mu(1-mu)"),
    stats::quasi(link = "log", variance = "mu"),
    stats::quasi(link = "log", variance = "mu^2"),
    stats::quasi(link = "log", variance = "mu^3")
  )) {
    fit_q <- sm_glm(y ~ x, family = fam, data = df)
    ref_q <- stats::glm(y ~ x, family = fam, data = df)
    expect_true(fit_q$converged)
    expect_equal(coef(fit_q), coef(ref_q), tolerance = 1e-8)
    expect_equal(fit_q$deviance, ref_q$deviance, tolerance = 1e-8)
  }
})

test_that("sm_glm boundary flag, NB convergence/AIC, and lasso zero-curvature behave accurately", {
  n <- 200L
  x <- seq(-1, 1, length.out = n)
  y_pois <- floor(exp(0.3 + 0.5 * x) + ifelse(seq_len(n) %% 3L == 1L, 1, 0))
  df_pois <- data.frame(x = x, y = y_pois)

  # Finite deviance overshoot from a far-away start must not set boundary = TRUE.
  fit_fin <- sm_glm(y ~ x, family = stats::poisson("log"), data = df_pois, start = c(-3.5, 0.0))
  ref_fin <- stats::glm(y ~ x, family = stats::poisson("log"), data = df_pois)
  expect_true(fit_fin$converged)
  expect_false(fit_fin$boundary)
  expect_equal(coef(fit_fin), coef(ref_fin), tolerance = 1e-10)

  # Genuine domain violation (negative mu on trial step) still sets boundary = TRUE.
  u <- 0.5 * (x + 1)
  df_bnd <- data.frame(x = x, y = 2.0 + 25.0 * u^4)
  fit_bnd <- sm_glm(
    y ~ x,
    family = stats::poisson("identity"),
    data = df_bnd,
    start = c(10.0, 0.0)
  )
  expect_true(fit_bnd$converged)
  expect_true(fit_bnd$boundary)

  # Pure lasso with a zero-curvature column from a huge nonzero start still matches reduced fit.
  df_zero <- data.frame(x = x, z = rep(0, n), y = y_pois)
  fit_red <- sm_glm(
    y ~ x,
    family = stats::poisson("log"),
    data = df_pois,
    lambda = 0.05,
    alpha = 1.0,
    start = c(0, 0)
  )
  fit_z <- sm_glm(
    y ~ x + z,
    family = stats::poisson("log"),
    data = df_zero,
    lambda = 0.05,
    alpha = 1.0,
    start = c(0, 0, 1e6)
  )
  expect_true(fit_z$converged)
  expect_equal(unname(coef(fit_z)[c("(Intercept)", "x")]), unname(coef(fit_red)), tolerance = 1e-10)
  expect_equal(fit_z$deviance, fit_red$deviance, tolerance = 1e-10)

  # Underdispersed negative binomial hitting theta cap must report converged = FALSE.
  df_under <- data.frame(x = x, y = rep(5, n))
  fit_under <- suppressWarnings(sm_glm(y ~ x, family = sm_negbin(), data = df_under))
  expect_false(fit_under$converged)

  # Overdispersed negative binomial matches MASS::glm.nb when available and stays self-consistent.
  set.seed(42)
  y_over <- stats::rnbinom(n, size = 1.5, mu = exp(1.0 + 0.5 * x))
  df_over <- data.frame(x = x, y = y_over)
  fit_nb <- sm_glm(y ~ x, family = sm_negbin(), data = df_over)
  expect_true(fit_nb$converged)
  if (requireNamespace("MASS", quietly = TRUE)) {
    ref_nb <- MASS::glm.nb(y ~ x, data = df_over)
    expect_equal(fit_nb$theta, ref_nb$theta, tolerance = 1e-4)
    expect_equal(coef(fit_nb), coef(ref_nb), tolerance = 1e-5)
    expect_equal(fit_nb$aic, ref_nb$aic, tolerance = 1e-4)
  }
})

test_that("sm_glm matches stats::glm on extreme scales, fractional Poisson, and aliasing", {
  set.seed(20261207L)
  example_data <- data.frame(
    large_value = seq(5e4, 15e5, length.out = 200L),
    predictor = stats::runif(200L, -1, 1)
  )
  example_data$response <- stats::rpois(
    nrow(example_data),
    lambda = exp(0.5 + 0.4 * example_data$predictor)
  )
  fractional_data <- example_data
  fractional_data$occ <- fractional_data$response / 2

  example_formula <- response ~ I(large_value^9) + predictor
  fractional_formula <- occ ~ I(large_value^9) + predictor

  # 1. Extreme predictor (~3.8e55) without reparameterisation matches stats::glm exactly.
  ref_ext <- stats::glm(
    example_formula,
    family = stats::poisson(),
    data = example_data,
    control = stats::glm.control(epsilon = 1e-12)
  )
  fit_ext <- sm_glm(example_formula, family = stats::poisson(), data = example_data, threads = 2L)
  expect_true(fit_ext$converged)
  expect_identical(fit_ext$rank, ref_ext$rank)
  expect_false(anyNA(coef(fit_ext)))
  expect_equal(coef(fit_ext), coef(ref_ext), tolerance = 1e-9)
  expect_equal(fit_ext$deviance, ref_ext$deviance, tolerance = 1e-10)
  expect_equal(fit_ext$null.deviance, ref_ext$null.deviance, tolerance = 1e-10)
  expect_equal(fit_ext$aic, ref_ext$aic, tolerance = 1e-10)
  expect_equal(vcov(fit_ext), vcov(ref_ext), tolerance = 1e-8)
  p_ext_sm <- predict(fit_ext, newdata = example_data, type = "response", se.fit = TRUE)
  p_ext_ref <- stats::predict(ref_ext, newdata = example_data, type = "response", se.fit = TRUE)
  expect_equal(p_ext_sm$fit, p_ext_ref$fit, tolerance = 1e-10)
  expect_equal(p_ext_sm$se.fit, p_ext_ref$se.fit, tolerance = 1e-9)

  # Direct matrix interface sm_glm.fit() matches stats::glm.fit() on raw extreme design matrix.
  x_ext <- stats::model.matrix(example_formula, data = example_data)
  ref_mat <- stats::glm.fit(x_ext, example_data$response, family = stats::poisson())
  fit_mat <- sm_glm.fit(x_ext, example_data$response, family = stats::poisson(), threads = 1L)
  expect_true(fit_mat$converged)
  expect_identical(fit_mat$rank, ref_mat$rank)
  expect_equal(fit_mat$coefficients, ref_mat$coefficients, tolerance = 1e-9)
  expect_equal(fit_mat$deviance, ref_mat$deviance, tolerance = 1e-10)

  # 2. Fractional Poisson counts match stats::glm on coefficients, deviance, and AIC = Inf.
  ref_frac <- suppressWarnings(
    stats::glm(fractional_formula, family = stats::poisson(), data = fractional_data)
  )
  fit_frac <- sm_glm(
    fractional_formula,
    family = stats::poisson(),
    data = fractional_data,
    threads = 2L
  )
  expect_true(fit_frac$converged)
  expect_identical(fit_frac$rank, ref_frac$rank)
  expect_equal(coef(fit_frac), coef(ref_frac), tolerance = 1e-9)
  expect_equal(fit_frac$deviance, ref_frac$deviance, tolerance = 1e-10)
  expect_identical(fit_frac$aic, ref_frac$aic)
  fit_frac_compact <- sm_glm(
    fractional_formula,
    family = stats::poisson(),
    data = fractional_data,
    keep_fitted = FALSE,
    threads = 1L
  )
  expect_identical(fit_frac_compact$aic, Inf)

  # 3. Raw cubic polynomial + factor interactions + empty + duplicate matches stats::glm
  #    on exact NA aliasing, deviance, fitted values, and standard errors across seeds.
  polish_formula <- response ~
    (I(age) + I(age^2) + I(age^3)) * (group + segment) + group:segment + empty + duplicate

  for (sd in c(20261207L, 4L, 5L, 6L)) {
    set.seed(sd)
    polish_data <- data.frame(
      age = stats::runif(1500L, 20, 75),
      group = factor(sample(letters[1:10], 1500L, replace = TRUE)),
      segment = factor(sample(LETTERS[1:3], 1500L, replace = TRUE)),
      empty = 0
    )
    polish_data$response <- stats::rpois(
      nrow(polish_data),
      lambda = exp(-0.5 + 0.01 * polish_data$age)
    )
    polish_data$duplicate <- polish_data$age

    ref_pol <- stats::glm(
      polish_formula,
      family = stats::poisson(),
      data = polish_data,
      control = stats::glm.control(epsilon = 1e-12)
    )
    fit_pol <- sm_glm(
      polish_formula,
      family = stats::poisson(),
      data = polish_data,
      threads = 2L
    )
    expect_true(fit_pol$converged)
    expect_identical(fit_pol$rank, ref_pol$rank)
    expect_identical(is.na(coef(fit_pol)), is.na(coef(ref_pol)))
    expect_equal(coef(fit_pol), coef(ref_pol), tolerance = 1e-6)
    expect_equal(fit_pol$deviance, ref_pol$deviance, tolerance = 1e-8)
    expect_equal(fit_pol$null.deviance, ref_pol$null.deviance, tolerance = 1e-10)
    expect_equal(fit_pol$aic, ref_pol$aic, tolerance = 1e-8)
    expect_equal(
      unname(fit_pol$linear.predictors),
      unname(ref_pol$linear.predictors),
      tolerance = 1e-7
    )
    p_pol_sm <- suppressWarnings(
      predict(fit_pol, newdata = polish_data[1:30, ], type = "response", se.fit = TRUE)
    )
    p_pol_ref <- suppressWarnings(
      stats::predict(ref_pol, newdata = polish_data[1:30, ], type = "response", se.fit = TRUE)
    )
    expect_equal(p_pol_sm$fit, p_pol_ref$fit, tolerance = 1e-7)
    expect_equal(p_pol_sm$se.fit, p_pol_ref$se.fit, tolerance = 1e-5)
  }
})

test_that("sm_glm matches stats::glm on ^9 polynomials, interactions and near-collinearity", {
  set.seed(20261209L)
  n <- 1200L
  df_ext9 <- data.frame(
    large_value = seq(5e4, 15e5, length.out = n),
    predictor = stats::runif(n, -1, 1),
    tiny_pred = stats::rnorm(n, 0, 1e-18),
    group = factor(sample(paste0("G", 1:6), n, replace = TRUE)),
    segment = factor(sample(LETTERS[1:3], n, replace = TRUE)),
    empty = 0
  )
  df_ext9$duplicate <- df_ext9$predictor
  df_ext9$near_col <- df_ext9$predictor + 1e-6 * stats::rnorm(n)
  lv_s <- df_ext9$large_value * 1e-6
  eta_true <- -0.3 +
    0.35 * lv_s -
    0.12 * lv_s^2 +
    0.04 * lv_s^9 +
    0.25 * df_ext9$predictor +
    0.08 * (df_ext9$group == "G2") -
    0.05 * lv_s^2 * df_ext9$predictor * (as.integer(df_ext9$segment) - 1)
  df_ext9$response <- stats::rpois(n, lambda = exp(eta_true))

  ext9_formula <- stats::reformulate(
    c(
      "I(large_value)",
      "I(large_value^2)",
      "I(large_value^3)",
      "I(large_value^6)",
      "I(large_value^9)",
      "predictor",
      "tiny_pred",
      "group",
      "segment",
      "I(large_value^9):group",
      "I(large_value^3):predictor",
      "group:segment",
      "I(large_value^2):predictor:segment",
      "empty",
      "duplicate",
      "near_col"
    ),
    response = "response"
  )

  ref <- stats::glm(
    ext9_formula,
    family = stats::poisson(),
    data = df_ext9,
    control = stats::glm.control(epsilon = 1e-12, maxit = 50L)
  )
  fit1 <- sm_glm(
    ext9_formula,
    family = stats::poisson(),
    data = df_ext9,
    keep_fitted = TRUE,
    threads = 1L,
    control = list(epsilon = 1e-12, maxit = 50L)
  )
  fit4 <- sm_glm(
    ext9_formula,
    family = stats::poisson(),
    data = df_ext9,
    keep_fitted = TRUE,
    threads = 4L,
    control = list(epsilon = 1e-12, maxit = 50L)
  )

  for (fit in list(fit1, fit4)) {
    expect_true(fit$converged)
    expect_identical(fit$rank, ref$rank)
    expect_equal(fit$df.residual, ref$df.residual)
    expect_equal(fit$df.null, ref$df.null)
    expect_identical(is.na(coef(fit)), is.na(coef(ref)))

    ok_c <- !is.na(coef(ref))
    rel_coef <- abs(coef(fit)[ok_c] - coef(ref)[ok_c]) / pmax(abs(coef(ref)[ok_c]), 1e-60)
    expect_lt(max(rel_coef), 1e-4)

    expect_equal(fit$deviance, ref$deviance, tolerance = 1e-8)
    expect_equal(fit$null.deviance, ref$null.deviance, tolerance = 1e-10)
    expect_equal(fit$aic, ref$aic, tolerance = 1e-8)
    expect_equal(unname(fit$fitted.values), unname(ref$fitted.values), tolerance = 1e-7)
    expect_equal(unname(fit$linear.predictors), unname(ref$linear.predictors), tolerance = 1e-7)
    expect_equal(unname(fit$weights), unname(ref$weights), tolerance = 1e-7)
    expect_equal(unname(fit$residuals), unname(ref$residuals), tolerance = 1e-6)

    v_sm <- vcov(fit)
    v_ref <- stats::vcov(ref, complete = FALSE)
    expect_identical(dim(v_sm), dim(v_ref))
    d_ref <- sqrt(pmax(diag(v_ref), 1e-300))
    v_scale <- outer(d_ref, d_ref)
    expect_lt(max(abs(v_sm - v_ref) / v_scale), 1e-4)

    p_sm <- suppressWarnings(
      predict(fit, newdata = df_ext9[1:120, ], type = "response", se.fit = TRUE)
    )
    p_ref <- suppressWarnings(
      stats::predict(ref, newdata = df_ext9[1:120, ], type = "response", se.fit = TRUE)
    )
    expect_equal(p_sm$fit, p_ref$fit, tolerance = 1e-7)
    expect_equal(p_sm$se.fit, p_ref$se.fit, tolerance = 1e-5)
  }

  # 1 vs 4 threads exact parity across all outputs
  expect_equal(coef(fit4), coef(fit1), tolerance = 1e-10)
  expect_equal(fit4$deviance, fit1$deviance, tolerance = 1e-12)
  expect_equal(unname(fit4$linear.predictors), unname(fit1$linear.predictors), tolerance = 1e-11)

  # Fractional Poisson variant preserves halved deviance and Inf AIC on the extreme ^9 model
  df_ext9$occ <- df_ext9$response / 2
  frac_formula <- stats::update(ext9_formula, occ ~ .)
  ref_frac <- suppressWarnings(
    stats::glm(
      frac_formula,
      family = stats::poisson(),
      data = df_ext9,
      control = stats::glm.control(epsilon = 1e-12, maxit = 50L)
    )
  )
  fit_frac <- sm_glm(
    frac_formula,
    family = stats::poisson(),
    data = df_ext9,
    threads = 2L,
    control = list(epsilon = 1e-12, maxit = 50L)
  )
  expect_true(fit_frac$converged)
  expect_identical(fit_frac$rank, ref_frac$rank)
  expect_identical(fit_frac$aic, Inf)
  expect_equal(fit_frac$deviance, ref_frac$deviance, tolerance = 1e-8)

  # Sparse extreme column (1e120 on a few rows missed by the 256-row strided probe)
  n_sp <- 5000L
  df_sp <- data.frame(
    x1 = stats::rnorm(n_sp),
    grp = factor(sample(paste0("L", 1:6), n_sp, replace = TRUE)),
    sparse_ext = 0
  )
  hit <- c(2501L, 2503L, 2505L)
  df_sp$sparse_ext[hit] <- c(1e120, 2e120, 1.5e120)
  df_sp$y <- stats::rpois(n_sp, exp(-0.4 + 0.3 * df_sp$x1 + 0.2 * (df_sp$sparse_ext * 1e-120)))

  ref_sp <- stats::glm(y ~ x1 + grp + sparse_ext, family = stats::poisson(), data = df_sp)
  fit_sp <- sm_glm(
    y ~ x1 + grp + sparse_ext,
    family = stats::poisson(),
    data = df_sp,
    keep_fitted = TRUE,
    threads = 2L
  )
  expect_true(fit_sp$converged)
  expect_identical(fit_sp$rank, ref_sp$rank)
  expect_false(anyNA(coef(fit_sp)))
  rel_sp <- abs(coef(fit_sp) - coef(ref_sp)) / pmax(abs(coef(ref_sp)), 1e-130)
  expect_lt(max(rel_sp), 1e-8)
  expect_equal(fit_sp$deviance, ref_sp$deviance, tolerance = 1e-10)
  expect_equal(unname(fit_sp$fitted.values), unname(ref_sp$fitted.values), tolerance = 1e-10)
})
