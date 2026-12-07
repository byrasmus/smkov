# Numerical parity and fitting behavior of the structured GLM engine.

test_that("sm_glm matches stats::glm across standard families and links", {
  set.seed(101)
  n <- 350L
  df <- data.frame(
    x1 = stats::rnorm(n, 0, 1),
    x2 = stats::runif(n, -1, 1),
    grp = factor(sample(c("A", "B", "C"), n, replace = TRUE)),
    w = stats::runif(n, 0.5, 2.0),
    expo = stats::runif(n, 0.4, 2.5)
  )
  eta <- 0.3 +
    0.5 * df$x1 -
    0.4 * df$x2 +
    ifelse(df$grp == "B", 0.3, ifelse(df$grp == "C", -0.25, 0))
  nd <- df[1:40, ]

  # Gaussian (identity and log)
  df$y_g <- eta + stats::rnorm(n, 0, 0.5)
  f_ref <- stats::glm(y_g ~ x1 + x2 + grp, family = stats::gaussian(), data = df, weights = w)
  f_sm <- sm_glm(
    y_g ~ x1 + x2 + grp,
    family = stats::gaussian(),
    data = df,
    weights = w,
    threads = 1L
  )
  expect_equal(coef(f_sm), coef(f_ref), tolerance = 1e-10)
  expect_equal(f_sm$deviance, f_ref$deviance, tolerance = 1e-10)
  expect_equal(f_sm$null.deviance, f_ref$null.deviance, tolerance = 1e-10)
  expect_equal(f_sm$aic, f_ref$aic, tolerance = 1e-10)
  expect_equal(vcov(f_sm), vcov(f_ref), tolerance = 1e-9)
  expect_equal(
    predict(f_sm, nd, type = "response"),
    predict(f_ref, nd, type = "response"),
    tolerance = 1e-10
  )
  p_sm_se <- predict(f_sm, nd, type = "response", se.fit = TRUE)
  p_ref_se <- predict(f_ref, nd, type = "response", se.fit = TRUE)
  expect_equal(p_sm_se$fit, p_ref_se$fit, tolerance = 1e-10)
  expect_equal(p_sm_se$se.fit, p_ref_se$se.fit, tolerance = 1e-9)

  # Poisson (log with offset)
  df$y_p <- stats::rpois(n, exp(-0.5 + eta) * df$expo)
  p_ref <- stats::glm(
    y_p ~ x1 + x2 + grp + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    control = stats::glm.control(epsilon = 1e-12)
  )
  p_sm <- sm_glm(
    y_p ~ x1 + x2 + grp + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    control = list(epsilon = 1e-12),
    threads = 2L
  )
  expect_equal(coef(p_sm), coef(p_ref), tolerance = 1e-10)
  expect_equal(p_sm$deviance, p_ref$deviance, tolerance = 1e-10)
  expect_equal(p_sm$null.deviance, p_ref$null.deviance, tolerance = 1e-10)
  expect_equal(p_sm$aic, p_ref$aic, tolerance = 1e-10)
  expect_equal(
    predict(p_sm, nd, type = "response"),
    predict(p_ref, nd, type = "response"),
    tolerance = 1e-10
  )
  expect_equal(
    predict(p_sm, nd, type = "response", se.fit = TRUE)$se.fit,
    predict(p_ref, nd, type = "response", se.fit = TRUE)$se.fit,
    tolerance = 1e-9
  )

  # Binomial (logit, probit, cloglog, cauchit, and 2-column cbind)
  df$y_b <- stats::rbinom(n, 1L, stats::plogis(eta))
  for (lk in c("logit", "probit", "cloglog", "cauchit")) {
    fam <- stats::binomial(link = lk)
    b_ref <- stats::glm(y_b ~ x1 + x2 + grp, family = fam, data = df)
    b_sm <- sm_glm(y_b ~ x1 + x2 + grp, family = fam, data = df, threads = 1L)
    expect_equal(coef(b_sm), coef(b_ref), tolerance = 1e-7, info = lk)
    expect_equal(b_sm$deviance, b_ref$deviance, tolerance = 1e-7, info = lk)
    expect_equal(
      predict(b_sm, nd, type = "response"),
      predict(b_ref, nd, type = "response"),
      tolerance = 1e-7,
      info = lk
    )
  }
  df$nt <- sample(5:15, n, replace = TRUE)
  df$ns <- stats::rbinom(n, df$nt, stats::plogis(eta))
  df$nf <- df$nt - df$ns
  bc_ref <- stats::glm(cbind(ns, nf) ~ x1 + grp, family = stats::binomial(), data = df)
  bc_sm <- sm_glm(cbind(ns, nf) ~ x1 + grp, family = stats::binomial(), data = df, threads = 1L)
  expect_equal(coef(bc_sm), coef(bc_ref), tolerance = 1e-9)
  expect_equal(bc_sm$deviance, bc_ref$deviance, tolerance = 1e-9)
  expect_equal(bc_sm$aic, bc_ref$aic, tolerance = 1e-9)

  # Gamma (log & inverse) and Inverse Gaussian (1/mu^2)
  df$y_gam <- stats::rgamma(n, shape = 5, scale = exp(0.4 + 0.3 * df$x1 - 0.2 * df$x2) / 5)
  g_ref <- stats::glm(y_gam ~ x1 + x2 + grp, family = stats::Gamma(link = "log"), data = df)
  g_sm <- sm_glm(
    y_gam ~ x1 + x2 + grp,
    family = stats::Gamma(link = "log"),
    data = df,
    threads = 1L
  )
  expect_equal(coef(g_sm), coef(g_ref), tolerance = 1e-8)
  expect_equal(g_sm$deviance, g_ref$deviance, tolerance = 1e-8)
  expect_equal(g_sm$aic, g_ref$aic, tolerance = 1e-7)

  # Inverse Gaussian (1/mu^2) on positive response with moderate spread
  df$y_ig <- stats::rgamma(n, shape = 20, scale = (1 / sqrt(0.5 + 0.1 * df$x1 + 0.05 * df$x2)) / 20)
  ig_ref <- stats::glm(y_ig ~ x1 + x2, family = stats::inverse.gaussian(), data = df)
  ig_sm <- sm_glm(y_ig ~ x1 + x2, family = stats::inverse.gaussian(), data = df, threads = 1L)
  expect_equal(coef(ig_sm), coef(ig_ref), tolerance = 1e-7)
  expect_equal(ig_sm$deviance, ig_ref$deviance, tolerance = 1e-7)

  # Quasi families (tight epsilon so stats::glm's lagged weights match converged weights)
  qp_ref <- stats::glm(
    y_p ~ x1 + grp,
    family = stats::quasipoisson(),
    data = df,
    control = stats::glm.control(epsilon = 1e-12)
  )
  qp_sm <- sm_glm(
    y_p ~ x1 + grp,
    family = stats::quasipoisson(),
    data = df,
    control = list(epsilon = 1e-12),
    threads = 1L
  )
  expect_equal(coef(qp_sm), coef(qp_ref), tolerance = 1e-10)
  expect_equal(summary(qp_sm)$dispersion, summary(qp_ref)$dispersion, tolerance = 1e-9)
})

test_that("exact row compression and multithreading preserve accuracy", {
  set.seed(303)
  n <- 4000L
  df <- data.frame(
    age = sample(seq(30, 65, by = 5), n, replace = TRUE),
    sex = factor(sample(c("F", "M"), n, replace = TRUE)),
    region = factor(sample(paste0("R", 1:4), n, replace = TRUE)),
    expo = stats::runif(n, 0.2, 2.0)
  )
  rate <- 0.01 * exp(0.05 * (df$age - 40) + 0.25 * (df$sex == "M"))
  df$events <- stats::rpois(n, rate * df$expo)

  ref <- stats::glm(
    events ~ age + sex * region + offset(log(expo)),
    family = stats::poisson(),
    data = df
  )
  f_off <- sm_glm(
    events ~ age + sex * region + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    compress = "off",
    threads = 1L
  )
  f_on <- sm_glm(
    events ~ age + sex * region + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    compress = "on",
    threads = 2L
  )
  expect_true(f_on$was_compressed)
  expect_lt(f_on$n_effective_rows, n)
  expect_equal(coef(f_on), coef(ref), tolerance = 1e-8)
  expect_equal(coef(f_on), coef(f_off), tolerance = 1e-8)
  expect_equal(f_on$deviance, ref$deviance, tolerance = 1e-8)
  expect_equal(f_on$aic, ref$aic, tolerance = 1e-8)
})

test_that("sm_glm handles rank deficiency, separation, Tweedie, NegBin, and L1/L2 penalties", {
  set.seed(404)
  n <- 300L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  x_col <- 2 * x1 - x2
  y <- 1.0 + 0.5 * x1 - 0.7 * x2 + stats::rnorm(n, 0, 0.2)
  df <- data.frame(x1 = x1, x2 = x2, x_col = x_col, y = y)

  # Exact rank detection & NA aliasing matching stats::glm predictions
  ref_col <- stats::glm(y ~ x1 + x2 + x_col, data = df)
  sm_col <- sm_glm(y ~ x1 + x2 + x_col, data = df, threads = 1L)
  expect_equal(sm_col$rank, 3L)
  expect_equal(sum(is.na(coef(sm_col))), 1L)
  expect_equal(
    suppressWarnings(predict(sm_col, df[1:20, ])),
    suppressWarnings(predict(ref_col, df[1:20, ])),
    tolerance = 1e-10
  )

  # Exact L2 Ridge against closed-form normal equations
  design <- cbind(1, x1, x2)
  lam <- 0.25
  pen_mat <- diag(c(0, n * lam, n * lam))
  beta_ridge <- as.numeric(solve(crossprod(design) + pen_mat, crossprod(design, y)))
  sm_l2 <- sm_glm(y ~ x1 + x2, data = df, alpha = 0, lambda = lam, threads = 1L)
  expect_equal(unname(coef(sm_l2)), beta_ridge, tolerance = 1e-10)

  # L1 Lasso zeroes pure noise variable
  df$noise <- stats::rnorm(n)
  sm_l1 <- sm_glm(y ~ x1 + x2 + noise, data = df, alpha = 1, lambda = 0.15, threads = 1L)
  expect_true(sm_l1$converged)
  expect_equal(unname(coef(sm_l1)["noise"]), 0.0, tolerance = 1e-8)

  # Tweedie (compound Poisson-Gamma, var_power = 1.5)
  df$y_tw <- ifelse(stats::runif(n) < 0.3, 0, stats::rgamma(n, 2, scale = exp(0.5 + 0.4 * x1) / 2))
  f_tw <- sm_glm(y_tw ~ x1 + x2, family = sm_tweedie(1.5, "log"), data = df, threads = 1L)
  expect_true(f_tw$converged)
  expect_gt(coef(f_tw)["x1"], 0.1)

  # Negative Binomial with estimated theta
  mu_nb <- exp(1.0 + 0.5 * x1 - 0.3 * x2)
  df$y_nb <- stats::rnbinom(n, size = 2.0, mu = mu_nb)
  f_nb <- sm_glm(y_nb ~ x1 + x2, family = sm_negbin(theta = NULL), data = df, threads = 1L)
  expect_true(f_nb$converged)
  expect_gt(f_nb$theta, 0.8)
  expect_lt(f_nb$theta, 6.0)
  expect_true(is.finite(f_nb$aic))

  # Matrix interface sm_glm.fit() matches sm_glm()
  f_mat <- sm_glm.fit(design, y, family = stats::gaussian(), threads = 1L)
  f_form <- sm_glm(y ~ x1 + x2, data = df, threads = 1L)
  expect_equal(unname(f_mat$coefficients), unname(coef(f_form)), tolerance = 1e-10)
})

test_that("GLM fits match stats with high-cardinality factors, splines, and alternate links", {
  skip_if_not_installed("splines")
  set.seed(707)
  n <- 1200L
  df <- data.frame(
    x = stats::runif(n, 0.5, 10),
    z = stats::runif(n, 0, 5),
    w = stats::rnorm(n, 0, 1),
    f_many = factor(sample.int(120L, n, replace = TRUE)),
    f_small = factor(sample(c("A", "B", "C"), n, replace = TRUE)),
    expo = 10^stats::runif(n, -2, 2)
  )
  # Complex parametric form with high-df splines + spline:factor interaction + wide exposures
  eta <- -2.5 +
    0.15 * sin(df$x) -
    0.1 * df$z +
    0.2 * (df$f_small == "B") +
    0.004 * as.integer(df$f_many)
  df$y_p <- stats::rpois(n, exp(eta) * df$expo)

  # 1. High-cardinality factor (120 levels) — exact match vs stats::glm, no approximation
  ref_hi <- stats::glm(y_p ~ x + f_many + offset(log(expo)), family = stats::poisson(), data = df)
  sm_hi <- sm_glm(
    y_p ~ x + f_many + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    threads = 2L
  )
  expect_true(sm_hi$converged)
  expect_equal(sm_hi$deviance, ref_hi$deviance, tolerance = 1e-6)
  expect_equal(
    predict(sm_hi, df[1:100, ], type = "response"),
    predict(ref_hi, df[1:100, ], type = "response"),
    tolerance = 1e-6
  )

  # 2. High-df splines + spline:factor interaction + polynomial
  form_sp <- y_p ~ splines::ns(x, df = 8) +
    splines::bs(z, df = 5) +
    poly(w, 3) +
    f_small +
    splines::ns(w, df = 3):f_small +
    offset(log(expo))
  ref_sp <- stats::glm(form_sp, family = stats::poisson(), data = df)
  sm_sp <- sm_glm(form_sp, family = stats::poisson(), data = df, threads = 2L)
  expect_equal(
    suppressWarnings(predict(sm_sp, df[1:40, ], type = "response")),
    suppressWarnings(predict(ref_sp, df[1:40, ], type = "response")),
    tolerance = 1e-7
  )

  # 3. Non-canonical restricted-domain links (poisson sqrt/identity, Gamma identity)
  df$y_pos <- stats::rpois(n, 2.5 + 0.3 * df$x + 0.2 * df$z)
  ref_sq <- stats::glm(y_pos ~ x + z, family = stats::poisson(link = "sqrt"), data = df)
  sm_sq <- sm_glm(y_pos ~ x + z, family = stats::poisson(link = "sqrt"), data = df, threads = 1L)
  expect_true(sm_sq$converged)
  expect_equal(coef(sm_sq), coef(ref_sq), tolerance = 1e-7)

  ref_id <- stats::glm(y_pos ~ x + z, family = stats::poisson(link = "identity"), data = df)
  sm_id <- sm_glm(
    y_pos ~ x + z,
    family = stats::poisson(link = "identity"),
    data = df,
    threads = 1L
  )
  expect_true(sm_id$converged)
  expect_equal(coef(sm_id), coef(ref_id), tolerance = 1e-7)

  # 4. Zero prior weights on an entire factor level -> clean NA aliasing, no NaN/crash
  w_zero <- ifelse(df$f_small == "C", 0.0, 1.0)
  sm_zw <- sm_glm(
    y_pos ~ x + f_small,
    family = stats::poisson(),
    data = df,
    weights = w_zero,
    threads = 1L
  )
  expect_true(sm_zw$converged)
  expect_true(is.na(coef(sm_zw)["f_smallC"]))
  expect_true(all(is.finite(coef(sm_zw)[c("(Intercept)", "x", "f_smallB")])))

  # 5. Intercept-only (y ~ 1), no-intercept (y ~ 0 + f_small), and 1-row newdata predict
  sm_int <- sm_glm(y_pos ~ 1, family = stats::poisson(), data = df, threads = 1L)
  expect_equal(unname(exp(coef(sm_int))), mean(df$y_pos), tolerance = 1e-10)
  expect_length(predict(sm_int, df[1L, , drop = FALSE], type = "response"), 1L)

  sm_noint <- sm_glm(y_pos ~ 0 + f_small, family = stats::poisson(), data = df, threads = 1L)
  ref_noint <- stats::glm(y_pos ~ 0 + f_small, family = stats::poisson(), data = df)
  expect_equal(coef(sm_noint), coef(ref_noint), tolerance = 1e-9)
})

test_that("sm_glm handles ill-centred predictors via conditional centring and QR uncentring", {
  set.seed(909)
  n <- 800L
  u <- stats::rnorm(n)
  df <- data.frame(
    x_big = 1e6 + u,
    yr = 2000 + sample.int(25L, n, replace = TRUE),
    y_g = 2.5 + 0.7 * u - 0.04 * seq_len(n) / n + stats::rnorm(n, 0, 0.4)
  )
  df$y_p <- stats::rpois(n, exp(0.3 + 0.35 * u + 0.02 * (df$yr - 2012)))
  nd <- df[1:25, ]

  # Gaussian formula + matrix interface match stats::glm on coef, deviance, vcov, and se.fit
  ref_g <- stats::glm(y_g ~ x_big + yr, data = df)
  sm_g <- sm_glm(y_g ~ x_big + yr, data = df, threads = 2L)
  expect_true(sm_g$converged)
  expect_equal(sm_g$rank, 3L)
  expect_equal(coef(sm_g), coef(ref_g), tolerance = 1e-7)
  expect_equal(sm_g$deviance, ref_g$deviance, tolerance = 1e-9)
  expect_equal(vcov(sm_g), vcov(ref_g), tolerance = 1e-6)
  p_sm <- predict(sm_g, nd, type = "response", se.fit = TRUE)
  p_ref <- stats::predict(ref_g, nd, type = "response", se.fit = TRUE)
  expect_equal(p_sm$fit, p_ref$fit, tolerance = 1e-8)
  expect_equal(p_sm$se.fit, p_ref$se.fit, tolerance = 1e-7)

  # Direct matrix interface sm_glm.fit() with shifted column
  mat <- cbind(1, df$x_big, df$yr)
  fit_m <- sm_glm.fit(mat, df$y_g, family = stats::gaussian(), threads = 1L)
  expect_equal(fit_m$rank, 3L)
  expect_equal(unname(fit_m$coefficients), unname(coef(ref_g)), tolerance = 1e-7)

  # Poisson with shifted predictors matches stats::glm
  ref_p <- stats::glm(y_p ~ x_big + yr, family = stats::poisson(), data = df)
  sm_p <- sm_glm(y_p ~ x_big + yr, family = stats::poisson(), data = df, threads = 2L)
  expect_true(sm_p$converged)
  expect_equal(sm_p$rank, 3L)
  expect_equal(coef(sm_p), coef(ref_p), tolerance = 1e-6)
  expect_equal(sm_p$deviance, ref_p$deviance, tolerance = 1e-8)

  # L2 Ridge invariance under conditional centring (unpenalised intercept)
  lam <- 0.2
  sm_r_big <- sm_glm(y_g ~ x_big, data = df, alpha = 0, lambda = lam, threads = 1L)
  sm_r_u <- sm_glm(
    y_g ~ u,
    data = data.frame(y_g = df$y_g, u = u),
    alpha = 0,
    lambda = lam,
    threads = 1L
  )
  expect_equal(unname(coef(sm_r_big)[2L]), unname(coef(sm_r_u)[2L]), tolerance = 1e-8)
  expect_equal(
    unname(coef(sm_r_big)[1L]),
    unname(coef(sm_r_u)[1L] - 1e6 * coef(sm_r_u)[2L]),
    tolerance = 1e-7
  )
})

test_that("factor-grouped Gram, num-first CatNum and C++ splines match glm() across families", {
  skip_if_not_installed("splines")
  set.seed(2027L)
  n <- 5000L
  df <- data.frame(
    x1 = stats::runif(n, 0.5, 3.0),
    x2 = stats::runif(n, 10.0, 70.0),
    x3 = stats::runif(n, 0.0, 8.0),
    x4 = stats::rnorm(n, 0.0, 1.0),
    x5 = stats::runif(n, -1.5, 1.5),
    f1 = factor(sample.int(4L, n, replace = TRUE), labels = paste0("A", 1:4)),
    f2 = factor(sample.int(3L, n, replace = TRUE), labels = paste0("B", 1:3)),
    f3 = factor(sample.int(5L, n, replace = TRUE), labels = paste0("C", 1:5)),
    expo = stats::runif(n, 0.3, 2.5)
  )
  eta <- -1.2 +
    0.15 * df$x1 -
    0.04 * df$x1^2 +
    0.2 * sin(df$x2 / 15) -
    0.1 * df$x3 +
    0.15 * df$x4 -
    0.1 * df$x5 +
    0.08 * df$x4 * df$x5 +
    0.12 * (as.integer(df$f1) - 2) -
    0.1 * (as.integer(df$f2) - 2) +
    0.05 * (as.integer(df$f3) - 3) +
    0.08 * (as.integer(df$f1) == 2) * df$x4 -
    0.07 * (as.integer(df$f2) == 3) * df$x5
  df$y_pois <- stats::rpois(n, exp(eta) * df$expo)
  df$y_bin <- stats::rbinom(n, 1L, stats::plogis(eta + 0.5))
  df$y_gaus <- eta + stats::rnorm(n, 0, 0.5)
  df$y_gam <- stats::rgamma(n, shape = 4, rate = 4 / exp(eta + 1.5))

  rhs <- ~ x1 +
    I(x1^2) +
    splines::ns(x2, df = 4) * f2 +
    splines::bs(x3, df = 4) +
    x4 +
    x5 +
    x4:x5 +
    f1 * f2 +
    f3 +
    f1:x4 +
    f2:x5
  nd <- df[seq_len(25L), , drop = FALSE]
  nd$x2[1L] <- 5.0
  nd$x2[2L] <- 75.0
  nd$x3[1L] <- -0.5
  nd$x3[2L] <- 9.0

  specs <- list(
    list(form = stats::update(rhs, y_pois ~ . + offset(log(expo))), fam = stats::poisson()),
    list(form = stats::update(rhs, y_bin ~ .), fam = stats::binomial()),
    list(form = stats::update(rhs, y_gaus ~ . + offset(log(expo))), fam = stats::gaussian()),
    list(form = stats::update(rhs, y_gam ~ . + offset(log(expo))), fam = stats::Gamma("log"))
  )
  for (sp in specs) {
    ref <- stats::glm(sp$form, family = sp$fam, data = df)
    fit <- sm_glm(sp$form, family = sp$fam, data = df, threads = 2L, device = "cpu")
    expect_true(fit$converged)
    expect_equal(coef(fit), coef(ref), tolerance = 1e-6)
    expect_equal(fit$deviance, ref$deviance, tolerance = 1e-6)
    expect_equal(fit$null.deviance, ref$null.deviance, tolerance = 1e-6)
    expect_equal(fit$aic, ref$aic, tolerance = 1e-6)
    expect_equal(vcov(fit), vcov(ref), tolerance = 1e-5)
    p_sm <- suppressWarnings(predict(fit, newdata = nd, type = "response", se.fit = TRUE))
    p_ref <- suppressWarnings(stats::predict(ref, newdata = nd, type = "response", se.fit = TRUE))
    expect_equal(p_sm$fit, p_ref$fit, tolerance = 1e-6)
    expect_equal(p_sm$se.fit, p_ref$se.fit, tolerance = 1e-5)
    t_sm <- suppressWarnings(predict(fit, newdata = nd, type = "terms"))
    t_ref <- suppressWarnings(stats::predict(ref, newdata = nd, type = "terms"))
    expect_equal(as.matrix(t_sm), as.matrix(t_ref), tolerance = 1e-6)
  }

  # Discretisation is no longer a user-facing fitting option.
  expect_error(
    sm_glm(y_pois ~ x1 + x2, family = stats::poisson(), data = df, discrete = TRUE, threads = 1L),
    "Unsupported GLM control.*discrete"
  )
})

test_that("sm_glm objects work with stats model diagnostics, confint, drop1, anova, logLik, BIC", {
  set.seed(404)
  n <- 160L
  df <- data.frame(
    x = stats::rnorm(n),
    z = stats::rnorm(n),
    f = factor(sample(c("a", "b", "c"), n, replace = TRUE)),
    expo = exp(stats::rnorm(n, 0, 0.2))
  )
  df$y_p <- stats::rpois(n, exp(-0.4 + 0.5 * df$x + 0.25 * (df$f == "b") + log(df$expo)))
  df$y_g <- 1.0 + 1.5 * df$x - 0.6 * df$z + stats::rnorm(n, 0, 0.4)

  fit_p <- sm_glm(
    y_p ~ x + z + f + offset(log(expo)),
    stats::poisson(),
    df,
    model = TRUE,
    y = TRUE,
    threads = 1L
  )
  ref_p <- stats::glm(y_p ~ x + z + f + offset(log(expo)), stats::poisson(), df)
  fit_g <- sm_glm(
    y_g ~ x + z + f,
    stats::gaussian(),
    df,
    model = TRUE,
    keep_fitted = FALSE,
    threads = 1L
  )
  fit_g_compact <- sm_glm(
    y_g ~ x + z + f,
    stats::gaussian(),
    df,
    keep_fitted = FALSE,
    threads = 1L
  )
  ref_g <- stats::glm(y_g ~ x + z + f, stats::gaussian(), df)

  # stats::glm.control()-compatible control list enables confint, drop1, add1, step, and anova.
  expect_identical(names(fit_p$control), c("epsilon", "maxit", "trace"))
  # before R 4.4 the profile methods of confint() are in MASS
  if (getRversion() >= "4.4.0" || nzchar(system.file(package = "MASS"))) {
    expect_equal(
      suppressMessages(stats::confint(fit_p)),
      suppressMessages(stats::confint(ref_p)),
      tolerance = 1e-6
    )
  }
  expect_equal(stats::drop1(fit_p)$AIC, stats::drop1(ref_p)$AIC, tolerance = 1e-8)
  fit_p_env <- fit_p
  environment(fit_p_env$formula) <- environment()
  environment(fit_p_env$terms) <- environment()
  expect_equal(
    stats::add1(fit_p_env, ~ . + x:z)$AIC,
    stats::add1(ref_p, ~ . + x:z)$AIC,
    tolerance = 1e-8
  )
  expect_equal(stats::anova(fit_p)$Deviance, stats::anova(ref_p)$Deviance, tolerance = 1e-8)

  # Compact keep_fitted = FALSE fits preserve exact nobs, logLik, AIC, BIC, and drop1/step.
  expect_identical(stats::nobs(fit_g_compact), stats::nobs(ref_g))
  expect_equal(stats::logLik(fit_g_compact), stats::logLik(ref_g), tolerance = 1e-10)
  expect_equal(stats::AIC(fit_g_compact), stats::AIC(ref_g), tolerance = 1e-10)
  expect_equal(stats::BIC(fit_g_compact), stats::BIC(ref_g), tolerance = 1e-10)
  expect_equal(stats::drop1(fit_g)$AIC, stats::drop1(ref_g)$AIC, tolerance = 1e-8)
  expect_equal(
    stats::coef(stats::step(fit_g, trace = 0)),
    stats::coef(stats::step(ref_g, trace = 0)),
    tolerance = 1e-10
  )
})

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
    (I(age) + I(age^2) + I(age^3)) * (group + segment) +
    group:segment +
    empty +
    duplicate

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
