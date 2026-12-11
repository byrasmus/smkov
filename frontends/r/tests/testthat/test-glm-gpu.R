test_that("a strict GPU fit rejects negative-binomial theta estimation", {
  withr::local_options(smkov.gpu_fallback = FALSE)
  expect_error(
    sm_glm.fit(
      cbind(1, c(-1, 0, 1)),
      c(2, 5, 8),
      family = sm_negbin(),
      device = "gpu",
      threads = 1L
    ),
    "A GPU cannot estimate theta",
    fixed = TRUE
  )
})

test_that("sm_glm OpenCL FP64 GPU backend matches CPU elementwise", {
  devs <- sm_devices()
  has_gpu <- any(devs$type == "gpu" & devs$usable)
  skip_if_not(has_gpu, "No usable FP64 OpenCL GPU available")

  set.seed(808)
  n <- 2000L
  df <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::runif(n, -1, 1),
    x3 = stats::rnorm(n),
    grp = factor(sample(c("A", "B", "C", "D"), n, replace = TRUE)),
    expo = stats::runif(n, 0.3, 2.0)
  )
  eta <- -1.2 + 0.4 * df$x1 - 0.3 * df$x2 + 0.2 * df$x3 + ifelse(df$grp == "B", 0.35, -0.1)
  df$y_p <- stats::rpois(n, exp(eta) * df$expo)
  df$y_b <- stats::rbinom(n, 1L, stats::plogis(eta + 1.0))
  df$y_g <- stats::rgamma(n, shape = 4, scale = exp(0.5 + 0.2 * df$x1) / 4)

  # Poisson + offset + factor + interaction on GPU vs CPU
  f_cpu <- sm_glm(
    y_p ~ x1 + x2 + x3 + grp + x1:grp + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    device = "cpu",
    compress = "off",
    threads = 2L
  )
  f_gpu <- sm_glm(
    y_p ~ x1 + x2 + x3 + grp + x1:grp + offset(log(expo)),
    family = stats::poisson(),
    data = df,
    device = "gpu",
    compress = "off",
    threads = 2L
  )
  expect_true(f_gpu$used_gpu)
  expect_equal(coef(f_gpu), coef(f_cpu), tolerance = 1e-10)
  expect_equal(f_gpu$deviance, f_cpu$deviance, tolerance = 1e-10)
  expect_equal(vcov(f_gpu), vcov(f_cpu), tolerance = 1e-9)

  # Binomial Logit with L2 Ridge on GPU vs CPU
  b_cpu <- sm_glm(
    y_b ~ x1 + x2 + x3 + grp,
    family = stats::binomial(),
    data = df,
    alpha = 0,
    lambda = 0.05,
    device = "cpu",
    threads = 2L
  )
  b_gpu <- sm_glm(
    y_b ~ x1 + x2 + x3 + grp,
    family = stats::binomial(),
    data = df,
    alpha = 0,
    lambda = 0.05,
    device = "gpu",
    threads = 2L
  )
  expect_true(b_gpu$used_gpu)
  expect_equal(coef(b_gpu), coef(b_cpu), tolerance = 1e-10)

  # Gamma Log on GPU vs CPU
  g_cpu <- sm_glm(
    y_g ~ x1 + x2 + grp,
    family = stats::Gamma("log"),
    data = df,
    device = "cpu",
    threads = 2L
  )
  g_gpu <- sm_glm(
    y_g ~ x1 + x2 + grp,
    family = stats::Gamma("log"),
    data = df,
    device = "gpu",
    threads = 2L
  )
  expect_true(g_gpu$used_gpu)
  expect_equal(coef(g_gpu), coef(g_cpu), tolerance = 1e-9)
})

test_that("OpenCL GLM validates fitting options before using them", {
  devices <- sm_devices()
  skip_if_not(any(devices$type == "gpu" & devices$usable), "No usable FP64 OpenCL GPU available")
  withr::local_options(smkov.gpu_fallback = FALSE)
  design <- cbind(1, c(-1, 0, 1))
  response <- c(2, 5, 8)

  expect_error(
    sm_glm.fit(design, response, alpha = 2, device = "gpu", threads = 1L),
    "`alpha`"
  )
  expect_error(
    sm_glm.fit(design, response, start = 0, device = "gpu", threads = 1L),
    "`start`"
  )
  expect_error(
    sm_glm.fit(design, response, penalty_factor = 1, device = "gpu", threads = 1L),
    "`penalty_factor`"
  )
})

test_that("OpenCL GLM preserves aligned starts when compression is requested", {
  devices <- sm_devices()
  skip_if_not(any(devices$type == "gpu" & devices$usable), "No usable FP64 OpenCL GPU available")
  withr::local_options(smkov.gpu_fallback = FALSE)
  rows <- seq_len(512L)
  data <- data.frame(x = rows %% 2L, y = 2 + rows %% 3L, eta = 0.1 * (rows %% 7L))
  take <- rev(rows)[seq_len(256L)]
  control <- list(maxit = 1L)
  cpu <- sm_glm(
    y ~ x,
    data = data[take, ],
    etastart = eta,
    family = stats::poisson(),
    control = control,
    compress = "off",
    device = "cpu",
    threads = 1L
  )
  gpu <- sm_glm(
    y ~ x,
    data = data,
    subset = take,
    etastart = eta,
    family = stats::poisson(),
    control = control,
    compress = "on",
    device = "gpu",
    threads = 1L
  )
  expect_true(gpu$used_gpu)
  expect_equal(coef(gpu), coef(cpu), tolerance = 1e-10)
  expect_equal(gpu$fitted.values, cpu$fitted.values, tolerance = 1e-10)
})

test_that("OpenCL GLM matches CPU on ill-centred predictors and non-canonical recovery", {
  devices <- sm_devices()
  skip_if_not(any(devices$type == "gpu" & devices$usable), "No usable FP64 OpenCL GPU available")
  withr::local_options(smkov.gpu_fallback = FALSE)

  set.seed(910)
  n <- 1000L
  u <- stats::rnorm(n)
  df <- data.frame(
    x_big = 1e6 + u,
    z = stats::runif(n, 0.5, 4.0)
  )
  df$y_g <- 2.5 + 0.7 * u + stats::rnorm(n, 0, 0.4)
  df$y_pos <- stats::rpois(n, 2.5 + 0.3 * df$z + 0.2 * (u + 3.0))

  # Conditional centring + QR uncentring parity on GPU vs CPU
  cpu_s <- sm_glm(y_g ~ x_big, data = df, device = "cpu", threads = 2L)
  gpu_s <- sm_glm(y_g ~ x_big, data = df, device = "gpu", threads = 2L)
  expect_true(gpu_s$used_gpu)
  expect_equal(gpu_s$rank, 2L)
  expect_equal(coef(gpu_s), coef(cpu_s), tolerance = 1e-8)
  expect_equal(gpu_s$deviance, cpu_s$deviance, tolerance = 1e-10)
  expect_equal(vcov(gpu_s), vcov(cpu_s), tolerance = 1e-7)

  # Restricted-domain non-canonical link (iter-1 recovery + step-halving/LM parity)
  cpu_id <- sm_glm(
    y_pos ~ z + u,
    family = stats::poisson(link = "identity"),
    data = transform(df, u = u),
    device = "cpu",
    threads = 2L
  )
  gpu_id <- sm_glm(
    y_pos ~ z + u,
    family = stats::poisson(link = "identity"),
    data = transform(df, u = u),
    device = "gpu",
    threads = 2L
  )
  expect_true(gpu_id$used_gpu)
  expect_true(gpu_id$converged)
  expect_equal(coef(gpu_id), coef(cpu_id), tolerance = 1e-9)
  expect_equal(gpu_id$deviance, cpu_id$deviance, tolerance = 1e-9)

  # Num-first kCatNum (spline matrix * factor) layout parity between CPU and OpenCL GPU
  skip_if_not_installed("splines")
  df_cn <- data.frame(
    x = stats::runif(n, 0.0, 10.0),
    f = factor(sample(c("A", "B", "C"), n, replace = TRUE))
  )
  df_cn$y <- stats::rpois(n, exp(-0.5 + 0.2 * sin(df_cn$x) * (as.integer(df_cn$f) - 1)))
  cpu_cn <- sm_glm(
    y ~ splines::ns(x, df = 3) * f,
    family = stats::poisson(),
    data = df_cn,
    device = "cpu",
    threads = 2L
  )
  gpu_cn <- sm_glm(
    y ~ splines::ns(x, df = 3) * f,
    family = stats::poisson(),
    data = df_cn,
    device = "gpu",
    threads = 2L
  )
  expect_true(gpu_cn$used_gpu)
  expect_equal(coef(gpu_cn), coef(cpu_cn), tolerance = 1e-9)
  expect_equal(gpu_cn$deviance, cpu_cn$deviance, tolerance = 1e-9)
  expect_equal(gpu_cn$aic, cpu_cn$aic, tolerance = 1e-9)

  # Severely ill-conditioned design (kappa(X) ~ 1e8): adaptive TSQR fallback on GPU matches CPU
  a <- stats::rnorm(n)
  u <- stats::rnorm(n)
  df_ill <- data.frame(x1 = a, x2 = a + 1e-8 * u)
  df_ill$y <- stats::rpois(n, exp(-0.3 + 0.4 * a + 0.25 * u))
  cpu_ill <- sm_glm(
    y ~ x1 + x2,
    family = stats::poisson(),
    data = df_ill,
    device = "cpu",
    threads = 2L
  )
  gpu_ill <- sm_glm(
    y ~ x1 + x2,
    family = stats::poisson(),
    data = df_ill,
    device = "gpu",
    threads = 2L
  )
  expect_true(gpu_ill$used_gpu)
  expect_true(cpu_ill$converged && gpu_ill$converged)
  expect_identical(gpu_ill$rank, 3L)
  expect_equal(coef(gpu_ill), coef(cpu_ill), tolerance = 1e-5)
  expect_equal(gpu_ill$deviance, cpu_ill$deviance, tolerance = 1e-8)

  # Extreme ^9 + interaction + duplicate + sparse 1e120 parity across GPU, CPU, and stats::glm()
  set.seed(909L)
  n_e <- 4096L
  df_e <- data.frame(
    large_value = seq(5e4, 15e5, length.out = n_e),
    predictor = stats::runif(n_e, -1, 1),
    grp = factor(sample(c("A", "B", "C", "D"), n_e, replace = TRUE)),
    sparse_ext = 0
  )
  df_e$duplicate <- df_e$predictor
  df_e$sparse_ext[c(2049L, 2051L)] <- c(1e120, 2e120)
  lv_s <- df_e$large_value * 1e-6
  df_e$y <- stats::rpois(
    n_e,
    exp(-0.4 + 0.12 * lv_s^2 + 0.03 * lv_s^9 + 0.3 * df_e$predictor + 0.1 * (df_e$grp == "B"))
  )
  f_e <- y ~ I(large_value^2) +
    I(large_value^9) +
    predictor +
    grp +
    I(large_value^9):grp +
    duplicate +
    sparse_ext

  ref_e <- stats::glm(f_e, family = stats::poisson(), data = df_e)
  cpu_e <- sm_glm(f_e, family = stats::poisson(), data = df_e, device = "cpu", threads = 2L)
  gpu_e <- sm_glm(f_e, family = stats::poisson(), data = df_e, device = "gpu", threads = 2L)
  expect_true(gpu_e$used_gpu)
  expect_true(cpu_e$converged && gpu_e$converged)
  expect_identical(gpu_e$rank, ref_e$rank)
  expect_identical(is.na(coef(gpu_e)), is.na(coef(ref_e)))
  ok_e <- !is.na(coef(ref_e))
  expect_lt(
    max(abs(coef(gpu_e)[ok_e] - coef(ref_e)[ok_e]) / pmax(abs(coef(ref_e)[ok_e]), 1e-130)),
    1e-7
  )
  expect_equal(gpu_e$deviance, cpu_e$deviance, tolerance = 1e-9)
  expect_equal(gpu_e$deviance, ref_e$deviance, tolerance = 1e-9)
})
