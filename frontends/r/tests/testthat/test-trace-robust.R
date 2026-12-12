test_that("monomial polynomials, poly(), approx(), cut() and array ops trace accurately", {
  # 1. Raw monomials, dot-monomials, 2D matrix polynomials, and params matrix dim preservation
  coef_mat <- matrix(seq(0.01, 0.16, length.out = 16), 4, 4)
  coef_vec <- c(0.2, -0.05, 0.03, -0.01, 0.004, -0.001, 0.0005)
  f_poly <- function(t, d, coef, coef_matrix) {
    x <- t / 5
    y <- d / 5
    p1 <- coef[1L] +
      coef[2L] * y +
      coef[3L] * y^2 +
      coef[4L] * y^3 +
      coef[5L] * y^4 +
      coef[6L] * y^5 +
      coef[7L] * y^6
    p2 <- as.vector(outer(x, 0:6, "^") %*% coef)
    p3 <- rowSums((outer(x, 0:3, "^") %*% coef_matrix) * outer(y, 0:3, "^"))
    p4 <- coef_matrix[2L, 3L] * nrow(coef_matrix) + ncol(coef_matrix) * 0.01
    p1 + p2 + p3 + p4
  }
  tr_p <- smkov:::trace_function(
    f_poly,
    list(t = "t", d = "d", coef = length(coef_vec), coef_matrix = length(coef_mat)),
    param_values = list(coef = coef_vec, coef_matrix = coef_mat)
  )
  expect_true(tr_p$ok)
  pts_p <- list(
    t = c(0, 1, 2.5, 4),
    d = c(0, 0.5, 2, 5),
    params = list(coef = coef_vec, coef_matrix = coef_mat)
  )
  expect_true(smkov:::trace_check(tr_p, pts_p, 4L))

  # 2. stats::poly (raw = TRUE and orthogonal with fitted coefs)
  train_x <- seq(0, 10, length.out = 25)
  ortho_coefs <- attr(stats::poly(train_x, 3), "coefs")
  w_p <- c(0.4, -0.2, 0.1)
  f_rpoly <- function(t, d) {
    as.vector(stats::poly(t, 3, raw = TRUE) %*% w_p) +
      as.vector(poly(d, 3, coefs = ortho_coefs) %*% w_p)
  }
  tr_rp <- smkov:::trace_function(f_rpoly, list(t = "t", d = "d"))
  expect_true(tr_rp$ok)
  expect_true(smkov:::trace_check(
    tr_rp,
    list(t = c(0, 1.5, 4, 8), d = c(0.5, 2, 5, 9), params = list()),
    4L
  ))

  # 3. approx() (linear, constant, concrete + params knots/vals, rule 1/2, yleft/yright)
  knots <- c(0, 1, 3, 6)
  vals <- c(0.1, 0.25, 0.6, 0.9)
  f_approx <- function(t, d, kv, yv) {
    stats::approx(knots, vals, xout = t, rule = 2)$y +
      approx(kv, yv, xout = d, method = "linear", rule = 2)$y +
      approx(knots, vals, xout = d, method = "constant", f = 0.5, yleft = 0.05, yright = 1.0)$y
  }
  tr_a <- smkov:::trace_function(
    f_approx,
    list(t = "t", d = "d", kv = 4L, yv = 4L),
    param_values = list(kv = knots, yv = vals)
  )
  expect_true(tr_a$ok)
  pts_a <- list(
    t = c(-1, 0, 0.5, 2.2, 6, 8),
    d = c(-0.5, 0, 1.5, 3, 5.5, 7),
    params = list(kv = knots, yv = vals)
  )
  expect_true(smkov:::trace_check(tr_a, pts_a, 6L))

  # 4. cut(..., labels = FALSE) + array(), aperm(), tcrossprod(), head(), tail(), as.numeric()
  br <- c(0, 1, 3, 6)
  f_arr <- function(t, d) {
    b1 <- cut(d, br, labels = FALSE, right = TRUE, include.lowest = TRUE)
    b2 <- cut(t, br, labels = FALSE, right = FALSE, include.lowest = FALSE)
    a3 <- array(c(t, d, t + 1, d + 1, t + 2, d + 2, t + 3, d + 3), dim = c(2L, 2L, 2L))
    ap <- aperm(a3, c(3L, 1L, 2L))
    m <- matrix(c(t, d, t + 1, d + 2), 2L, 2L)
    tc <- tcrossprod(m)
    as.numeric(b1) +
      as.numeric(b2) +
      sum(head(as.vector(ap), 4L)) +
      sum(tail(as.vector(tc), 2L))
  }
  tr_ar <- smkov:::trace_function(f_arr, list(t = "t", d = "d"))
  expect_true(tr_ar$ok)
  pts_ar <- list(t = 2.9, d = 1.0, params = list())
  expect_true(smkov:::trace_check(tr_ar, pts_ar, 1L))
  # Vectorized cut() across all boundary combinations (P = 4)
  f_cut <- function(t, d) {
    as.numeric(cut(d, br, labels = FALSE, right = TRUE, include.lowest = TRUE)) +
      as.numeric(cut(t, br, labels = FALSE, right = FALSE, include.lowest = FALSE))
  }
  tr_cut <- smkov:::trace_function(f_cut, list(t = "t", d = "d"))
  expect_true(tr_cut$ok)
  expect_true(smkov:::trace_check(
    tr_cut,
    list(t = c(0.1, 1.0, 2.9, 5.5), d = c(0.0, 1.0, 3.0, 6.0), params = list()),
    4L
  ))
})

test_that("dynamic 1D/2D array indexing and base::/stats:: qualified calls compile end-to-end", {
  # Dynamic 1D and 2D indexing on params/ext vectors & matrices + qualified base::/stats:: calls
  ss <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "disabled -> active", "disabled -> dead", "active -> dead")
  )
  q_vec <- c(0.01, 0.02, 0.04, 0.08, 0.12)
  rate_table <- matrix(seq(0.02, 0.20, length.out = 12), 3L, 4L)
  knots <- c(0.5, 1.5, 2.5)
  m <- build_model(
    ss,
    transitions = list(
      "active -> disabled" = function(t, age, q_par) {
        idx <- base::pmin(base::pmax(base::floor(t) + 1L, 1L), length(q_par))
        q_par[idx] * (1 + 0.01 * stats::pnorm((age - 45) / 10))
      },
      "disabled -> active" = function(t, d, age, rates) {
        i <- base::pmin(base::pmax(base::floor(t) + 1L, 1L), nrow(rates))
        j <- base::pmin(base::pmax(findInterval(d, knots) + 1L, 1L), ncol(rates))
        rates[cbind(i, j)] + 0.01 * stats::plogis((age - 50) / 10)
      },
      "disabled -> dead" = function(t, d, coef) {
        x <- d / 4
        base::pmax(0.005, as.vector(outer(x, 0:4, "^") %*% coef) + 0.001 * t)
      },
      "active -> dead" = 0.004
    )
  )
  df <- data.frame(age = seq(35, 65, length.out = 12))
  pr <- list(q_par = q_vec, rates = rate_table, coef = c(0.02, 0.01, -0.005, 0.002, 0.001))
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE, smkov.kernel = "generic"),
    solve_model(m, "active", 2, 6, data = df, params = pr, threads = 1L)
  )
  for (mode in c("jit", "interpret")) {
    got <- withr::with_options(
      list(
        smkov.auto_r = TRUE,
        smkov.ir_jit = mode,
        smkov.kernel = "generic",
        smkov.report = TRUE
      ),
      solve_model(m, "active", 2, 6, data = df, params = pr, threads = 2L)
    )
    expect_equal(got$probability, ref$probability, tolerance = 1e-12)
    expect_identical(unique(sm_report(got)$table$tier), "A")
  }

  # Matrix dim change in params (3x4 -> 4x3, same length 12) invalidates cached trace cleanly
  pr2 <- pr
  pr2$rates <- matrix(seq(0.02, 0.20, length.out = 12), 4L, 3L)
  ref2 <- withr::with_options(
    list(smkov.auto_r = FALSE, smkov.kernel = "generic"),
    solve_model(m, "active", 2, 6, data = df, params = pr2, threads = 1L)
  )
  got2 <- withr::with_options(
    list(smkov.auto_r = TRUE, smkov.kernel = "generic"),
    solve_model(m, "active", 2, 6, data = df, params = pr2, threads = 2L)
  )
  expect_equal(got2$probability, ref2$probability, tolerance = 1e-12)

  # Out-of-bounds dynamic indexing returns NA_real_ (matching base R)
  tr_oob <- smkov:::trace_function(function(t) q_vec[floor(t) + 1L], list(t = "t"))
  expect_true(tr_oob$ok)
  expect_true(smkov:::trace_check(tr_oob, list(t = c(0, 2, 4, 10), params = list()), 4L))

  # Live OpenCL FP64 parity for dynamic indexing and polynomial evaluation.
  if (has_fp64_test_gpu()) {
    gpu <- withr::with_options(
      list(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE, smkov.kernel = "generic"),
      solve_model(m, "active", 2, 6, data = df, params = pr, threads = 1L)
    )
    expect_equal(gpu$probability, ref$probability, tolerance = 1e-12)
  }
})

test_that("traced base R functions give R's own numbers at the edges", {
  # The probe that accepts a trace compares at a few ordinary points. These are the
  # points where a rewritten function differs: halves, negative and missing numbers,
  # infinite and huge divisors, and numbers that are no logical values.
  functions <- list(
    "%% Inf" = function(x) x %% Inf,
    "%% -Inf" = function(x) x %% -Inf,
    "%% 1e300" = function(x) x %% 1e300,
    "%/% Inf" = function(x) x %/% Inf,
    "%/% 1e300" = function(x) x %/% 1e300,
    "%/% 3" = function(x) x %/% 3,
    "as.logical" = function(x) as.logical(x) * 0.25,
    "as.logical of a comparison" = function(x) as.logical(x > 1) + 1,
    "round 0" = function(x) round(x),
    "round 1" = function(x) round(x, 1),
    "round 2" = function(x) round(x, 2),
    "round 12" = function(x) round(x, 12),
    "round -1" = function(x) round(x, -1),
    "round -5" = function(x) round(x, -5)
  )
  x <- c(0, 0.15, 0.25, 0.35, 0.45, 1.005, 2.5, 2.675, 5, 7.25, 15, 25, 137265.8, 1e15, 3e17)
  x <- c(x, -x, NaN, Inf, -Inf)
  # One kind of missing and one zero: the sign of zero does not reach a rate.
  plain <- function(value) {
    value <- as.double(value) + 0
    replace(value, is.na(value), NA)
  }
  for (name in names(functions)) {
    f <- functions[[name]]
    tr <- smkov:::trace_function(f, list(x = "t"))
    expect_true(tr$ok, info = name)
    # R warns about the digits that %/% loses for 3e17.
    suppressWarnings({
      got <- smkov:::trace_eval(tr, list(x = x, params = list()), length(x))
      want <- f(x)
    })
    expect_identical(plain(got), plain(want), info = name)
  }
})

test_that("%% and %/% with huge and infinite divisors are R's in a solve", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(
    ss,
    transitions = list(
      "a -> b" = function(t, x, none) {
        0.1 * ((t + x) %% (1 / none)) + 0.02 * (-x %/% (1e300 * x)) + 0.05
      }
    )
  )
  data <- data.frame(x = c(0.5, 1, 2), none = 0)
  run <- function(..., tier = "A") {
    withr::local_options(list(smkov.kernel = "generic", smkov.report = TRUE, ...))
    result <- solve_model(model, "a", 2, 6, data = data, threads = 1L)
    expect_identical(unique(sm_report(result)$table$tier), tier)
    result$probability
  }
  # t + x and -1, as R gives them
  expected <- exp(-2 * (0.1 * (1 + data$x) - 0.02 + 0.05))
  ref <- run(smkov.auto_r = FALSE, smkov.device = "cpu", tier = "C")
  expect_equal(unname(ref[nrow(ref), , "a"]), expected, tolerance = 1e-12)
  for (mode in c("jit", "interpret")) {
    expect_equal(run(smkov.ir_jit = mode, smkov.device = "cpu"), ref, tolerance = 1e-12)
  }
  if (has_fp64_test_gpu()) {
    gpu <- run(smkov.device = "gpu:1d", smkov.gpu_fallback = FALSE)
    expect_equal(gpu, ref, tolerance = 1e-12)
  }
})

test_that("tcrossprod() of a traced vector is a matrix, as in R", {
  f <- function(t) {
    m <- tcrossprod(c(t, 2 * t, 1))
    m[1L, 2L] + 10 * m[3L, 2L] + 100 * nrow(m)
  }
  tr <- smkov:::trace_function(f, list(t = "t"))
  expect_true(tr$ok)
  got <- smkov:::trace_eval(tr, list(t = 0.5, params = list()), 1L)
  expect_equal(as.vector(got), f(0.5), tolerance = 1e-14)
})
