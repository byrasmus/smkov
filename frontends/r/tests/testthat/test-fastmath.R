# The fast elementary functions must match base R to within a few ulp.

fm <- function(id, x) smkov:::.sm_math(x, id)

check_close <- function(f, e, abs_tol = 0) {
  ok <- is.finite(e)
  expect_identical(is.na(f), is.na(e))
  expect_identical(f[!ok & !is.na(e)], e[!ok & !is.na(e)])
  err <- abs(f[ok] - e[ok])
  expect_true(
    all(err <= 4 * .Machine$double.eps * abs(e[ok]) + abs_tol),
    info = paste("max rel err", max(err / pmax(abs(e[ok]), 1e-300)))
  )
}

set.seed(42)
wide <- c(
  -10^seq(-300, 2.8, length.out = 2000),
  10^seq(-300, 2.8, length.out = 2000),
  runif(20000, -50, 50),
  runif(5000, -1, 1),
  0,
  -0,
  NA,
  NaN,
  Inf,
  -Inf
)

test_that("exp is accurate on the whole range, incl. subnormal results", {
  x <- c(
    wide,
    seq(-745.2, -700, length.out = 500),
    seq(700, 709.9, length.out = 200),
    709.78,
    710,
    -746
  )
  check_close(fm(0L, x), exp(x))
})

test_that("sm_exp preserves R's integer and matrix semantics", {
  expect_identical(sm_exp(1:3), exp(1:3))
  x <- matrix(c(0.5, 1, 2, 3), nrow = 2)
  expect_equal(sm_exp(x), exp(x), tolerance = 4 * .Machine$double.eps)
})

test_that("log and log1p are accurate", {
  pos <- c(
    10^seq(-320, 307, length.out = 5000),
    runif(10000, 0, 10),
    1,
    2,
    .Machine$double.xmin,
    5e-324,
    1e-310,
    0,
    -1,
    NA,
    NaN,
    Inf,
    -Inf
  )
  check_close(fm(1L, pos), suppressWarnings(log(pos)))
  x <- c(
    -1 + 10^seq(-15, -1, length.out = 200),
    10^seq(-300, 300, length.out = 2000),
    -10^seq(-300, -0.01, length.out = 500),
    runif(10000, -0.999, 10),
    -1,
    -2,
    NA,
    NaN,
    Inf
  )
  check_close(fm(2L, x), suppressWarnings(log1p(x)))
})

test_that("expm1 and tanh are accurate", {
  check_close(fm(3L, wide), expm1(wide))
  check_close(fm(6L, wide), tanh(wide))
})

test_that("sin and cos are accurate", {
  x <- c(
    runif(20000, -100, 100),
    runif(5000, -1e6, 1e6),
    seq(-50 * pi, 50 * pi, by = pi / 4),
    10^seq(-300, 0, length.out = 500),
    1e10,
    1e300,
    0,
    -0,
    NA,
    NaN,
    Inf,
    -Inf
  )
  expected_sin <- suppressWarnings(sin(x))
  expected_cos <- suppressWarnings(cos(x))
  check_close(fm(4L, x), expected_sin, abs_tol = 2e-16 * pmax(1, abs(x[is.finite(expected_sin)])))
  check_close(fm(5L, x), expected_cos, abs_tol = 2e-16 * pmax(1, abs(x[is.finite(expected_cos)])))
})

test_that("user functions get the fast versions only when they use base R's", {
  shim <- smkov:::with_fast_math
  f <- function(x) exp(x) + log(x) + sin(x)
  g <- shim(f)
  expect_false(identical(environment(g), environment(f)))
  expect_equal(g(c(0.5, 2)), f(c(0.5, 2)), tolerance = 1e-15)
  my <- local({
    exp <- function(x) 42
    function(x) exp(x)
  })
  expect_equal(shim(my)(1), 42)
  expect_equal(shim(function(x) log(x, base = 2))(8), 3)
  expect_equal(shim(function(x) exp(x))(1i), exp(1i))
  withr::local_options(smkov.fast_math = FALSE)
  expect_identical(environment(shim(f)), environment(f))
})

test_that("traced IR SIMD ops match base R for sqrt, pow, min/max and rounding", {
  ss <- state_space(c("a", "b"), "a -> b")
  f <- function(t, age) {
    0.01 *
      sqrt(t + 1) +
      0.002 * (age / 40)^1.5 +
      0.001 * pmin(pmax(floor(t), 0), ceiling(t / 2) + trunc(age / 50))
  }
  mod <- build_model(ss, transitions = list("a -> b" = f))
  dat <- data.frame(age = c(30, 45, 60, 75))
  withr::local_options(smkov.report = TRUE)
  res_traced <- solve_model(
    mod,
    initial_at("a"),
    horizon = 5,
    steps_per_unit = 4,
    data = dat,
    probability = prob_state(),
    threads = 1
  )
  res_r <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(
      mod,
      initial_at("a"),
      horizon = 5,
      steps_per_unit = 4,
      data = dat,
      probability = prob_state(),
      threads = 1
    )
  )
  expect_identical(unique(sm_report(res_traced)$table$tier), "A")
  expect_false(any(sm_report(res_r)$table$tier == "A"))
  expect_equal(res_traced$probability, res_r$probability, tolerance = 1e-13)
})
