# Tracing R functions into the IR (R/trace.R).

points <- function(point_count = 40, params = list()) {
  set.seed(7)
  list(
    t = runif(point_count, 0, 40),
    d = runif(point_count, 0, 20),
    age = runif(point_count, 20, 80),
    salary = runif(point_count, 1, 3),
    params = params
  )
}

test_that("arithmetic, elementary functions and the masked functions trace and match R", {
  fs <- list(
    function(t, age) 0.0005 * exp(0.09 * (age + t - 20)),
    function(d) 0.8 * exp(-0.7 * d) + 0.05,
    function(age) pmax(65 - age, 0),
    function(t, d, age) ifelse(d > 2, 0.01 * exp(0.03 * (age + t)), 0.02),
    function(t, salary) {
      x <- salary * (1 + 0.02 * t)
      -x / 2 + sqrt(x) - log1p(x)
    },
    function(d) as.numeric(d >= 0.25),
    function(t, age) pmin(tanh(t / 10), sin(age), cos(t))^2
  )
  for (f in fs) {
    args <- lapply(stats::setNames(nm = names(formals(f))), function(nm) {
      if (nm %in% c("t", "d")) nm else "col"
    })
    tr <- smkov:::trace_function(f, args)
    expect_true(tr$ok, info = deparse(body(f))[1])
    expect_true(smkov:::trace_check(tr, points(), 40), info = deparse(body(f))[1])
  }
})

test_that("a condition on a symbolic value stops the trace instead of taking a branch", {
  tr <- smkov:::trace_function(function(t) if (t > 1) 1 else 2, list(t = "t"))
  expect_false(tr$ok)
  tr <- smkov:::trace_function(function(t) lgamma(t), list(t = "t")) # not in IR version 1
  expect_false(tr$ok)
})

test_that("a value that depends on other points traces but fails the check", {
  f <- function(d) max(d, 1) # max() of all points; pmax() is meant
  tr <- smkov:::trace_function(f, list(d = "d"))
  expect_true(tr$ok)
  expect_false(smkov:::trace_check(tr, points(), 40))
})

test_that("tracing does not execute explicit state changes or random draws", {
  state <- new.env()
  state$calls <- 0L
  increment <- function(x) {
    state$calls <<- state$calls + 1L
    x
  }
  check <- smkov:::trace_function
  update <- check(function(t) increment(t), list(t = "t"))
  expect_false(update$ok)
  expect_identical(update$call[[1L]], quote(`<<-`))
  expect_identical(state$calls, 0L)

  withr::local_seed(11)
  seed <- .Random.seed
  random <- check(function(t) t + stats::runif(length(t)), list(t = "t"))
  expect_false(random$ok)
  expect_identical(random$call[[1L]], quote(stats::runif))
  expect_identical(.Random.seed, seed)
})

test_that("numbers from the function's environment stay run-time data", {
  beta <- c(0.0005, 0.08)
  level <- 1.2
  f <- function(t, age) beta[1] * exp(beta[2] * (age + t - 40)) * level
  tr <- smkov:::trace_function(f, list(t = "t", age = "col"))
  expect_true(tr$ok)
  expect_setequal(tr$ext, c("beta", "level"))
  expect_true(smkov:::trace_check(tr, points(), 40))
  key <- smkov:::ir_key(tr)
  beta <- c(0.0007, 0.09)
  level <- 0.8
  expect_true(smkov:::trace_check(tr, points(), 40)) # the trace reads the new numbers
  expect_identical(smkov:::ir_key(smkov:::trace_function(f, list(t = "t", age = "col"))), key)
})

test_that("params entries, matrices and loops trace", {
  w <- c(0.3, -0.2, 0.5, 0.1, -0.4, 0.2)
  net <- function(t, age, w1, b1, w2) {
    n <- length(t)
    W <- matrix(w1, 2, 3) # nolint: object_name_linter. Uppercase name in the traced function.
    h <- tanh(outer(t / 10, W[1, ]) + outer(age / 50, W[2, ]) + matrix(b1, n, 3, byrow = TRUE))
    log1p(exp(as.vector(h %*% w2)))
  }
  params <- list(w1 = w, b1 = c(0.1, 0, -0.1), w2 = c(1, -1, 0.5))
  tr <- smkov:::trace_function(net, list(t = "t", age = "col", w1 = 6L, b1 = 3L, w2 = 3L))
  expect_true(tr$ok)
  expect_true(smkov:::trace_check(tr, points(params = params), 40))
  poly <- function(t, d, cf) {
    p <- 0
    for (i in 3:0) {
      p <- p * (t / 40) + cf[i + 1] * (1 + d / 20)
    }
    exp(p)
  }
  tr <- smkov:::trace_function(poly, list(t = "t", d = "d", cf = 4L))
  expect_true(tr$ok)
  expect_true(smkov:::trace_check(tr, points(params = list(cf = c(-3, 0.2, -0.1, 0.05))), 40))
})

test_that("the text form is deterministic and equal subexpressions are one node", {
  f <- function(t, age) (age + t) * 0.5 + (age + t) * 0.5
  tr <- smkov:::trace_function(f, list(t = "t", age = "col"))
  txt <- smkov:::ir_text(tr)
  expect_identical(
    txt,
    c(
      "%1 = leaf(age)",
      "%2 = leaf(t)",
      "%3 = +(%1, %2)",
      "%4 = const(0.5)",
      "%5 = *(%3, %4)",
      "%6 = +(%5, %5)",
      "out %6"
    )
  )
  g <- function(t, age) (age + t) * 0.5 + (age + t) * 0.5
  expect_identical(
    smkov:::ir_key(smkov:::trace_function(g, list(t = "t", age = "col"))),
    smkov:::ir_key(tr)
  )
  h <- function(t, age) (age + t) * 0.25 + (age + t) * 0.5
  expect_false(identical(
    smkov:::ir_key(smkov:::trace_function(h, list(t = "t", age = "col"))),
    smkov:::ir_key(tr)
  ))

  left_first <- function(t, age) {
    left <- age + 1
    right <- t * 2
    left + right
  }
  right_first <- function(t, age) {
    right <- t * 2
    left <- age + 1
    left + right
  }
  key <- function(fn) smkov:::ir_key(smkov:::trace_function(fn, list(t = "t", age = "col")))
  expect_identical(key(left_first), key(right_first))
})

test_that("the user's helper functions are traced through, with the masks", {
  floor_at <- function(x, lo) pmax(x, lo)
  cond <- function(x) ifelse(x > 1, x, 0)
  twice <- function(x) floor_at(x, 0) * 2 # a helper that calls a helper
  fs <- list(
    function(t, age) floor_at(0.01 * (age + t - 50), 0),
    function(d) cond(d) + 1,
    function(t) twice(t - 10)
  )
  for (f in fs) {
    args <- lapply(stats::setNames(nm = names(formals(f))), function(nm) {
      if (nm %in% c("t", "d")) nm else "col"
    })
    tr <- smkov:::trace_function(f, args)
    expect_true(tr$ok, info = deparse(body(f)))
    expect_true(smkov:::trace_check(tr, points(), 40), info = deparse(body(f)))
  }
})

test_that("the same function gives the same IR key in two fresh sessions", {
  skip_on_cran()
  code <- paste(
    "f <- function(t, d, age) 0.002 * exp(0.08 * (age + t - 20)) * pmax(1 + exp(-d), 1.5);",
    "cat(smkov:::ir_key(smkov:::trace_function(f, list(t = 't', d = 'd', age = 'col'))))"
  )
  rs <- file.path(R.home("bin"), "Rscript")
  keys <- vapply(1:2, function(i) system2(rs, c("-e", shQuote(code)), stdout = TRUE)[1], "")
  expect_identical(keys[1], keys[2])
  expect_match(keys[1], "^[0-9a-f]+$")
})

test_that("indexing bounds, matrix [[i, j]] and dimension-dropping casts trace safely", {
  w <- c(0.01, 0.02)
  expect_false(
    smkov:::trace_function(function(t, d) w[5] + 0 * t + 0 * d, list(t = "t", d = "d"))$ok
  )

  M <- matrix(c(1, 2, 3, 4), 2, 2) # nolint: object_name_linter. Uppercase capture.
  pts1 <- list(t = 1.5, d = 0.7, params = list())
  f_idx <- function(t, d) M[[1, 2]] + 0.001 * (t + d)
  tr_idx <- smkov:::trace_function(f_idx, list(t = "t", d = "d"))
  expect_true(tr_idx$ok)
  expect_true(smkov:::trace_check(tr_idx, pts1, 1L))

  f_drop <- function(t, d) {
    v <- drop(M[1, , drop = FALSE] * (1 + t))
    u <- as.vector(M[, 1, drop = FALSE] * (1 + d))
    sum(v * u)
  }
  tr_drop <- smkov:::trace_function(f_drop, list(t = "t", d = "d"))
  expect_true(tr_drop$ok)
  expect_true(smkov:::trace_check(tr_drop, pts1, 1L))
})

test_that("log bases, log2, log10, na.rm checks and vector/matrix helpers trace accurately", {
  pts1 <- list(t = 1.5, d = 0.7, params = list())

  f_log <- function(t, d) {
    sum(log(c(2 + t, 3 + d), base = c(2 + d, 3 + t))) +
      log(2, base = d + 2) +
      log2(d + 2) +
      log10(d + 2)
  }
  tr_log <- smkov:::trace_function(f_log, list(t = "t", d = "d"))
  expect_true(tr_log$ok)
  expect_true(smkov:::trace_check(tr_log, pts1, 1L))

  expect_false(
    smkov:::trace_function(function(t, d) sum(t, d, na.rm = TRUE), list(t = "t", d = "d"))$ok
  )
  expect_false(
    smkov:::trace_function(function(t, d) pmin(t, d, na.rm = TRUE), list(t = "t", d = "d"))$ok
  )
  expect_false(
    smkov:::trace_function(function(t, d) pmax(t, d, na.rm = TRUE), list(t = "t", d = "d"))$ok
  )

  f_mat <- function(t, d) {
    M <- cbind(c(1, t), c(d + 1, t + 2)) # nolint: object_name_linter. Uppercase traced name.
    v <- c(t, d)
    m1 <- matrix(c(1, 2, 3), nrow = 1L)
    mean(c(t, d)) +
      sum(rowSums(M)) +
      sum(colSums(M)) +
      sum(rowMeans(M)) +
      sum(colMeans(M)) +
      sum(diag(M)) +
      sum(crossprod(M)) +
      sum(tcrossprod(M)) +
      sum(v %o% c(1, 2)) +
      sum(rep.int(t, 3)) +
      sum(rep_len(v, 5)) +
      sum(v %*% m1) +
      sum(outer(c(t, 1), c(d, 2), "-")) +
      sum(outer(c(t, 1), c(d, 2), `*`)) +
      sum(outer(c(t, 1), c(d, 2), function(a, b) a * a + b))
  }
  tr_mat <- smkov:::trace_function(f_mat, list(t = "t", d = "d"))
  expect_true(tr_mat$ok)
  expect_true(smkov:::trace_check(tr_mat, pts1, 1L))

  f_var <- local({
    matrix <- 0.5
    function(t, d) sum(c(t, d)) + matrix
  })
  tr_var <- smkov:::trace_function(f_var, list(t = "t", d = "d"))
  expect_true(tr_var$ok)
  expect_true(smkov:::trace_check(tr_var, pts1, 1L))
})

test_that("trig, hyperbolic, logistic, subassignment and sweep/apply trace accurately", {
  pts <- list(t = 0.4, d = 0.3, params = list())
  f_ops <- function(t, d) {
    v <- c(t, d, 0.25)
    v[2] <- plogis(d - t)
    v[[3]] <- qlogis(0.6)
    mat <- cbind(c(t + 1, d + 2), c(d + 3, t + 4))
    sw <- sweep(mat, 2, c(0.1, 0.2), "+")
    rs <- apply(sw, 1, sum)
    tan(t * 0.5) +
      sinh(d * 0.5) +
      cosh(t * 0.5) +
      sign(d - 0.5) +
      pmin.int(t, d, 0.35) +
      pmax.int(t, d, 0.1) +
      as.integer(t * 5 + 0.4) +
      sum(v) +
      sum(rs)
  }
  tr <- smkov:::trace_function(f_ops, list(t = "t", d = "d"))
  expect_true(tr$ok)
  expect_true(smkov:::trace_check(tr, pts, 1L))
})

test_that("survival distributions, cumsum/cumprod/diff and findInterval trace accurately", {
  pts <- list(t = 1.4, d = 0.8, params = list())
  knots <- c(0.25, 0.75, 1.5, 3.0)
  f_dist <- function(t, d) {
    v <- c(t, d, 0.5, t + d)
    dnorm(t, 1.0, 0.8) +
      dnorm(d, 0.5, 1.2, log = TRUE) +
      dexp(d, 0.6) +
      pexp(d, 0.6) +
      pexp(t, 0.6, lower.tail = FALSE, log.p = TRUE) +
      dweibull(d, 1.8, 2.0) +
      pweibull(t, 1.8, 2.0) +
      pweibull(d, 1.8, 2.0, lower.tail = FALSE) +
      dlnorm(t + 0.1, 0.2, 0.7) +
      dlogis(d - t, 0.1, 0.9) +
      sum(cumsum(v)) +
      sum(cumprod(v * 0.25 + 1)) +
      sum(diff(v)) +
      sum(diff(v, lag = 2L)) +
      findInterval(d, knots) +
      findInterval(t, knots, rightmost.closed = TRUE, all.inside = TRUE)
  }
  tr <- smkov:::trace_function(f_dist, list(t = "t", d = "d"))
  expect_true(tr$ok)
  expect_true(smkov:::trace_check(tr, pts, 1L))
})

test_that("pnorm, plnorm, qexp, qweibull, inverse hyperbolics and round trace accurately", {
  f_more <- function(t, d) {
    p <- pmin(pmax(0.05 + 0.15 * t + 0.1 * d, 1e-4), 0.9999)
    lp <- log(p)
    pnorm(t - 1.5, 0.2, 0.9) +
      pnorm(d - 2.0, 0.1, 1.3, lower.tail = FALSE) +
      pnorm(t - 8.0, 0, 1, log.p = TRUE) +
      pnorm(d + 5.0, 0, 1, lower.tail = FALSE, log.p = TRUE) +
      plnorm(t + 0.05, 0.2, 0.7) +
      plnorm(d - 0.5, 0.1, 0.6, lower.tail = FALSE) +
      plnorm(t + 0.01, 0.2, 0.7, log.p = TRUE) +
      qexp(p, 0.8) +
      qexp(p, 0.8, lower.tail = FALSE) +
      qexp(lp, 0.8, log.p = TRUE) +
      qweibull(p, 1.7, 2.5) +
      qweibull(p, 1.7, 2.5, lower.tail = FALSE) +
      qweibull(lp, 1.7, 2.5, lower.tail = FALSE, log.p = TRUE) +
      asinh(t - 2.5) +
      acosh(1.0 + d * d + 0.05) +
      atanh(0.8 * tanh(t - d)) +
      round(t * 2.5 - 1.25) +
      round(d * 3.14159, 2) +
      round(t * 100 - 55, -1)
  }
  tr <- smkov:::trace_function(f_more, list(t = "t", d = "d"))
  expect_true(tr$ok)
  pts <- list(t = c(0.1, 0.5, 1.0, 2.5, 3.0), d = c(0.0, 0.2, 1.0, 2.2, 4.0), params = list())
  expect_true(smkov:::trace_check(tr, pts, 5L))
  # Half-to-even rounding on positive and negative halves (digits = 0 and digits = -1)
  f_round <- function(t, d) {
    round(t) + round(d, -1) + round(t * 0.371, 2)
  }
  tr_r <- smkov:::trace_function(f_round, list(t = "t", d = "d"))
  expect_true(tr_r$ok)
  pts_r <- list(
    t = c(-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5),
    d = c(-35, -25, -15, -5, 5, 15, 25, 35),
    params = list()
  )
  expect_true(smkov:::trace_check(tr_r, pts_r, 8L))
  # Stable plogis at extreme negative/positive eta (matches stats::plogis without exp overflow)
  f_logit <- function(t, d) plogis(t) + plogis(d, lower.tail = FALSE)
  tr_l <- smkov:::trace_function(f_logit, list(t = "t", d = "d"))
  expect_true(tr_l$ok)
  pts_l <- list(
    t = c(-800, -50, -1e-6, 0, 1e-6, 50, 800),
    d = c(800, 50, 1e-6, 0, -1e-6, -50, -800),
    params = list()
  )
  expect_true(smkov:::trace_check(tr_l, pts_l, 7L))
  # End-to-end solve parity across JIT and bytecode modes (zero R callbacks)
  ss <- state_space(c("a", "b"), "a -> b")
  m <- build_model(
    ss,
    transitions = list(
      "a -> b" = function(t, d, age) {
        0.02 *
          pnorm((age + t - 50) / 10) +
          0.01 * plnorm(d + 0.2, 0.1, 0.6) +
          0.005 * asinh(d) +
          0.002 * round(t * 2) / 10
      }
    )
  )
  df <- data.frame(age = c(35, 50, 65))
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m, "a", 3, 6, data = df, threads = 1L)
  )
  for (mode in c("jit", "interpret")) {
    got <- withr::with_options(
      list(smkov.auto_r = TRUE, smkov.ir_jit = mode),
      solve_model(m, "a", 3, 6, data = df, threads = 1L)
    )
    expect_equal(got$probability, ref$probability, tolerance = 1e-12)
  }
})

test_that("a trace with the opposite infinity or another vector mode is refused", {
  check <- function(got, want) smkov:::trace_check_values(got, want, 1e-12)
  expect_true(check(c(Inf, 1), c(Inf, 1)))
  expect_false(check(c(-Inf, 1), c(Inf, 1)))

  ss <- state_space(c("a", "b"), "a -> b")
  rate <- function(t, d) 0.1 * as.vector(d * 3, mode = "integer") + 0.05
  solve <- function() {
    model <- build_model(ss, list("a -> b" = rate))
    solve_model(model, "a", 1, 4, threads = 1L)$probability
  }
  reference <- withr::with_options(list(smkov.auto_r = FALSE), solve())
  expect_tree_equal(solve(), reference, tol = 1e-14)
})
