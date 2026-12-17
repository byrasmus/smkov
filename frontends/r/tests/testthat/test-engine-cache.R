test_that("translated parts with the same code and the same numbers are shared within a solve", {
  withr::local_options(smkov.auto_r = TRUE)
  pay <- function(growth) function(t, salary) salary * (0.5 + growth * t)
  ss <- ss_id()
  run <- function() {
    cf <- cashflows(
      ss,
      a = cf_state_rate(disabled = pay(0.03)),
      b = cf_state_rate(disabled = pay(0.03)),
      c = cf_state_rate(healthy = pay(0.25))
    )
    solve_model(
      model_id(ss),
      mix_initial(),
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = cf,
      views = list(raw = view_raw(), w = view_total(weight = pay(0.07)))
    )
  }
  ref <- withr::with_options(list(smkov.reuse = FALSE), run())
  expect_tree_equal(run()$cashflows, ref$cashflows, tol = 1e-12)
})

test_that("the limit of the compile cache is a positive finite number of bytes", {
  withr::local_options(smkov.cpp_cache_limit = -1)
  expect_error(smkov:::cpp_cache_limit(), "positive number of bytes")
  withr::local_options(smkov.cpp_cache_limit = Inf)
  expect_error(smkov:::cpp_cache_limit(), "finite")
})

test_that("failed native splits are retried after eviction from the session cache", {
  env <- smkov:::.sm_env
  previous <- env$cpp_split
  withr::defer(env$cpp_split <- previous)
  env$cpp_split <- NULL
  attempts <- new.env(parent = emptyenv())
  attempts$count <- 0L
  local_mocked_bindings(
    cpp_split_build = function(...) {
      attempts$count <- attempts$count + 1L
      NULL
    },
    .package = "smkov"
  )
  split <- function(id) smkov:::cpp_split_spec(list(code = id), list(), FALSE, FALSE)
  keys <- sprintf("split-%d", seq_len(256L))
  for (key in keys) {
    split(key)
  }
  split(tail(keys, 1L))
  expect_identical(attempts$count, length(keys))
  split(keys[[1L]])
  expect_identical(attempts$count, length(keys) + 1L)
})

test_that("a model built again reuses the plan and reads its new numbers", {
  withr::local_options(smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  build <- function(k, shared = TRUE) {
    f <- function(t) 0.05 + k * 0.001 * t # k is read from the environment
    g <- if (shared) f else function(t) 0.05 + k * 0.001 * t
    environment(g) <- list2env(list(k = 2 * k))
    if (shared) {
      g <- f
    }
    list(
      model = build_model(
        ss,
        transitions = list("a -> b" = sm_sum(f, function(x) 0.01 * x), "b -> a" = g)
      ),
      cf = cashflows(ss, rate = cf_state_rate(a = sm_product(2, function(d) 1 + d)))
    )
  }
  run <- function(m, data = data.frame(x = c(0.5, 1, 2))) {
    solve_model(
      m$model,
      "a",
      2,
      4,
      data = data,
      cashflows = m$cf,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(m, ...) withr::with_options(list(smkov.reuse = FALSE), run(m, ...))
  first <- run(build(1))
  # the same code with another value in the environment: the new value is used
  second <- build(3)
  out <- run(second)
  expect_identical(out$probability, fresh(second)$probability)
  expect_identical(out$cashflows, fresh(second)$cashflows)
  expect_false(identical(out$probability, first$probability))
  # one function in two places is not the same structure as two functions
  # with the same code that read different numbers
  apart <- build(3, shared = FALSE)
  out <- run(apart)
  expect_identical(out$probability, fresh(apart)$probability)
  # new data of the same shape or integer columns give fresh-identical answers
  out <- run(second, data.frame(x = c(1, 2, 3)))
  expect_identical(out$probability, fresh(second, data.frame(x = c(1, 2, 3)))$probability)
  out <- run(second, data.frame(x = 1:3))
  expect_identical(out$probability, fresh(second, data.frame(x = 1:3))$probability)
})

test_that("a later solve or batch of the same structure gets the numbers of a fresh solve", {
  withr::local_options(smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model <- build_model(
    ss,
    transitions = list(
      "a -> b" = sm_sum(function(t) 0.05 + 0.001 * t, function(x) 0.01 * x),
      "b -> a" = function(d) 0.1 + 0.02 * d
    )
  )
  cf <- cashflows(
    ss,
    rate = cf_state_rate(a = sm_product(2, function(d) 1 + d)),
    bonus = cf_scheduled_event(when = function(x) 0.5 + x, a = 3)
  )
  run <- function(x, batch_size = 2000L) {
    solve_model(
      model,
      "a",
      2,
      4,
      data = data.frame(x = x),
      cashflows = cf,
      batch_size = batch_size,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(...) withr::with_options(list(smkov.reuse = FALSE), run(...))
  x <- c(0.1, 0.4, 0.4, 0.9)
  expect_identical(run(x)$cashflows, fresh(x)$cashflows)
  # the next solve of the same structure, with the bonus at the same steps
  out <- run(x + 1e-9)
  expect_identical(out$cashflows, fresh(x + 1e-9)$cashflows)
  # the bonus at other steps: the event times are this batch's, and so are
  # the tables computed on them
  out <- run(x + 0.3)
  expect_identical(out$cashflows, fresh(x + 0.3)$cashflows)
  # another number of individuals, and batches of two
  out <- run(c(x, 0.2))
  expect_identical(out$cashflows, fresh(c(x, 0.2))$cashflows)
  out <- run(c(0.1, 0.4, 0.1, 0.4), batch_size = 2L)
  expect_identical(out$cashflows, fresh(c(0.1, 0.4, 0.1, 0.4), batch_size = 2L)$cashflows)
})

test_that("a rebuilt model's event times, durations and derived fields are its own", {
  withr::local_options(smkov.hints = FALSE)
  # a state named like a field of the package's objects
  ss <- state_space(c("id", "b"), c("id -> b", "b -> id"))
  build <- function(k, at = 1.5) {
    model <- build_model(
      ss,
      transitions = list("id -> b" = function(t, z) 0.05 + 0.001 * t * z, "b -> id" = function(d) {
        0.1 + 0.02 * d
      }),
      derived = list(z = function(x) k * x)
    )
    cf <- cashflows(
      ss,
      rate = cf_state_rate(id = function(d) 1 + d),
      bonus = cf_scheduled_event(when = function(x) k / 4 + x, id = 3),
      anniversary = cf_duration_event(at = list(id = at), id = 7)
    )
    list(model = model, cf = cf)
  }
  run <- function(m) {
    solve_model(
      m$model,
      "id",
      2,
      4,
      data = data.frame(x = c(0.1, 0.4, 0.9)),
      cashflows = m$cf,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(m) withr::with_options(list(smkov.reuse = FALSE), run(m))
  first <- run(build(1))
  for (m in list(build(2), build(2, at = 0.75), build(1))) {
    out <- run(m)
    expect_identical(out$probability, fresh(m)$probability)
    expect_identical(out$cashflows, fresh(m)$cashflows)
  }
  expect_false(identical(run(build(2))$cashflows, first$cashflows))
})
