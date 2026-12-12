test_that("a table shares knots across batches but resolves the offset in each batch", {
  ns <- asNamespace("smkov")
  knots <- seq_len(4096L)
  table <- sm_table(data.frame(t = knots, value = knots / 2), t = "t", t_offset = "age")
  leaf <- table$terms[[1L]][[1L]]
  cache <- new.env(parent = emptyenv())
  block <- function(age) {
    ns$table_block(leaf$native, list(age = age), length(age), "table", cache, leaf$uid)
  }
  first <- block(c(12, 14))
  second <- block(16)
  expect_identical(ns$.sm_address(first$par), ns$.sm_address(second$par))
  expect_identical(first$x, c(12, 14))
  expect_identical(second$x, 16)
  expect_error(block(NA_real_), "non-finite")
})

test_that("a solve shares packed lookup tables and keeps each row's captures", {
  ns <- asNamespace("smkov")
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = TRUE, smkov.ir_jit = "jit")
  rate <- function(mult) {
    force(mult)
    function(t, d, i, curve) mult * sm_interp(curve, i + pmax(0, t - d))
  }
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  model <- build_model(ss, transitions = list("a -> b" = rate(0.1), "a -> c" = rate(0.2)))
  data <- data.frame(i = c(0, 20, 4094))
  params <- list(other = 5, curve = seq_len(4096) / 4096)
  plan <- ns$prepare_plan(
    model,
    "a",
    2,
    4,
    data,
    params,
    0,
    NULL,
    cashflows(ss, paid = cf_state_rate(a = 1)),
    list(raw = view_raw()),
    list(record_every = 1L, limits = duration_limits()),
    NULL,
    1L
  )
  rows <- Filter(Negate(is.null), lapply(plan$ir$nodes, function(nd) nd$leaf$native))
  expect_length(rows, 2L)
  cache <- plan$global_cache
  for (j in seq_along(rows)) {
    nat <- rows[[j]]
    for (i in data$i) {
      block <- ns$native_block(nat, list(i = i), params, 1L, "rate", cache = cache)
      bound <- block$binding %||% nat
      if (isTRUE(nat$ir_jit)) {
        expect_false(is.null(block$binding))
        expect_identical(ns$.sm_address(block$par), ns$.sm_address(cache$packed_user))
      }
      result <- ns$.sm_native_probe(
        bound$ptr,
        0.75,
        0.25,
        block$x,
        length(bound$data),
        0L,
        block$par
      )
      expect_equal(result, 0.1 * j * (i + 1.5) / 4096)
    }
  }
  fresh <- function(p) {
    ns$native_block(rows[[1L]], list(i = 0), p, 1L, "rate", cache = new.env(parent = emptyenv()))
  }
  params$curve[1L] <- 42
  block <- fresh(params)
  bound <- block$binding %||% rows[[1L]]
  expect_equal(
    ns$.sm_native_probe(bound$ptr, 0, 0, block$x, length(bound$data), 0L, block$par),
    4.2
  )
  expect_null(fresh(rev(params))$binding)
  params$other <- NA_real_
  expect_null(fresh(params)$binding)
  params$curve[4096L] <- NA_real_
  expect_error(fresh(params), "parameters contain NA")
})

test_that("staged rows share the time table across different scalar captures", {
  ns <- asNamespace("smkov")
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = TRUE, smkov.ir_jit = "jit")
  rate <- function(a) {
    force(a)
    function(t, d, x) exp(exp(t * log(1 - x)) + ifelse(d < a, d + x + t, x + t))
  }
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  model <- build_model(ss, transitions = list("a -> b" = rate(0.1), "a -> c" = rate(0.2)))
  data <- data.frame(x = c(0.02, 0.04, 0.05))
  plan <- ns$prepare_plan(
    model,
    "a",
    3,
    48,
    data,
    list(),
    0,
    NULL,
    cashflows(ss, paid = cf_state_rate(a = 1)),
    list(raw = view_raw()),
    list(record_every = 1L, limits = duration_limits()),
    NULL,
    3L
  )
  leaves <- Filter(function(x) !is.null(x$native), lapply(plan$ir$nodes, function(nd) nd$leaf))
  expect_length(leaves, 2L)
  ev <- ns$new_evaluator(data, list(), list(), 3L, plan$global_cache)
  grid <- (0:143 + 0.5) / 48
  build <- function(id, t) {
    ctx <- ns$new_context(
      id,
      c(b = 3L, n = 144L, k = 144L),
      ns$coord("n", t, id),
      ns$coord("k", grid, "d")
    )
    lapply(leaves, function(leaf) ns$native_factor(leaf, ctx, ev)$native)
  }
  rows <- build("t1", grid)
  if (isTRUE(leaves[[1L]]$native$ir_jit)) {
    expect_false(is.null(rows[[1L]]$ir$stage))
    expect_identical(ns$.sm_address(rows[[1L]]$par), ns$.sm_address(rows[[2L]]$par))
    other <- build("t2", grid + 1)
    expect_false(identical(ns$.sm_address(rows[[1L]]$par), ns$.sm_address(other[[1L]]$par)))
    for (j in 1:2) {
      r <- rows[[j]]
      expect_equal(
        ns$.sm_native_probe(r$ptr, 0, 0.15, r$x, r$nx, 0L, r$par),
        rate(j / 10)(grid[1], 0.15, data$x[1])
      )
    }
  }
})
