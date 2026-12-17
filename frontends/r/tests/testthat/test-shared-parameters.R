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
  withr::local_options(smkov.auto_r = TRUE, smkov.ir_jit = "jit", smkov.report = TRUE)
  rate <- function(mult) {
    force(mult)
    function(t, d, i, curve) mult * sm_interp(curve, i + pmax(0, t - d))
  }
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  model <- build_model(ss, transitions = list("a -> b" = rate(0.1), "a -> c" = rate(0.2)))
  data <- data.frame(i = c(0, 20, 4094))
  params <- list(other = 5, curve = seq_len(4096) / 4096)
  res <- solve_model(
    model, "a", 2, 4,
    data = data, params = params,
    cashflows = cashflows(ss, paid = cf_state_rate(a = 1)),
    views = list(raw = view_raw())
  )
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(
      model, "a", 2, 4,
      data = data, params = params,
      cashflows = cashflows(ss, paid = cf_state_rate(a = 1)),
      views = list(raw = view_raw())
    )
  )
  expect_true(all(sm_report(res)$table$tier == "A"))
  expect_equal(res$probability, ref$probability, tolerance = 1e-12)
  expect_equal(res$cashflows, ref$cashflows, tolerance = 1e-12)

  params$curve[1L] <- 42
  res2 <- solve_model(model, "a", 2, 4, data = data, params = params)
  expect_false(identical(res2$probability, res$probability))
})

test_that("staged rows share cuts and match plain R across different scalar captures", {
  withr::local_options(smkov.auto_r = TRUE, smkov.ir_jit = "jit", smkov.report = TRUE)
  rate <- function(a) {
    force(a)
    function(t, d, x) exp(exp(t * log(1 - x)) + ifelse(d < a, d + x + t, x + t))
  }
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  model <- build_model(ss, transitions = list("a -> b" = rate(0.1), "a -> c" = rate(0.2)))
  data <- data.frame(x = c(0.02, 0.04, 0.05))
  res <- solve_model(model, "a", 2, 24, data = data)
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(model, "a", 2, 24, data = data)
  )
  expect_true(all(sm_report(res)$table$tier == "A"))
  expect_equal(res$probability, ref$probability, tolerance = 1e-12)
})
