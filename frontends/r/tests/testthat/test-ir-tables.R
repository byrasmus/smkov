# The operations a counted solve (options(smkov.kernel_counters = TRUE))
# evaluated more often than planned: a data frame with the leaf, scope
# ("table" or "row"), operation, required (its projection) and logical
# evaluations. An interpreted table computes each operation on its own axes.
# A compiled row or table computes each operation at most at each of its
# points, and above the projection only where its unit carries a reason
# (smkov::ir::Recompute), which the report shows (sm_report()$table$recomputed).
ir_work_unexplained <- function(result) {
  counts <- attr(result, "ir_counts")
  explained <- function(bits) {
    !is.null(bits) &&
      bits > 0L &&
      !bitwAnd(as.integer(bits), smkov:::engine_const("recompute_unexplained"))
  }
  check <- function(nodes, scope, label, compiled, bits) {
    if (!nrow(nodes) || anyNA(nodes$required)) {
      return(NULL)
    }
    logical <- nodes$visits - nodes$padding
    # a compiled unit's points; its code computes a value that is the same
    # along a row once per row
    points <- if (compiled) {
      max(nodes$required)
    } else {
      nodes$required
    }
    bad <- logical > points |
      logical < nodes$required |
      (logical > nodes$required & !explained(bits))
    if (!any(bad)) {
      return(NULL)
    }
    data.frame(
      leaf = label,
      scope = scope,
      op = nodes$op[bad],
      required = nodes$required[bad],
      logical = logical[bad],
      stringsAsFactors = FALSE
    )
  }
  rows <- list()
  for (batch in counts) {
    for (t in batch$tables) {
      rows[[length(rows) + 1L]] <- check(t$nodes, "table", t$label, isTRUE(t$compiled), t$recompute)
    }
    for (k in batch$kernel) {
      if (!is.null(k)) {
        rows[[length(rows) + 1L]] <- check(k, "row", k$leaves[1L] %||% "", TRUE, k$recompute[1L])
      }
    }
  }
  out <- do.call(
    rbind,
    c(
      rows,
      list(data.frame(
        leaf = character(),
        scope = character(),
        op = character(),
        required = numeric(),
        logical = numeric()
      ))
    )
  )
  rownames(out) <- NULL
  out
}

test_that("counted syntax translation preserves a lazy parameter branch", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  local_compiled()
  withr::local_options(smkov.kernel_counters = TRUE)
  rate <- sm_r(function(t, d, age, logarithm) {
    z <- 0.001 * (age + t) * (1 + d)
    if (logarithm > 0) log1p(z) else exp(z) / 100
  })
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  m <- build_model(ss, transitions = list("a -> b" = 0.15, "b -> c" = rate))
  run <- function(logarithm) {
    solve_model(
      m,
      "a",
      2,
      4,
      data = data.frame(age = c(40, 60)),
      params = list(logarithm = logarithm),
      threads = 2,
      duration_limits = duration_limits(probability = 0.75)
    )
  }
  for (mode in 0:1) {
    measured <- run(mode)
    expect_identical(attr(measured, "kernel"), "compiled")
    counters <- attr(measured, "ir_counts")[[1L]]$kernel[[1L]]
    taken <- if (mode == 1L) "log1p" else "exp"
    skipped <- if (mode == 1L) "exp" else "log1p"
    expect_gt(counters$visits[counters$op == taken], 0)
    expect_equal(counters$visits[counters$op == skipped], 0)
    expect_equal(counters$padding[counters$op == skipped], 0)
    expect_true(all(counters$padding >= 0 & counters$padding <= counters$visits))
    expect_true(all(is.na(counters$required)))
    reference <- withr::with_options(list(smkov.kernel_counters = FALSE), run(mode))
    expect_equal(measured$probability, reference$probability, tolerance = 1e-12)
  }
})

test_that("nested duration tables share work on distinct cells and preserve the tail", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  shape <- function(a) sin(a) + log1p(a)
  rates <- list(
    "well -> ill" = 0.05,
    "ill -> dead" = function(t, d, age) {
      exp((shape(age + d) + shape(t + d) + shape(2 * d) + 0.001 * age * t) / 8) / 100
    },
    "ill -> well" = function(t, d, age) {
      exp((shape(age + d) + shape(t + d) + shape(2 * d) + 0.001 * age * t + d / 4) / 9) / 100
    }
  )
  ss <- state_space(c("well", "ill", "dead"), names(rates))
  m <- build_model(ss, transitions = rates)
  run <- function(age = c(40, 55, 67)) {
    solve_model(
      m,
      "well",
      3,
      8,
      data = data.frame(age = age),
      duration_limits = duration_limits(intensity = 1, probability = 2)
    )
  }
  result <- run()
  tab <- sm_report(result)$table
  expect_setequal(tab$axes, c("b,k", "n,k", "k", "b,n,k"))
  expect_equal(tab$evaluations[match(c("b,k", "n,k", "k"), tab$axes)], c(27, 216, 9))
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_equal(result$probability, expected$probability, tolerance = 1e-12)
  expect_setequal(sm_report(run(c(40, 55)))$table$axes, "b,n,k")

  measured <- withr::with_options(
    list(smkov.kernel_counters = TRUE, smkov.cpp_native_isa = FALSE),
    run()
  )
  expect_equal(measured$probability, result$probability, tolerance = 1e-12)
  ir <- attr(measured, "ir_counts")[[1L]]
  point_axes <- vapply(ir$tables, function(x) paste(x$axes, collapse = ","), "")
  expect_setequal(point_axes, c("b,k", "n,k", "k"))
  expect_length(ir$tables, 3L)
  table_rows <- c("b,k" = 3, "n,k" = 24, "k" = 1)
  sin_visits <- vapply(ir$tables, function(x) x$nodes$visits[x$nodes$op == "sin"], 0)
  widths <- if (smkov:::.sm_simd_available()) c(2, 4, 8) else 1
  fits <- vapply(
    widths,
    function(w) {
      isTRUE(all.equal(sin_visits, unname(table_rows[point_axes]) * ceiling(9 / w) * w))
    },
    logical(1)
  )
  expect_true(any(fits))
  sin_padding <- vapply(ir$tables, function(x) x$nodes$padding[x$nodes$op == "sin"], 0)
  expect_equal(sin_visits - sin_padding, unname(table_rows[point_axes]) * 9)
  expect_length(ir$kernel, 2L)
  expect_false(any(vapply(
    ir$kernel,
    function(nodes) any(nodes$op %in% c("sin", "log1p")),
    logical(1)
  )))
})

test_that("large active rows reuse a single costly duration term in an existing stage", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  local_compiled()
  withr::local_options(smkov.kernel_counters = TRUE)
  shape <- function(a) sin(a) + log1p(a)
  rate <- function(t, d, age) 0.01 + 0.001 * (0.001 * t + shape(age + d) + sin(2 * d))
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  m <- build_model(ss, transitions = list("a -> b" = 0.05, "b -> c" = rate))
  data <- data.frame(age = seq(40, 60, length.out = 200))
  run <- function(limit = NULL) {
    solve_model(
      m,
      "a",
      5,
      30,
      data = data,
      record_interval = 5,
      duration_limits = duration_limits(intensity = limit)
    )
  }
  result <- run()
  expect_identical(attr(result, "kernel"), "compiled")
  ops <- attr(result, "ir_counts")[[1L]]
  expect_length(ops$kernel, 1L)
  expect_false("sin" %in% ops$kernel[[1L]]$op)
  duration <- Filter(function(table) identical(table$axes, "k"), ops$tables)
  expect_length(duration, 1L)
  nodes <- duration[[1L]]$nodes
  sine <- nodes[nodes$op == "sin", ]
  expect_equal(sine$visits - sine$padding, 150)

  clipped <- attr(run(limit = 1), "ir_counts")[[1L]]
  expect_true("sin" %in% clipped$kernel[[1L]]$op)
  expect_length(Filter(function(table) identical(table$axes, "k"), clipped$tables), 0L)
  reference <- withr::with_options(
    list(smkov.auto_r = FALSE, smkov.kernel_counters = FALSE),
    run()
  )
  expect_equal(result$probability, reference$probability, tolerance = 1e-12)

  pointer <- smkov:::native_pointer
  local_mocked_bindings(
    native_pointer = function(native) {
      if (identical(native$stage_count, 2L)) {
        stop("extended row unavailable")
      }
      pointer(native)
    },
    .package = "smkov"
  )
  fallback <- run()
  ops <- attr(fallback, "ir_counts")[[1L]]
  expect_true("sin" %in% ops$kernel[[1L]]$op)
  expect_false("log1p" %in% ops$kernel[[1L]]$op)
  expect_equal(fallback$probability, result$probability, tolerance = 1e-12)
})

test_that("the built-in IR evaluator tabulates a duration expression", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.report = TRUE,
    smkov.ir_axis_tables = NULL,
    smkov.fast_math = TRUE,
    smkov.hints = FALSE
  )
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  rate <- function(d) 0.01 + 0.02 * exp(-pmin(d, 1.95))
  model <- build_model(ss, transitions = list("a -> b" = rate, "b -> a" = 0.12))
  run <- function() {
    solve_model(
      model,
      "a",
      2,
      100,
      data = data.frame(x = 1:2),
      record_interval = 1,
      duration_limits = duration_limits(intensity = 1.95)
    )
  }
  actual <- run()
  expect_identical(sm_report(actual)$table$tier, "A")
  off <- withr::with_options(list(smkov.ir_axis_tables = FALSE), run())
  expect_identical(sm_report(off)$table$tier, "C")
  base <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_identical(sm_report(base)$table$tier, "C")
  expect_equal(actual$probability, base$probability, tolerance = 1e-12)

  evaluate <- smkov:::.sm_ir_table
  local_mocked_bindings(
    .sm_ir_table = function(code, literals, inputs, size, reference, count) {
      literals[code[, 1L] == 1L] <- literals[code[, 1L] == 1L] + 0.01
      evaluate(code, literals, inputs, size, reference, count)
    },
    .package = "smkov"
  )
  fallback <- withr::with_options(list(smkov.kernel_counters = TRUE), run())
  tab <- sm_report(fallback)$table
  expect_identical(tab$tier, "C")
  expect_identical(tab$code, "N05")
  expect_identical(fallback$probability, base$probability)
  expect_null(attr(fallback, "ir_counts")[[1L]]$tables)
})

test_that("IR table validation uses the actual inputs of each batch", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.report = TRUE,
    smkov.ir_axis_tables = TRUE,
    smkov.hints = FALSE
  )
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, transitions = list("a -> b" = function(age) 0.01 + 0.0002 * age))
  run <- function() {
    solve_model(model, "a", 1, 4, data = data.frame(age = c(40, 42, 51, 53)), batch_size = 2L)
  }
  base <- withr::with_options(list(smkov.ir_axis_tables = FALSE), run())
  evaluate <- smkov:::.sm_ir_table
  probes <- list()
  local_mocked_bindings(
    .sm_ir_table = function(code, literals, inputs, size, reference, count) {
      ref <- function(age) {
        probes[[length(probes) + 1L]] <<- age
        reference(age)
      }
      if (inputs[[1L]][1L] > 45) {
        literals[code[, 1L] == 1L] <- literals[code[, 1L] == 1L] + 0.01
      }
      evaluate(code, literals, inputs, size, ref, count)
    },
    .package = "smkov"
  )
  out <- run()
  expect_identical(probes, list(c(40, 42), c(51, 53)))
  expect_identical(sm_report(out)$table$code, "N05")
  expect_identical(sm_report(out)$table$tier, "C")
  expect_identical(out$probability, base$probability)
})

test_that("every batch probes a traced function on its own inputs", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.ir_axis_tables = TRUE,
    smkov.hints = FALSE
  )
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(
    ss,
    transitions = list("a -> b" = sm_sum(function(age) 0.01 + 0.0002 * age, function(d) 0.02 * d))
  )
  run <- function() {
    solve_model(model, "a", 1, 4, data = data.frame(age = c(40, 42, 51, 53)), batch_size = 2L)
  }
  base <- withr::with_options(list(smkov.ir_axis_tables = FALSE), run())
  # the engine checks each batch's table against the R function the binding
  # gives it; here that function records its points, and in the second batch
  # it differs from the table, which is then evaluated in R
  ready <- smkov:::answer_ready
  probes <- list()
  local_mocked_bindings(
    answer_ready = function(id, ev) {
      r <- ready(id, ev)
      if (is.null(r$reference) || !identical(names(formals(r$reference)), "age")) {
        return(r)
      }
      reference <- r$reference
      r$reference <- function(age) {
        probes[[length(probes) + 1L]] <<- age
        if (age[1L] > 45) reference(age) + 0.01 else reference(age)
      }
      r
    },
    .package = "smkov"
  )
  out <- run()
  expect_identical(probes, list(c(40, 42), c(51, 53)))
  expect_identical(out$probability, base$probability)
})

test_that("the engine computes traced tables itself, with the numbers R gives", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.ir_axis_tables = TRUE,
    smkov.hints = FALSE
  )
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  base <- sm_sum(function(x) 0.1 + 0.02 * x, function(d) 0.02 * d, function(t) 0.0002 * t)
  model <- build_model(ss, transitions = list("a -> b" = base, "b -> a" = base))
  cf <- cashflows(ss, rate = cf_state_rate(a = sm_sum(1, sm_product(5, base))))
  run <- function() {
    solve_model(
      model,
      "a",
      2,
      6,
      data = data.frame(x = c(0.1, 0.5, 0.9)),
      cashflows = cf,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  # R makes the tables only while the report counts them
  calls <- 0L
  table <- smkov:::.sm_ir_table
  local_mocked_bindings(
    .sm_ir_table = function(...) {
      calls <<- calls + 1L
      table(...)
    },
    .package = "smkov"
  )
  engine <- run()
  expect_identical(calls, 0L)
  in_r <- withr::with_options(list(smkov.report = TRUE), run())
  expect_gt(calls, 0L)
  expect_identical(engine$probability, in_r$probability)
  expect_identical(engine$cashflows, in_r$cashflows)
})

test_that("axis table counters distinguish distinct inputs from SIMD padding", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.ir_axis_tables = TRUE,
    smkov.fast_math = TRUE,
    smkov.kernel_counters = TRUE
  )
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  rate <- function(d) 0.01 + 0.02 * exp(-pmin(d, 1.95))
  back <- function(log_rate) 0.12 + 0.01 * exp(log_rate)
  model <- build_model(ss, transitions = list("a -> b" = rate, "b -> a" = back))
  run <- function() {
    solve_model(
      model,
      "a",
      2,
      100,
      data = data.frame(x = 1:2),
      record_interval = 1,
      params = list(log_rate = 0.3),
      duration_limits = duration_limits(intensity = 1.95)
    )
  }
  result <- run()
  tables <- attr(result, "ir_counts")[[1L]]$tables
  expect_setequal(vapply(tables, function(t) paste(t$axes, collapse = ","), ""), c("n", "k", ""))
  for (t in tables) {
    # 195 midpoints below the cutoff plus the cutoff itself. A scalar
    # parameter needs one evaluation irrespective of the caller's grid.
    points <- if (length(t$axes)) 196 else 1
    expect_equal(t$nodes$required, rep(points, nrow(t$nodes)))
    expect_equal(t$nodes$visits - t$nodes$padding, t$nodes$required)
    expect_true(all(t$nodes$padding[t$nodes$op != "exp"] == 0))
    expect_true(all(t$nodes$padding >= 0))
    if (points == 1 && smkov:::.sm_simd_available()) {
      expect_gt(t$nodes$padding[t$nodes$op == "exp"], 0)
    }
  }
  ordinary <- withr::with_options(list(smkov.kernel_counters = FALSE), run())
  expect_identical(ordinary$probability, result$probability)
  expect_null(attr(ordinary, "ir_counts"))
})

test_that("two-axis tables compute each operation on its own axes", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "generic",
    smkov.ir_axis_tables = TRUE,
    smkov.kernel_counters = TRUE,
    smkov.report = TRUE,
    smkov.hints = FALSE
  )
  ss <- state_space(c("a", "b"), "a -> b")
  rate <- function(attained, sex) 0.0004 * exp(0.06 * (attained - 20)) * (1 + 0.2 * sex)
  model <- build_model(
    ss,
    transitions = list("a -> b" = rate),
    derived = list(attained = function(t, age) age + t)
  )
  data <- data.frame(age = c(30, 45, 58), sex = c(0, 1, 1))
  run <- function(...) solve_model(model, "a", 5, 12, data = data, record_interval = 5, ...)
  result <- run()
  tables <- Filter(
    function(t) identical(t$axes, c("b", "n")),
    attr(result, "ir_counts")[[1L]]$tables
  )
  expect_length(tables, 1L)
  nodes <- tables[[1L]]$nodes
  # the sex term once per individual, the rest at each of 3 x 60 points
  expect_setequal(nodes$required, c(3, 180))
  expect_equal(nodes$visits - nodes$padding, nodes$required)
  expect_identical(nrow(ir_work_unexplained(result)), 0L)
  # small blocks probe each group of rows and give the same numbers
  blocks <- withr::with_options(list(smkov.eval_block = 7L), run())
  expect_identical(blocks$probability, result$probability)
  plain <- withr::with_options(list(smkov.ir_axis_tables = FALSE), run())
  expect_equal(result$probability, plain$probability, tolerance = 1e-12)
})

test_that("a compiled row states why it computes parts on fewer axes at each point", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE, smkov.kernel_counters = TRUE, smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  f <- function(t, d, x) 0.1 + 0.02 * (d + x + 0.01 * t) + 0.05 * sin(d)
  model <- build_model(ss, transitions = list("a -> b" = f, "b -> a" = 0.1))
  result <- solve_model(model, "a", 2, 12, data = data.frame(x = c(0, 0.5, 1)), record_interval = 2)
  tab <- sm_report(result)$table
  expect_match(tab$recomputed[tab$axes == "b,n,k"], "cheap")
  expect_identical(nrow(ir_work_unexplained(result)), 0L)
  # Two costly duration operations are worth a table. A row of 8 duration
  # cells is too short to read one, and the report says so; a row of 24
  # stages them. Without the reason the work above the projection is
  # unexplained.
  heavy <- function(t, d, x) exp((x + t) / 50 + sin(cos(d)) * x / 100)
  m2 <- build_model(ss, transitions = list("a -> b" = heavy, "b -> a" = 0.1))
  run <- function(steps) {
    solve_model(m2, "a", 1, steps, data = data.frame(x = c(1, 2, 3)), record_interval = 1)
  }
  short <- run(8)
  tab <- sm_report(short)$table
  expect_match(tab$recomputed[tab$axes == "b,n,k"], "row too small")
  expect_identical(nrow(ir_work_unexplained(short)), 0L)
  long <- run(24)
  tab <- sm_report(long)$table
  expect_true("b,k" %in% tab$axes)
  expect_false(grepl("one costly", tab$recomputed[tab$axes == "b,n,k"]))
  expect_identical(nrow(ir_work_unexplained(long)), 0L)
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run(24))
  expect_equal(long$probability, expected$probability, tolerance = 1e-12)
  local_mocked_bindings(recompute_by_caller = function(bits) bits, .package = "smkov")
  expect_gt(nrow(ir_work_unexplained(run(8))), 0L)
})

test_that("the same code over another helper gets its own stage and reasons", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model_over <- function(helper) {
    rate <- function(t, d, x) exp((x + t) / 50 + helper(d) * x / 100)
    build_model(ss, transitions = list("a -> b" = rate, "b -> a" = 0.1))
  }
  run <- function(m) {
    solve_model(m, "a", 1, 24, data = data.frame(x = c(1, 2, 3)), record_interval = 1)
  }
  # a cheap helper first: nothing worth a table
  cheap <- sm_report(run(model_over(function(d) 0.5 * d)))$table
  expect_false("b,k" %in% cheap$axes)
  # the same code over a costly helper is staged, with its own reasons
  heavy <- sm_report(run(model_over(function(d) sin(cos(d)))))$table
  expect_true("b,k" %in% heavy$axes)
  expect_false(grepl("unexplained", heavy$recomputed[heavy$axes == "b,n,k"]))
})

test_that("axis tables intern each sign of a repeated zero separately", {
  withr::local_options(smkov.auto_r = TRUE, smkov.ir_axis_tables = TRUE)
  ns <- asNamespace("smkov")
  leaf <- ns$spec_leaves(ns$as_spec(function(d) 1 / d))[[1L]]
  ctx <- ns$new_context("duration", c(b = 1L, n = 4L, k = 1L), d = ns$coord("n", c(0, -0, 0, -0)))
  ev <- ns$new_evaluator(list(), list(), list(), 1L, new.env(parent = emptyenv()))
  ev$count_kernel <- TRUE
  tab <- ns$ir_axis_eval(leaf, ctx, ev, "n")
  expect_identical(tab$value, c(Inf, -Inf, Inf, -Inf))
  work <- ev$ir_tables[[1L]]$nodes
  expect_equal(work$required, 2)
  expect_equal(work$visits, 2)
  expect_equal(work$padding, 0)
})
test_that("derived IR tables sharing an argument keep separate reference functions", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.fast_math = TRUE,
    smkov.ir_axis_tables = TRUE
  )
  fields <- list(first = function(t) exp(-t), second = function(t) exp(-2 * t))
  grid <- seq(0, 1, length.out = 256L)
  ctx <- list(sizes = c(n = length(grid)), t = list(v = grid, dims = "n"))
  ev <- smkov:::new_evaluator(list(), list(), fields, 1L, new.env(parent = emptyenv()))
  for (field in names(fields)) {
    value <- smkov:::ir_field_eval(field, fields[[field]], ctx, ev, "n")
    expect_equal(value, fields[[field]](grid), tolerance = 1e-12)
  }
})
