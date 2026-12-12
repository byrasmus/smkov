test_that("a compiled R function is tier A, and a number-only model has no rows", {
  local_report()
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  m <- build_model(
    report_ss(),
    transitions = list("alive -> dead" = function(t, age) 0.001 * exp(0.08 * (age + t - 40)))
  )
  rep <- sm_report(solve_model(m, "alive", 3, 4, data = report_data))
  expect_s3_class(rep, "sm_report")
  expect_named(
    rep$table,
    c(
      "leaf",
      "tier",
      "axes",
      "evaluations",
      "seconds",
      "share",
      "traceable",
      "code",
      "advice",
      "recomputed"
    )
  )
  expect_true(any(rep$table$tier %in% c("A", "C")))
  expect_true(all(rep$table$code == ""))
  m0 <- build_model(report_ss(), transitions = list("alive -> dead" = 0.01))
  rep0 <- sm_report(solve_model(m0, "alive", 3, 4))
  expect_identical(nrow(rep0$table), 0L)
  expect_output(print(rep0), "every intensity and payment is a number")
})

test_that("a function the package cannot trace is named with its reason code and the fix", {
  local_report()
  skip_on_cran()
  # lgamma() is not in the IR, and the function varies over individuals, time
  # and duration together, so it is evaluated in R at every step
  ss <- state_space(c("healthy", "disabled", "dead"), c("healthy -> disabled", "disabled -> dead"))
  m <- build_model(
    ss,
    transitions = list("healthy -> disabled" = 0.05, "disabled -> dead" = function(t, d, age) {
      0.01 * lgamma(age / 10) * exp(-d) * (1 + t / 100)
    })
  )
  res <- suppressMessages(solve_model(m, "healthy", 2, 4, data = report_data))
  rep <- sm_report(res)
  row <- rep$table[rep$table$tier == "D", ]
  expect_identical(nrow(row), 1L)
  expect_false(row$traceable)
  expect_identical(row$code, "N07")
  expect_match(row$advice, "Expression `lgamma(age/10)`", fixed = TRUE)
  expect_identical(row$axes, "b,n,k")
  expect_false(rep$optimal)
  expect_output(print(rep), "N07")
})

test_that("`if` on values gives N01; `...` gives N06", {
  expect_identical(smkov:::report_classify(function(t) if (t > 1) 1 else 2)$code, "N01")
  expect_identical(smkov:::report_classify(function(t) c(t, t))$code, "N04")
  expect_identical(smkov:::report_classify(function(t, ...) t)$code, "N06")
  expect_true(smkov:::report_classify(function(t, age) pmax(age - t, 0))$traceable)
})

test_that("computed table indices give N03 with a replacement", {
  cls <- smkov:::report_classify(function(t) c(0.01, 0.02, 0.03)[floor(t) + 1L])
  expect_identical(cls$code, "N03")
  expect_match(cls$advice, "sm_lookup", fixed = TRUE)
  expect_match(cls$advice, "Expression `c(0.01, 0.02, 0.03)[floor(t) + 1L]`", fixed = TRUE)
})

test_that("failed traces give the same actionable reason at solve and in the report", {
  local_report()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  functions <- list(
    N01 = function(t, d) if (d[1L] > 1) 0.1 + t else 0.02 + t,
    N02 = function(t, d) stats::pgamma(t + d + 1, 2),
    N03 = function(t, d) c(0.01, 0.02, 0.03)[pmin(floor(t + d) + 1L, 3L)],
    N06 = function(t, ...) 0.01 * (1 + t + list(...)$age / 50),
    N07 = function(t, d) 0.01 + 0.001 * lgamma(t + d + 2)
  )
  expressions <- c(
    "d[1L] > 1",
    "stats::pgamma(t + d + 1, 2)",
    "c(0.01, 0.02, 0.03)[pmin(floor(t + d) + 1L, 3L)]",
    "...",
    "lgamma(t + d + 2)"
  )
  for (i in seq_along(functions)) {
    code <- names(functions)[i]
    expect_message(
      m <- build_model(report_ss(), transitions = list("alive -> dead" = functions[[i]])),
      NA
    )
    run <- function() solve_model(m, "alive", 2, 4, data = report_data)
    expect_message(
      out <- run(),
      paste0(code, ": Intensity 'alive -> dead'. Expression `", expressions[i], "`"),
      fixed = TRUE
    )
    expect_message(run(), NA)
    row <- sm_report(out)$table
    expect_identical(row$code, code)
    expect_match(row$advice, "See ?", fixed = TRUE)
  }
  env$hinted <- NULL
  withr::with_options(list(smkov.hints = FALSE), expect_message(out <- run(), NA))
  expect_identical(sm_report(out)$table$code, "N07")

  m <- build_model(report_ss(), transitions = list("alive -> dead" = function(t, d) c(t, d)))
  expect_message(
    expect_error(run(), "returned .* expected"),
    "N04: Intensity 'alive -> dead'",
    fixed = TRUE
  )
  expect_message(expect_error(run(), "returned .* expected"), NA)

  env$hinted <- NULL
  helper <- function(x) base::lgamma(x + 2.125)
  m <- build_model(
    report_ss(),
    transitions = list("alive -> dead" = function(t, d) {
      0.01 * lgamma(2.1) + 0.001 * helper(t + d)
    })
  )
  expect_message(
    out <- run(),
    "N07: Intensity 'alive -> dead'. Expression `base::lgamma(x + 2.125)`",
    fixed = TRUE
  )
  expect_message(run(), NA)
  expect_match(sm_report(out)$table$advice, "Expression `base::lgamma(x + 2.125)`", fixed = TRUE)
})

test_that("unsupported base arithmetic on one axis gives the same hint and report reason", {
  local_report()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  f <- function(d) 0.01 + 0.001 * lgamma(d + 2)
  model <- build_model(report_ss(), transitions = list("alive -> dead" = f))
  solve <- function() solve_model(model, "alive", 2, 4)
  expect_message(
    out <- solve(),
    "N07: Intensity 'alive -> dead'. Expression `lgamma(d + 2)`",
    fixed = TRUE
  )
  expect_message(solve(), NA)
  row <- sm_report(out)$table
  expect_identical(row$code, "N07")
  expect_match(row$advice, "Expression `lgamma(d + 2)`", fixed = TRUE)
})

test_that("the R fallback explains an expression the compiler did not try", {
  local_report()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  run <- function(f) {
    model <- build_model(report_ss(), transitions = list("alive -> dead" = f))
    solve_model(model, "alive", 2, 4)
  }
  f <- function(d) 0.01 * stats::pgamma(d + 1, shape = 2, rate = 1)
  expect_message(
    out <- run(f),
    "N02: Intensity 'alive -> dead'. Expression `0.01 * stats::pgamma(d + 1, shape = 2, rate = 1)`",
    fixed = TRUE
  )
  expect_message(run(f), NA)
  expect_identical(sm_report(out)$table$code, "N02")
  rewritten <- run(function(d) 0.01 * (1 - (2 + d) * exp(-(d + 1))))
  expect_identical(sm_report(rewritten)$table$tier, "A")
  expect_equal(out$probability, rewritten$probability, tolerance = 1e-12)
})

test_that("a derived input that prevents binding has a reason and a working rewrite", {
  local_report()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  run <- function(f) {
    m <- build_model(
      report_ss(),
      transitions = list("alive -> dead" = f),
      derived = list(adjusted = function(age) age - 20)
    )
    solve_model(m, "alive", 2, 4, data = report_data, params = list(flag = 1))
  }
  f <- function(t, d, adjusted, flag) if (flag > 0) 0.01 + 0.001 * floor(t + d + adjusted) else 0.01
  expect_message(
    out <- run(f),
    "N15: Intensity 'alive -> dead'. Expression `adjusted`",
    fixed = TRUE
  )
  expect_message(run(f), NA)
  row <- sm_report(out)$table
  expect_identical(row$code, "N15")
  expect_match(row$advice, "write its expression in the function", fixed = TRUE)
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  expect_message(
    ref <- run(function(t, d, age, flag) {
      if (flag > 0) 0.01 + 0.001 * floor(t + d + (age - 20)) else 0.01
    }),
    NA
  )
  expect_identical(sm_report(ref)$table$tier, "A")
  expect_equal(out$probability, ref$probability, tolerance = 1e-12)
})

test_that("compiled table arithmetic and direct factors accept derived inputs", {
  local_report()
  withr::local_options(
    smkov.hints = FALSE,
    smkov.kernel = "generic",
    smkov.auto_r = TRUE,
    smkov.eval_block = 8L,
    smkov.kernel_counters = TRUE
  )
  ss <- report_ss()
  model <- build_model(
    ss,
    transitions = list("alive -> dead" = function(t, risk) 0.001 * (risk + t)),
    derived = list(risk = function(t, age) age - 20 + t)
  )
  benefit <- cashflows(
    ss,
    income = cf_state_rate(alive = function(base) 2 * base),
    derived = list(base = function(age) age / 20)
  )
  run <- function() {
    solve_model(
      model,
      "alive",
      2,
      4,
      data = report_data,
      batch_size = 2L,
      cashflows = benefit,
      derived = list(discount = function(t, age) age / 50 + t),
      views = list(
        pv = view_total(weight = function(discount) discount, cumulate = TRUE),
        weighted = view_total(weight = function(t, age) 1 + age * t / 100, cumulate = TRUE)
      )
    )
  }
  out <- run()
  rows <- sm_report(out)$table
  expect_gte(nrow(rows), 4L)
  expect_true(all(rows$tier == "A" & rows$code == ""))
  tables <- lapply(attr(out, "ir_counts"), `[[`, "tables")
  counts <- do.call(rbind, lapply(unlist(tables, recursive = FALSE), `[[`, "nodes"))
  expect_gt(nrow(counts), 0L)
  expect_equal(counts$visits - counts$padding, counts$required)
  ref <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_identical(out$probability, ref$probability)
  expect_identical(out$cashflows, ref$cashflows)
})

test_that("duration comparisons become compiled factors with or without numeric coercion", {
  local_report()
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  comparisons <- list(
    function(d) d < 0.25,
    function(d) d <= 0.25,
    function(d) d > 0.25,
    function(d) d >= 0.25,
    function(d) d == 0.25,
    function(d) d != 0.25,
    function(d) as.numeric(d >= 0.25)
  )
  for (f in comparisons) {
    run <- function() {
      model <- build_model(report_ss(), transitions = list("alive -> dead" = f))
      solve_model(model, "alive", 2, 4, initial_duration = 0.125)
    }
    out <- run()
    expect_identical(sm_report(out)$table$tier, "A")
    expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
    expect_identical(out$probability, expected$probability)
  }
})

test_that("tables compile after unused arguments and scalar parameters are resolved", {
  local_report()
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  evaluate <- function(f, data = report_data) {
    model <- build_model(report_ss(), transitions = list("alive -> dead" = f))
    solve_model(model, "alive", 2, 4, data = data, params = list(scale = 0.03))
  }
  f <- function(t, d, age) 0.01 + pmin(d, 2) * 0.1
  explicit <- sm_r(function(d, scale) exp(-scale * d))
  for (fn in list(f, explicit)) {
    out <- evaluate(fn)
    expect_identical(unique(sm_report(out)$table$tier), "A")
    expected <- withr::with_options(list(smkov.ir_axis_tables = FALSE), evaluate(fn))
    expect_identical(out$probability, expected$probability)
  }
  expect_error(evaluate(f, data = NULL), "unknown argument 'age'", fixed = TRUE)
})

test_that("a traced module must agree with R in later batches", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_report()
  local_test_cache()
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  modifier <- function(age) {
    if (is.double(age)) ifelse(age == 45, 0.02, 0.001) else 0.001
  }
  f <- function(t, age) 0.002 * age + t * modifier(age)
  run <- function(batch_size) {
    model <- build_model(report_ss(), transitions = list("alive -> dead" = f))
    solve_model(
      model,
      "alive",
      2,
      4,
      data = data.frame(age = as.double(40:52)),
      batch_size = batch_size
    )
  }
  out <- run(4L)
  expect_identical(sm_report(out)$table$code, "N05")
  expect_identical(sm_report(out)$table$tier, "C")
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run(4L))
  expect_identical(out$probability, expected$probability)
})

test_that("a missing compiler for an R leaf gives N12 once", {
  local_report()
  withr::local_options(
    smkov.hints = TRUE,
    smkov.kernel = "generic",
    smkov.auto_r = TRUE,
    smkov.ir_jit = "off"
  )
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  local_mocked_bindings(
    build_module = function(...) list(ok = FALSE, log = "make: g++: command not found"),
    .package = "smkov"
  )
  f <- function(t, age) exp(0.0217 * (t + age - 60)) / 73
  m <- build_model(report_ss(), transitions = list("alive -> dead" = f))
  run <- function() solve_model(m, "alive", 2, 4, data = report_data)
  expect_message(out <- run(), "N12: Intensity 'alive -> dead'. Expression", fixed = TRUE)
  expect_message(run(), NA)
  row <- sm_report(out)$table
  expect_identical(row$code, "N12")
  expect_match(row$advice, "Install a C++ toolchain", fixed = TRUE)
  expect_identical(
    out$probability,
    withr::with_options(list(smkov.hints = FALSE), run())$probability
  )
})
