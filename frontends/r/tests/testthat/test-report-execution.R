test_that("reports count custom probability callbacks and identify fitted intensities", {
  local_report()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.allow_fallback = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  m <- build_model(report_ss(), transitions = list("alive -> dead" = 0.01))
  occupancy <- function(state) {
    vapply(state, function(s) sum(s$density) + sum(s$point_mass$value), 0)
  }
  run <- function() solve_model(m, "alive", 2, 4, probability = occupancy, record_interval = 1)
  expect_message(out <- run(), "N11: `probability`", fixed = TRUE)
  expect_message(run(), NA)
  row <- sm_report(out)$table
  expect_identical(row$code, "N11")
  expect_equal(row$evaluations, 3)
  expect_match(row$advice, "prob_state", fixed = TRUE)
  ref <- solve_model(m, "alive", 2, 4, probability = prob_state(), record_interval = 1)
  expect_equal(unname(out$probability), unname(ref$probability[, 1L, ]), tolerance = 1e-12)

  training <- data.frame(age = 40:44, rate = 0.001 * (1:5))
  fit <- stats::lm(rate ~ age, data = training)
  f <- intensity_from_model(fit, function(age) data.frame(age = age))
  m <- build_model(report_ss(), transitions = list("alive -> dead" = f))
  fitted <- function() solve_model(m, "alive", 2, 4, data = data.frame(age = 40:44))
  expect_message(
    out <- fitted(),
    "N13: Intensity 'alive -> dead'. Expression `stats::predict`",
    fixed = TRUE
  )
  expect_message(fitted(), NA)
  row <- sm_report(out)$table
  expect_identical(row$code, "N13")
  expect_match(row$advice, "predict()", fixed = TRUE)
})

test_that("native source limitations have stable reason codes", {
  reason <- smkov:::report_native_reason
  expect_identical(reason("A-opaque", c("b", "n", "k"))$code, "N08")
  expect_null(reason("A-opaque", c("b", "n")))
  expect_identical(reason("A-opaque", "k", list(scalar_fallback = TRUE))$code, "N09")
  expect_identical(reason("B", "b")$code, "N10")
})

test_that("native hints name the transition and the suggested replacements work", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_report()
  local_test_cache()
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.allow_fallback = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  run <- function(f) {
    m <- build_model(ss, transitions = list("a -> b" = 0.1, "b -> c" = f))
    solve_model(m, "a", 2, 4, data = report_data)
  }
  opaque <- sm_cpp("return 0.02 * (1 + 0.001 * age * t * d);", data = "age", split = FALSE)
  expect_message(out <- run(opaque), "N08: Intensity 'b -> c'", fixed = TRUE)
  expect_message(run(opaque), NA)
  expect_identical(sm_report(out)$table$code, "N08")
  expect_message(plain <- run(function(t, d, age) 0.02 * (1 + 0.001 * age * t * d)), NA)
  expect_identical(sm_report(plain)$table$tier, "A")
  expect_equal(plain$probability, out$probability, tolerance = 1e-12)

  ptr <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  pointer <- sm_native(ptr)
  expect_message(out <- run(pointer), "N10: Intensity 'b -> c'", fixed = TRUE)
  expect_message(run(pointer), NA)
  expect_identical(sm_report(out)$table$code, "N10")
  expect_message(native <- run(sm_cpp("return 0.05;", split = FALSE)), NA)
  expect_identical(sm_report(native)$table$tier, "A-opaque")
  expect_equal(native$probability, out$probability, tolerance = 1e-12)
})

test_that("rewriting unsupported R expressions as advised reaches the compiled path", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_report()
  local_test_cache()
  train <- data.frame(age = 40:44, rate = 0.001 * (1:5))
  fit <- stats::lm(rate ~ age, data = train)
  beta <- unname(stats::coef(fit))
  before <- list(
    N01 = function(t, d, age) if (d >= 0.25) 0.01 * (1 + (age + t) / 100) else 0.005,
    N02 = function(t, d, age) 0.01 * stats::pgamma(0.05 * (age + t + d), shape = 2, rate = 1),
    N03 = function(t, d, age) {
      c(0.01, 0.015, 0.02, 0.025, 0.03)[pmin(pmax(floor(age + t + d - 60) + 1L, 1L), 5L)]
    },
    N04 = function(t, d, age) c(0.001 * (1 + t * d), 0.001 * age / 50),
    N05 = function(t, d, age) exp(0.02 * max(d, 1) * (1 + (age + t) / 100)) / 100,
    N06 = function(t, d, ...) 0.001 * (1 + (t + d) * list(...)$age / 60),
    N07 = function(t, d, age) 0.01 * (1 + sinpi(0.01 * (age + t + d))),
    N13 = intensity_from_model(fit, function(t, d, age) data.frame(age = age + t + d))
  )
  after <- list(
    N01 = function(t, d, age) {
      ifelse(d >= 0.25, 0.01 * (1 + (age + t) / 100), 0.005)
    },
    N02 = function(t, d, age) {
      z <- 0.05 * (age + t + d)
      0.01 * (1 - (1 + z) * exp(-z))
    },
    N03 = function(t, d, age, q) {
      sm_lookup(q, floor(age + t + d - 60))
    },
    N04 = function(t, d, age) 0.001 * (1 + t * d + age / 50),
    N05 = function(t, d, age) {
      exp(0.02 * pmax(d, 1) * (1 + (age + t) / 100)) / 100
    },
    N06 = function(t, d, age) 0.001 * (1 + (t + d) * age / 60),
    N07 = function(t, d, age) 0.01 * (1 + sin(pi * 0.01 * (age + t + d))),
    N13 = function(t, d, age) pmax(beta[1L] + beta[2L] * (age + t + d), 0)
  )
  ss <- state_space(c("healthy", "disabled", "dead"), c("healthy -> disabled", "disabled -> dead"))
  for (code in names(before)) {
    expect_identical(smkov:::report_classify(before[[code]])$code, code)
    model <- build_model(
      ss,
      transitions = list("healthy -> disabled" = 0.05, "disabled -> dead" = after[[code]])
    )
    run <- function(m = model) {
      solve_model(
        m,
        "healthy",
        2,
        4,
        data = data.frame(age = c(60, 61)),
        params = if (code == "N03") list(q = c(0.01, 0.015, 0.02, 0.025, 0.03)) else list()
      )
    }
    out <- run()
    rows <- sm_report(out)$table
    rewritten <- rows[rows$leaf == "Intensity 'disabled -> dead'", ]
    expect_identical(rewritten$tier, "A", info = code)
    expect_identical(rewritten$code, "", info = code)
    expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
    expect_equal(out$probability, expected$probability, tolerance = 1e-12, info = code)
    if (code %in% c("N02", "N03", "N06", "N07", "N13")) {
      original <- build_model(
        ss,
        transitions = list("healthy -> disabled" = 0.05, "disabled -> dead" = before[[code]])
      )
      expect_equal(out$probability, run(original)$probability, tolerance = 1e-12, info = code)
    }
  }
})

test_that("optimal needs the compiled kernel", {
  local_report()
  skip_on_cran()
  m <- build_model(
    report_ss(),
    transitions = list("alive -> dead" = function(t, age) 0.001 * exp(0.08 * (age + t - 40)))
  )
  generic <- withr::with_options(
    list(smkov.kernel = "generic"),
    sm_report(solve_model(m, "alive", 3, 4, data = report_data))
  )
  expect_identical(generic$kernel, "generic")
  expect_false(generic$optimal)
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_test_cache()
  fused <- withr::with_options(
    list(smkov.kernel = "fused"),
    sm_report(solve_model(m, "alive", 3, 4, data = report_data))
  )
  expect_identical(fused$kernel, "fused")
  expect_true(fused$optimal)
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "fused")
  expect_message(solve_model(m, "alive", 3, 4, data = report_data), NA)
})

test_that("results show the kernel and strict mode requires the fused path", {
  withr::local_options(smkov.report = FALSE, smkov.kernel = "generic")
  m <- build_model(report_ss(), transitions = list("alive -> dead" = 0.01))
  run <- function() solve_model(m, "alive", 2, 4)
  expect_output(print(run()), "kernel: generic", fixed = TRUE)
  withr::local_options(smkov.strict = TRUE)
  expect_error(run(), "Strict solve requires the fused kernel")
  # every bucket of a portfolio with its own horizons is held to the same
  expect_error(solve_model(m, "alive", c(1, 2), 4), "Strict solve requires the fused kernel")
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_test_cache()
  withr::local_options(smkov.kernel = "fused")
  result <- run()
  expect_output(print(result), "kernel: fused", fixed = TRUE)
  expect_true(sm_report(result)$optimal)
})

test_that("sm_report() wants a result that recorded a report", {
  expect_error(sm_report(list()), "result of solve_model")
  m <- build_model(report_ss(), transitions = list("alive -> dead" = 0.01))
  withr::local_options(smkov.report = FALSE)
  res <- solve_model(m, "alive", 2, 4)
  expect_null(attr(res, "report"))
  expect_error(sm_report(res), "smkov.report = TRUE")
})

test_that("a plain function the translation cannot take is traced and compiled, and checked", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_report()
  local_test_cache()
  rate <- function(x) pmax(x, 0) # a helper of the user's: not base R, so not translated
  ss <- state_space(c("healthy", "disabled", "dead"), c("healthy -> disabled", "disabled -> dead"))
  run <- function(f, auto = TRUE) {
    m <- build_model(ss, transitions = list("healthy -> disabled" = 0.05, "disabled -> dead" = f))
    withr::with_options(
      list(smkov.auto_r = auto),
      solve_model(m, "healthy", 3, 6, data = data.frame(age = c(40, 55, 70)))
    )
  }
  for (f in list(
    function(t, d, age) rate(0.01 * (age + t - 50)) * exp(-d) + 0.01,
    function(t, d, age) 0.02 * as.numeric(d >= 0.25) * (1 + age / 100 + t / 50)
  )) {
    res <- run(f)
    tab <- sm_report(res)$table
    tier <- tab$tier[tab$leaf == "Intensity 'disabled -> dead'"]
    expect_true(length(tier) > 0L && all(tier == "A"))
    ref <- run(f, auto = FALSE)$probability
    expect_lt(max(abs(res$probability - ref)) / max(abs(ref)), 1e-12)
  }
  # max() over all points traces to its value at one point: the check finds
  # the difference, and the function runs in R with the same numbers as before
  f <- function(t, d, age) 0.02 * max(d, 1) * (1 + age / 100 + t / 50)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.allow_fallback = TRUE)
  expect_message(res <- run(f), "N05: Intensity 'disabled -> dead'. Expression", fixed = TRUE)
  expect_message(run(f), NA)
  row <- sm_report(res)$table
  row <- row[row$leaf == "Intensity 'disabled -> dead'", ]
  expect_false(row$tier == "A")
  expect_identical(row$code, "N05")
  expect_match(row$advice, "The compiled check differed", fixed = TRUE)
  withr::with_options(list(smkov.strict = TRUE), expect_error(run(f), "N05"))
  reference <- withr::with_options(list(smkov.hints = FALSE), run(f, auto = FALSE))
  expect_identical(without_report(res), without_report(reference))
})

test_that("a trace too large to compile unrolled stays in R with N14", {
  big <- function(t, d, age) {
    s <- 0
    for (i in 1:250) {
      s <- s + (t + i) * d
    }
    exp(s * 1e-6 + age * 1e-4) / 100
  }
  cls <- smkov:::report_classify(big)
  expect_true(cls$traceable)
  expect_identical(cls$code, "N14")
  automatic <- smkov:::r_auto_traced(big)
  expect_null(automatic$spec)
  expect_identical(automatic$trace_failure$code, "N14")
  withr::local_options(smkov.hints = TRUE, smkov.kernel = "generic", smkov.allow_fallback = TRUE)
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  env$hinted <- NULL
  m <- build_model(report_ss(), transitions = list("alive -> dead" = big))
  run <- function(model = m) solve_model(model, "alive", 2, 4, data = report_data)
  expect_message(out <- run(), "N14: Intensity 'alive -> dead'", fixed = TRUE)
  expect_message(run(), NA)
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_report()
  local_test_cache()
  closed_form <- function(t, d, age) exp((250 * t + 31375) * d * 1e-6 + age * 1e-4) / 100
  fixed <- build_model(report_ss(), transitions = list("alive -> dead" = closed_form))
  expect_message(result <- run(fixed), NA)
  expect_true("A" %in% sm_report(result)$table$tier)
  expect_equal(result$probability, out$probability, tolerance = 1e-12)
})

test_that("one-axis math stays tier A and symbolic loop bounds report N01", {
  local_report()
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic", smkov.auto_r = TRUE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  f_axis <- function(d) 0.01 + 0.002 * (plogis(d) + pweibull(d, 1.5, 2.0) + 0.1 * sinh(d * 0.2))
  m <- build_model(ss, transitions = list("alive -> dead" = f_axis))
  res <- solve_model(m, "alive", 2, 4)
  ref <- withr::with_options(list(smkov.auto_r = FALSE), solve_model(m, "alive", 2, 4))
  expect_identical(sm_report(res)$table$tier, "A")
  expect_equal(res$probability, ref$probability, tolerance = 1e-12)

  # Loop bound depending on a varying data column gives N01 with loop-bound guidance
  cls <- smkov:::report_classify(function(t, d, age) {
    s <- 0
    for (i in seq_len(age)) {
      s <- s + 0.001 * (t + d)
    }
    s
  })
  expect_identical(cls$code, "N01")
  expect_match(cls$advice, "Loop bound", fixed = TRUE)
})
