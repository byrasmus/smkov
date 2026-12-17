test_that("syntax translation preserves a lazy parameter branch", {
  skip_on_cran()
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
    reference <- withr::with_options(list(smkov.auto_r = FALSE), run(mode))
    expect_equal(measured$probability, reference$probability, tolerance = 1e-12)
  }
})

test_that("nested duration tables share work on distinct cells and preserve the tail", {
  skip_on_cran()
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
})

test_that("large active rows stage duration terms and match plain R", {
  skip_on_cran()
  withr::local_options(smkov.report = TRUE)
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
  tab <- sm_report(result)$table
  expect_true("k" %in% tab$axes)
  reference <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_equal(result$probability, reference$probability, tolerance = 1e-12)

  clipped <- run(limit = 1)
  clipped_ref <- withr::with_options(list(smkov.auto_r = FALSE), run(limit = 1))
  expect_equal(clipped$probability, clipped_ref$probability, tolerance = 1e-12)
})

test_that("a compiled row states why it computes parts on fewer axes at each point", {
  skip_on_cran()
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  f <- function(t, d, x) 0.1 + 0.02 * (d + x + 0.01 * t) + 0.05 * sin(d)
  model <- build_model(ss, transitions = list("a -> b" = f, "b -> a" = 0.1))
  result <- solve_model(model, "a", 2, 12, data = data.frame(x = c(0, 0.5, 1)), record_interval = 2)
  tab <- sm_report(result)$table
  expect_match(tab$recomputed[tab$axes == "b,n,k"], "cheap")

  heavy <- function(t, d, x) exp((x + t) / 50 + sin(cos(d)) * x / 100)
  m2 <- build_model(ss, transitions = list("a -> b" = heavy, "b -> a" = 0.1))
  run <- function(steps) {
    solve_model(m2, "a", 1, steps, data = data.frame(x = c(1, 2, 3)), record_interval = 1)
  }
  short <- run(8)
  tab <- sm_report(short)$table
  expect_match(tab$recomputed[tab$axes == "b,n,k"], "row too small")
  long <- run(24)
  tab <- sm_report(long)$table
  expect_true("b,k" %in% tab$axes)
  expect_false(grepl("one costly", tab$recomputed[tab$axes == "b,n,k"]))
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run(24))
  expect_equal(long$probability, expected$probability, tolerance = 1e-12)
})

test_that("the same code over another helper gets its own stage and reasons", {
  skip_on_cran()
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model_over <- function(helper) {
    rate <- function(t, d, x) exp((x + t) / 50 + helper(d) * x / 100)
    build_model(ss, transitions = list("a -> b" = rate, "b -> a" = 0.1))
  }
  run <- function(m) {
    solve_model(m, "a", 1, 24, data = data.frame(x = c(1, 2, 3)), record_interval = 1)
  }
  cheap <- sm_report(run(model_over(function(d) 0.5 * d)))$table
  expect_false("b,k" %in% cheap$axes)
  heavy <- sm_report(run(model_over(function(d) sin(cos(d)))))$table
  expect_true("b,k" %in% heavy$axes)
  expect_false(grepl("unexplained", heavy$recomputed[heavy$axes == "b,n,k"]))
})
