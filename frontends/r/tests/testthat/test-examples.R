# The shipped example scripts run, and their numbers agree with an answer
# computed another way: stored expected results, or, where a script fits a
# model in R, the fitted coefficients or weights.

run_example <- function(name) {
  file <- system.file("examples", name, package = "smkov")
  env <- new.env(parent = globalenv())
  utils::capture.output(sys.source(file, envir = env))
  env
}

test_that("glm.R solves with the rates its fitted coefficients describe", {
  ex <- run_example("glm.R")
  a <- unname(stats::coef(ex$onset_fit))
  b <- unname(stats::coef(ex$mortality_fit))
  by_hand <- build_model(
    ex$states,
    transitions = list(
      "healthy -> disabled" = function(t, age) exp(a[1] + a[2] * (age + t)),
      "healthy -> dead" = function(t, age) 0.0005 + exp(-10 + 0.09 * (age + t)),
      "disabled -> dead" = function(t, d, age) exp(b[1] + b[2] * (age + t) + b[3] * exp(-d))
    )
  )
  expected <- solve_model(
    by_hand,
    initial = "healthy",
    horizon = 20,
    steps_per_unit = 12,
    data = ex$people,
    record_interval = 5,
    cashflows = cashflows(ex$states, annuity = cf_state_rate(disabled = 100000)),
    outputs = list(occupancy = prob_state(), pv = view_pv(0.02))
  )
  expect_equal(ex$res$outputs$occupancy, expected$outputs$occupancy, tolerance = 1e-12)
  expect_equal(ex$res$outputs$pv, expected$outputs$pv, tolerance = 1e-12)
})

test_that("neural-net.R solves with the network its weights describe", {
  skip_if_not_installed("nnet")
  ex <- run_example("neural-net.R")
  # nnet stores bias and input weights per hidden unit, then the output unit
  w <- ex$net$wts
  expect_length(w, 13L)
  forward <- function(t, d, age) {
    x1 <- (age + t - 60) / 20
    x2 <- d / 4 - 1
    # nnet's logistic unit is exactly 0 below -15 and exactly 1 above 15
    hidden <- function(i) {
      z <- w[i] + w[i + 1] * x1 + w[i + 2] * x2
      ifelse(z < -15, 0, ifelse(z > 15, 1, stats::plogis(z)))
    }
    exp(w[10] + w[11] * hidden(1) + w[12] * hidden(4) + w[13] * hidden(7))
  }
  expected <- withr::with_options(
    list(smkov.allow_fallback = TRUE),
    ex$project(forward)$outputs$occupancy
  )
  expect_equal(ex$res_exact$outputs$occupancy, expected, tolerance = 1e-12)
  # the table interpolates between knots, so it is close but not exact
  expect_lt(max(abs(ex$res_table$outputs$occupancy - expected)), 1e-3)
})

test_that("xgboost.R gives the survival that XGBoost's own predictions imply", {
  skip_if_not_installed("jsonlite")
  ex <- run_example("xgboost.R")
  # predict() of XGBoost 3.1.3 for ages 45, 60 and 65: hazard ratios, which
  # XGBoost reports in single precision
  ratio <- c(0.4068605601787567, 0.6451597809791565, 2.3960206508636475)
  alive <- unname(ex$res$outputs$occupancy[3, , "alive"])
  expect_equal(alive, exp(-10 * 0.02 * ratio), tolerance = 1e-8)
})

test_that("portfolio.R gives the stored three-person projection", {
  ex <- run_example("portfolio.R")
  expect_stored(ex$res, "examples", "portfolio")
})

# the stored results cover the first twenty of the script's individuals
first_twenty <- function(res) {
  list(
    probability = res$outputs$occupancy[, 1:20, ],
    cashflows = list(pv = res$outputs$pv[1:20])
  )
}

test_that("gpu.R runs on a machine without a GPU", {
  withr::local_options(smkov.gpu_simulate_unavailable = TRUE)
  expect_message(ex <- run_example("gpu.R"), "No usable float64 GPU")
  expect_null(ex$on_gpu)
  expect_identical(attr(ex$on_cpu, "device"), "cpu")
  expect_stored(first_twenty(ex$on_cpu), "examples", "gpu")
})

test_that("gpu.R forces the GPU, gets the CPU's numbers and restores the options", {
  skip_on_cran()
  skip_if_not(has_fp64_test_gpu(), "no float64 GPU")
  withr::local_options(smkov.gpu_fallback = TRUE, smkov.gpu_device = -1L)
  ex <- run_example("gpu.R")
  expect_match(attr(ex$on_gpu, "device"), "^gpu")
  expect_equal(ex$on_gpu$outputs$occupancy, ex$on_cpu$outputs$occupancy, tolerance = 1e-11)
  expect_equal(ex$on_gpu$outputs$pv, ex$on_cpu$outputs$pv, tolerance = 1e-11)
  expect_true(getOption("smkov.gpu_fallback"))
  expect_identical(getOption("smkov.gpu_device"), -1L)
  expect_stored(first_twenty(ex$on_gpu), "examples", "gpu", tol = 1e-11)
})
