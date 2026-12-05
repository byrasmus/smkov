test_that("a portable nnet keeps its fitted skip connections and log-rate scale", {
  skip_if_not_installed("nnet")
  set.seed(36)
  train <- expand.grid(age = seq(0, 3, length.out = 9), d = c(0, 0.5, 1, 2))
  train$log_rate <- with(train, -3.1 + 0.2 * age - 0.35 * d + 0.1 * sin(age))
  fit <- nnet::nnet(
    log_rate ~ age + d,
    data = train,
    size = 2,
    skip = TRUE,
    linout = TRUE,
    decay = 0.02,
    trace = FALSE,
    maxit = 500
  )
  file <- tempfile()
  on.exit(unlink(file))
  sm_export_rate(fit, file, log_rate = TRUE)
  loaded <- sm_read_rate(file)
  newdata <- data.frame(age = c(0.2, 0.8, 2.4), d = c(0.1, 1.0, 1.5))
  expected <- as.numeric(exp(predict(fit, newdata)))
  expect_equal(loaded(age = newdata$age, d = newdata$d), expected, tolerance = 1e-12)
})

test_that("portable nnet logistic predictions preserve saturation for matrix fits", {
  skip_if_not_installed("nnet")
  fit <- nnet::nnet(
    matrix(1:10),
    seq(0, 1, length.out = 10),
    size = 0,
    skip = TRUE,
    Wts = c(0, 1),
    mask = c(FALSE, FALSE),
    trace = FALSE
  )
  file <- tempfile()
  on.exit(unlink(file))
  expect_error(sm_export_rate(fit, file), "fitted nnet design columns")
  sm_export_rate(fit, file, inputs = "age")
  age <- c(-50, -15.01, -15, 0, 15, 15.01, 50)
  expected <- as.numeric(predict(fit, matrix(age)))
  loaded <- sm_read_rate(file)
  expect_equal(loaded(age), expected, tolerance = 1e-12)
  expect_identical(loaded(age)[c(1L, 2L, 6L, 7L)], c(0, 0, 1, 1))

  fit$conn[1L] <- 1.5
  expect_error(sm_export_rate(fit, file, inputs = "age"), "Invalid fitted nnet layout")
})
