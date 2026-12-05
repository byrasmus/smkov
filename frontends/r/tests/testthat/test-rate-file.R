test_that("a portable GLM keeps its fitted spline, interaction, and exposure convention", {
  train <- expand.grid(age = seq(35, 60, by = 1), d = c(0, 0.5, 1, 2))
  train$exposure <- 100
  train$events <- round(with(train, exposure * exp(-4 + 0.07 * (age - 45) - 0.4 * d)))
  fit <- sm_glm(
    events ~ splines::ns(age, df = 3) + d + I(age * d) + offset(log(exposure)),
    poisson(),
    train,
    threads = 1
  )
  file <- tempfile()
  on.exit(unlink(file))
  sm_export_rate(fit, file, constants = list(exposure = 1))
  loaded <- sm_read_rate(file)
  newdata <- data.frame(age = c(36, 44, 58), d = c(0.1, 0.6, 1.8), exposure = 1)
  expected <- predict(fit, newdata, type = "response")
  expect_equal(loaded(age = newdata$age, d = newdata$d), unname(expected), tolerance = 1e-12)

  space <- state_space(c("healthy", "dead"), "healthy -> dead")
  project <- function(rate, device = "cpu") {
    model <- build_model(space, transitions = list("healthy -> dead" = rate))
    solve_model(
      model,
      initial = "healthy",
      horizon = 2,
      steps_per_unit = 4,
      data = data.frame(age = newdata$age),
      outputs = list(occupancy = prob_state()),
      device = device,
      threads = 1
    )$outputs$occupancy
  }
  reference <- glm_to_r(fit, constants = list(exposure = 1))
  cpu <- project(reference)
  expect_equal(project(loaded), cpu, tolerance = 1e-12)
  hardware <- sm_devices()
  if (any(hardware$type == "gpu" & hardware$usable)) {
    withr::local_options(list(smkov.gpu_fallback = FALSE))
    expect_equal(project(loaded, "gpu"), cpu, tolerance = 1e-12)
  }
})

test_that("portable export refuses to discard fitted factor domains", {
  fit <- stats::lm(y ~ band, data.frame(y = 1:6, band = rep(c("a", "b"), 3)))
  file <- tempfile()
  expect_error(sm_export_rate(fit, file), "fitted factor or cut")
  expect_false(file.exists(file))
})
