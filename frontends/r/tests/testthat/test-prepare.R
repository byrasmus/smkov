test_that("sm_prepare() fast C++ path matches solve_model() on fresh data, params, and sizes", {
  old <- options(smkov.device = "cpu")
  on.exit(options(old), add = TRUE)

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> healthy", "disabled -> dead")
  )
  # Separable Gompertz/semi-Markov model: every factor lowers to a pure C++ table program
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = sm_product(
        function(mult) mult,
        function(age) 0.0004 * exp(0.06 * (age - 20)),
        function(t) exp(0.06 * t)
      ),
      "healthy -> dead" = sm_product(function(age) 0.00005 * exp(0.09 * (age - 20)), function(t) {
        exp(0.09 * t)
      }),
      "disabled -> healthy" = function(d) 0.8 * exp(-0.7 * d) + 0.05,
      "disabled -> dead" = sm_product(
        function(age) 0.0002 * exp(0.08 * (age - 20)),
        function(t) exp(0.08 * t),
        function(d) 1 + 0.5 * exp(-d)
      )
    )
  )
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
    annuity = cf_state_rate(
      disabled = sm_product(function(salary) 0.6 * salary, function(d) as.numeric(d >= 0.25))
    ),
    death = cf_transition_lump("healthy -> dead" = function(salary) 2 * salary)
  )
  views <- list(yearly = view_raw(), pv = view_pv(0.02))

  df1 <- data.frame(age = c(30, 45, 60), salary = c(4e5, 5e5, 6e5))
  prep <- sm_prepare(
    m,
    "healthy",
    horizon = 5,
    steps_per_unit = 12,
    data = df1,
    params = list(mult = 1.0),
    record_interval = 1,
    cashflows = cf,
    views = views,
    threads = 1
  )
  expect_s3_class(prep, "sm_prepared")
  expect_true(isTRUE(prep$fast_cpp))
  expect_match(
    paste(capture.output(print(prep)), collapse = "\n"),
    "fast C++ path: yes",
    fixed = TRUE
  )

  # 1. Exact match on original data/params
  r_ref1 <- solve_model(
    m,
    "healthy",
    horizon = 5,
    steps_per_unit = 12,
    data = df1,
    params = list(mult = 1.0),
    record_interval = 1,
    cashflows = cf,
    views = views,
    threads = 1
  )
  r_pre1 <- solve_model(prep, data = df1, params = list(mult = 1.0))
  expect_equal(r_pre1$probability, r_ref1$probability, tolerance = 1e-13)
  expect_equal(r_pre1$cashflows$pv, r_ref1$cashflows$pv, tolerance = 1e-13)
  expect_equal(r_pre1$cashflows$yearly, r_ref1$cashflows$yearly, tolerance = 1e-13)

  # 2. Different nrow(data), reordered columns, and changed params
  df2 <- data.frame(salary = seq(3e5, 9e5, length.out = 25), age = seq(25, 65, length.out = 25))
  r_ref2 <- solve_model(
    m,
    "healthy",
    horizon = 5,
    steps_per_unit = 12,
    data = df2,
    params = list(mult = 2.2),
    record_interval = 1,
    cashflows = cf,
    views = views,
    threads = 1
  )
  r_pre2 <- solve_model(prep, data = df2, params = list(mult = 2.2))
  expect_equal(r_pre2$probability, r_ref2$probability, tolerance = 1e-13)
  expect_equal(r_pre2$cashflows$pv, r_ref2$cashflows$pv, tolerance = 1e-13)
  expect_equal(r_pre2$cashflows$yearly, r_ref2$cashflows$yearly, tolerance = 1e-13)
  expect_false(isTRUE(all.equal(r_pre2$cashflows$pv[1], r_pre1$cashflows$pv[1])))

  # 3. aggregate = TRUE on prepared model
  w <- seq(1, 5, length.out = 25)
  r_agg_ref <- solve_model(
    m,
    "healthy",
    horizon = 5,
    steps_per_unit = 12,
    data = df2,
    params = list(mult = 2.2),
    record_interval = 1,
    cashflows = cf,
    views = views,
    threads = 1,
    aggregate = TRUE,
    weights = w
  )
  r_agg_pre <- solve_model(
    prep,
    data = df2,
    params = list(mult = 2.2),
    aggregate = TRUE,
    weights = w
  )
  expect_equal(r_agg_pre$probability, r_agg_ref$probability, tolerance = 1e-13)
  expect_equal(r_agg_pre$cashflows$pv, r_agg_ref$cashflows$pv, tolerance = 1e-13)
  expect_stored(r_ref1, "prepare", "first")
  expect_stored(r_ref2, "prepare", "second")
})

test_that("sm_prepare() never caches environment captures and validates inputs", {
  old <- options(smkov.auto_r = FALSE, smkov.device = "cpu")
  on.exit(options(old), add = TRUE)

  ss <- state_space(c("alive", "dead"), "alive -> dead")
  ext <- 0.05
  m <- build_model(
    ss,
    transitions = list("alive -> dead" = function(t, age) ext * (1 + 0.01 * age))
  )
  df <- data.frame(age = c(40, 50))
  prep <- sm_prepare(m, "alive", horizon = 3, steps_per_unit = 6, data = df, threads = 1)
  expect_false(isTRUE(prep$fast_cpp)) # ext capture routes to prepared R path

  r1 <- solve_model(prep, data = df)
  ext <- 0.25
  r2 <- solve_model(prep, data = df)
  r2_ref <- solve_model(m, "alive", horizon = 3, steps_per_unit = 6, data = df, threads = 1)
  expect_equal(r2$probability, r2_ref$probability, tolerance = 1e-13)
  expect_true(abs(r1$probability[19, 1, "alive"] - r2$probability[19, 1, "alive"]) > 0.1)

  # Validation errors
  expect_error(solve_model(prep, data = df, horizon = 5), "Cannot override")
  expect_error(
    sm_prepare(m, "alive", horizon = c(3, 2), steps_per_unit = 6, data = df),
    "call solve_model\\(\\) directly"
  )
  expect_error(solve_model(prep, data = data.frame(wrong = c(1, 2))), "missing")

  # A restored handle has null native pointers on every solve path.
  path <- tempfile(fileext = ".rds")
  on.exit(unlink(path), add = TRUE)
  saveRDS(prep, path)
  restored <- readRDS(path)
  for (id in list(NULL, c("a", "b"))) {
    expect_error(solve_model(restored, data = df, id = id), "saved and loaded again")
  }
  expect_stored(r2_ref, "prepare", "captured")
})

test_that("sm_prepare() prepares and solves a scheduled payment", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  m <- build_model(
    ss,
    transitions = list("alive -> dead" = function(age) 0.001 * exp(0.08 * (age - 40)))
  )
  cf <- cashflows(
    ss,
    annuity = cf_state_rate(alive = 1),
    bonus = cf_scheduled_event(when = function(age) 70 - age, alive = 10)
  )
  df <- data.frame(age = c(40, 50))
  prep <- sm_prepare(
    m,
    initial = "alive",
    horizon = 10,
    steps_per_unit = 4L,
    data = df,
    cashflows = cf,
    views = list(pv = view_pv(0.02))
  )
  res <- solve_model(prep, data = df)
  expect_identical(attr(res, "kernel"), "compiled")
  expect_true(all(is.finite(res$cashflows$pv)))
})
