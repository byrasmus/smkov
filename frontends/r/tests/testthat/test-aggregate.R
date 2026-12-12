test_that("aggregate = TRUE matches full weighted portfolio totals across outputs", {
  old <- options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  on.exit(options(old), add = TRUE)

  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> healthy", "disabled -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age, band) {
        0.002 * (1 + 0.02 * (age - 30) + 0.01 * t) * ifelse(band == "B", 1.2, 1.0)
      },
      "healthy -> dead" = function(t, age) 0.0005 * exp(0.06 * (age + t - 30)),
      "disabled -> healthy" = function(d) 0.5 * exp(-0.6 * d) + 0.05,
      "disabled -> dead" = sm_product(
        function(t, age) 0.001 * exp(0.05 * (age + t - 30)),
        function(d) 1 + 0.4 * exp(-d)
      )
    )
  )
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = -100),
    annuity = cf_state_rate(disabled = function(d) 1200 * (d >= 0.25)),
    death = cf_transition_lump("healthy -> dead" = 5000, "disabled -> dead" = 5000)
  )
  views <- list(yearly = view_raw(), pv = view_pv(0.03))

  # 40 individuals in 4 (age, band) groups with varied initial states and durations.
  age <- rep(c(35, 45, 55, 65), times = 10)
  band <- rep(c("A", "B", "A", "B"), times = 10)
  unused <- seq_len(40) * 1000 # not read by model or cashflows
  df <- data.frame(age = age, band = band, unused = unused, stringsAsFactors = FALSE)
  init <- initial_per_individual(
    rep(c("healthy", "healthy", "disabled", "healthy"), times = 10),
    duration = rep(c(0, 0, 0.5, 0), times = 10)
  )
  w <- seq(0.5, 20, length.out = 40)
  w[1] <- 0 # zero weight allowed

  full <- solve_model(
    m,
    init,
    horizon = 3,
    steps_per_unit = 12,
    data = df,
    record_interval = 1,
    cashflows = cf,
    views = views,
    probability = prob_state(),
    threads = 1
  )
  agg <- solve_model(
    m,
    init,
    horizon = 3,
    steps_per_unit = 12,
    data = df,
    record_interval = 1,
    cashflows = cf,
    views = views,
    probability = prob_state(),
    threads = 1,
    aggregate = TRUE,
    weights = w
  )

  info <- attr(agg, "aggregated")
  expect_equal(info$individuals, 40L)
  expect_equal(info$groups, 4L)
  expect_equal(info$weight, sum(w))

  s_full <- summary(full, weights = w)
  s_agg <- summary(agg)
  expect_equal(s_agg$individuals, 40L)
  expect_equal(s_agg$weight, sum(w))
  expect_equal(s_agg$occupancy, s_full$occupancy, tolerance = 1e-12)
  expect_equal(s_agg$cashflows$total, s_full$cashflows$total, tolerance = 1e-12)

  df_full_p <- as.data.frame(full, what = "probability", portfolio = TRUE, weights = w)
  df_agg_p <- as.data.frame(agg, what = "probability", portfolio = TRUE)
  expect_equal(df_agg_p$expected, df_full_p$expected, tolerance = 1e-12)

  df_full_c <- as.data.frame(full, what = "cashflows", portfolio = TRUE, weights = w)
  df_agg_c <- as.data.frame(agg, what = "cashflows", portfolio = TRUE)
  expect_equal(df_agg_c$value, df_full_c$value, tolerance = 1e-12)

  out_txt <- paste(capture.output(print(agg)), collapse = "\n")
  expect_match(out_txt, "aggregated: 40 individuals -> 4 groups", fixed = TRUE)

  # Tail and full probability outputs preserve duration cutoff (not summed across groups)
  full_tail <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 12,
    data = df,
    record_interval = 1,
    duration_limits = duration_limits(probability = 1),
    probability = prob_tail(),
    threads = 1
  )
  agg_tail <- solve_model(
    m,
    "healthy",
    horizon = 3,
    steps_per_unit = 12,
    data = df,
    record_interval = 1,
    duration_limits = duration_limits(probability = 1),
    probability = prob_tail(),
    threads = 1,
    aggregate = TRUE,
    weights = w
  )
  expect_equal(
    as.numeric(agg_tail$probability$duration),
    rep(1, length(agg_tail$probability$duration))
  )
  expect_equal(
    agg_tail$probability$mass[, 1, ],
    apply(full_tail$probability$mass, c(1, 3), function(x) sum(x * w)),
    tolerance = 1e-12
  )
  expect_stored(full, "aggregate", "individuals")
  expect_stored(full_tail, "aggregate", "tail")
})

test_that("aggregate = TRUE validates arguments cleanly", {
  old <- options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  on.exit(options(old), add = TRUE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  m <- build_model(ss, transitions = list("alive -> dead" = 0.05))
  df <- data.frame(age = c(40, 50))

  expect_error(solve_model(m, "alive", 2, 4, data = df, aggregate = NA, threads = 1), "`aggregate`")
  expect_error(
    solve_model(m, "alive", 2, 4, data = df, weights = c(1, 2), threads = 1),
    "aggregate = TRUE"
  )
  expect_error(
    solve_model(m, "alive", 2, 4, data = df, aggregate = TRUE, id = c("a", "b"), threads = 1),
    "`id`"
  )
  expect_error(
    solve_model(
      m,
      "alive",
      2,
      4,
      data = df,
      aggregate = TRUE,
      probability = function(s) s$alive$point_mass$value,
      threads = 1
    ),
    "custom `probability`"
  )
  expect_error(
    solve_model(m, "alive", 2, 4, data = df, aggregate = TRUE, weights = c(-1, 2), threads = 1),
    "non-negative"
  )
})

test_that("aggregate preserves signed zeros in covariates read by payment functions", {
  withr::local_options(smkov.auto_r = FALSE)
  ss <- state_space("alive", NULL)
  model <- build_model(ss)
  cf <- cashflows(ss, pay = cf_state_rate(alive = function(x) ifelse(1 / x > 0, 1, 3)))
  # Generate both signs together so R's byte compiler preserves them.
  data <- list(x = c(1, -1) / Inf)
  for (horizon in list(1, c(1, 1))) {
    result <- solve_model(
      model,
      "alive",
      horizon,
      1,
      data = data,
      cashflows = cf,
      outputs = list(total = view_total(cumulate = TRUE)),
      aggregate = TRUE
    )
    expect_equal(unname(result$outputs$total), 4)
  }
})

test_that("aggregate = TRUE keeps people with different starting durations apart", {
  withr::local_options(smkov.kernel = "generic")
  ss <- state_space(c("ill", "dead"), "ill -> dead")
  model <- build_model(ss, list("ill -> dead" = function(d, age) 0.01 * age * exp(-d)))
  people <- data.frame(age = c(50, 50, 50, 50, 70))
  duration <- c(0, 0.5, 0, 2, 0)
  weights <- c(1, 2, 3, 4, 5)
  result <- solve_model(
    model,
    initial_per_individual(rep("ill", 5), duration = duration),
    horizon = 2,
    steps_per_unit = 200,
    data = people,
    probability = prob_state(),
    aggregate = TRUE,
    weights = weights,
    threads = 1
  )
  expect_equal(attr(result, "aggregated")$groups, 4L)
  # The exact survival, whose hazard integrates to 0.01 * age * (exp(-d0) - exp(-d0 - 2)).
  alive <- exp(-0.01 * people$age * (exp(-duration) - exp(-duration - 2)))
  occupancy <- summary(result)$occupancy
  expect_equal(occupancy[[nrow(occupancy), "ill"]], sum(weights * alive), tolerance = 1e-4)
})
