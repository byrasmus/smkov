# Unified compiled kernel tests: random whole-horizon models, signed shared-state
# coefficients, and compiled user leaves (`sm_cpp()`).

# A random whole-horizon model (no leaf varies over individual, time and
# duration together): 3-5 states, leaves on every axis set, every cashflow
# kind, every view, starting durations, duration limits.
fused_draw <- function(seed) {
  set.seed(seed)
  state_count <- sample(3:5, 1)
  states <- paste0("s", seq_len(state_count))
  pairs <- cbind(seq_len(state_count - 1), 2:state_count)
  extra <- expand.grid(from = seq_len(state_count), to = seq_len(state_count))
  extra <- extra[extra$from != extra$to & extra$from < state_count, , drop = FALSE]
  extra <- extra[sample(nrow(extra), min(nrow(extra), state_count)), , drop = FALSE]
  pairs <- unique(rbind(pairs, as.matrix(extra)))
  labels <- paste(states[pairs[, 1]], "->", states[pairs[, 2]])
  ss <- state_space(states, labels)
  leaf <- function() {
    a <- runif(1, 0.01, 0.15)
    g <- runif(1, -0.03, 0.06)
    k <- runif(1, 0.2, 1.5)
    switch(
      sample(5, 1),
      function(t, age) a * exp(g * (age + t - 50) / 10),
      function(d) a * (1 + exp(-k * d)),
      sm_product(function(t, age) a * exp(g * (age + t - 50) / 10), function(d) {
        1 + 0.5 * exp(-k * d)
      }),
      a,
      sm_sum(function(t) a * (1 + 0.1 * t), function(d) 0.5 * a * exp(-k * d))
    )
  }
  model <- build_model(
    ss,
    transitions = stats::setNames(lapply(labels, function(x) leaf()), labels)
  )
  individuals <- sample(c(1L, 3L, 7L), 1)
  data <- data.frame(age = runif(individuals, 30, 60), salary = runif(individuals, 0.5, 2))
  m1 <- runif(individuals, 0.3, 1)
  init <- stats::setNames(
    list(list(mass = m1, duration = runif(individuals, 0, 1)), list(mass = 1 - m1, duration = 0.3)),
    states[1:2]
  )
  lp <- labels[sample(length(labels), 2)]
  cf <- do.call(
    cashflows,
    c(
      list(ss),
      list(
        r1 = do.call(
          cf_state_rate,
          stats::setNames(list(cf_scaled("c1", weight = function(salary) -salary)), states[1])
        ),
        r2 = do.call(
          cf_state_rate,
          stats::setNames(list(function(d, salary) ifelse(d >= 0.25, salary, 0)), states[2])
        ),
        l1 = do.call(
          cf_transition_lump,
          stats::setNames(list(function(salary) 2 * salary, cf_scaled("c1", 3)), lp)
        ),
        e1 = do.call(
          cf_scheduled_event,
          c(
            list(when = function(age) (age - 25) / 15),
            stats::setNames(list(function(t, d) 100 + 10 * t + d), states[2])
          )
        ),
        w1 = do.call(
          cf_duration_event,
          c(
            list(at = stats::setNames(list(0.25, function(age) age / 40), states[1:2])),
            stats::setNames(list(function(t) 10 * (1 + t), 7), states[1:2])
          )
        )
      ),
      list(cores = list(c1 = function(d) 1 + 0.1 * d))
    )
  )
  disc <- function(t) exp(-0.03 * t)
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = disc, cumulate = TRUE),
    by_state = view_by_state(),
    by_kind = view_by_kind(weight = disc, cumulate = TRUE),
    grp = view_group(c("r2", "l1"), weight = disc)
  )
  spu <- sample(c(2L, 3L, 4L), 1)
  lim <- list()
  if (runif(1) < 0.5) {
    lim$intensity <- 0.75
  }
  if (runif(1) < 0.5) {
    lim$payment <- 0.3
  }
  tail_on <- runif(1) < 0.5
  if (tail_on) {
    lim$probability <- 1
  }
  limits <- list(duration_limits = do.call(duration_limits, lim))
  prob <- list(
    prob_state(),
    prob_full(),
    prob_components(),
    prob_density(),
    if (tail_on) prob_tail() else prob_point_mass()
  )[[sample(5, 1)]]
  function(threads = 1L) {
    do.call(
      solve_model,
      c(
        list(
          model = model,
          initial = initial_distribution(init),
          horizon = 2,
          steps_per_unit = spu,
          record_interval = 1,
          data = data,
          probability = prob,
          cashflows = cf,
          views = views,
          threads = threads
        ),
        limits
      )
    )
  }
}

test_that("unified compiled kernel matches R-evaluated leaves and multi-thread runs on random models", {
  skip_on_cran()
  for (seed in 1:5) {
    run <- fused_draw(seed)
    ref <- withr::with_options(list(smkov.auto_r = FALSE, smkov.reuse = FALSE), run(1L))
    compiled <- run(2L)
    expect_identical(attr(compiled, "kernel"), "compiled", info = paste("seed", seed))
    expect_lt(
      worst_diff(compiled$probability, ref$probability),
      1e-12,
      label = paste("probability, seed", seed)
    )
    expect_lt(
      worst_diff(compiled$cashflows, ref$cashflows),
      1e-12,
      label = paste("cashflows, seed", seed)
    )
  }
})

test_that("shared-state solves apply signed coefficients to scheduled and duration payments", {
  skip_on_cran()
  ss <- state_space(c("active", "claim", "closed"), c("active -> claim", "claim -> closed"))
  model <- build_model(
    ss,
    transitions = list("active -> claim" = 0.25, "claim -> closed" = function(d) 0.05 + 0.01 * d)
  )
  people <- data.frame(delay = rep(c(0.25, 0.5, 0.75), 6L))
  scheduled <- cashflows(
    ss,
    a = cf_scheduled_event(when = function(delay) delay, active = 40),
    b = cf_scheduled_event(when = function(delay) 1 - delay, active = 25)
  )
  duration <- cashflows(
    ss,
    waiting = cf_duration_event(at = list(claim = function(delay) delay), claim = 100)
  )
  run <- function(cf, term) {
    solve_model(
      model,
      "active",
      horizon = 2,
      steps_per_unit = 8,
      data = people,
      cashflows = cf,
      outputs = list(payment = view_group(term, cumulate = TRUE)),
      threads = 1L
    )
  }
  for (case in list(list(scheduled, ~ -2.5 * a + 0.25 * b), list(duration, ~ -3.25 * waiting))) {
    unshared <- withr::with_options(list(smkov.reuse = FALSE), run(case[[1L]], case[[2L]]))
    shared <- run(case[[1L]], case[[2L]])
    expect_identical(attr(shared, "kernel"), "compiled")
    expect_true(all(unshared$outputs$payment < 0))
    expect_equal(shared$outputs$payment, unshared$outputs$payment, tolerance = 1e-12)
  }
})

test_that("compiled leaves and shared payment cores run in the unified compiled kernel", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_test_cache()
  ss <- ss_id()
  model_cpp <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = sm_cpp("0.004 * exp(0.06 * (age + t - 20))", data = "age"),
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        sm_cpp("1 + 0.5 * exp(-d)")
      )
    )
  )
  model_r <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age) 0.004 * exp(0.06 * (age + t - 20)),
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        function(d) 1 + 0.5 * exp(-d)
      )
    )
  )
  run <- function(m) {
    solve_model(
      m,
      mix_events_initial(),
      3,
      12,
      data = portfolio,
      record_interval = 1 / 3,
      probability = prob_full(),
      cashflows = event_cf(ss),
      views = event_views()
    )
  }
  ref <- withr::with_options(list(smkov.auto_r = FALSE), run(model_r))
  got <- run(model_cpp)
  expect_identical(attr(got, "kernel"), "compiled")
  expect_lt(worst_diff(got$probability, ref$probability), 1e-12)
  expect_lt(worst_diff(got$cashflows, ref$cashflows), 1e-12)
})
