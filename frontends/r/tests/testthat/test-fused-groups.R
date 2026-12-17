test_that("individuals who share the states are solved as a group with the same numbers", {
  # When no exit hazard varies over individuals and all start the same way,
  # the unified compiled solver solves the states once per group and the
  # cashflows per member. Every member must get what it gets alone and with
  # smkov.reuse = FALSE.
  skip_on_cran()
  ss <- ss_id()
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t) 0.02 + 0.002 * t,
      "healthy -> dead" = 0.005,
      "disabled -> healthy" = function(d) 0.3 * exp(-d),
      "disabled -> dead" = sm_product(function(t) 0.01 + 0.001 * t, function(d) 1 + exp(-d))
    )
  )
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
    annuity = cf_state_rate(disabled = function(d, salary) ifelse(d >= 0.25, 0.6 * salary, 0)),
    death = cf_transition_lump(
      "healthy -> dead" = function(salary) 2 * salary,
      "disabled -> dead" = 1000
    ),
    bonus = cf_scheduled_event(when = function(event_time) event_time, healthy = function(salary) {
      salary
    }),
    waiting = cf_duration_event(at = list(disabled = function(wait) wait), disabled = 100)
  )
  set.seed(3)
  n <- 23
  data <- data.frame(salary = runif(n, 1, 3), event_time = runif(n, 0, 3), wait = runif(n, 0.1, 1))
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE),
    by_state = view_by_state()
  )
  run <- function(data, probability = prob_full(), ...) {
    solve_model(
      model,
      "healthy",
      3,
      6,
      data = data,
      record_interval = 1 / 3,
      cashflows = cf,
      views = views,
      probability = probability,
      ...
    )
  }
  for (limit in list(NULL, 1)) {
    for (prob in list(prob_full(), prob_state(), prob_components())) {
      group <- run(data, prob, duration_limits = duration_limits(probability = limit), threads = 4L)
      unshared <- withr::with_options(
        list(smkov.reuse = FALSE),
        run(data, prob, duration_limits = duration_limits(probability = limit), threads = 1L)
      )
      expect_lt(worst_diff(group$probability, unshared$probability), 1e-12)
      expect_lt(worst_diff(group$cashflows, unshared$cashflows), 1e-12)
    }
    group <- run(
      data,
      prob_state(),
      duration_limits = duration_limits(probability = limit),
      threads = 4L
    )
    for (b in c(1, 7, n)) {
      alone <- run(
        data[b, , drop = FALSE],
        prob_state(),
        duration_limits = duration_limits(probability = limit)
      )
      expect_lt(worst_diff(alone$cashflows$pv, group$cashflows$pv[b]), 1e-14)
      expect_lt(worst_diff(alone$probability[, 1, ], group$probability[, b, ]), 1e-14)
    }
  }
  # one thread, shuffled rows and no reuse give the same numbers
  ref <- run(data)
  expect_identical(attr(ref, "device"), "cpu")
  expect_identical(attr(ref, "kernel"), "compiled")
  expect_identical(run(data, threads = 1L)$cashflows, ref$cashflows)
  perm <- sample(n)
  shuffled <- run(data[perm, ])
  expect_identical(unname(shuffled$cashflows$pv), unname(ref$cashflows$pv[perm]))
  withr::with_options(
    list(smkov.reuse = FALSE),
    expect_identical(run(data)$cashflows, ref$cashflows)
  )
})

test_that("states with identical hazards give consistent results with and without sharing", {
  skip_on_cran()
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c", "b -> a", "b -> c", "c -> a"))
  up <- function(t, d) 0.2 + 0.01 * t + 0.05 * d
  out <- function(d) 0.03 + 0.02 * d
  build <- function(by_x) {
    first <- if (by_x) function(t, d, x) 0.2 + 0.01 * t + 0.05 * d + 0.02 * x else up
    build_model(
      ss,
      transitions = list(
        "a -> b" = first,
        "a -> c" = out,
        "b -> a" = first,
        "b -> c" = out,
        "c -> a" = function(d) 0.1 + 0.03 * d
      )
    )
  }
  cf <- cashflows(
    ss,
    rate = cf_state_rate(b = function(d, x) 1 + 0.3 * d * x),
    jump = cf_transition_lump("a -> b" = function(d) 2 + d)
  )
  set.seed(11)
  data <- data.frame(x = runif(9, 0.5, 2))
  for (by_x in c(FALSE, TRUE)) {
    model <- build(by_x)
    run <- function(...) {
      solve_model(
        model,
        "a",
        3,
        6,
        data = data,
        record_interval = 0.5,
        cashflows = cf,
        views = list(pv = view_total(cumulate = TRUE), raw = view_raw()),
        probability = prob_full(),
        threads = 2L,
        ...
      )
    }
    for (limit in list(NULL, 1)) {
      ref <- withr::with_options(
        list(smkov.reuse = FALSE, smkov.auto_r = FALSE),
        run(duration_limits = duration_limits(probability = limit))
      )
      got <- run(duration_limits = duration_limits(probability = limit))
      info <- paste("by_x", by_x, "limit", format(limit))
      expect_lt(worst_diff(got$probability, ref$probability), 1e-12, label = info)
      expect_lt(worst_diff(got$cashflows, ref$cashflows), 1e-12, label = info)
    }
  }
})

test_that("shared group cashflows match unshared and solo solves", {
  skip_on_cran()
  ss <- ss_id()
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t) 0.02 + 0.002 * t,
      "healthy -> dead" = 0.005,
      "disabled -> healthy" = function(d) 0.3 * exp(-d),
      "disabled -> dead" = sm_product(function(t) 0.01 + 0.001 * t, function(d) 1 + exp(-d))
    )
  )
  core <- sm_product(function(d) exp(-0.2 * d), function(t) 1 + 0.01 * t)
  cf <- cashflows(
    ss,
    a = cf_state_rate(
      disabled = cf_scaled("base", weight = function(t, amount) amount * (1 + 0.03 * t))
    ),
    b = cf_state_rate(disabled = cf_scaled("base", weight = function(other) other)),
    premium = cf_state_rate(healthy = function(t) -1 - 0.1 * t),
    death = cf_transition_lump(
      "healthy -> dead" = function(level) level,
      "disabled -> dead" = function(d) 10 + d
    ),
    bonus = cf_scheduled_event(
      when = function(event_time) event_time,
      healthy = 5,
      disabled = function(d) 1 + d
    ),
    waiting = cf_duration_event(at = list(disabled = function(wait) wait), disabled = 100),
    cores = list(base = core)
  )
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE),
    by_state = view_by_state(),
    scaled = view_total(weight = function(level) level)
  )
  run <- function(data, ...) {
    solve_model(
      model,
      "healthy",
      3,
      6,
      data = data,
      record_interval = 1 / 3,
      cashflows = cf,
      views = views,
      probability = prob_state(),
      ...
    )
  }
  n <- 19
  alike <- data.frame(amount = rep(2, n), other = 0.5, level = 3, event_time = 1.5, wait = 0.5)
  set.seed(11)
  weights <- transform(alike, amount = runif(n, 1, 3), other = runif(n))
  events <- transform(
    weights,
    event_time = rep(c(0.5, 1.5, 2.5), length.out = n),
    wait = runif(n, 0.1, 1)
  )
  amounts <- transform(weights, level = runif(n, 1, 4))
  cases <- list(alike = alike, weights = weights, events = events, amounts = amounts)
  for (data in cases) {
    for (limit in list(NULL, 1)) {
      group <- run(data, duration_limits = duration_limits(probability = limit), threads = 3L)
      unshared <- withr::with_options(
        list(smkov.reuse = FALSE),
        run(data, duration_limits = duration_limits(probability = limit), threads = 1L)
      )
      expect_lt(worst_diff(group$probability, unshared$probability), 1e-12)
      expect_lt(worst_diff(group$cashflows, unshared$cashflows), 1e-12)
      one <- function(x, b) {
        if (is.list(x)) {
          lapply(x, one, b = b)
        } else if (is.matrix(x)) {
          unname(x[, b])
        } else {
          unname(x[b])
        }
      }
      for (b in c(1, 8, n)) {
        alone <- run(
          data[b, , drop = FALSE],
          duration_limits = duration_limits(probability = limit)
        )
        expect_lt(worst_diff(one(alone$cashflows, 1), one(group$cashflows, b)), 1e-14)
      }
    }
    ref <- run(data)
    expect_lt(worst_diff(run(data, threads = 1L)$cashflows, ref$cashflows), 1e-14)
    withr::with_options(
      list(smkov.reuse = FALSE),
      expect_lt(worst_diff(run(data)$cashflows, ref$cashflows), 1e-14)
    )
  }
  plain <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(t) -1 - 0.1 * t, disabled = function(d) 2 + d),
    death = cf_transition_lump("healthy -> dead" = 3, "disabled -> dead" = function(d) 10 + d),
    bonus = cf_scheduled_event(when = 1.5, healthy = 5, disabled = function(d) 1 + d),
    waiting = cf_duration_event(at = list(disabled = 0.5), disabled = 100)
  )
  plain_views <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE),
    by_state = view_by_state(cumulate = TRUE),
    by_kind = view_by_kind()
  )
  run_plain <- function(data, ...) {
    solve_model(
      model,
      "healthy",
      3,
      6,
      data = data,
      record_interval = 1 / 3,
      cashflows = plain,
      views = plain_views,
      probability = prob_state(),
      ...
    )
  }
  group <- run_plain(weights, threads = 3L)
  unshared <- withr::with_options(list(smkov.reuse = FALSE), run_plain(weights, threads = 1L))
  expect_lt(worst_diff(group$probability, unshared$probability), 1e-12)
  expect_lt(worst_diff(group$cashflows, unshared$cashflows), 1e-12)
  alone <- run_plain(weights[1, , drop = FALSE])
  member <- function(x, b) {
    if (is.list(x)) {
      lapply(x, member, b = b)
    } else if (is.matrix(x)) {
      unname(x[, b])
    } else {
      unname(x[b])
    }
  }
  for (b in seq_len(n)) {
    expect_identical(member(group$cashflows, b), member(alone$cashflows, 1))
  }
  expect_identical(run_plain(weights, threads = 1L)$cashflows, group$cashflows)
})

test_that("extreme hazards and duration limits match R-evaluated leaves", {
  skip_on_cran()
  ss <- state_space(c("a", "b", "c", "d"), c("a -> b", "a -> c", "b -> a", "b -> c", "c -> d"))
  model <- build_model(
    ss,
    transitions = list(
      "a -> b" = function(t, scale) 0.2 * scale * (1 + 0.1 * t),
      "a -> c" = 0.05,
      "b -> a" = sm_sum(function(t, scale) scale * (0.3 - 0.2 * t), function(d) 0.4 * exp(-d)),
      "b -> c" = sm_product(function(scale) scale, function(d) 0.1 + 0.3 * d),
      "c -> d" = function(d) 0.2 + 0.1 * d
    )
  )
  data <- data.frame(scale = c(0.2, 1, 3, 8), salary = c(1, 2, 0.5, 1.5))
  pay <- function(d, salary) salary * (1 + 0.5 * d)
  cf <- cashflows(
    ss,
    rate = cf_state_rate(b = pay, a = function(salary) -salary),
    lump = cf_transition_lump("b -> c" = pay, "b -> a" = function(d) 2 + d, "a -> b" = 5),
    once = cf_scheduled_event(when = function(salary) salary, b = function(d) 10 + d)
  )
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE)
  )
  run <- function(probability, ...) {
    solve_model(
      model,
      "a",
      4,
      4,
      data = data,
      record_interval = 0.5,
      probability = probability,
      cashflows = cf,
      views = views,
      ...
    )
  }
  cases <- list(
    list(probability = NULL),
    list(probability = prob_full()),
    list(probability = NULL, duration_limits = duration_limits(probability = 1.5)),
    list(
      probability = prob_tail(),
      duration_limits = duration_limits(probability = 1.5, intensity = 1, payment = 0.75)
    ),
    list(probability = prob_density(), duration_limits = duration_limits(intensity = 0.5))
  )
  for (i in seq_along(cases)) {
    ref <- withr::with_options(list(smkov.auto_r = FALSE), do.call(run, cases[[i]]))
    got <- do.call(run, cases[[i]])
    expect_identical(attr(got, "kernel"), "compiled", info = paste("case", i))
    expect_lt(
      worst_diff(got$cashflows, ref$cashflows),
      1e-12,
      label = paste("cashflows, case", i)
    )
    if (!is.null(cases[[i]]$probability)) {
      expect_lt(
        worst_diff(got$probability, ref$probability),
        1e-12,
        label = paste("probability, case", i)
      )
    }
  }
})

test_that("absorbing density totals retain small inflows after a large transfer", {
  skip_on_cran()
  steps <- 8192L
  remaining <- 4e-13
  ss <- state_space(c("bulk", "slow", "end"), c("bulk -> end", "slow -> end"))
  model <- build_model(
    ss,
    transitions = list(
      "bulk -> end" = function(t) ifelse(t < 1 / steps, 100 * steps, 0),
      "slow -> end" = log(2)
    )
  )
  initial <- initial_distribution(list(
    bulk = list(mass = 1 - remaining, duration = 0),
    slow = list(mass = remaining, duration = 0)
  ))
  cf <- cashflows(ss, at_entry = cf_duration_event(at = list(end = 0), end = 1))
  result <- solve_model(
    model,
    initial,
    1,
    steps,
    cashflows = cf,
    probability = prob_state(),
    record_interval = 1,
    threads = 1L
  )
  expect_identical(attr(result, "kernel"), "compiled")
  expect_lt(abs(result$probability[2, 1, "end"] - (1 - remaining / 2)), 2e-15)
})
