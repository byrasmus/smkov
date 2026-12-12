# The default switches from the generic to the compiled kernel while a session runs,
# so both must give the same numbers. They share work in different ways: people with
# the same hazards are solved as one group, and cells without probability are
# skipped. These models vary what such a shortcut can overlook. Each person has an
# amount, a waiting time and an event time of their own, and transitions pause.

parity_space <- function() {
  state_space(
    c("active", "ill", "dead"),
    c("active -> ill", "ill -> active", "ill -> dead")
  )
}

# The same solve by the named kernel. It fails if another kernel ran.
solve_by <- function(kernel, ...) {
  local_kernel(kernel)
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  result <- solve_model(..., threads = 2L, device = "cpu")
  expect_identical(unique(sm_report(result)$kernel), kernel)
  result
}

expect_same_numbers <- function(object, expected, tolerance = 1e-12, info = NULL) {
  expect_lt(worst_diff(object$cashflows, expected$cashflows), tolerance, label = info)
  expect_lt(worst_diff(object$probability, expected$probability), tolerance, label = info)
}

test_that("people in one group keep their own amounts and waiting times", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  ss <- state_space(c("active", "ill", "dead"), c("active -> ill", "ill -> dead"))
  model <- build_model(
    ss,
    transitions = list(
      "active -> ill" = function(t) 0.4 + 0.01 * t,
      "ill -> dead" = function(d) 0.3 * exp(-d)
    )
  )
  people <- 12L
  data <- data.frame(
    amount = 100 + 10 * seq_len(people),
    wait = 0.25 + 0.05 * seq_len(people)
  )
  views <- list(pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE))
  amounts <- list(function(amount) amount, function(t, amount) amount * (1 + 0.1 * t))
  for (amount in amounts) {
    flows <- cashflows(ss, lump = cf_duration_event(at = list(ill = \(wait) wait), ill = amount))
    run <- function(kernel, rows) {
      result <- solve_by(
        kernel,
        model,
        "active",
        4,
        12,
        data = data[rows, , drop = FALSE],
        cashflows = flows,
        views = views,
        probability = NULL
      )
      as.numeric(unlist(result$cashflows))
    }
    alone <- vapply(seq_len(people), function(i) run("generic", i), 0)
    expect_gt(min(alone), 0)
    expect_equal(run("compiled", seq_len(people)), alone, tolerance = 1e-12)
    expect_equal(run("generic", seq_len(people)), alone, tolerance = 1e-12)
  }
})

test_that("arrivals after a pause longer than the duration limit are counted once", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  ss <- parity_space()
  # The hazards are constant after two years, so a limit of two years changes nothing.
  model <- build_model(
    ss,
    transitions = list(
      "active -> ill" = function(t, x) 0.6 * x * ifelse(t < 0.7 | t >= 5, 1, 0),
      "ill -> active" = function(t, d, x) (0.1 + 0.05 * pmin(d, 2)) * x,
      "ill -> dead" = function(t, d, x) (0.3 + 0.2 * pmin(d, 2)) * x * (1 + 0.01 * t)
    )
  )
  run <- function(kernel, limit = NULL) {
    solve_by(
      kernel,
      model,
      "active",
      10,
      4,
      data = data.frame(x = c(1, 1.3)),
      duration_limits = duration_limits(intensity = limit, probability = limit)
    )
  }
  without_limit <- run("generic")
  for (kernel in c("generic", "compiled")) {
    limited <- run(kernel, 2)
    expect_equal(limited$probability, without_limit$probability, tolerance = 1e-12, info = kernel)
    expect_equal(
      unname(rowSums(limited$probability[, 1, ])),
      rep(1, 41),
      tolerance = 1e-12,
      info = kernel
    )
  }
})

# A model with random hazards and payments, and a value for each person wherever
# there can be one.
random_parity_model <- function(seed) {
  withr::local_seed(seed)
  one_of <- function(...) list(...)[[sample.int(...length(), 1L)]]
  level <- runif(6L, 0.05, 0.5)
  pause <- c(runif(1L, 0, 1), runif(1L, 2, 3.5))
  gate <- function(t) ifelse(t < pause[1L] | t >= pause[2L], 1, 0)
  ss <- parity_space()
  people <- 9L
  flows <- list(
    wait = cf_duration_event(
      at = list(ill = one_of(0.5, function(wait) wait)),
      ill = one_of(function(amount) amount, function(t, amount) amount * (1 + t))
    ),
    event = cf_scheduled_event(
      when = one_of(1.5, function(when) when),
      active = one_of(function(amount) amount, 3)
    ),
    rate = cf_state_rate(ill = one_of(function(amount) amount, function(d, x) x * exp(-d)))
  )
  # A kernel shares most work when there is one kind of payment.
  flows <- flows[one_of("wait", "wait", "event", "rate", names(flows))]
  list(
    model = build_model(
      ss,
      transitions = list(
        "active -> ill" = one_of(
          function(t) level[1L] * gate(t),
          function(t, x) level[1L] * x * gate(t)
        ),
        "ill -> active" = one_of(
          function(d) level[2L] * exp(-d),
          function(t) level[2L] * gate(t + 1),
          function(t, d, x) level[2L] * x * exp(-d) * (1 + 0.1 * t)
        ),
        "ill -> dead" = one_of(
          level[3L],
          function(d) level[3L] * pmin(d, 1),
          function(t, x) level[3L] * x * (1 + 0.05 * t)
        )
      )
    ),
    cashflows = do.call(cashflows, c(list(ss), flows)),
    data = data.frame(
      x = runif(people, 0.5, 1.5),
      amount = runif(people, 1, 9),
      wait = sample(1:8, people, TRUE) / 8,
      when = sample(1:30, people, TRUE) / 8
    ),
    limit = one_of(NULL, 0.5, 1)
  )
}

test_that("both kernels give each person of a random portfolio the numbers of a solve alone", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  for (seed in 1:5) {
    case <- random_parity_model(seed)
    for (views in list(list(pv = view_total(cumulate = TRUE)), list(raw = view_raw()))) {
      run <- function(kernel, rows) {
        solve_by(
          kernel,
          case$model,
          "active",
          4,
          8,
          data = case$data[rows, , drop = FALSE],
          cashflows = case$cashflows,
          views = views,
          duration_limits = duration_limits(intensity = case$limit, probability = case$limit)
        )
      }
      everyone <- seq_len(nrow(case$data))
      together <- run("generic", everyone)
      info <- paste("seed", seed, names(views))
      expect_same_numbers(run("compiled", everyone), together, info = info)
      for (person in c(1L, 5L, 9L)) {
        alone <- run("generic", person)
        one <- together$probability[, person, , drop = FALSE]
        expect_lt(worst_diff(one, alone$probability), 1e-12, label = info)
      }
    }
  }
})

# Step-by-step evaluation in R is the slowest path and must give the same numbers.
solve_in_r <- function(...) {
  withr::local_options(
    smkov.auto_r = FALSE,
    smkov.allow_fallback = TRUE,
    smkov.hints = FALSE,
    smkov.report = TRUE
  )
  result <- solve_model(..., threads = 1L, device = "cpu")
  expect_true("D" %in% sm_report(result)$table$tier)
  result$probability
}

test_that("step-by-step evaluation in R uses the rate beyond the duration limit", {
  # Arrivals in b pause, so only its cell beyond the limit still has probability.
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model <- build_model(
    ss,
    list(
      "a -> b" = function(t) ifelse(t < 1 | t > 3, 1, 0),
      "b -> a" = function(t, d, x) 3 * x / (1 + x * d * (4 + t))
    )
  )
  arguments <- list(
    model,
    "a",
    horizon = 4,
    steps_per_unit = 12,
    data = data.frame(x = c(0.5, 1, 2)),
    duration_limits = duration_limits(intensity = 0.5, probability = 0.5)
  )
  expect_tree_equal(
    do.call(solve_in_r, arguments),
    do.call(solve_by, c("generic", arguments))$probability,
    tol = 1e-12
  )
})

test_that("step-by-step evaluation in R aligns `t` with the people", {
  # With a single `t`, ifelse() would return the x of the first person for everybody.
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model <- build_model(
    ss,
    list(
      "a -> b" = function(t, d, x) ifelse(t < 1 | t > 2, x, 0) / (1 + x * d * (1 + t)),
      "b -> a" = function(t, d, x) ifelse(x > 0.7, 1, 0) * x / (1 + x * d * (1 + t))
    )
  )
  people <- data.frame(x = c(0.5, 1, 2))
  expected <- solve_by("generic", model, "a", 3, 12, data = people)$probability
  expect_tree_equal(solve_in_r(model, "a", 3, 12, data = people), expected, tol = 1e-12)
  for (b in 1:3) {
    alone <- solve_in_r(model, "a", 3, 12, data = people[b, , drop = FALSE])
    expect_tree_equal(alone[, 1, ], expected[, b, ], tol = 1e-12)
  }
})
