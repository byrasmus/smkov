# solve_model() against the slow, obvious implementation in helper-oracle.R.
# The two share no code, so this checks the scheme itself and not only that the
# package's internal paths agree with each other. Absolute and relative
# tolerance 1e-11 per element allows for the order of floating-point
# operations and the package's own exp/expm1 (1-2 ulp).

test_that("illness-death recovery, mixtures and all payment kinds match the oracle", {
  states <- c("healthy", "disabled", "dead")
  trans <- list(
    list(from = "healthy", to = "disabled", f = function(t, d, age) {
      0.05 * exp(0.04 * (age + t - 40)) * (1 + 0.3 * exp(-d))
    }),
    list(from = "healthy", to = "dead", f = function(t, d, age) {
      0.01 * exp(0.08 * (age + t - 40)) + 0 * d
    }),
    list(from = "disabled", to = "healthy", f = function(t, d) 0.9 * exp(-1.2 * d) + 0.05 + 0 * t),
    list(from = "disabled", to = "dead", f = function(t, d, age) {
      0.03 * exp(0.06 * (age + t - 40)) * (1 + exp(-d))
    })
  )
  initial <- list(
    healthy = list(mass = c(0.8, 1, 0.3), duration = c(0, 0.4, 1.3)),
    disabled = list(mass = c(0.2, 0, 0.7), duration = c(0.25, 0, 2))
  )
  cfs <- list(
    list(name = "premium", kind = "rate", state = "healthy", f = function(t, d, salary) {
      -0.05 * salary * (1 + 0.1 * d)
    }),
    list(name = "annuity", kind = "rate", state = "disabled", f = function(t, d, salary) {
      0.6 * salary * (1 - exp(-3 * d))
    }),
    list(
      name = "claim",
      kind = "lump",
      from = "healthy",
      to = "disabled",
      f = function(t, d, salary) salary * (1 + d + t)
    ),
    list(name = "death", kind = "lump", from = "disabled", to = "dead", f = function(t, d, salary) {
      2 * salary + 0 * d
    }),
    list(
      name = "bonus",
      kind = "event",
      state = "healthy",
      when_f = function(age) (age - 28) / 20,
      f = function(t, d, salary) 0.1 * salary * (1 + d)
    )
  )
  data <- data.frame(age = c(30, 45, 52), salary = c(1, 1.5, 0.8))
  case <- oracle_case(
    states,
    trans,
    initial,
    data,
    horizon = 3,
    spu = 4,
    record_interval = 0.75,
    cfs = cfs,
    weight = function(t) exp(-0.03 * t)
  )
  expect_matches_oracle(case)
})

test_that("oracle comparison detects a missing reachable state and a wrong time grid", {
  case <- oracle_case(
    states = c("alive", "dead", "isolated"),
    trans = list(list(from = "alive", to = "dead", f = function(t) rep(0.1, length(t)))),
    initial = list(alive = list(mass = 1, duration = 0)),
    data = data.frame(id = 1:2),
    horizon = 1,
    spu = 2,
    record_interval = 0.5,
    cfs = list(list(name = "premium", kind = "rate", state = "alive", f = function(t) 2 + t)),
    weight = NULL
  )
  expect_matches_oracle(case)
  missing_state <- case
  missing_state$res$states <- "alive"
  missing_state$res$probability <- case$res$probability[,, "alive", drop = FALSE]
  expect_comparison_failure(expect_matches_oracle(missing_state), "reachable states")

  case$res$times[2L] <- 0.25
  expect_comparison_failure(expect_matches_oracle(case), "recording times")
})

test_that("random models match the oracle", {
  for (seed in 1:12) {
    set.seed(seed)
    state_count <- sample(3:5, 1)
    states <- paste0("s", seq_len(state_count))
    # a chain keeps every state reachable; extra forward and backward transitions add structure
    pairs <- cbind(seq_len(state_count - 1), 2:state_count)
    extra <- expand.grid(from = seq_len(state_count), to = seq_len(state_count))
    extra <- extra[extra$from != extra$to & extra$from < state_count, , drop = FALSE]
    extra <- extra[sample(nrow(extra), min(nrow(extra), state_count)), , drop = FALSE]
    pairs <- unique(rbind(pairs, as.matrix(extra)))
    # a function on a random axis set: any of t, d and the data column age
    make_f <- function() {
      a <- runif(1, 0.02, 0.2)
      g <- runif(1, -0.05, 0.08)
      c1 <- runif(1, 0, 1)
      k <- runif(1, 0.3, 2)
      switch(
        sample(7, 1),
        function(t, d, age) a * exp(g * (age + t - 50) / 10) * (1 + c1 * exp(-k * d)),
        function(t) a * (1 + g * t),
        function(d) a * (1 + c1 * exp(-k * d)),
        function(age) a * exp(g * (age - 50) / 10),
        function(t, age) a * exp(g * (age + t - 50) / 10),
        function(d, age) a * (1 + c1 * exp(-k * d)) * (1 + (age - 50) / 200),
        function(t, d) a * (1 + g * t) * (1 + c1 * exp(-k * d))
      )
    }
    trans <- lapply(seq_len(nrow(pairs)), function(i) {
      list(from = states[pairs[i, 1]], to = states[pairs[i, 2]], f = make_f())
    })
    # the same function on two transitions (a shared subexpression)
    if (length(trans) > 2L && runif(1) < 0.5) {
      trans[[2L]]$f <- trans[[1L]]$f
    }
    individuals <- 3
    m1 <- runif(individuals, 0.3, 1)
    initial <- list(
      list(mass = m1, duration = runif(individuals, 0, 1)),
      list(mass = 1 - m1, duration = runif(individuals, 0, 2))
    )
    names(initial) <- states[1:2]
    pay <- function() {
      a <- runif(1, 0.5, 2)
      k <- runif(1, 0, 1)
      function(t, d, salary) a * salary * (1 + k * d + 0.1 * t)
    }
    lp <- pairs[sample(nrow(pairs), 1), ]
    cfs <- list(
      list(name = "r1", kind = "rate", state = states[1], f = pay()),
      list(name = "r2", kind = "rate", state = states[2], f = pay()),
      list(name = "l1", kind = "lump", from = states[lp[1]], to = states[lp[2]], f = pay()),
      list(
        name = "e1",
        kind = "event",
        state = states[2],
        when_f = function(age) (age - 25) / 15,
        f = pay()
      )
    )
    data <- data.frame(age = runif(individuals, 30, 60), salary = runif(individuals, 0.5, 2))
    spu <- sample(c(2, 3, 4), 1)
    case <- oracle_case(
      states,
      trans,
      initial,
      data,
      horizon = 2,
      spu = spu,
      record_interval = 1,
      cfs = cfs,
      weight = function(t) exp(-0.02 * t),
      intensity_limit = if (runif(1) < 0.5) runif(1, 0.4, 1.5),
      payment_limit = if (runif(1) < 0.5) runif(1, 0.4, 1.5)
    )
    expect_matches_oracle(case)
  }
})

expect_permuted_portfolio <- function(kernel, device, backend) {
  data <- data.frame(age = c(35, 42, 55, 38, 60), salary = c(1, 5, 3, 2, 4))
  horizons <- c(2, 1, 2, 1, 2)
  initial <- list(
    active = list(mass = c(1, 0.2, 0.7, 0.4, 0.8), duration = c(0, 0.3, 0, 0.6, 0.1)),
    ill = list(mass = c(0, 0.8, 0.3, 0.6, 0.2), duration = c(0, 0.4, 0.7, 0.9, 0.2))
  )
  states <- c("active", "ill", "dead", "isolated")
  from <- c("active", "active", "ill")
  to <- c("ill", "dead", "dead")
  rates <- list(
    function(t, d, age) 0.01 + 0.001 * (age + t),
    function(t, d, age) 0.03 + 0.01 * t,
    function(t, d, age) 0.05 + 0.02 * d
  )
  benefit <- function(d, salary) salary * (1 + d)
  transitions <- lapply(seq_along(rates), function(i) {
    rate <- rates[[i]]
    list(from = from[i], to = to[i], fn = function(t, d, x) rate(t, d, x$age))
  })
  payments <- list(list(
    name = "benefit",
    kind = "rate",
    state = "ill",
    fn = function(t, d, x) benefit(d, x$salary)
  ))

  # Both long and short policies cross the batch boundaries after reordering.
  rows <- c(4L, 3L, 2L, 5L, 1L)
  labels <- stats::setNames(c("well", "claim", "closed", "unused"), states)
  edges <- rev(seq_along(rates))
  keys <- paste(labels[from[edges]], "->", labels[to[edges]])
  ss <- state_space(unname(labels[c(3L, 4L, 2L, 1L)]), keys)
  model <- build_model(ss, stats::setNames(rates[edges], keys))
  start <- lapply(rev(initial), function(x) lapply(x, function(v) v[rows]))
  names(start) <- unname(labels[names(start)])
  cf <- cashflows(ss, benefit = cf_state_rate(claim = benefit))
  local_kernel(kernel)
  withr::local_options(smkov.gpu_fallback = FALSE)
  result <- solve_model(
    model,
    initial_distribution(start),
    horizons[rows],
    steps_per_unit = 2L,
    record_interval = 0.5,
    data = data[rows, ],
    batch_size = 2L,
    threads = 1L,
    device = device,
    cashflows = cf,
    views = list(benefit = view_group("benefit", cumulate = TRUE))
  )
  expect_identical(attr(result, "device"), backend)
  if (device == "cpu") {
    expect_identical(attr(result, "kernel"), kernel)
  }
  expect_identical(sort(result$states), sort(unname(labels[states[1:3]])))
  expect_identical(result$horizons, horizons[rows])
  expect_equal(result$times, seq(0, max(horizons), by = 0.5), tolerance = 0)

  for (i in seq_along(rows)) {
    row <- rows[i]
    start <- lapply(initial, function(x) lapply(x, function(v) v[row]))
    ref <- oracle_solve(
      states,
      transitions,
      start,
      data[row, , drop = FALSE],
      horizons[row],
      2L,
      cashflows = payments
    )
    times <- seq_along(ref$times)
    states_i <- labels[dimnames(ref$probability)[[3L]]]
    expect_tree_equal(
      result$probability[times, i, states_i, drop = FALSE],
      ref$probability,
      tol = 1e-12,
      path = paste("policy", row, "probabilities")
    )
    expect_true(all(is.na(result$probability[-times, i, ])))
    expect_tree_equal(
      result$cashflows$benefit[i],
      ref$terminal[1L, 1L],
      tol = 1e-12,
      path = paste("policy", row, "terminal benefit")
    )
  }
}

test_that("generic portfolios preserve the oracle after reordering states and policies", {
  expect_permuted_portfolio("generic", "cpu", "cpu")
})

test_that("fused portfolios preserve the oracle across reordered horizon batches", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_test_cache()
  expect_permuted_portfolio("compiled", "cpu", "cpu")
})

test_that("OpenCL portfolio layouts preserve the oracle across reordered horizon batches", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  layouts <- c("gpu:1d" = "gpu-1d", "gpu:2d" = "gpu-2d-coop", "gpu:cohort" = "gpu-cohort")
  for (device in names(layouts)) {
    expect_permuted_portfolio("generic", device, layouts[[device]])
  }
})
