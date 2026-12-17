# Boundaries of the solver: reachability, extreme rates, starting values, layouts.

one_way_out <- function(mu) {
  build_model(
    state_space(c("alive", "dead"), "alive -> dead"),
    transitions = list("alive -> dead" = mu)
  )
}

chain3 <- function(lam, mu) {
  build_model(
    state_space(c("a", "b", "c"), c("a -> b", "b -> c")),
    transitions = list("a -> b" = lam, "b -> c" = mu)
  )
}

p_b_chain <- function(t, lam, mu) lam / (mu - lam) * (exp(-lam * t) - exp(-mu * t))

test_that("starting downstream drops the states that can no longer be reached", {
  ss <- state_space(
    c("healthy", "ill", "dead"),
    c("healthy -> ill", "healthy -> dead", "ill -> dead")
  )
  m <- build_model(
    ss,
    transitions = list("healthy -> ill" = 0.4, "healthy -> dead" = 0.1, "ill -> dead" = 0.25)
  )
  r <- solve_model(m, "ill", horizon = 8, steps_per_unit = 8, record_interval = 1)
  expect_equal(r$states, c("ill", "dead"))
  expect_equal(
    r$probability[, 1, "ill"],
    exp(-0.25 * r$times),
    tolerance = 1e-12,
    ignore_attr = TRUE
  )
  expect_stored(r, "edge-solver", "downstream")
})

test_that("traffic back and forth keeps all mass and approaches the exact split", {
  onset <- 0.45
  recovery <- 1.2
  m <- build_model(
    state_space(c("healthy", "ill"), c("healthy -> ill", "ill -> healthy")),
    transitions = list("healthy -> ill" = onset, "ill -> healthy" = recovery)
  )
  r <- solve_model(m, "healthy", horizon = 6, steps_per_unit = 96, record_interval = 1)
  expect_equal(rowSums(r$probability[, 1, ]), rep(1, 7), tolerance = 1e-13, ignore_attr = TRUE)
  total <- onset + recovery
  healthy <- recovery / total + onset / total * exp(-total * r$times)
  expect_equal(r$probability[, 1, "healthy"], healthy, tolerance = 1e-5, ignore_attr = TRUE)
  expect_stored(r, "edge-solver", "traffic")
})

test_that("a coarser record_interval returns the same numbers at fewer times", {
  m <- chain3(0.55, function(d) 0.15 + 0.3 * d)
  every <- solve_model(m, "a", 3, 8, record_interval = 1 / 8)
  halves <- solve_model(m, "a", 3, 8, record_interval = 0.5)
  expect_equal(
    unname(every$probability[seq(1, 25, by = 4), , , drop = FALSE]),
    unname(halves$probability),
    tolerance = 0
  )
  expect_stored(halves, "edge-solver", "coarser")
})

test_that("intensities of zero or of enormous size give finite, conserved mass", {
  still <- solve_model(chain3(0, 0), "a", 4, 8, record_interval = 1)
  expect_true(all(still$probability[, 1, "a"] == 1))
  expect_true(all(still$probability[, 1, c("b", "c")] == 0))
  for (mu in c(2e3, 5e5)) {
    r <- solve_model(one_way_out(mu), "alive", 2, 8, record_interval = 1 / 8)
    expect_true(all(is.finite(r$probability)))
    expect_true(all(r$probability >= 0))
    expect_stored(r, "edge-solver", if (mu == 2e3) "huge_2e3" else "huge_5e5")
    expect_equal(r$probability[17, 1, "dead"], 1, ignore_attr = TRUE)
  }
  # a large exit from the state that mass has just entered, also by duration
  for (fast in list(800, function(d) 800 + 0 * d)) {
    r <- solve_model(chain3(1.3, fast), "a", 3, 8, record_interval = 1 / 8)
    expect_true(all(is.finite(r$probability)) && all(r$probability >= 0))
    expect_equal(rowSums(r$probability[, 1, ]), rep(1, 25), tolerance = 1e-13, ignore_attr = TRUE)
    expect_lt(max(r$probability[, 1, "b"]), 1.3 / 800 * 1.05)
    expect_stored(r, "edge-solver", "fast_chain")
  }
  expect_stored(still, "edge-solver", "zero")
})

test_that("both survival branches (small and large step hazards) are consistent", {
  # h * mu just below and just above the polynomial threshold 0.125
  for (mu in c(0.124 * 12, 0.126 * 12, 4 * 12)) {
    lam <- 0.6
    r_const <- solve_model(chain3(lam, mu), "a", 2, 12, record_interval = 1)
    r_dur <- solve_model(chain3(lam, function(d) mu + 0 * d), "a", 2, 12, record_interval = 1)
    expect_equal(r_dur$probability, r_const$probability, tolerance = 1e-13)
    ref <- solve_model(chain3(lam, mu), "a", 2, 384, record_interval = 1)$probability[3, 1, "b"]
    expect_equal(r_const$probability[3, 1, "b"], ref, tolerance = 2e-2, ignore_attr = TRUE)
    expect_equal(ref, p_b_chain(2, lam, mu), tolerance = 1e-2, ignore_attr = TRUE)
  }
  branch <- solve_model(chain3(0.6, 0.126 * 12), "a", 2, 12, record_interval = 1)
  expect_stored(branch, "edge-solver", "survival_branch")
})

# The midpoint scheme for a -> b -> c written out in plain R: a constant
# intensity out of the starting point mass, a duration-dependent intensity out
# of b and a duration-dependent payment rate in b.
chain3_scheme <- function(lam, mu, pay, horizon, steps) {
  time_steps <- horizon * steps
  h <- 1 / steps
  d_mid <- (seq_len(time_steps) - 0.5) * h
  transfer <- function(x) ifelse(x > 0, -expm1(-x) / x, 1)
  density <- numeric(time_steps)
  log_a <- 0
  p_a <- 1
  p_c <- 0
  prob <- rbind(c(1, 0, 0), matrix(0, time_steps, 3L))
  rate <- numeric(time_steps)
  for (n in seq_len(time_steps)) {
    k <- seq_len(n)
    tot <- pmax(h * mu(d_mid[k]), 0)
    to_b <- p_a * (h * lam) * transfer(h * lam)
    to_c <- sum(density[k] * tot * transfer(tot))
    survived <- to_b * exp(-0.5 * tot[1L])
    chained <- to_b * 0.5 * tot[1L] * transfer(0.5 * tot[1L])
    rate[n] <- h *
      sum(density[k] * exp(-0.5 * tot) * pay(d_mid[k])) +
      0.5 * h * survived * pay(0.5 * h)
    log_a <- log_a - h * lam
    p_a <- exp(log_a)
    p_c <- p_c + to_c + chained
    sur <- pmax(density[k] + density[k] * expm1(-tot), 0)
    if (n >= time_steps - 1L) {
      # the last cell collects everything older than the grid
      last <- sur[time_steps - 1L] + if (n == time_steps) sur[time_steps] else 0
      density[seq_len(time_steps - 2L) + 1L] <- sur[seq_len(time_steps - 2L)]
      density[time_steps] <- last
    } else {
      density[k + 1L] <- sur
    }
    density[1L] <- 0.5 * survived
    density[2L] <- density[2L] + 0.5 * survived
    prob[n + 1L, ] <- c(p_a, sum(density), p_c)
  }
  list(probability = prob, rate = rate)
}

test_that("cells of one SIMD group may take different survival branches", {
  # h * mu(d) crosses the polynomial threshold 0.125 inside the duration grid,
  # so groups of four cells mix the polynomial and the exact branch, and the
  # number of active cells runs through every remainder modulo four. The
  # payment rate depends on duration, which exercises the half-step survival.
  lam <- 0.7
  pay <- function(d) 100 * (1 + d)
  cf <- cashflows(
    state_space(c("a", "b", "c"), c("a -> b", "b -> c")),
    rate = cf_state_rate(b = pay)
  )
  rates <- list(
    function(d) 12 * (0.02 + 0.13 * d), # small, then large
    function(d) 12 * (0.40 - 0.13 * d), # large, then small
    function(d) 0.3 + 0.2 * d
  )
  names(rates) <- c("simd_rising", "simd_falling", "simd_slow")
  for (name in names(rates)) {
    mu <- rates[[name]]
    # polynomial branch only
    r <- solve_model(chain3(lam, mu), "a", 3, 12, record_interval = 1 / 12, cashflows = cf)
    ref <- chain3_scheme(lam, mu, pay, 3, 12)
    # same arithmetic, different exp/expm1 implementations: 1e-12 relative
    expect_equal(unname(r$probability[, 1, ]), ref$probability, tolerance = 1e-12)
    expect_equal(as.vector(r$cashflows$raw$rate), ref$rate, tolerance = 1e-12)
    expect_stored(r, "edge-solver", name)
  }
})

test_that("an intensity that jumps on a grid point still converges", {
  lam <- 0.8
  m <- chain3(lam, function(d) ifelse(d < 0.5, 0.9, 0.25))
  survive <- function(u) ifelse(u < 0.5, exp(-0.9 * u), exp(-0.45 - 0.25 * (u - 0.5)))
  exact <- stats::integrate(
    function(s) lam * exp(-lam * s) * survive(2 - s),
    0,
    2,
    rel.tol = 1e-12,
    subdivisions = 1000
  )$value
  error <- sapply(c(16, 32, 64), function(spu) {
    solve_model(m, "a", 2, spu, record_interval = 1)$probability[3, 1, "b"] - exact
  })
  expect_true(all(is.finite(error)))
  expect_lt(abs(error[3]), abs(error[1]))
  expect_lt(abs(error[3]), 1e-4)
  fine <- solve_model(m, "a", 2, 64, record_interval = 1)
  expect_stored(fine, "edge-solver", "jump")
})

test_that("time already spent in the state shifts a duration-dependent intensity exactly", {
  ss <- state_space(c("ill", "dead"), "ill -> dead")
  m <- build_model(ss, transitions = list("ill -> dead" = function(d) 0.2 + 0.5 * d))
  spent <- c(0.15, 0.8, 3)
  r <- solve_model(m, "ill", 2, 8, initial_duration = spent, record_interval = 0.5)
  tt <- r$times
  for (i in seq_along(spent)) {
    exact <- exp(-(0.2 * tt + 0.25 * ((spent[i] + tt)^2 - spent[i]^2)))
    expect_equal(r$probability[, i, "ill"], exact, tolerance = 1e-12, ignore_attr = TRUE)
  }
  alone <- solve_model(m, "ill", 2, 8, initial_duration = 0.8, record_interval = 0.5)
  expect_equal(dim(alone$probability)[2], 1L)
  expect_equal(alone$probability[, 1, ], r$probability[, 2, ], tolerance = 0, ignore_attr = TRUE)
  expect_stored(r, "edge-solver", "time_spent")
})

test_that("a mixed start between grid points converges to the exact occupancy", {
  lam <- 0.65
  ss <- state_space(c("healthy", "ill", "dead"), c("healthy -> ill", "ill -> dead"))
  m <- build_model(
    ss,
    transitions = list("healthy -> ill" = lam, "ill -> dead" = function(d) 0.2 + 0.6 * d)
  )
  start <- initial_distribution(list(
    healthy = list(mass = 0.55, duration = 0),
    ill = list(mass = 0.45, duration = 0.23)
  ))
  r <- solve_model(m, start, 2, 96, record_interval = 1)
  expect_equal(rowSums(r$probability[, 1, ]), rep(1, 3), tolerance = 1e-13, ignore_attr = TRUE)
  survive <- function(spent, u) exp(-(0.2 * u + 0.3 * ((spent + u)^2 - spent^2)))
  arrived <- stats::integrate(
    function(s) lam * exp(-lam * s) * survive(0, 2 - s),
    0,
    2,
    rel.tol = 1e-12
  )$value
  exact <- 0.45 * survive(0.23, 2) + 0.55 * arrived
  expect_equal(r$probability[3, 1, "ill"], exact, tolerance = 1e-5, ignore_attr = TRUE)
  expect_stored(r, "edge-solver", "mixed_start")
})

test_that("each way of giving the initial state keeps what it can reach", {
  ss <- state_space(
    c("active", "disabled", "dead", "retired"),
    c("active -> disabled", "disabled -> dead", "retired -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "active -> disabled" = 0.2,
      "disabled -> dead" = 0.15,
      "retired -> dead" = 0.05
    )
  )
  # state indices name every state; names reduce to what they reach
  expect_equal(
    solve_model(m, c(1L, 2L), 2, 4)$states,
    c("active", "disabled", "dead", "retired")
  )
  expect_equal(
    solve_model(
      m,
      initial_per_individual(c("active", "active"), initial_states = "active"),
      2,
      4
    )$states,
    c("active", "disabled", "dead")
  )
  mix <- initial_distribution(list(
    active = list(mass = 1, duration = 0),
    retired = list(mass = 0, duration = 0)
  ))
  r <- solve_model(m, mix, 2, 4, probability = prob_point_mass())
  expect_equal(r$states, c("active", "retired", "disabled", "dead"))
  expect_setequal(names(r$probability), c("active", "retired"))
  expect_true(all(r$probability$retired == 0))
  expect_error(solve_model(m, c(1L, 5L), 2, 4), "1..4")
  expect_error(
    solve_model(m, initial_at("active"), 2, 4, initial_duration = 1),
    "cannot be combined"
  )
  expect_stored(r, "edge-solver", "point_mass_mix")
})

test_that("the portfolio size comes from the data or the starting values, else it is one", {
  m <- one_way_out(0.2)
  expect_equal(dim(solve_model(m, "alive", 2, 4)$probability), c(9L, 1L, 2L))
  expect_equal(
    dim(solve_model(m, "alive", 2, 4, initial_duration = c(0, 0.5, 3))$probability),
    c(9L, 3L, 2L)
  )
  expect_error(
    solve_model(m, "alive", 2, 4, initial_duration = c(0, 0.5), data = data.frame(x = 1:3)),
    "different numbers"
  )
  spread <- solve_model(m, "alive", 2, 4, initial_duration = c(0, 0.5, 3))
  expect_stored(spread, "edge-solver", "from_durations")
})

test_that("every probability output has its own layout", {
  m <- chain3(0.45, function(d) 0.15 + 0.8 * d)
  start <- initial_distribution(list(
    a = list(mass = 0.4, duration = 0),
    b = list(mass = 0.6, duration = 0.25)
  ))
  run <- function(output, ...) {
    solve_model(m, start, 2, 4, record_interval = 0.5, probability = output, ...)$probability
  }
  expect_equal(dim(run(prob_state())), c(5L, 1L, 3L))
  expect_equal(dim(run(prob_density())), c(5L, 1L, 3L, 8L))
  expect_equal(names(run(prob_point_mass())), c("a", "b"))
  parts <- run(prob_components())
  expect_equal(names(parts), c("density", "point_mass"))
  points <- simplify2array(list(parts$point_mass$a, parts$point_mass$b, parts$point_mass$a * 0))
  expect_equal(parts$density + points, run(prob_state()), tolerance = 1e-14, ignore_attr = TRUE)
  tail <- run(prob_tail())
  expect_true(all(tail$mass == 0) && all(tail$duration == 0))
  expect_equal(names(run(prob_full())), c("density", "point_mass"))
  expect_equal(
    names(run(prob_full(), duration_limits = duration_limits(probability = 0.5))),
    c("density", "point_mass", "tail")
  )
  expect_null(solve_model(m, start, 2, 4, probability = NULL)$probability)
  expect_stored(
    list(probability = run(prob_state())),
    "edge-solver",
    "layout_state",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_density())),
    "edge-solver",
    "layout_density",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_point_mass())),
    "edge-solver",
    "layout_point_mass",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_components())),
    "edge-solver",
    "layout_components",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_tail())),
    "edge-solver",
    "layout_tail",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_full())),
    "edge-solver",
    "layout_full",
    parts = "probability"
  )
  expect_stored(
    list(probability = run(prob_full(), duration_limits = duration_limits(probability = 0.5))),
    "edge-solver",
    "layout_full_limited",
    parts = "probability"
  )
})

test_that("the C++ kernel rejects malformed input instead of crashing", {
  # Direct validation of the C++ solve entry point (.sm_solve_model).
  m_spec <- list(states = "a", transitions = list())
  g_spec <- list(
    steps = 3L,
    steps_per_unit = 3L,
    record_every = 1L,
    probability = NULL,
    intensity = NULL,
    payment = NULL
  )
  init_spec <- list(list(state = "a", mass = c(1, 1), duration = c(0, 0)))
  out_spec <- list(prob_type = 0L, views = list())
  run_raw <- function(n = 2L, init = init_spec, grid = g_spec) {
    smkov:::.sm_solve_model(
      m_spec, grid, init, as.integer(n), NULL, out_spec, 1L, 2000L,
      "cpu", "", NULL, NULL, NULL, NULL, TRUE
    )
  }
  expect_error(run_raw(n = 0L), "at least 1|positive")
  expect_error(
    run_raw(n = 2L, init = list(list(state = "a", mass = c(1, 1, 1), duration = c(0, 0)))),
    "length|individual|initial"
  )
  expect_error(
    run_raw(n = 2L, init = list(list(state = "missing", mass = c(1, 1), duration = c(0, 0)))),
    "Unknown|state"
  )
  bad_grid <- g_spec
  bad_grid$steps <- 0L
  expect_error(run_raw(grid = bad_grid), "positive|steps")
})

test_that("a scalar horizon may end between whole time units", {
  m <- chain3(0.4, function(d) 0.2 + 0.5 * d)
  cf <- cashflows(
    state_space(c("a", "b", "c"), c("a -> b", "b -> c")),
    rate = cf_state_rate(b = 2),
    jump = cf_transition_lump("b -> c" = 5)
  )
  solve_to <- function(horizon, ...) {
    solve_model(m, "a", horizon, 12, cashflows = cf, ...)
  }
  r <- solve_to(2.5)
  expect_identical(length(r$times), 31L)
  expect_equal(r$times[31], 2.5, tolerance = 1e-14)
  expect_stored(r, "edge-solver", "fractional_horizon")
  per_person <- solve_to(c(2.5, 2.5))
  expect_equal(
    unname(per_person$probability[, 1, ]),
    unname(r$probability[, 1, ]),
    tolerance = 1e-14
  )
  half <- solve_to(2.5, record_interval = 0.5, views = list(v = view_total(cumulate = TRUE)))
  expect_equal(half$times, seq(0, 2.5, by = 0.5), tolerance = 1e-14)
  expect_equal(sm_check(m, "a", 2.5, 12)$steps, 30L)
  prepared <- sm_prepare(m, "a", 2.5, 12, cashflows = cf)
  expect_equal(solve_model(prepared)$probability, r$probability, tolerance = 1e-12)
  expect_error(solve_to(2.5, record_interval = 1), "must divide `horizon`")
})

test_that("recording every step hints at record_interval only for large outputs", {
  said <- character()
  testthat::local_mocked_bindings(
    sm_hint = function(key, ...) said <<- c(said, paste0(...)),
    .package = "smkov"
  )
  plan <- list(
    ir = list(cf = list(views = list(list(terminal = FALSE, leaves = 1:2)))),
    probability = prob_state(),
    S = 3L,
    n = 1000L,
    grid = list(N = 360L)
  )
  smkov:::hint_large_output(plan)
  expect_identical(said, character())
  plan$n <- 100000L
  smkov:::hint_large_output(plan)
  expect_match(said, "records every step: about .* of output. Set `record_interval`")
})
