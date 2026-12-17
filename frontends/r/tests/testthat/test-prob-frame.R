# prob_*(as_df = TRUE): the tables must hold exactly the recorded arrays, and
# prob_full() must add the density, the tail and the point masses per duration.

frame_model <- function() {
  ss <- state_space(
    c("healthy", "ill", "dead"),
    c("healthy -> ill", "healthy -> dead", "ill -> healthy", "ill -> dead")
  )
  build_model(
    ss,
    transitions = list(
      "healthy -> ill" = function(t, age) 0.02 * exp(0.04 * (age + t - 50)),
      "healthy -> dead" = 0.01,
      "ill -> healthy" = function(d) 0.5 * exp(-d),
      "ill -> dead" = 0.1
    )
  )
}

frame_solve <- function(output, horizon = 3, data = data.frame(age = c(40, 60, 70)), ...) {
  solve_model(
    frame_model(),
    "healthy",
    horizon = horizon,
    steps_per_unit = 4,
    data = data,
    record_interval = 1,
    threads = 1,
    outputs = list(p = output),
    ...
  )
}

# The occupancy rebuilt from a long table: time x individual x state.
frame_occupancy <- function(table, state) {
  ids <- if (is.null(table$id)) rep(1L, nrow(table)) else table$id
  sums <- tapply(
    table$probability,
    list(
      factor(table$time, as.numeric(dimnames(state)[[1L]])),
      factor(ids, seq_len(dim(state)[2L])),
      factor(table$state, dimnames(state)[[3L]])
    ),
    sum
  )
  sums[is.na(sums)] <- 0
  unname(sums)
}

# The recorded state probabilities with zero in place of the NaN after a horizon.
frame_reference <- function(result) {
  p <- result$probability
  p[is.na(p)] <- 0
  unname(p)
}

frame_rows <- function(table, keep) {
  out <- table[keep, ]
  rownames(out) <- NULL
  out
}

frame_near <- function(x, values) {
  vapply(x, function(v) any(abs(v - values) < 1e-9), TRUE)
}

test_that("prob_full(as_df = TRUE) adds up to prob_state() with one row per duration", {
  withr::local_options(smkov.device = "cpu")
  cases <- list(
    grid_start = list(initial_duration = 0),
    between_cells = list(initial_duration = c(0.1, 0.5, 1.25)),
    batches = list(batch_size = 2L),
    horizons = list(horizon = c(1, 2.5, 3)),
    tail = list(duration_limits = duration_limits(probability = 1), initial_duration = 0.5),
    mixture = list(
      initial = initial_distribution(list(
        healthy = list(mass = c(0.75, 0.5, 1), duration = 0),
        ill = list(mass = c(0.25, 0.5, 0), duration = 0.25)
      ))
    )
  )
  for (case in names(cases)) {
    args <- cases[[case]]
    run <- function(output) {
      defaults <- list(
        model = frame_model(),
        initial = "healthy",
        horizon = 3,
        steps_per_unit = 4,
        data = data.frame(age = c(40, 60, 70)),
        record_interval = 1,
        threads = 1,
        outputs = list(p = output)
      )
      do.call(solve_model, utils::modifyList(defaults, args, keep.null = TRUE))
    }
    state <- run(prob_state())
    full <- run(prob_full(as_df = TRUE))
    table <- full$outputs$p
    expect_named(table, c("id", "time", "duration", "state", "probability"), label = case)
    expect_equal(
      frame_occupancy(table, state$probability),
      frame_reference(state),
      tolerance = 1e-12,
      label = case
    )
    expect_false(anyDuplicated(table[c("time", "id", "state", "duration")]) > 0, label = case)
    expect_true(all(is.finite(table$probability) & table$probability != 0), label = case)
    # the arrays stay available as they were
    expect_identical(full$probability, run(prob_full())$probability, label = case)

    # a selection is the same rows as taking them from the whole table
    times <- c(3, 1)
    durations <- c(0, 0.5, 1, 2.1, 2.5)
    some <- run(prob_full(as_df = TRUE, time = times, duration = durations))$outputs$p
    expect_identical(
      some,
      frame_rows(table, table$time %in% times & frame_near(table$duration, durations)),
      label = case
    )
    expect_gt(nrow(some), 0L, label = case)
  }
})

test_that("the duration column places cells, point masses and the tail", {
  withr::local_options(smkov.device = "cpu")
  full <- frame_solve(prob_full(as_df = TRUE), initial_duration = 0.1)
  arrays <- full$probability
  table <- full$outputs$p
  row <- table[table$time == 2 & table$id == 1 & table$state == "ill", ]
  cells <- arrays$density["2", 1, "ill", ]
  expect_equal(row$duration, (which(cells != 0) - 1) / 4)
  expect_equal(row$probability, unname(cells[cells != 0]))
  start <- table[table$time == 2 & table$id == 1 & table$state == "healthy", ]
  at <- which(abs(start$duration - 2.1) < 1e-12)
  expect_equal(start$probability[at], unname(arrays$point_mass$healthy["2", 1]))

  # starting on a cell, the point mass and the returning density share a row
  on_grid <- frame_solve(prob_full(as_df = TRUE))
  both <- on_grid$outputs$p
  both <- both[both$time == 2 & both$id == 1 & both$state == "healthy", ]
  expect_equal(
    both$probability[both$duration == 2],
    unname(
      on_grid$probability$density["2", 1, "healthy", 9] +
        on_grid$probability$point_mass$healthy["2", 1]
    )
  )

  limit <- frame_solve(
    prob_tail(as_df = TRUE),
    duration_limits = duration_limits(probability = 1)
  )
  tail <- limit$outputs$p
  expect_equal(unique(tail$duration), 1)
  expect_equal(
    tail$probability[tail$time == 3 & tail$id == 2 & tail$state == "ill"],
    unname(limit$probability$mass["3", 2, "ill"])
  )
})

test_that("the duration column gives the closed-form mean time since entry", {
  withr::local_options(smkov.device = "cpu")
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = 0.4))
  table <- solve_model(
    model,
    "alive",
    horizon = 2,
    steps_per_unit = 24,
    record_interval = 1,
    threads = 1,
    outputs = list(p = prob_full(as_df = TRUE))
  )$outputs$p
  dead <- table[table$time == 1 & table$state == "dead", ]
  # E[(t - entry) 1{dead at t}] at t = 1; durations half a step off miss by 0.007
  exact <- 1 - (1 - exp(-0.4)) / 0.4
  expect_lt(abs(sum(dead$duration * dead$probability) - exact), 2e-4)
})

test_that("each prob_*(as_df = TRUE) table holds its recorded arrays", {
  withr::local_options(smkov.device = "cpu")
  id <- c("a", "b", "c")
  state <- frame_solve(prob_state(as_df = TRUE), id = id)
  expect_identical(state$outputs$p, as.data.frame(state)[c("id", "time", "state", "probability")])
  marginal <- frame_solve(prob_density_marginal(as_df = TRUE), id = id)
  expect_identical(
    marginal$outputs$p,
    as.data.frame(marginal)[c("id", "time", "state", "probability")]
  )

  parts <- frame_solve(prob_components(as_df = TRUE), id = id)
  table <- parts$outputs$p
  expect_named(table, c("id", "time", "state", "density", "point_mass"))
  expect_equal(table$density + table$point_mass, as.vector(state$probability), tolerance = 1e-12)

  density <- frame_solve(prob_density(as_df = TRUE), id = id)
  expect_equal(sum(density$outputs$p$probability), sum(density$probability))
  expect_type(density$outputs$p$id, "character")
  point <- frame_solve(prob_point_mass(as_df = TRUE), id = id, initial_duration = c(0, 1, 2))
  points <- point$outputs$p
  expect_equal(points$duration, points$time + c(a = 0, b = 1, c = 2)[points$id], ignore_attr = TRUE)
  expect_equal(points$probability[points$id == "b"], unname(point$probability$healthy[, "b"]))
  empty <- frame_solve(prob_tail(as_df = TRUE))$outputs$p
  expect_identical(nrow(empty), 0L)
  expect_named(empty, c("id", "time", "duration", "state", "probability"))

  # `time` selects rows of the tables without a duration too
  later <- frame_solve(prob_state(as_df = TRUE, time = c(3, 2)), id = id)$outputs$p
  expect_identical(later, frame_rows(state$outputs$p, state$outputs$p$time %in% c(2, 3)))
  both <- frame_solve(prob_components(as_df = TRUE, time = 2), id = id)$outputs$p
  expect_identical(both, frame_rows(table, table$time == 2))
})

test_that("a selected time must be recorded, however it was computed", {
  withr::local_options(smkov.device = "cpu")
  solve_at <- function(time) {
    solve_model(
      frame_model(),
      "healthy",
      horizon = 1,
      steps_per_unit = 10,
      data = data.frame(age = 50),
      record_interval = 0.1,
      threads = 1,
      outputs = list(p = prob_full(as_df = TRUE, time = time, duration = 0.1 * 3))
    )$outputs$p
  }
  # 3 * 0.1 and 0.3 differ in the last bit
  expect_identical(solve_at(0.3), solve_at(3 * 0.1))
  expect_identical(solve_at(0.3)$time, rep(0.3, nrow(solve_at(0.3))))
  expect_gt(nrow(solve_at(0.3)), 0L)
  expect_error(solve_at(0.35), "`time` 0.35 is not a recording time")
  expect_error(solve_at(2), "`time` 2 is not a recording time")
})

test_that("selections are checked and belong to `outputs`", {
  expect_error(prob_full(time = 1), "set `as_df = TRUE`")
  expect_error(prob_full(state = "ill"), "set `as_df = TRUE`")
  expect_error(prob_full(id = 1), "set `as_df = TRUE`")
  expect_error(prob_full(as_df = TRUE, duration = -1), "`duration` must be")
  expect_error(prob_state(as_df = TRUE, time = NA_real_), "`time` must be")
  expect_error(prob_state(as_df = TRUE, state = ""), "`state` must be")
  expect_error(prob_state(as_df = TRUE, id = NA_integer_), "`id` must be")
  expect_error(
    solve_model(
      frame_model(),
      "healthy",
      1,
      4,
      data = data.frame(age = 50),
      probability = prob_full(as_df = TRUE, time = 1)
    ),
    "only `outputs` returns"
  )
  expect_error(
    frame_solve(prob_state(as_df = TRUE, state = "missing")),
    "Unknown state 'missing'"
  )
  expect_error(
    frame_solve(prob_state(as_df = TRUE, id = 99)),
    "whole numbers from 1 to 3"
  )
  expect_error(
    frame_solve(prob_state(as_df = TRUE, id = "z"), id = c("a", "b", "c")),
    "Unknown `id` 'z'"
  )
  expect_error(
    frame_solve(prob_state(as_df = TRUE, id = 1), aggregate = TRUE),
    "aggregate = TRUE"
  )
})

test_that("state and id filters match subset() across all prob_*(as_df = TRUE) outputs", {
  withr::local_options(smkov.device = "cpu")
  ids <- c("p1", "p2", "p3")

  full_all <- frame_solve(prob_full(as_df = TRUE), id = ids)$outputs$p
  full_sel <- frame_solve(
    prob_full(
      as_df = TRUE,
      time = c(3, 1),
      duration = c(0, 0.5, 1),
      state = c("dead", "ill"),
      id = c("p3", "p1")
    ),
    id = ids
  )$outputs$p
  expect_identical(
    full_sel,
    frame_rows(
      full_all,
      full_all$time %in%
        c(1, 3) &
        frame_near(full_all$duration, c(0, 0.5, 1)) &
        full_all$state %in% c("ill", "dead") &
        full_all$id %in% c("p1", "p3")
    )
  )
  expect_gt(nrow(full_sel), 0L)

  state_all <- frame_solve(prob_state(as_df = TRUE), id = ids)$outputs$p
  state_sel <- frame_solve(
    prob_state(as_df = TRUE, time = 2, state = "ill", id = "p2"),
    id = ids
  )$outputs$p
  expect_identical(
    state_sel,
    frame_rows(state_all, state_all$time == 2 & state_all$state == "ill" & state_all$id == "p2")
  )

  comp_all <- frame_solve(prob_components(as_df = TRUE), id = ids)$outputs$p
  comp_sel <- frame_solve(
    prob_components(as_df = TRUE, time = c(0, 3), state = c("healthy", "ill"), id = c("p2")),
    id = ids
  )$outputs$p
  expect_identical(
    comp_sel,
    frame_rows(
      comp_all,
      comp_all$time %in% c(0, 3) & comp_all$state %in% c("healthy", "ill") & comp_all$id == "p2"
    )
  )

  # Numeric id positions without explicit id labels, plus heterogeneous portfolio.
  port_all <- frame_solve(prob_full(as_df = TRUE), horizon = c(1, 2.5, 3))$outputs$p
  port_sel <- frame_solve(
    prob_full(as_df = TRUE, time = 2, state = "ill", id = c(3, 2)),
    horizon = c(1, 2.5, 3)
  )$outputs$p
  expect_identical(
    port_sel,
    frame_rows(port_all, port_all$time == 2 & port_all$state == "ill" & port_all$id %in% c(2L, 3L))
  )

  # Aggregated solve with state filter.
  agg_all <- frame_solve(prob_full(as_df = TRUE), aggregate = TRUE)$outputs$p
  agg_sel <- frame_solve(
    prob_full(as_df = TRUE, time = 3, state = "ill"),
    aggregate = TRUE
  )$outputs$p
  expect_identical(agg_sel, frame_rows(agg_all, agg_all$time == 3 & agg_all$state == "ill"))
})

test_that("how a table is returned gives consistent probabilities without re-compiling IR", {
  withr::local_options(smkov.device = "cpu")
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(t) 0.4 + 0 * t))
  run <- function(output) {
    solve_model(model, "alive", 3, 4, record_interval = 1, threads = 1, outputs = list(p = output))
  }
  r0 <- run(prob_full())
  cached <- length(ls(smkov:::.sm_env$ir_fn_cache))
  expect_gt(cached, 0L)
  r1 <- run(prob_full(as_df = TRUE, time = 1))
  r2 <- run(prob_full(as_df = TRUE, time = 2, duration = 0.5))
  expect_identical(length(ls(smkov:::.sm_env$ir_fn_cache)), cached)
  expect_true(is.data.frame(r1$outputs$p))
  expect_true(is.data.frame(r2$outputs$p))
  expect_equal(r1$probability$point_mass$alive, r0$probability$point_mass$alive)
})

test_that("as_df tables of aggregated and prepared solves", {
  withr::local_options(smkov.device = "cpu")
  data <- data.frame(age = c(40, 40, 70))
  state <- frame_solve(prob_state(), data = data, aggregate = TRUE)
  total <- frame_solve(prob_full(as_df = TRUE), data = data, aggregate = TRUE)$outputs$p
  expect_named(total, c("time", "duration", "state", "probability"))
  expect_equal(
    frame_occupancy(total, state$probability),
    frame_reference(state),
    tolerance = 1e-12
  )
  expect_named(
    frame_solve(prob_state(as_df = TRUE), data = data, aggregate = TRUE)$outputs$p,
    c("time", "state", "probability")
  )
  expect_error(
    frame_solve(prob_full(as_df = TRUE), aggregate = TRUE, initial_duration = c(0, 1, 2)),
    "start at the same duration"
  )
  # summed densities have no starting duration, so differing ones are fine
  expect_no_error(
    frame_solve(prob_density(as_df = TRUE), aggregate = TRUE, initial_duration = c(0, 1, 2))
  )

  prepared <- sm_prepare(
    frame_model(),
    "healthy",
    horizon = 3,
    steps_per_unit = 4,
    data = data,
    record_interval = 1,
    threads = 1,
    outputs = list(p = prob_full(as_df = TRUE))
  )
  direct <- frame_solve(prob_full(as_df = TRUE), data = data, initial_duration = 0.5)
  again <- solve_model(prepared, "healthy", initial_duration = 0.5, data = data)
  expect_equal(again$outputs$p, direct$outputs$p, tolerance = 1e-12)
  slow <- solve_model(prepared, "healthy", initial_duration = 0.5, data = data, id = 1:3)
  expect_equal(slow$outputs$p$probability, direct$outputs$p$probability, tolerance = 1e-12)
  chosen <- sm_prepare(
    frame_model(),
    "healthy",
    horizon = 3,
    steps_per_unit = 4,
    data = data,
    record_interval = 1,
    threads = 1,
    outputs = list(p = prob_full(as_df = TRUE, time = 2, duration = 2.5))
  )
  one <- solve_model(chosen, "healthy", initial_duration = 0.5, data = data)$outputs$p
  expect_identical(
    one,
    frame_rows(again$outputs$p, again$outputs$p$time == 2 & again$outputs$p$duration == 2.5)
  )
  summed <- frame_solve(
    prob_full(as_df = TRUE, time = 2),
    data = data,
    aggregate = TRUE
  )$outputs$p
  expect_identical(summed, frame_rows(total, total$time == 2))
})

test_that("as_df is checked and only changes `outputs`", {
  expect_error(prob_full(as_df = NA), "`as_df` must be TRUE or FALSE")
  withr::local_options(smkov.device = "cpu")
  plain <- solve_model(
    frame_model(),
    "healthy",
    1,
    4,
    data = data.frame(age = 50),
    probability = prob_full(as_df = TRUE),
    threads = 1
  )
  expect_named(plain$probability, c("density", "point_mass"))
  expect_null(plain$outputs)
})
