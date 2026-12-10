test_that("individuals who share the states are solved as a group with the same numbers", {
  # when no exit hazard varies over individuals and all
  # start the same way, the compiled kernel solves the states once per group
  # and the cashflows per member. Members differ in salary, event times and
  # duration targets. Every member must get what it gets alone, up to rounding:
  # a lone member can take another pass, and ARM64 then moves the last bit.
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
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
      generic <- with_kernel(
        "generic",
        run(data, prob, duration_limits = duration_limits(probability = limit))
      )
      expect_lt(worst_diff(group$probability, generic$probability), 1e-12)
      expect_lt(worst_diff(group$cashflows, generic$cashflows), 1e-12)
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

test_that("states with the same hazards share them in a compiled kernel with the same numbers", {
  # Two states whose exits have the same intensities in the same order: the
  # second reads the first's hazards and survival terms in each step instead
  # of computing them again. The first has no rate and a lump with an amount
  # that varies over duration, the second a rate that does; a third state
  # with other hazards is computed on its own. Every layout, with and without
  # a tail, alone and as a group, gives the generic kernel's numbers.
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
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
  seen <- character()
  structure <- smkov:::.sm_structure
  local_mocked_bindings(
    .sm_structure = function(ptr) {
      s <- structure(ptr)
      seen <<- c(seen, s)
      s
    },
    .package = "smkov"
  )
  for (by_x in c(FALSE, TRUE)) {
    # TRUE: the hazards vary over individuals, so no group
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
      generic <- with_kernel("generic", run(duration_limits = duration_limits(probability = limit)))
      for (outline in c(FALSE, TRUE)) {
        fused <- withr::with_options(
          list(smkov.fused_outline = outline),
          run(duration_limits = duration_limits(probability = limit))
        )
        info <- paste("by_x", by_x, "limit", format(limit), "outline", outline)
        expect_lt(worst_diff(fused$probability, generic$probability), 1e-12, label = info)
        expect_lt(worst_diff(fused$cashflows, generic$cashflows), 1e-12, label = info)
      }
    }
  }
  # the exits of a and b have the same hazard expressions in the structure:
  # each exit_<index, target, grid, point>, split at the top-level commas
  args_of <- function(s) {
    ch <- strsplit(s, "")[[1]]
    depth <- cumsum(ch == "<") - cumsum(ch == ">") + (ch == ">")
    cut <- which(ch == "," & depth == 0)
    substring(s, c(1, cut + 1), c(cut - 1, length(ch)))
  }
  inner <- function(s, from) {
    ch <- strsplit(substring(s, from), "")[[1]]
    depth <- cumsum(ch == "<") - cumsum(ch == ">")
    substring(s, from + 1, from + which(depth == 0)[1] - 2)
  }
  starts <- gregexpr("exit_<", seen[1], fixed = TRUE)[[1]] + 5
  grids <- vapply(starts, function(p) args_of(inner(seen[1], p))[3], "")
  expect_length(grids, 5L)
  expect_identical(grids[1:2], grids[3:4])
  expect_false(identical(grids[1], grids[5]))
})

test_that("shared group cashflows are computed once and match the generic kernel", {
  # a payment whose amounts and event do not
  # depend on the individual has one value per step for the whole group, and
  # a group alike in every cashflow has one set of outputs. Which of the two
  # applies is run-time data: the same model and kernel serve every case.
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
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
    run(data[1:2, ])
  }
  expect_identical(n_fused(), 1L)
  for (data in cases) {
    for (limit in list(NULL, 1)) {
      group <- run(data, duration_limits = duration_limits(probability = limit), threads = 3L)
      generic <- with_kernel(
        "generic",
        run(data, duration_limits = duration_limits(probability = limit))
      )
      expect_lt(worst_diff(group$probability, generic$probability), 1e-12)
      expect_lt(worst_diff(group$cashflows, generic$cashflows), 1e-12)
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
        # A lone member's payments are summed in the pass that advances the
        # states, a group's after it. On some CPUs the two round the last bit
        # differently, and the thread count decides who is solved alone.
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
  # Cashflows in which nothing reads a column: the group is alike in every
  # cashflow and keeps one set of sums, streamed and terminal, which every
  # member must get (the columns of `alike` above are equal, but columns).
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
  generic <- with_kernel("generic", run_plain(weights))
  expect_lt(worst_diff(group$probability, generic$probability), 1e-12)
  expect_lt(worst_diff(group$cashflows, generic$cashflows), 1e-12)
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
  withr::with_options(
    list(smkov.reuse = FALSE),
    expect_identical(run_plain(weights)$cashflows, group$cashflows)
  )
})

test_that("unused work is dropped and density rows match generic in one pass", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  ss <- state_space(c("a", "b", "c", "d"), c("a -> b", "a -> c", "b -> a", "b -> c", "c -> d"))
  # `scale` moves the step hazards of some individuals outside the survival
  # polynomial's range (0.125 per step) and makes one hazard negative for
  # others, so rows take the fast pass, the pass group by group and the clip.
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
    # `d` is dead without probabilities: no payment is attached to it and it reaches none
    list(probability = NULL),
    list(probability = prob_full()),
    # rows of full width, with and without a tail cell
    list(probability = NULL, duration_limits = duration_limits(probability = 1.5)),
    list(
      probability = prob_tail(),
      duration_limits = duration_limits(probability = 1.5, intensity = 1, payment = 0.75)
    ),
    list(probability = prob_density(), duration_limits = duration_limits(intensity = 0.5))
  )
  for (i in seq_along(cases)) {
    generic <- with_kernel("generic", do.call(run, cases[[i]]))
    before <- n_fused()
    fused <- do.call(run, cases[[i]])
    expect_equal(n_fused(), before + 1L, info = paste("case", i))
    expect_lt(
      worst_diff(fused$cashflows, generic$cashflows),
      1e-12,
      label = paste("cashflows, case", i)
    )
    if (!is.null(cases[[i]]$probability)) {
      expect_lt(
        worst_diff(fused$probability, generic$probability),
        1e-12,
        label = paste("probability, case", i)
      )
    }
  }
})

test_that("row transfers, varying payments and survivors share the input density", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.kernel_counters = TRUE)
  ss <- state_space(c("a", "b", "dead"), c("a -> b", "b -> dead"))
  cf <- cashflows(
    ss,
    rate = cf_state_rate(b = function(d) 1 + d, dead = function(d) 3 + d),
    lump = cf_transition_lump("b -> dead" = function(t, d) 2 + t + d),
    waiting = cf_duration_event(at = list(b = 0.25, dead = 0.5), b = 7, dead = 2),
    once = cf_scheduled_event(when = 0.5, b = function(t) 1 + t, dead = 4),
    late = cf_scheduled_event(when = 0.9, b = 9, dead = 6)
  )
  run <- function(model, steps, cap = NULL) {
    solve_model(
      model,
      "a",
      1,
      steps,
      probability = prob_full(),
      cashflows = cf,
      duration_limits = duration_limits(probability = cap)
    )
  }
  cases <- list(
    list(steps = 1L),
    list(steps = 2L),
    list(steps = 12L, cap = 0),
    list(steps = 12L),
    list(steps = 36L, cap = 0.25)
  )
  for (hazard in list(0.03, function(d) 0.01 + 0.002 * d)) {
    model <- build_model(ss, transitions = list("a -> b" = 0.02, "b -> dead" = hazard))
    for (case in cases) {
      args <- c(list(model = model), case)
      result <- do.call(run, args)
      expect_identical(attr(result, "kernel"), "compiled")
      count <- attr(result, "kernel_counts")[[1L]]
      expect_true(all(count$density_output_cells[c("b", "dead")] > 0))
      expect_equal(count$density_flux_reads[["b"]], count$density_cells[["b"]])
      expect_equal(count$density_payment_reads[["b"]], 0)
      expect_equal(count$density_writes[["b"]], count$density_output_cells[["b"]])
      expect_lte(count$density_advance_reads[["dead"]], 3 * case$steps)
      expect_lte(count$density_writes[["dead"]], 3 * case$steps)
      expect_equal(sum(count$density_repeat_writes), 0)
      expected <- with_kernel("generic", do.call(run, args))
      expect_lt(worst_diff(result$probability, expected$probability), 1e-12)
      expect_lt(worst_diff(result$cashflows, expected$cashflows), 1e-12)
    }
  }
})

test_that("density counters locate the first repeated read across individuals", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.kernel_counters = TRUE, smkov.reuse = FALSE)
  ss <- state_space(c("a", "b", "dead"), c("a -> b", "a -> dead"))
  model <- build_model(ss, transitions = list("a -> b" = 0.2, "a -> dead" = 0.1))
  cf <- cashflows(
    ss,
    waiting = cf_duration_event(at = list(b = function(target) target), b = 5),
    scheduled = cf_scheduled_event(when = 0.5, dead = function(d) 2 + d),
    flat = cf_scheduled_event(when = 0.25, dead = 9)
  )
  run <- function() {
    solve_model(
      model,
      "a",
      1,
      4,
      data = data.frame(target = c(0.75, 0.25, 0.5, 0.25)),
      cashflows = cf,
      probability = prob_full(),
      threads = 2L
    )
  }
  result <- run()
  expect_identical(attr(result, "kernel"), "compiled")
  count <- attr(result, "kernel_counts")[[1L]]
  expect_equal(count$density_repeat_reads, c(a = 0, b = 2, dead = 4))
  expect_equal(count$density_first_read_step, c(a = 0, b = 4, dead = 3))
  expect_equal(count$density_first_read_cell, c(a = 0, b = 3, dead = 1))
  expect_equal(sum(count$density_repeat_writes), 0)
  expect_lt(worst_diff(result$cashflows, with_kernel("generic", run())$cashflows), 1e-12)
})

test_that("absorbing density totals retain small inflows after a large transfer", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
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

test_that("scalar density shares one read across transfers, payments and advance", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.kernel_counters = TRUE)
  ss <- state_space(c("a", "b", "dead"), c("a -> b", "b -> dead"))
  model <- build_model(ss, transitions = list("a -> b" = 0.2, "b -> dead" = 0.1))
  cf <- cashflows(
    ss,
    rate = cf_state_rate(b = function(amount) amount, dead = 2),
    once = cf_scheduled_event(when = function(at) at, b = 7, dead = function(amount) 2 * amount)
  )
  data <- data.frame(at = c(0.25, 0.75, 1.5), amount = c(4, 8, 5))
  run <- function() {
    solve_model(
      model,
      "a",
      2,
      4,
      data = data,
      cashflows = cf,
      probability = prob_state(),
      duration_limits = duration_limits(probability = 0.5)
    )
  }
  result <- run()
  expect_identical(attr(result, "kernel"), "compiled")
  count <- attr(result, "kernel_counts")[[1L]]
  expect_true(all(count$density_cells[c("b", "dead")] > 0))
  expect_equal(count$density_flux_reads, count$density_cells)
  expect_equal(sum(count$density_payment_reads), 0)
  expect_equal(sum(count$density_advance_reads), 0)
  expect_equal(count$density_writes, count$density_output_cells)
  expected <- with_kernel("generic", run())
  expect_lt(worst_diff(result$cashflows, expected$cashflows), 1e-12)
  expect_lt(worst_diff(result$probability, expected$probability), 1e-12)
})
