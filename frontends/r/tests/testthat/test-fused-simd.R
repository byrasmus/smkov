test_that("instrumented rows count shared native work and omit states outside the output path", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  ss <- state_space(
    c("a", "b", "paid", "side", "closed"),
    c("a -> b", "a -> side", "b -> a", "b -> paid", "side -> closed")
  )
  rate <- sm_cpp("return 0.01 + 0.0001 * age + 0.002 * t + 0.003 * d;", data = "age", split = FALSE)
  model <- build_model(
    ss,
    transitions = list(
      "a -> b" = 0.15,
      "a -> side" = 0.05,
      "b -> a" = rate,
      "b -> paid" = rate,
      "side -> closed" = rate
    )
  )
  cf <- cashflows(ss, benefit = cf_state_rate(b = rate))
  run <- function(payment_limit = 0.5, m = model, payments = cf, age = c(41, 52, 63)) {
    solve_model(
      m,
      "a",
      2,
      4,
      data = data.frame(age = age),
      probability = NULL,
      cashflows = payments,
      duration_limits = duration_limits(
        intensity = 0.5,
        payment = payment_limit,
        probability = 0.75
      ),
      batch_size = 2L,
      threads = 2L
    )
  }
  ordinary <- run()
  expect_null(attr(ordinary, "kernel_counts"))
  withr::local_options(smkov.kernel_counters = TRUE)
  checked <- run()
  expect_identical(attr(checked, "kernel"), "compiled")
  expect_identical(checked$cashflows, ordinary$cashflows)
  expect_equal(n_fused(), 2L)

  check_counts <- function(result, limits) {
    counts <- attr(result, "kernel_counts")
    expect_length(counts, 2L)
    for (i in seq_along(counts)) {
      b <- c(2, 1)[i]
      actual <- counts[[i]]
      expect_equal(actual$point_updates, b * c(a = 8, b = 0, paid = 0, side = 0, closed = 0))
      # State a stores one total. State b keeps four regular cells and a tail.
      # Count distinct coordinates directly to allow a tail equal to a regular cell.
      cells <- sum(pmin(seq_len(8), 4) + 1)
      output_cells <- sum(pmin(seq_len(8) + 1, 4) + 1)
      expect_equal(actual$density_cells, b * c(a = 8, b = cells, paid = 0, side = 0, closed = 0))
      expect_equal(actual$density_output_cells[["b"]], b * output_cells)
      expect_equal(actual$density_flux_reads[["b"]], b * cells)
      expect_equal(actual$density_payment_reads[["b"]], 0)
      expect_equal(actual$density_advance_reads[["b"]], 0)
      expect_equal(actual$density_writes[["b"]], b * output_cells)
      for (field in grep("^density_", names(actual), value = TRUE)) {
        expect_equal(sum(actual[[field]][c("paid", "side", "closed")]), 0)
      }
      points <- vapply(
        limits,
        function(limit) {
          regular <- pmin(c(0.125, 0.375, 0.625, 0.875), limit)
          tail <- min(0.75, limit)
          b *
            sum(vapply(
              pmin(seq_len(8), 4),
              function(k) length(unique(c(regular[seq_len(k)], tail))),
              0L
            ))
        },
        0
      )
      expect_equal(actual$native_calls[actual$native_calls > 0], rep(b * 8, length(points)))
      expect_equal(sort(actual$native_points[actual$native_points > 0]), sort(points))
    }
  }
  check_counts(checked, 0.5)
  # Unequal limits give the payment a separate grid, while the two hazards
  # still share one row.
  check_counts(run(payment_limit = 0.25), c(0.5, 0.25))
  check_counts(run(payment_limit = 1), c(0.5, 1))
  # At the first full pack, age 2375 has totals both below and above the
  # polynomial cutoff. The other two inputs have all their totals above it.
  high_age <- c(2375, 40000, 60000)
  high <- run(age = high_age)
  check_counts(high, 0.5)
  expected_high <- with_kernel("generic", run(age = high_age))
  expect_lt(worst_diff(high$cashflows, expected_high$cashflows), 1e-12)
  expect_equal(n_fused(), 2L)
  separate <- withr::with_options(list(smkov.reuse = FALSE), run())
  check_counts(separate, rep(0.5, 3L))
  expect_identical(separate$cashflows, checked$cashflows)

  flat_rate <- cf_state_rate(b = function(age) age / 100)
  cases <- list(
    list(payments = cashflows(ss, flat_rate = flat_rate), age = c(41, 52, 63)),
    list(
      payments = cashflows(ss, flat_rate = flat_rate, row_rate = cf_state_rate(b = rate)),
      age = high_age
    )
  )
  for (case in cases) {
    measured <- run(payments = case$payments, age = case$age)
    expect_identical(attr(measured, "kernel"), "compiled")
    for (batch in attr(measured, "kernel_counts")) {
      expect_equal(batch$density_payment_reads[["b"]], 0)
    }
    expected <- with_kernel("generic", run(payments = case$payments, age = case$age))
    expect_lt(worst_diff(measured$cashflows, expected$cashflows), 1e-12)
  }

  # A pure R expression evaluates the full grid without native row reuse.
  withr::local_options(smkov.auto_r = FALSE)
  plain <- function(t, d, age) 0.01 + 0.0001 * age + 0.002 * t + 0.003 * d
  reference <- build_model(
    ss,
    transitions = list(
      "a -> b" = 0.15,
      "a -> side" = 0.05,
      "b -> a" = plain,
      "b -> paid" = plain,
      "side -> closed" = plain
    )
  )
  payments <- cashflows(ss, benefit = cf_state_rate(b = plain))
  for (limit in c(0.5, 1)) {
    expected <- with_kernel("generic", run(limit, reference, payments))$cashflows
    expect_lt(worst_diff(run(limit)$cashflows, expected), 1e-12)
    expect_lt(worst_diff(with_kernel("generic", run(limit))$cashflows, expected), 1e-12)
  }
})

test_that("a native tail shares a zero duration only when the signs match", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.kernel_counters = TRUE, smkov.auto_r = FALSE)
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  rate <- sm_cpp(
    "return (std::signbit(d) ? 0.04 : 0.02) * (1 + 0.01 * age + t);",
    data = "age",
    split = FALSE,
    simd = FALSE
  )
  plain <- function(t, d, age) ifelse(1 / d < 0, 0.04, 0.02) * (1 + 0.01 * age + t)
  run <- function(f, cutoff) {
    model <- build_model(ss, transitions = list("a -> b" = 0.15, "b -> c" = f))
    solve_model(
      model,
      "a",
      1,
      4,
      data = data.frame(age = c(40, 60)),
      duration_limits = duration_limits(intensity = 0, probability = cutoff),
      threads = 1L
    )
  }
  results <- lapply(list(0.0, -0.0), function(cutoff) {
    result <- run(rate, cutoff)
    expect_identical(attr(result, "kernel"), "compiled")
    count <- attr(result, "kernel_counts")[[1L]]
    expect_equal(sum(count$native_points), if (1 / cutoff < 0) 16 else 8)
    expected <- with_kernel("generic", run(plain, cutoff))$probability
    expect_lt(worst_diff(result$probability, expected), 1e-12)
    expect_lt(worst_diff(with_kernel("generic", run(rate, cutoff))$probability, expected), 1e-12)
    result$probability[5, , "c"]
  })
  expect_true(all(results[[2L]] > results[[1L]]))
})

test_that("point update counts include SIMD padding and omit a dead initial state", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  withr::local_options(smkov.kernel_counters = TRUE)
  ss <- state_space(c("a", "side", "paid", "closed"), c("a -> paid", "side -> closed"))
  model <- build_model(
    ss,
    transitions = list("a -> paid" = function(age) 0.001 * age, "side -> closed" = 0.02)
  )
  init <- initial_distribution(list(
    a = list(mass = 0.7, duration = 0),
    side = list(mass = 0.3, duration = 0)
  ))
  cf <- cashflows(ss, benefit = cf_state_rate(a = 1))
  result <- solve_model(
    model,
    init,
    1,
    4,
    data = data.frame(age = 35:43),
    cashflows = cf,
    probability = NULL,
    threads = 2L
  )
  expect_identical(attr(result, "kernel"), "compiled")
  counts <- attr(result, "kernel_counts")[[1L]]
  lanes <- smkov:::.sm_kernel_lanes(sm_env()$fused$values[[1L]])
  active_lanes <- ceiling(9 / lanes) * lanes
  expect_equal(counts$point_updates, c(a = 4 * active_lanes, side = 0, paid = 0, closed = 0))
  expect_equal(sum(counts$density_cells), 0)
  expect_equal(sum(counts$native_calls), 0)
})

test_that("a model with point masses only is solved in SIMD lanes, each individual as if alone", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  lanes_of_last <- function() {
    reg <- sm_env()$fused
    smkov:::.sm_kernel_lanes(reg$values[[length(reg$values)]])
  }
  # No live state can be entered: `dead` and `retired` carry no payment, so
  # only `active`'s point mass is solved.
  ss <- state_space(c("active", "dead", "retired"), c("active -> dead", "active -> retired"))
  model <- build_model(
    ss,
    transitions = list(
      "active -> dead" = sm_product(
        function(t, age) 0.001 * exp(0.08 * (age + t - 40)),
        function(d) 1 + 0.2 * exp(-d)
      ),
      # negative for some individuals and steps: the clip
      "active -> retired" = sm_sum(function(t) 0.02 * (t - 1), function(age) 0.001 * age)
    )
  )
  individuals <- 13L # not a multiple of the lanes of a block
  data <- data.frame(
    age = seq(30, 62, length.out = individuals),
    salary = seq(1, 3, length.out = individuals)
  )
  init <- initial_distribution(list(
    active = list(mass = rep(1, individuals), duration = seq(0, 2.4, length.out = individuals))
  ))
  cf <- cashflows(
    ss,
    premium = cf_state_rate(active = function(t, salary) -salary * (1 + 0.02 * t)),
    death = cf_transition_lump(
      "active -> dead" = function(salary) 10 * salary,
      "active -> retired" = 3
    ),
    bonus = cf_scheduled_event(when = function(age) (65 - age) / 10, active = function(salary) {
      salary
    }),
    anniversary = cf_duration_event(at = list(active = 2.5), active = 7)
  )
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE)
  )
  run <- function(data, initial, threads = NULL, ...) {
    solve_model(
      model,
      initial,
      4,
      6,
      data = data,
      record_interval = 0.5,
      probability = NULL,
      cashflows = cf,
      views = views,
      threads = threads,
      ...
    )
  }
  generic <- with_kernel("generic", run(data, init))
  fused <- run(data, init, threads = 4L)
  expect_identical(lanes_of_last(), 8L)
  expect_lt(worst_diff(fused$cashflows, generic$cashflows), 1e-12)
  expect_identical(run(data, init, threads = 1L)$cashflows, fused$cashflows)
  # every individual alone, and in a block of three, gets its own numbers to the bit
  person <- function(res, b) {
    c(unname(res$cashflows$pv[b]), unlist(lapply(res$cashflows$raw, function(m) unname(m[, b]))))
  }
  dur <- seq(0, 2.4, length.out = individuals)
  for (b in c(1L, 8L, 9L, 13L)) {
    one <- run(
      data[b, , drop = FALSE],
      initial_distribution(list(active = list(mass = 1, duration = dur[b])))
    )
    expect_identical(person(one, 1L), person(fused, b), info = paste("individual", b))
  }
  three <- run(
    data[5:7, ],
    initial_distribution(list(active = list(mass = rep(1, 3), duration = dur[5:7])))
  )
  for (b in 1:3) {
    expect_identical(person(three, b), person(fused, 4L + b))
  }
  # probabilities make every state live, so lanes need a model nothing can
  # move in: then the probability outputs are written by the lanes too
  ss0 <- state_space(c("a", "b"), character())
  m0 <- build_model(ss0, transitions = stats::setNames(list(), character()))
  d0 <- data.frame(x = seq(1, 3, length.out = 11))
  init0 <- initial_distribution(list(
    a = list(mass = seq(0.1, 1, length.out = 11), duration = 0),
    b = list(mass = seq(0.9, 0, length.out = 11), duration = 0)
  ))
  run0 <- function() {
    solve_model(
      m0,
      init0,
      2,
      6,
      data = d0,
      record_interval = 1 / 3,
      probability = prob_full(),
      cashflows = cashflows(ss0, r = cf_state_rate(a = function(t, x) x * (1 + t))),
      views = list(
        raw = view_raw(),
        pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE)
      )
    )
  }
  lanes0 <- run0()
  expect_identical(lanes_of_last(), 8L)
  expect_true(any(unlist(lanes0$probability) != 0))
  expect_identical(without_report(lanes0), without_report(with_kernel("generic", run0())))
  # hazards of the individual only are computed once per block (the same numbers)
  ssc <- state_space(c("alive", "dead"), "alive -> dead")
  mc <- build_model(ssc, transitions = list("alive -> dead" = function(age) 0.0004 * age))
  cfc <- cashflows(
    ssc,
    annuity = cf_state_rate(alive = function(salary) salary),
    death = cf_transition_lump("alive -> dead" = function(salary) 5 * salary)
  )
  runc <- function(data) {
    solve_model(
      mc,
      "alive",
      3,
      8,
      data = data,
      record_interval = 0.5,
      probability = NULL,
      cashflows = cfc,
      views = list(
        raw = view_raw(),
        pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE)
      )
    )
  }
  constant <- runc(data)
  expect_identical(lanes_of_last(), 8L)
  expect_lt(worst_diff(constant$cashflows, with_kernel("generic", runc(data))$cashflows), 1e-12)
  for (b in c(2L, 9L, 13L)) {
    expect_identical(
      person(runc(data[b, , drop = FALSE]), 1L),
      person(constant, b),
      info = paste("individual", b)
    )
  }
})
