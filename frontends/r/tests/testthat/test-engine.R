# The solver has several internal paths (whole-horizon and step-wise kernel,
# block-wise evaluation of R functions, SIMD and scalar compiled functions,
# one or many threads). They must all give the same numbers.

test_that("the order of factors in a product does not matter", {
  # A factor that is constant over duration may come before or after one that
  # varies with duration; with and without a tail cell.
  ss <- ss_id()
  f_td <- function(t, age) 0.002 * exp(0.08 * (age + t - 20))
  f_d <- function(d) 1 + 0.5 * exp(-d)
  mk <- function(a, b) {
    build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = sm_product(a, b)
      )
    )
  }
  pay <- function(a, b) {
    cashflows(
      ss,
      annuity = cf_state_rate(disabled = sm_product(a, b, 0.5)),
      death = cf_transition_lump("disabled -> dead" = sm_product(2, a, b))
    )
  }
  w <- function(salary) salary / 1e5
  g <- function(d) as.numeric(d >= 0.25)
  for (limit in list(NULL, 1.5)) {
    r1 <- solve_model(
      mk(f_td, f_d),
      "healthy",
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = pay(w, g),
      duration_limits = duration_limits(probability = limit)
    )
    r2 <- solve_model(
      mk(f_d, f_td),
      "healthy",
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = pay(g, w),
      duration_limits = duration_limits(probability = limit)
    )
    ref <- solve_model(
      model_id(ss),
      "healthy",
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = cashflows(
        ss,
        annuity = cf_state_rate(disabled = function(d, salary) 0.5 * (d >= 0.25) * salary / 1e5),
        death = cf_transition_lump("disabled -> dead" = function(d, salary) {
          2 * (d >= 0.25) * salary / 1e5
        })
      ),
      duration_limits = duration_limits(probability = limit)
    )
    expect_tree_equal(r1$probability, ref$probability, tol = 1e-12)
    expect_tree_equal(r2$probability, ref$probability, tol = 1e-12)
    expect_tree_equal(r1$cashflows, ref$cashflows, tol = 1e-12)
    expect_tree_equal(r2$cashflows, ref$cashflows, tol = 1e-12)
  }
})

test_that("the order of terms in a sum does not matter", {
  # Terms that are constant over duration are added up to one number before
  # the row over durations is filled. They may come before, between or after
  # the terms that vary with duration, and the first varying term may have one
  # varying factor or two. As intensity and as payment, with and without a
  # tail cell; the reference is one R function of everything.
  ss <- ss_id()
  c_t <- function(t, age) 0.002 * exp(0.08 * (age + t - 20))
  c_b <- function(age) 0.0001 * age
  v_d <- function(d) 0.01 * exp(-d)
  v_td <- sm_product(function(t) 1 + 0.01 * t, function(d) 0.005 * (d >= 0.5), function(d) 1 + d)
  whole <- function(t, d, age) {
    0.002 *
      exp(0.08 * (age + t - 20)) +
      0.0001 * age +
      0.01 * exp(-d) +
      (1 + 0.01 * t) * 0.005 * (d >= 0.5) * (1 + d) +
      0.003
  }
  orders <- list(
    list(c_t, c_b, v_d, v_td, 0.003),
    list(v_d, c_t, v_td, 0.003, c_b),
    list(v_td, v_d, 0.003, c_b, c_t),
    list(0.003, v_td, c_b, v_d, c_t)
  )
  mk <- function(mu) {
    build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = mu
      )
    )
  }
  pay <- function(p) {
    cashflows(
      ss,
      annuity = cf_state_rate(disabled = sm_product(1000, p)),
      death = cf_transition_lump("disabled -> dead" = p)
    )
  }
  for (limit in list(NULL, 1.5)) {
    solve <- function(p) {
      solve_model(
        mk(p),
        mix_initial(),
        4,
        12,
        data = portfolio,
        record_interval = 0.5,
        cashflows = pay(p),
        duration_limits = duration_limits(probability = limit)
      )
    }
    ref <- solve(whole)
    for (o in orders) {
      r <- solve(do.call(sm_sum, o))
      # the same terms added in another order: 1e-12
      expect_tree_equal(r$probability, ref$probability, tol = 1e-12)
      expect_tree_equal(r$cashflows, ref$cashflows, tol = 1e-12)
    }
  }
})

test_that("whole-horizon and step-wise kernels agree", {
  # A custom probability function forces the step-wise kernel.
  ss <- ss_id()
  occupancy <- function(state) {
    vapply(
      state,
      function(s) rowSums(s$density) + if (is.null(s$point_mass)) 0 else s$point_mass$value,
      numeric(nrow(state[[1]]$density))
    )
  }
  for (init in list("healthy", mix_events_initial())) {
    a <- solve_model(
      model_id(ss),
      init,
      3,
      12,
      data = portfolio,
      record_interval = 1 / 3,
      cashflows = event_cf(ss),
      views = event_views()
    )
    b <- solve_model(
      model_id(ss),
      init,
      3,
      12,
      data = portfolio,
      record_interval = 1 / 3,
      cashflows = event_cf(ss),
      views = event_views(),
      probability = occupancy
    )
    expect_tree_equal(unname(b$probability), unname(a$probability), tol = 1e-13)
    expect_tree_equal(a$cashflows, b$cashflows, tol = 1e-13)
  }
})

test_that("the kernel interface describes structure only and refuses an invalid kernel", {
  # The structure the host hands to a kernel (smkov/kernel.h)
  # is the key of a kernel generated for the model: it must not change with
  # run-time data, and must change with the model.
  ss <- ss_id()
  sep <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        function(d) 1 + exp(-d)
      )
    )
  )
  seen <- character()
  local_mocked_bindings(
    whole_kernel = function(ptr, counters = FALSE) {
      seen <<- c(seen, smkov:::.sm_structure(ptr))
      NULL
    },
    .package = "smkov"
  )
  run <- function(model = sep, data = portfolio, horizon = 3, ...) {
    solve_model(
      model,
      "healthy",
      horizon,
      12,
      data = data,
      record_interval = 1 / 3,
      cashflows = basic_cf(ss),
      ...
    )
  }
  run()
  run(data = transform(portfolio, age = age + 3, salary = 2 * salary), horizon = 5)
  run(duration_limits = duration_limits(probability = 1))
  expect_length(seen, 3L)
  expect_identical(seen[2], seen[1])
  expect_false(identical(seen[3], seen[1])) # a tail cell is structure
  expect_match(seen[1], "^0,1,", fixed = FALSE)

  local_mocked_bindings(
    whole_kernel = function(ptr, counters = FALSE) list(solve = NULL, work = NULL, check = NULL),
    .package = "smkov"
  )
  expect_error(run(), "internal: kernel entry point `solve` is not valid", fixed = TRUE)
})

test_that("results do not depend on threads, batch size or evaluation block size", {
  ss <- ss_id()
  big <- data.frame(age = seq(25, 64, length.out = 37), salary = seq(3e5, 7e5, length.out = 37))
  run <- function(...) {
    solve_model(
      model_id(ss),
      "healthy",
      4,
      12,
      data = big,
      record_interval = 0.5,
      cashflows = basic_cf(ss),
      views = basic_views(),
      initial_duration = seq(0, 1, length.out = 37),
      ...
    )
  }
  same <- function(out, ref) {
    expect_tree_equal(out$probability, ref$probability, tol = 1e-15)
    expect_tree_equal(out$cashflows, ref$cashflows, tol = 1e-15)
  }
  ref <- run(threads = 1)
  same(run(threads = 2), ref)
  same(run(threads = 2, batch_size = 5), ref)
  withr::local_options(smkov.eval_block = 50L)
  same(run(threads = 2), ref)
  withr::local_options(smkov.eval_block = 1L)
  same(run(threads = 1), ref)
})

test_that("large outputs bound across batches equal one batch, element for element", {
  # Each streamed leaf (300 intervals x 450 individuals) and the probability
  # array are above the size where binding and the finite check run threaded,
  # and batches of 97 split the workers' ranges inside the per-batch blocks.
  ss <- ss_id()
  n <- 450L
  data <- data.frame(age = seq(25, 64, length.out = n), salary = seq(3e5, 7e5, length.out = n))
  run <- function(...) {
    solve_model(
      model_id(ss),
      "healthy",
      25,
      12,
      data = data,
      cashflows = basic_cf(ss),
      views = list(raw = view_raw(), pv = view_total(weight = discount, cumulate = TRUE)),
      id = sprintf("p%03d", seq_len(n)),
      ...
    )
  }
  one <- run(threads = 1, batch_size = n)
  split <- run(threads = 2, batch_size = 97L)
  expect_gt(length(one$cashflows$raw$annuity), 2^17)
  expect_identical(split$probability, one$probability)
  expect_identical(split$cashflows, one$cashflows)
})

test_that("block-wise evaluation handles grouped outputs, derived fields and duration limits", {
  withr::local_options(smkov.allow_fallback = TRUE)
  ss <- ss_id()
  exits_h <- function(t, age) cbind(f_onset(t, age), f_mort_h(t, age))
  exits_d <- function(t, d, level) {
    list(0.8 * exp(-0.7 * d) + 0.05 + 0 * t, level * (1 + 0.5 * exp(-d)))
  }
  m <- build_model(
    ss,
    exits = list(healthy = exits_h, disabled = exits_d),
    derived = list(level = function(t, age) 0.002 * exp(0.08 * (age + t - 20)))
  )
  big <- data.frame(age = seq(25, 64, length.out = 23), salary = seq(3e5, 7e5, length.out = 23))
  run <- function() {
    solve_model(
      m,
      mix_initial_n(23),
      4,
      12,
      data = big,
      record_interval = 1,
      cashflows = basic_cf(ss),
      duration_limits = duration_limits(intensity = 1.5, payment = 1, probability = 2)
    )
  }
  mix_initial_n <- function(n) {
    initial_distribution(list(
      healthy = list(mass = rep(c(0.7, 1), length.out = n), duration = seq(0, 1, length.out = n)),
      disabled = list(mass = rep(c(0.3, 0), length.out = n), duration = seq(0.5, 0, length.out = n))
    ))
  }
  ref <- run()
  withr::local_options(smkov.eval_block = 64L)
  out <- run()
  expect_tree_equal(out$probability, ref$probability, tol = 1e-15)
  expect_tree_equal(out$cashflows, ref$cashflows, tol = 1e-15)
})

test_that("functions that are not elementwise are reported, not mis-evaluated", {
  ss <- ss_id()
  bad <- function(t, age) rep(0.01, 3)
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = bad,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = f_mort_d
    )
  )
  expect_error(solve_model(m, "healthy", 2, 4, data = portfolio), "returned 3 values")
  withr::local_options(smkov.eval_block = 2L)
  expect_error(solve_model(m, "healthy", 2, 4, data = portfolio), "returned 3 values")
  m2 <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(level) level,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = f_mort_d
    ),
    derived = list(level = function(t, age) c(0.1, 0.2, 0.3))
  )
  expect_error(
    solve_model(m2, "healthy", 2, 4, data = portfolio),
    "Derived field 'level' returned 3 values"
  )
})

test_that("phase timings are attached on request", {
  withr::local_options(smkov.timing = TRUE)
  r <- solve_model(model_id(), "healthy", 1, 4, data = portfolio)
  tm <- attr(r, "timing")
  expect_true(is.numeric(tm) && all(c("plan", "tabulate", "solve", "assemble") %in% names(tm)))
  withr::local_options(smkov.timing = FALSE)
  expect_null(attr(solve_model(model_id(), "healthy", 1, 4, data = portfolio), "timing"))
})

test_that("the fast elementary functions agree on every element of a vector", {
  # the last, partial SIMD group goes through the same code as full groups
  x <- seq(-3, 3, length.out = 11)
  for (n in 1:11) {
    expect_identical(sm_exp(x[seq_len(n)]), sm_exp(x)[seq_len(n)])
  }
  expect_equal(sm_exp(x), exp(x), tolerance = 4e-16)
  special <- sm_exp(c(-Inf, Inf, NA, 800, -800))
  expect_identical(special[-3], c(0, Inf, Inf, 0))
  expect_true(is.na(special[3]))
})

# ---- compiled functions ---------------------------------------------------------

test_that("overlapping table columns equal group views on every kernel", {
  ss <- ss_id()
  insured <- c("annuity", "death")
  everything <- c(insured, "bonus", "waiting", "premium")
  views <- list(
    streamed = view_table(
      insured = ~ annuity + death,
      everything = ~ insured + bonus + waiting + premium
    ),
    valued = view_table(
      insured = ~ annuity + death,
      everything = ~ insured + bonus + waiting + premium,
      weight = discount,
      cumulate = TRUE
    ),
    insured = view_group(insured),
    everything = view_group(everything, weight = discount, cumulate = TRUE)
  )
  solve <- function(kernel, ...) {
    local_kernel(kernel)
    withr::local_options(smkov.hints = FALSE)
    solve_model(
      model_id(ss),
      mix_events_initial(),
      3,
      12,
      data = portfolio,
      record_interval = 1 / 3,
      cashflows = event_cf(ss),
      views = views,
      ...
    )$cashflows
  }
  generic <- solve("generic")
  expect_tree_equal(generic$streamed$insured, generic$insured, tol = 1e-13)
  expect_tree_equal(generic$valued$everything, generic$everything, tol = 1e-13)
  occupancy <- function(state) {
    vapply(state, function(s) rowSums(s$density), numeric(nrow(state[[1]]$density)))
  }
  expect_tree_equal(solve("generic", probability = occupancy), generic, tol = 1e-13)
  skip_if_not(has_toolchain(), "no C++ toolchain")
  expect_tree_equal(solve("compiled"), generic, tol = 1e-12)
})

test_that("cohort and time-scan SIMD paths propagate NaN exit hazards and abort", {
  # Each factor is finite so pre-solve checks pass, while their product
  # overflows to Inf * 0 = NaN inside the SIMD cohort and time-scan loops.
  ss_coh <- state_space(
    c("healthy", "disabled", "dead"),
    transitions = c("healthy -> disabled", "disabled -> dead")
  )
  m_coh <- build_model(
    ss_coh,
    transitions = list(
      "healthy -> disabled" = function(t) rep(0.2, length(t)),
      "disabled -> dead" = sm_product(
        function(t, d) ifelse(d >= 1.25 & d <= 1.4, 1e300, 0.04 + 0.001 * t + 0.002 * d),
        function(d) ifelse(d >= 1.25 & d <= 1.4, 1e300, 1.0),
        function(d) ifelse(d >= 1.25 & d <= 1.4, 0.0, 1.0)
      )
    )
  )
  dat <- data.frame(id = seq_len(8L))
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  expect_error(
    solve_model(m_coh, "healthy", 8, 8, data = dat, threads = 1L),
    "The solve produced non-finite values in",
    fixed = TRUE
  )
  expect_error(
    solve_model(m_coh, "healthy", 8, 8, data = dat, threads = 2L),
    "The solve produced non-finite values in",
    fixed = TRUE
  )

  ss_ts <- state_space(c("alive", "dead"), transitions = "alive -> dead")
  m_ts <- build_model(
    ss_ts,
    transitions = list(
      "alive -> dead" = sm_product(
        function(t) ifelse(t >= 6.0 & t < 6.0625, 1e300, 0.02 + 0.001 * t),
        function(t) ifelse(t >= 6.0 & t < 6.0625, 1e300, 1.0),
        function(t) ifelse(t >= 6.0 & t < 6.0625, 0.0, 1.0)
      )
    )
  )
  expect_error(
    solve_model(
      m_ts,
      "alive",
      32,
      16,
      data = dat[1L, , drop = FALSE],
      record_interval = 1,
      threads = 2L
    ),
    "The solve produced non-finite values in",
    fixed = TRUE
  )
})
