test_that("build_model requires each transition exactly once", {
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  expect_error(build_model(ss, transitions = list("a -> b" = 1)), "No intensity")
  expect_error(
    build_model(
      ss,
      transitions = list("a -> b" = 1, "a -> c" = 1),
      exits = list(a = function(t) cbind(1, 1))
    ),
    "more than once"
  )
  expect_error(build_model(ss, transitions = list("a -> b" = 1, "b -> c" = 1)), "not declared")
  expect_error(build_model(ss, transitions = list("a -> b" = "x", "a -> c" = 1)), "must be")
  m <- build_model(ss, exits = list(a = function(t) cbind(0.1, 0.2)))
  expect_equal(transition_info(m, "a", "c")$index, 2L)
  expect_equal(reduce_model(m, "b")$reachable_states, "b")
})

test_that("derived field graphs are validated", {
  ss <- state_space(c("a", "b"), "a -> b")
  m <- build_model(
    ss,
    transitions = list("a -> b" = function(x1) x1),
    derived = list(x1 = function(x2) x2, x2 = function(x1) x1)
  )
  expect_error(solve_model(m, "a", 1, 2, threads = 1), "Cycle")
  m <- build_model(
    ss,
    transitions = list("a -> b" = function(x1) x1),
    derived = list(x1 = function(nope) nope)
  )
  expect_error(solve_model(m, "a", 1, 2, threads = 1), "missing dependency")
  expect_error(
    build_model(ss, transitions = list("a -> b" = 1), derived = list(t = function() 1)),
    "reserved"
  )
  m <- build_model(ss, transitions = list("a -> b" = 1), derived = list(age = function() 1))
  expect_error(solve_model(m, "a", 1, 2, data = data.frame(age = 1), threads = 1), "collides")
})

test_that("unknown function arguments give a clear error", {
  ss <- state_space(c("a", "b"), "a -> b")
  m <- build_model(ss, transitions = list("a -> b" = function(t, agee) 0.1))
  expect_error(
    solve_model(m, "a", 1, 2, data = data.frame(age = 40), threads = 1),
    "unknown argument 'agee'"
  )
  m <- build_model(ss, transitions = list("a -> b" = function(t, age) c(1, 2)))
  expect_error(
    solve_model(m, "a", 1, 2, data = data.frame(age = c(40, 50, 60)), threads = 1),
    "returned"
  )
})

test_that("solve_model validates its arguments", {
  m <- model_id()
  expect_error(
    solve_model(m, "healthy", 1.55, 12, data = portfolio),
    "whole positive number of steps"
  )
  expect_error(
    solve_model(m, "healthy", 1, 12, record_interval = 5 / 12, data = portfolio),
    "divide"
  )
  expect_error(solve_model(m, "healthy", 1, 12, views = list(), data = portfolio), "requires")
  expect_error(solve_model(m, "nope", 1, 12, data = portfolio), "Unknown state 'nope'")
  expect_error(
    solve_model(
      m,
      "healthy",
      1,
      12,
      data = portfolio,
      duration_limits = duration_limits(intensity = -1)
    ),
    "non-negative"
  )
  expect_error(
    solve_model(m, initial_at("healthy", c(0, 1)), 1, 12, data = portfolio),
    "different numbers"
  )
  expect_error(solve_model(m, "healthy", 1, 12, data = portfolio, params = list(age = 1)), "both")
  cf <- cashflows(state_space(c("x", "y"), "x -> y"), a = cf_state_rate(x = 1))
  expect_error(solve_model(m, "healthy", 1, 12, data = portfolio, cashflows = cf), "state space")
})

test_that("every solve rejects matrix columns before subsetting policy rows", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(rate) rate))
  prepared <- sm_prepare(model, "alive", 2L, 1L, data = list(rate = 0.1), threads = 1L)
  data <- list(rate = matrix(c(0.1, 0.2, 0.3, 0.4), nrow = 2L))

  expect_error(solve_model(model, "alive", 2L, 1L, data = data), "'rate' must be a vector")
  expect_error(
    solve_model(model, "alive", c(1, 2, 1, 2), 1L, data = data, threads = 1L, device = "cpu"),
    "'rate' must be a vector"
  )
  expect_error(solve_model(prepared, data = data), "'rate' must be a vector")
})

test_that("input names must identify a single data column or parameter", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(rate) rate))
  valid <- list(rate = 0.1, ignored = 1)
  prepared <- sm_prepare(model, "alive", 2L, 1L, data = valid, threads = 1L)
  duplicate <- stats::setNames(valid, c("rate", "rate"))
  unnamed <- stats::setNames(valid, c("rate", NA_character_))

  expect_error(sm_check(model, "alive", 2L, 1L, data = duplicate), "Duplicate name 'rate'.*data")
  expect_error(solve_model(prepared, data = duplicate), "Duplicate name 'rate'.*data")
  expect_error(sm_check(model, "alive", 2L, 1L, data = unnamed), "data.*non-empty names")
  expect_error(
    sm_check(model, "alive", 2L, 1L, params = duplicate),
    "Duplicate name 'rate'.*params"
  )
})

test_that("every solve entry point rejects data without rows", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(rate) rate))
  prepared <- sm_prepare(model, "alive", 2L, 1L, data = list(rate = 0.1), threads = 1L)
  empty <- data.frame(rate = numeric())

  expect_error(sm_check(model, "alive", 2L, 1L, data = empty), "`data` has no rows")
  expect_error(solve_model(model, "alive", 2L, 1L, data = empty), "`data` has no rows")
  expect_error(
    solve_model(model, "alive", c(1, 2), 1L, data = empty, device = "cpu"),
    "`data` has no rows"
  )
  expect_error(solve_model(prepared, data = empty), "`data` has no rows")
})

test_that("a data frame without columns still sets the number of individuals", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(t) 0.1 + 0 * t))
  frame <- data.frame(row.names = seq_len(3L))
  r <- solve_model(model, "alive", 2L, 1L, data = frame, threads = 1L)
  alone <- solve_model(model, "alive", 2L, 1L, threads = 1L)
  expect_identical(dim(r$probability), c(3L, 3L, 2L))
  for (i in seq_len(3L)) {
    expect_identical(unname(r$probability[, i, ]), unname(alone$probability[, 1L, ]))
  }
})

test_that("threads and batch sizes must be positive whole numbers", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = function(rate) rate))
  data <- list(rate = c(0.1, 0.2))
  prepared <- sm_prepare(model, "alive", 2L, 1L, data = data, threads = 1L)
  for (bad in list(NA, 0, -1, 1.5, Inf, "2", c(1, 2))) {
    expect_error(solve_model(model, "alive", 2L, 1L, data = data, threads = bad), "`threads`")
    expect_error(solve_model(prepared, data = data, threads = bad), "`threads`")
    expect_error(sm_prepare(model, "alive", 2L, 1L, data = data, threads = bad), "`threads`")
    expect_error(sm_check(model, "alive", 2L, 1L, data = data, threads = bad), "`threads`")
    expect_error(
      solve_model(model, "alive", 2L, 1L, data = data, batch_size = bad),
      "`batch_size`"
    )
    expect_error(sm_check(model, "alive", 2L, 1L, data = data, batch_size = bad), "`batch_size`")
  }
  withr::local_options(smkov.threads = NA)
  expect_error(solve_model(model, "alive", 2L, 1L, data = data), "smkov.threads")
})

test_that("views need unique non-empty names in every planning entry point", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  ss <- ss_id()
  model <- model_id(ss)
  cf <- basic_cf(ss)
  bad_views <- list(
    unnamed = list(view_raw()),
    duplicated = list(a = view_raw(), a = view_total()),
    bare = view_raw()
  )
  for (views in bad_views) {
    expect_error(
      solve_model(model, "healthy", 1, 4, data = portfolio, cashflows = cf, views = views),
      "`views` must be a list of view"
    )
    expect_error(
      sm_check(model, "healthy", 1, 4, data = portfolio, cashflows = cf, views = views),
      "`views` must be a list of view"
    )
    expect_error(
      sm_prepare(model, "healthy", 1, 4, data = portfolio, cashflows = cf, views = views),
      "`views` must be a list of view"
    )
  }
})

test_that("preflight rejects long data before converting policy counts to integers", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = 0.1))
  rows <- seq_len(.Machine$integer.max + 1)
  expect_error(
    sm_check(model, "alive", 1L, 1L, data = list(row = rows)),
    "data.*too many individuals"
  )
})

test_that("cashflow declarations are validated", {
  ss <- ss_id()
  expect_error(cashflows(ss), "at least one")
  expect_error(cashflows(ss, a = cf_state_rate(nope = 1)), "Unknown state 'nope'")
  expect_error(
    cashflows(ss, a = cf_transition_lump("dead -> healthy" = 1)),
    "not a declared transition"
  )
  expect_error(
    cashflows(ss, a = cf_state_rate(healthy = cf_scaled("missing"))),
    "unknown payment core"
  )
  expect_error(
    cashflows(ss, a = cf_duration_event(at = list(disabled = 1), healthy = 1)),
    "same states"
  )
  expect_error(cashflows(ss, a = 1), "must be created")
  expect_error(
    cashflows(
      ss,
      a = cf_state_rate(healthy = cf_scaled("core")),
      cores = list(core = function(t) 1 + 0 * t, core = function(t) 2 + 0 * t)
    ),
    "Duplicate payment core 'core'"
  )
  cf <- basic_cf(ss)
  expect_error(
    solve_model(
      model_id(ss),
      "healthy",
      1,
      4,
      data = portfolio,
      cashflows = cf,
      views = list(v = view_raw("nope"))
    ),
    "unknown component"
  )
  expect_error(view_total(cumulate = NA), "TRUE or FALSE")
})

test_that("payment weights cannot depend on duration", {
  ss <- ss_id()
  cf <- cashflows(
    ss,
    a = cf_state_rate(healthy = cf_scaled("u", weight = function(d) d)),
    cores = list(u = 1)
  )
  expect_error(
    solve_model(model_id(ss), "healthy", 1, 4, data = portfolio, cashflows = cf),
    "cannot depend on `d`"
  )
})

test_that("portfolio preflight rejects invalid masses in a restored initial distribution", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = 0.1))
  initial <- initial_distribution(
    list(alive = list(mass = c(1, 0), duration = 0), dead = list(mass = c(0, 1), duration = 0)),
    normalise = FALSE
  )
  initial$masses[[1L]][2L] <- -1
  expect_error(
    sm_check(model, initial, horizon = c(1, 2), steps_per_unit = 1),
    "Initial mass.*finite and non-negative"
  )
})

test_that("initial distributions are validated and normalised", {
  expect_error(initial_at("a", -1), "non-negative")
  expect_error(initial_distribution(list(a = list(mass = 1))), "both")
  # NA used to fail inside if() with a missing-value error.
  expect_error(
    solve_model(model_id(), initial_at("healthy"), 1, 2, data = portfolio, initial_duration = NA),
    "`initial_duration` cannot be combined"
  )
  components <- list(
    healthy = list(mass = c(2, 0), duration = 0),
    disabled = list(mass = c(2, 0), duration = 0)
  )
  for (value in list(NA, "yes", c(TRUE, FALSE))) {
    expect_error(initial_distribution(components, normalise = value), "`normalise`.*TRUE.*FALSE")
  }
  init <- initial_distribution(components)
  r <- solve_model(model_id(), init, 1, 2, data = portfolio[1:2, ], threads = 1)
  expect_equal(unname(r$probability[1, 1, ]), c(0.5, 0.5, 0))
  expect_equal(unname(r$probability[1, 2, ]), c(0, 0, 0))
  unnormalised <- initial_distribution(components, normalise = FALSE)
  r <- solve_model(model_id(), unnormalised, 1, 2, data = portfolio[1:2, ], threads = 1)
  expect_equal(unname(r$probability[1, 1, ]), c(2, 2, 0))
  expect_error(
    solve_model(
      model_id(),
      c("healthy", "nope", "dead", "dead"),
      1,
      2,
      data = portfolio,
      threads = 1
    ),
    "Unknown initial state"
  )
})

test_that("factor initial states are read by their labels, not their codes", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  model <- model_id()
  states <- c("disabled", "healthy", "dead", "healthy")
  # Levels in another order than the model's states, so codes and labels differ.
  labels <- factor(states, levels = c("dead", "disabled", "healthy"))
  expected <- solve_model(model, states, 1, 2, data = portfolio, threads = 1)
  for (initial in list(labels, initial_per_individual(labels))) {
    r <- solve_model(model, initial, 1, 2, data = portfolio, threads = 1)
    expect_identical(r$probability, expected$probability)
  }
  one <- solve_model(model, factor("disabled"), 1, 2, data = portfolio, threads = 1)
  expect_identical(
    one$probability,
    solve_model(model, "disabled", 1, 2, data = portfolio, threads = 1)$probability
  )
})

test_that("initial masses normalise even when their finite sum exceeds double range", {
  largest <- .Machine$double.xmax
  space <- state_space(c("a", "b"), "a -> b")
  model <- build_model(space, transitions = list("a -> b" = 0))
  initial <- initial_distribution(list(
    a = list(mass = c(largest, 0), duration = 0),
    b = list(mass = c(largest, 0), duration = 0)
  ))
  result <- solve_model(model, initial, 1, 1, data = data.frame(id = 1:2), threads = 1)
  expect_identical(unname(result$probability[1, , 1]), c(0.5, 0))
  expect_identical(unname(result$probability[1, , 2]), c(0.5, 0))
})

test_that("grouped intensities can come from a fitted-model wrapper", {
  ss <- ss_id()
  apply_fn <- function(params, x) cbind(params[1] * exp(params[2] * x), params[3])
  grp <- bind_intensity(apply_fn, c(0.004, 0.06), function(t, age) age + t - 20, output_count = 2)
  expect_error(
    bind_intensity(apply_fn, c(1, 1, 1), function(t) t, output_count = 3)(t = 1),
    "expected 3"
  )
  m <- build_model(
    ss,
    exits = list(
      healthy = bind_intensity(
        function(p, x) cbind(p[1] * exp(p[2] * x), p[3] * exp(p[4] * x)),
        c(0.004, 0.06, 0.0005, 0.09),
        function(t, age) age + t - 20,
        output_count = 2
      )
    ),
    transitions = list("disabled -> healthy" = f_recov, "disabled -> dead" = f_mort_d)
  )
  r <- solve_model(
    m,
    "healthy",
    5,
    12,
    record_interval = 0.25,
    data = portfolio,
    cashflows = basic_cf(ss),
    views = basic_views(),
    threads = 2
  )
  ref <- solve_model(
    model_id(ss),
    "healthy",
    5,
    12,
    record_interval = 0.25,
    data = portfolio,
    cashflows = basic_cf(ss),
    views = basic_views(),
    threads = 2
  )
  expect_tree_equal(r$probability, ref$probability, tol = 1e-13)
  expect_tree_equal(r$cashflows, ref$cashflows, tol = 1e-13)
})

test_that("intensity_from_model uses predict() and keeps the dependencies", {
  set.seed(1)
  d <- data.frame(x = runif(50))
  d$y <- 0.01 * exp(d$x) * exp(rnorm(50, 0, 0.01))
  fit <- stats::lm(log(y) ~ x, data = d)
  f <- intensity_from_model(
    fit,
    function(t, age) data.frame(x = (age + t) / 100),
    type = "response"
  )
  expect_equal(names(formals(f)), c("t", "age"))
  expect_equal(
    f(t = 0, age = c(10, 20)),
    unname(pmax(predict(fit, data.frame(x = c(0.1, 0.2))), 0))
  )
})

test_that("sm_cpp functions match R closures", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) ||
      nzchar(Sys.getenv("RTOOLS44_HOME")) ||
      nzchar(Sys.getenv("RTOOLS45_HOME")),
    "no C++ toolchain"
  )
  ss <- ss_id()
  mort <- sm_cpp(
    "0.002 * exp(0.08 * (age + t - 20)) * (1 + scale * exp(-d))",
    data = "age",
    params = "scale"
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = mort
    )
  )
  pay <- sm_cpp("d >= 0.25 ? 0.6 * salary : 0.0", data = "salary")
  death <- function(salary) 2 * salary
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
    annuity = cf_state_rate(disabled = pay),
    death = cf_transition_lump("healthy -> dead" = death, "disabled -> dead" = death)
  )
  r <- solve_model(
    m,
    "healthy",
    5,
    12,
    record_interval = 0.25,
    data = portfolio,
    params = list(scale = 0.5),
    cashflows = cf,
    views = basic_views(),
    threads = 2
  )
  ref <- solve_model(
    model_id(ss),
    "healthy",
    5,
    12,
    record_interval = 0.25,
    data = portfolio,
    cashflows = basic_cf(ss),
    views = basic_views(),
    threads = 2
  )
  expect_tree_equal(r$probability, ref$probability, tol = 1e-12)
  expect_tree_equal(r$cashflows, ref$cashflows, tol = 1e-12)
})

test_that("record_interval is a time and must be a whole number of steps", {
  m <- model_id()
  r <- solve_model(m, "healthy", 2, 12, record_interval = 0.5, data = portfolio, threads = 1)
  expect_equal(r$times, seq(0, 2, by = 0.5))
  expect_error(
    solve_model(m, "healthy", 2, 12, record_interval = 0.3, data = portfolio),
    "whole number of steps"
  )
  expect_error(
    solve_model(m, "healthy", 2, 12, record_interval = 0, data = portfolio),
    "positive number"
  )
  expect_error(
    solve_model(m, "healthy", 2, 12, record_interval = 1.5, data = portfolio),
    "divide `horizon`"
  )
})

test_that("the replaced argument names are gone", {
  m <- model_id()
  expect_error(solve_model(m, "healthy", 2, 12, record_every = 6), "unused argument")
  expect_error(solve_model(m, "healthy", 2, 12, probability_duration_limit = 1), "unused argument")
  expect_error(view_total(terminal = TRUE), "unused argument")
  expect_error(
    solve_model(m, "healthy", 2, 12, duration_limits = list(intensity = 1)),
    "duration_limits\\(\\)"
  )
})

test_that("view_pv() is a discounted, cumulated total or group", {
  v <- view_pv(0.03)
  expect_true(v$cumulate)
  expect_equal(v$weight(c(0, 2)), 1.03^-c(0, 2))
  g <- view_pv(force = 0.02, members = "premium")
  expect_identical(g$type, "group")
  expect_identical(g$members, "premium")
  m <- model_id()
  cf <- basic_cf()
  r <- solve_model(
    m,
    "healthy",
    2,
    12,
    data = portfolio,
    cashflows = cf,
    threads = 1,
    views = list(a = view_pv(0.03), b = view_total(weight = sm_discount(0.03), cumulate = TRUE))
  )
  expect_identical(r$cashflows$a, r$cashflows$b)
})

test_that("sm_check() plans a solve without solving and sizes its outputs", {
  m <- model_id()
  cf <- basic_cf()
  chk <- sm_check(
    m,
    "healthy",
    3,
    12,
    record_interval = 1,
    data = portfolio,
    cashflows = cf,
    views = list(yearly = view_total(), pv = view_pv(0.02)),
    batch_size = 2
  )
  res <- solve_model(
    m,
    "healthy",
    3,
    12,
    record_interval = 1,
    data = portfolio,
    cashflows = cf,
    views = list(yearly = view_total(), pv = view_pv(0.02)),
    threads = 1
  )
  n <- nrow(portfolio)
  expect_s3_class(chk, "sm_check")
  expect_identical(chk$states, res$states)
  expect_equal(chk$times, res$times)
  expect_equal(chk$steps, 36L)
  expect_equal(chk$batches, ceiling(n / 2))
  sizes <- setNames(chk$outputs$bytes, chk$outputs$output)
  expect_equal(sizes[["probability (state)"]], 8 * length(res$probability))
  expect_equal(sizes[["view yearly"]], 8 * length(res$cashflows$yearly))
  expect_equal(sizes[["view pv"]], 8 * length(res$cashflows$pv))
  expect_output(print(chk), "reachable states: healthy")
  # the same mistakes as a solve, without solving
  ss <- state_space(c("a", "b"), "a -> b")
  bad <- build_model(ss, transitions = list("a -> b" = function(t, agee) 0.1))
  expect_error(sm_check(bad, "a", 1, 2, data = data.frame(age = 40)), "unknown argument 'agee'")
  expect_error(sm_check(m, "healthy", 1, 12, record_interval = 5 / 12, data = portfolio), "divide")
})

test_that("sm_check() sizes streamed output beyond the integer range without allocating it", {
  states <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(states, list("alive -> dead" = 0.1))
  cash <- cashflows(states, payment = cf_state_rate(alive = 1))
  count <- 50000L
  expect_no_warning(
    checked <- sm_check(
      model,
      "alive",
      count,
      1L,
      data = data.frame(covariate = seq_len(count)),
      probability = NULL,
      cashflows = cash
    )
  )
  expect_identical(checked$outputs$bytes, 8 * count * count)
})
test_that("a large batch cap preserves row bounds in all solve entry points", {
  withr::local_options(smkov.kernel = "generic", smkov.device = "cpu")
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = function(rate) rate))
  data <- data.frame(rate = c(0.01, 0.02, 0.03))
  id <- c("x", "y", "z")
  for (horizon in list(2, c(1, 2, 1))) {
    reference <- solve_model(model, "a", horizon, 2, data = data, id = id, batch_size = 3L)
    expect_no_warning(
      result <- solve_model(
        model,
        "a",
        horizon,
        2,
        data = data,
        id = id,
        batch_size = .Machine$integer.max
      )
    )
    expect_identical(result$probability, reference$probability)
  }
  prep <- sm_prepare(model, "a", 2, 2, data = data, batch_size = .Machine$integer.max)
  reference <- solve_model(model, "a", 2, 2, data = data, id = id, batch_size = 3L)
  expect_no_warning(result <- solve_model(prep, data = data, id = id))
  expect_identical(result$probability, reference$probability)
})

test_that("values that R would turn into NA or drop are errors", {
  expect_error(sm_cpp("w[0]", params = c(w = Inf)), "positive lengths")
  expect_error(sm_cpp("w[0]", params = c(w = 3e9)), "positive lengths")
  expect_error(cf_duration_event(list(ill = 1, ill = 2), ill = 1), "more than one target")

  ss <- state_space(c("a", "b"), "a -> b")
  expect_true(ss_has_transition(ss, "a", "b"))
  expect_false(ss_has_transition(ss, "b", "a"))
  expect_error(ss_has_transition(ss, "a", "bb"), "Unknown state: bb")
})

test_that("a prepared model rejects an infinite starting duration, as a direct solve", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = function(t, d) 0.1 * exp(-d)))
  prepared <- sm_prepare(model, "a", 1, 4, threads = 1L)
  for (duration in c(Inf, NA, -1)) {
    expect_error(
      solve_model(model, "a", 1, 4, initial_duration = duration, threads = 1L),
      "initial_duration|[Dd]uration"
    )
    expect_error(
      solve_model(prepared, initial_duration = duration),
      "`initial_duration` must be finite and non-negative"
    )
  }
})

test_that("a misspelled GPU precision is an error on the CPU too", {
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, list("a -> b" = 0.1))
  withr::local_options(smkov.gpu_precision = "flaot64")
  expect_error(solve_model(model, "a", 1, 4, device = "cpu"), "smkov.gpu_precision")
})
