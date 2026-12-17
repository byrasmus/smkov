# What the cashflow components and views pay, checked against closed forms.

one_exit <- function(mu) {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  list(ss = ss, model = build_model(ss, transitions = list("alive -> dead" = mu)))
}

claim_chain <- function() {
  state_space(c("healthy", "ill", "dead"), c("healthy -> ill", "ill -> dead"))
}

test_that("named outputs select exactly what is computed in request order", {
  ss <- state_space(c("alive", "dead"), list(c("alive", "dead")))
  m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
  cf <- cashflows(ss, benefit = cf_transition_lump("alive -> dead" = 100))
  selected <- list(pv = view_pv(0), occupancy = prob_state())
  result <- solve_model(m, "alive", 10, 12, record_interval = 1, cashflows = cf, outputs = selected)
  expect_named(result$outputs, names(selected))
  expect_identical(result$outputs$occupancy, result$probability)
  expect_identical(result$outputs$pv, result$cashflows$pv)
  expect_equal(unname(result$outputs$occupancy[11, 1, "alive"]), exp(-1), tolerance = 1e-12)
  expect_equal(result$outputs$pv, 100 * (1 - exp(-1)), tolerance = 1e-12)

  only_pv <- solve_model(m, "alive", 10, 12, cashflows = cf, outputs = selected["pv"])
  expect_null(only_pv$probability)
  expect_named(only_pv$outputs, "pv")
  only_prob <- solve_model(m, "alive", 10, 12, record_interval = 1, outputs = selected["occupancy"])
  expect_identical(only_prob$outputs$occupancy, result$probability)
  unused_cf <- cashflows(ss, unused = cf_state_rate(alive = function(t) stop("unused")))
  expect_identical(
    solve_model(
      m,
      "alive",
      10,
      12,
      record_interval = 1,
      cashflows = unused_cf,
      outputs = selected["occupancy"]
    )$outputs,
    only_prob$outputs
  )

  checked <- sm_check(m, "alive", 10, 12, cashflows = cf, outputs = selected)
  expect_identical(checked$outputs$output, names(selected))
  prepared <- sm_prepare(
    m,
    "alive",
    10,
    12,
    record_interval = 1,
    cashflows = cf,
    outputs = selected
  )
  expect_equal(solve_model(prepared)$outputs, result$outputs, tolerance = 1e-12)
  expect_error(solve_model(prepared, outputs = selected), "Cannot override.*outputs")
  expect_error(
    solve_model(m, "alive", 10, 12, probability = NULL, outputs = selected),
    "Use `outputs` on its own"
  )
  expect_error(
    solve_model(m, "alive", 10, 12, outputs = unname(selected)),
    "unique, non-empty names"
  )
  expect_error(
    solve_model(m, "alive", 10, 12, outputs = list(a = prob_state(), b = prob_density())),
    "one probability output"
  )
  expect_error(solve_model(m, "alive", 10, 12, outputs = selected["pv"]), "requires `cashflows`")
  expect_stored(result, "edge-cashflows", "named_outputs")
})

test_that("named probability and present value give the stored results", {
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age) 0.002 * exp(0.05 * (age + t - 40)),
      "healthy -> dead" = function(t, age) 0.0005 * exp(0.08 * (age + t - 40)),
      "disabled -> dead" = function(t, d, age) 0.02 + 0.001 * (age + t - 40) + 0.05 * exp(-2 * d)
    )
  )
  cf <- cashflows(
    ss,
    annuity = cf_state_rate(disabled = function(d) 1 + 0.1 * d),
    death = cf_transition_lump("healthy -> dead" = 1)
  )
  result <- solve_model(
    m,
    "healthy",
    10,
    12,
    record_interval = 1,
    data = data.frame(age = c(40, 50, 60)),
    cashflows = cf,
    outputs = list(pv = view_pv(force = 0.03, members = "annuity"), occupancy = prob_state())
  )
  expect_stored(result, "edge-cashflows", "present_value")
  expect_identical(result$outputs$pv, result$cashflows$pv)
})

test_that("without transitions a state rate accumulates over projection time and duration", {
  ss <- state_space("alive", character(0))
  cf <- cashflows(
    ss,
    premium = cf_state_rate(alive = 3),
    bonus = cf_state_rate(alive = function(d) d)
  )
  r <- solve_model(
    build_model(ss),
    "alive",
    horizon = 3,
    steps_per_unit = 8,
    record_interval = 0.5,
    initial_duration = 1.5,
    cashflows = cf,
    views = list(stream = view_raw("premium"), total = view_raw(cumulate = TRUE))
  )
  expect_equal(as.vector(r$cashflows$stream), rep(3 * 0.5, 6), tolerance = 1e-14)
  expect_equal(unname(r$cashflows$total$premium), 3 * 3, tolerance = 1e-14)
  # duration runs from 1.5 to 4.5
  expect_equal(unname(r$cashflows$total$bonus), 1.5 * 3 + 3^2 / 2, tolerance = 1e-13)
  expect_stored(r, "edge-cashflows", "state_rate_only")
})

test_that("transition lumps are exact for constant and linear intensities", {
  died_by <- function(mu, horizon) {
    unit <- one_exit(mu)
    unname(
      solve_model(
        unit$model,
        "alive",
        horizon = horizon,
        steps_per_unit = 8,
        cashflows = cashflows(unit$ss, death = cf_transition_lump("alive -> dead" = 1)),
        views = list(total = view_total(cumulate = TRUE))
      )$cashflows$total
    )
  }
  expect_equal(died_by(0.35, 4), 1 - exp(-0.35 * 4), tolerance = 1e-13)
  # midpoint steps integrate a linear intensity without error, in t and in d
  expect_equal(died_by(function(t) 0.2 + 0.1 * t, 3), 1 - exp(-1.05), tolerance = 1e-13)
  expect_equal(died_by(function(d) 0.1 + 0.6 * d, 3), 1 - exp(-3), tolerance = 1e-13)
  expect_stored(
    list(cashflows = list(total = died_by(0.35, 4))),
    "edge-cashflows",
    "lump_constant",
    parts = "cashflows"
  )
  expect_stored(
    list(cashflows = list(total = died_by(function(t) 0.2 + 0.1 * t, 3))),
    "edge-cashflows",
    "lump_linear_t",
    parts = "cashflows"
  )
  expect_stored(
    list(cashflows = list(total = died_by(function(d) 0.1 + 0.6 * d, 3))),
    "edge-cashflows",
    "lump_linear_d",
    parts = "cashflows"
  )
})

test_that("occupancy-based payments converge at second order, with and without discounting", {
  mu <- 0.55
  delta <- 0.045
  horizon <- 4
  unit <- one_exit(mu)
  cf <- cashflows(unit$ss, premium = cf_state_rate(alive = 1))
  value <- function(spu, weight) {
    unname(
      solve_model(
        unit$model,
        "alive",
        horizon = horizon,
        steps_per_unit = spu,
        cashflows = cf,
        views = list(total = view_total(weight = weight, cumulate = TRUE))
      )$cashflows$total
    )
  }
  exact <- (1 - exp(-mu * horizon)) / mu
  error <- sapply(c(8, 16, 32), function(spu) value(spu, NULL) - exact)
  expect_true(all(log2(abs(error[-3] / error[-1])) > 1.9))
  discounted <- (1 - exp(-(mu + delta) * horizon)) / (mu + delta)
  expect_equal(value(192, function(t) exp(-delta * t)), discounted, tolerance = 1e-6)
  expect_stored(
    list(cashflows = list(total = value(8, NULL))),
    "edge-cashflows",
    "premium",
    parts = "cashflows"
  )
  expect_stored(
    list(cashflows = list(total = value(192, function(t) exp(-delta * t)))),
    "edge-cashflows",
    "premium_discounted",
    parts = "cashflows"
  )
})

test_that("a claim that arrives and leaves within one step is still paid at second order", {
  lam <- 1.1
  mu <- 0.65
  horizon <- 3
  ss <- claim_chain()
  m <- build_model(ss, transitions = list("healthy -> ill" = lam, "ill -> dead" = mu))
  cf <- cashflows(
    ss,
    annuity = cf_state_rate(ill = 1),
    death = cf_transition_lump("ill -> dead" = 1)
  )
  paid <- function(spu) {
    solve_model(
      m,
      "healthy",
      horizon = horizon,
      steps_per_unit = spu,
      cashflows = cf,
      views = list(total = view_raw(cumulate = TRUE))
    )$cashflows$total
  }
  ill <- function(t) lam / (mu - lam) * (exp(-lam * t) - exp(-mu * t))
  annuity <- stats::integrate(ill, 0, horizon, rel.tol = 1e-13)$value
  death <- 1 - exp(-lam * horizon) - ill(horizon)
  grids <- c(8, 16, 32)
  annuity_error <- sapply(grids, function(spu) paid(spu)$annuity - annuity)
  death_error <- sapply(grids, function(spu) paid(spu)$death - death)
  expect_true(all(log2(abs(annuity_error[-3] / annuity_error[-1])) > 1.8))
  expect_true(all(log2(abs(death_error[-3] / death_error[-1])) > 1.8))
  expect_stored(
    list(cashflows = list(total = paid(16))),
    "edge-cashflows",
    "claim",
    parts = "cashflows"
  )
})

test_that("a very fast exit right after arrival is settled exponentially", {
  lam <- 1.4
  mu <- 2.5e4
  ss <- claim_chain()
  m <- build_model(ss, transitions = list("healthy -> ill" = lam, "ill -> dead" = mu))
  cf <- cashflows(
    ss,
    annuity = cf_state_rate(ill = 1),
    death = cf_transition_lump("ill -> dead" = 1)
  )
  r <- solve_model(
    m,
    "healthy",
    horizon = 2,
    steps_per_unit = 8,
    record_interval = 2,
    cashflows = cf,
    views = list(total = view_raw(cumulate = TRUE))
  )
  expect_true(all(is.finite(unlist(r$cashflows))))
  expect_gte(r$cashflows$total$annuity, 0)
  expect_lt(r$cashflows$total$annuity, 2 / mu)
  expect_equal(
    r$cashflows$total$death,
    1 - exp(-lam * 2) - r$probability[2, 1, "ill"],
    tolerance = 1e-6,
    ignore_attr = TRUE
  )
  expect_stored(r, "edge-cashflows", "fast_exit")
})

test_that("every view adds up to the same payments in each recording interval", {
  solve_views <- function(record_interval, views) {
    solve_model(
      model_id(),
      mix_events_initial(),
      horizon = 3,
      steps_per_unit = 8,
      record_interval = record_interval,
      data = portfolio,
      cashflows = event_cf(),
      views = views
    )$cashflows
  }
  fine <- solve_views(
    1 / 8,
    list(
      raw = view_raw(),
      total = view_total(),
      state = view_by_state(),
      kind = view_by_kind(),
      group = view_group(c("premium", "bonus")),
      end = view_total(cumulate = TRUE)
    )
  )
  expect_equal(Reduce(`+`, fine$raw), fine$total, tolerance = 1e-12)
  expect_equal(Reduce(`+`, fine$state), fine$total, tolerance = 1e-12)
  expect_equal(Reduce(`+`, fine$kind), fine$total, tolerance = 1e-12)
  expect_equal(fine$raw$premium + fine$raw$bonus, fine$group, tolerance = 1e-12)
  # "waiting" is the only duration event, so its kind holds nothing else
  expect_equal(fine$kind$duration_event, fine$raw$waiting, tolerance = 1e-13)
  expect_equal(colSums(fine$total), fine$end, tolerance = 1e-12, ignore_attr = TRUE)
  half_years <- solve_views(0.5, list(total = view_total()))
  blocks <- apply(fine$total, 2, function(x) tapply(x, rep(1:6, each = 4), sum))
  expect_equal(unname(half_years$total), unname(blocks), tolerance = 1e-12)
  expect_stored(list(cashflows = fine), "edge-cashflows", "views_fine", parts = "cashflows")
  expect_stored(
    list(cashflows = half_years),
    "edge-cashflows",
    "views_half_years",
    parts = "cashflows"
  )
})

test_that("cashflow dependencies omit unused functions and retain competing exits", {
  withr::local_options(smkov.auto_r = FALSE)
  calls <- c(hazard = 0L, weight = 0L, event = 0L)
  test_scope <- environment()
  ss <- state_space(
    c("a", "side", "b", "paid", "closed", "unreachable"),
    c("a -> side", "a -> b", "side -> closed", "b -> paid", "b -> closed")
  )
  model <- build_model(
    ss,
    transitions = list(
      "a -> side" = 0.3,
      "a -> b" = 0.4,
      "side -> closed" = function(t, d, x) {
        test_scope$calls["hazard"] <- calls["hazard"] + 1L
        0.01 * (1 + t + d + x)
      },
      "b -> paid" = 0.2,
      "b -> closed" = 0.1
    )
  )
  cf <- cashflows(
    ss,
    cores = list(amount = function(d) 2 + d),
    ignored = cf_state_rate(
      side = cf_scaled("amount", weight = function(x) {
        test_scope$calls["weight"] <- calls["weight"] + 1L
        x
      })
    ),
    first = cf_transition_lump("b -> paid" = cf_scaled("amount", weight = 2)),
    ignored_event = cf_scheduled_event(
      when = function(x) {
        test_scope$calls["event"] <- calls["event"] + 1L
        x
      },
      side = 7
    ),
    second = cf_transition_lump("b -> paid" = cf_scaled("amount", weight = 3)),
    unreachable = cf_state_rate(unreachable = 1)
  )
  views <- list(
    stream = view_raw("first"),
    terminal = view_group(c("first", "second"), weight = 0.5, cumulate = TRUE),
    empty = view_raw("unreachable")
  )
  run <- function(probability = NULL, selected_views = views) {
    solve_model(
      model,
      "a",
      2,
      8,
      data = data.frame(x = c(1, 2)),
      record_interval = 0.5,
      cashflows = cf,
      views = selected_views,
      probability = probability
    )
  }
  selected <- run()
  expect_identical(unname(calls), c(0L, 0L, 0L))
  expect_true(all(selected$cashflows$stream > 0))
  with_probs <- run(prob_state())
  expect_gt(calls[["hazard"]], 0L)
  expect_identical(unname(calls[c("weight", "event")]), c(0L, 0L))
  reference <- run(prob_state(), c(views, list(raw = view_raw())))
  expect_true(all(calls > 0L))
  expect_identical(selected$states, reference$states)
  expect_equal(selected$cashflows, reference$cashflows[names(views)], tolerance = 1e-12)
  expect_equal(with_probs$cashflows, selected$cashflows, tolerance = 1e-12)

  before <- calls
  empty <- run(selected_views = list(v = view_raw("unreachable")))
  expect_identical(empty$cashflows$v, selected$cashflows$empty)
  expect_identical(calls, before)
  expect_error(
    run(selected_views = list(v = view_raw("unreachable", weight = function(t) Inf))),
    "non-finite values"
  )
})

test_that("asking for no views gives an empty cashflow list", {
  r <- solve_model(
    model_id(),
    "healthy",
    horizon = 1,
    steps_per_unit = 4,
    data = portfolio,
    cashflows = basic_cf(),
    views = list()
  )
  expect_identical(r$cashflows, list())
})

weight_people <- data.frame(age = c(40, 55, 40), male = c(0, 1, 1))

weight_truth <- function(t, age, male) exp(-1 - 0.02 * (age + t) + 0.3 * male)

solve_weighted <- function(weight, ..., data = weight_people) {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  solve_model(
    build_model(ss, transitions = list("alive -> dead" = 0.1)),
    "alive",
    horizon = 3,
    steps_per_unit = 12,
    data = data,
    record_interval = 1,
    cashflows = cashflows(ss, p = cf_state_rate(alive = 1000)),
    outputs = list(truth = view_total(weight = weight, cumulate = TRUE)),
    ...
  )
}

# The step midpoints are odd multiples of 1/24, so every one is a knot.
weight_table <- function(factor = 1) {
  knots <- expand.grid(t = seq(0, 3, 1 / 24), age = c(40, 55), male = c(0, 1))
  knots$value <- factor * weight_truth(knots$t, knots$age, knots$male)
  sm_table(knots, t = "t", by = c("age", "male"))
}

test_that("a view weight can be a table, a combinator or a fitted model", {
  plain <- solve_weighted(weight_truth)
  expect_stored(plain, "edge-cashflows", "model_weight", parts = "cashflows")
  train <- expand.grid(age = 40:60, male = c(0, 1))
  train$y <- weight_truth(0, train$age, train$male)
  fit <- stats::glm(y ~ age + male, family = stats::quasipoisson("log"), data = train)
  weights <- list(
    table = weight_table(),
    product = sm_product(
      function(age, male) exp(-1 - 0.02 * age + 0.3 * male),
      function(t) exp(-0.02 * t)
    ),
    loglinear = sm_loglinear(
      function(age, male) -1 - 0.02 * age + 0.3 * male,
      function(t) -0.02 * t
    ),
    sum = sm_sum(weight_truth, 0),
    translated = sm_r(weight_truth),
    predicted = sm_predict(fit, features = function(t, age, male) {
      data.frame(age = age + t, male = male)
    })
  )
  for (name in names(weights)) {
    r <- solve_weighted(weights[[name]])
    expect_equal(r$cashflows$truth, plain$cashflows$truth, tolerance = 1e-10, info = name)
  }
})

test_that("a view weight is tabulated, not evaluated in R", {
  local_report()
  # the weight is the only function of this model
  tiers <- function(r) sm_report(r)$table$tier
  people <- weight_people
  people[] <- lapply(people, as.integer)
  integer <- solve_weighted(weight_truth, data = people)
  expect_identical(tiers(integer), "A")
  expect_equal(
    integer$cashflows$truth,
    solve_weighted(weight_truth)$cashflows$truth,
    tolerance = 1e-12
  )
  # the R function parts of a combinator or of sm_r() are tabulated too
  weights <- list(
    loglinear = sm_loglinear(
      function(age, male) -1 - 0.02 * age + 0.3 * male,
      function(t) -0.02 * t
    ),
    sum = sm_sum(weight_truth, 0),
    translated = sm_r(weight_truth)
  )
  for (name in names(weights)) {
    found <- tiers(solve_weighted(weights[[name]]))
    expect_true(length(found) > 0L && all(found == "A"), info = name)
  }
})

test_that("an sm_glm fit weighs by the covariates it was fitted on", {
  train <- expand.grid(age = 40:60, male = c(0, 1))
  train$y <- weight_truth(0, train$age, train$male)
  fit <- sm_glm(y ~ age + male, family = stats::Gamma("log"), data = train)
  r <- solve_weighted(fit)
  expected <- solve_weighted(function(age, male) weight_truth(0, age, male))
  expect_equal(r$cashflows$truth, expected$cashflows$truth, tolerance = 1e-8)
})

test_that("table weights follow their values through every kind of solve", {
  once <- solve_weighted(weight_table())$cashflows$truth
  twice <- solve_weighted(weight_table(2))$cashflows$truth
  expect_equal(twice, 2 * once, tolerance = 1e-12)
  total <- solve_weighted(weight_table(), aggregate = TRUE)$cashflows$truth
  expect_equal(unname(total), sum(once), tolerance = 1e-12)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  prepared <- sm_prepare(
    build_model(ss, transitions = list("alive -> dead" = 0.1)),
    "alive",
    horizon = 3,
    steps_per_unit = 12,
    data = weight_people,
    record_interval = 1,
    cashflows = cashflows(ss, p = cf_state_rate(alive = 1000)),
    outputs = list(truth = view_total(weight = weight_table(), cumulate = TRUE))
  )
  again <- solve_model(prepared, data = weight_people)
  expect_equal(again$cashflows$truth, once, tolerance = 1e-12)
})

test_that("a view weight object cannot read duration or be anything else", {
  expect_error(
    solve_weighted(sm_product(function(d) exp(-d), function(t) exp(-t))),
    "cannot depend on `d`"
  )
  expect_error(view_total(weight = "a"), "a function or an sm_\\* object")
  expect_error(view_total(weight = list(1)), "a function or an sm_\\* object")
})

test_that("a compiled sm_cpp() function can weigh a view", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  compiled <- sm_cpp("exp(-1 - 0.02 * (age + t) + 0.3 * male)", data = c("age", "male"))
  expect_equal(
    solve_weighted(compiled)$cashflows$truth,
    solve_weighted(weight_truth)$cashflows$truth,
    tolerance = 1e-12
  )
})

test_that("table leaves tabulate logical data columns in tier A with exact reference parity", {
  withr::local_options(smkov.report = TRUE, smkov.auto_r = TRUE)
  people <- data.frame(age = c(40, 55, 40), male = c(FALSE, TRUE, TRUE))
  wt <- function(t, age, male) exp(-1 - 0.02 * (age + t) + 0.3 * ifelse(male, 1, 0))
  got <- solve_weighted(wt, data = people)
  ref <- withr::with_options(list(smkov.auto_r = FALSE), solve_weighted(wt, data = people))
  expect_equal(got$cashflows$truth, ref$cashflows$truth, tolerance = 1e-12)
  tab <- sm_report(got)$table
  wt_rows <- tab[grepl("weight", tab$leaf, ignore.case = TRUE), , drop = FALSE]
  expect_true(nrow(wt_rows) > 0L && all(wt_rows$tier == "A"))

  wt_not <- function(male) 1 + 0.5 * (!male)
  got_not <- solve_weighted(wt_not, data = people)
  ref_not <- withr::with_options(list(smkov.auto_r = FALSE), solve_weighted(wt_not, data = people))
  expect_equal(got_not$cashflows$truth, ref_not$cashflows$truth, tolerance = 1e-12)
})
