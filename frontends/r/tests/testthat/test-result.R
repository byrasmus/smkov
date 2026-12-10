# Tables, portfolio totals and summaries of a result, and discount weights.
# The numbers are checked against closed forms and against the result's own
# arrays element by element.

result_model <- function() {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  list(
    ss = ss,
    model = build_model(ss, transitions = list("alive -> dead" = function(age) 0.01 * (age - 40)))
  )
}

result_solve <- function(
  id = NULL,
  probability = prob_state(),
  weight = sm_discount(force = 0.03)
) {
  m <- result_model()
  cf <- cashflows(
    m$ss,
    pension = cf_state_rate(alive = function(age) 10 * age),
    death = cf_transition_lump("alive -> dead" = 1000)
  )
  solve_model(
    m$model,
    "alive",
    horizon = 4,
    steps_per_unit = 12,
    record_interval = 1,
    data = data.frame(age = c(50, 60, 70)),
    id = id,
    probability = probability,
    cashflows = cf,
    views = list(
      yearly = view_raw(),
      total = view_total(),
      pv = view_total(weight = weight, cumulate = TRUE),
      by_kind = view_by_kind(cumulate = TRUE)
    ),
    threads = 1
  )
}

test_that("sm_discount() gives the discount factors of a rate, a force and a curve", {
  t <- c(0, 0.5, 1, 7.25)
  expect_equal(sm_discount(0.03)(t), 1.03^(-t), tolerance = 1e-14)
  expect_equal(sm_discount(force = 0.03)(t), exp(-0.03 * t), tolerance = 1e-14)
  expect_equal(sm_discount(0.03, maturity = 5)(t), 1.03^(-t), tolerance = 1e-14)
  curve <- sm_discount(c(0.01, 0.02, 0.04), maturity = c(1, 2, 4))
  r <- c(0.01, 0.01, 0.01, 0.015, 0.02, 0.03, 0.04, 0.04)
  tt <- c(0, 0.5, 1, 1.5, 2, 3, 4, 10)
  expect_equal(curve(tt), (1 + r)^(-tt), tolerance = 1e-14)
  expect_equal(sm_discount(c(0.02, 0.03))(1.5), 1.025^(-1.5), tolerance = 1e-14)
})

test_that("sm_discount() rejects invalid rates and curves", {
  expect_error(sm_discount(), "exactly one of")
  expect_error(sm_discount(0.03, force = 0.03), "exactly one of")
  expect_error(sm_discount(NA_real_), "finite")
  expect_error(sm_discount("3%"), "finite")
  expect_error(sm_discount(-1), "greater than -1")
  expect_error(sm_discount(force = c(0.01, 0.02)), "single finite number")
  expect_error(sm_discount(force = 0.01, maturity = 1), "not to `force`")
  expect_error(sm_discount(c(0.01, 0.02), maturity = 1), "one per rate")
  expect_error(sm_discount(c(0.01, 0.02), maturity = c(2, 1)), "positive and increasing")
  expect_error(sm_discount(c(0.01, 0.02), maturity = c(0, 1)), "positive and increasing")
})

test_that("a discounted view matches the closed form and a hand-written weight", {
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, transitions = list("alive -> dead" = 0.02))
  cf <- cashflows(ss, annuity = cf_state_rate(alive = 1))
  run <- function(weight) {
    solve_model(
      model,
      "alive",
      horizon = 10,
      steps_per_unit = 12,
      probability = NULL,
      cashflows = cf,
      views = list(pv = view_total(weight = weight, cumulate = TRUE)),
      threads = 1
    )$cashflows$pv
  }
  delta <- log(1.03)
  # integral of exp(-(mu + delta) t) over [0, 10]; midpoint error is O(h^2)
  exact <- (1 - exp(-(0.02 + delta) * 10)) / (0.02 + delta)
  expect_equal(run(sm_discount(0.03)), exact, tolerance = 1e-6)
  expect_equal(run(sm_discount(0.03)), run(function(t) exp(-log1p(0.03) * t)), tolerance = 1e-14)
  # a flat curve is the constant rate
  expect_equal(run(sm_discount(c(0.03, 0.03, 0.03))), run(sm_discount(0.03)), tolerance = 1e-14)
  expect_equal(
    run(sm_discount(c(0.02, 0.04), maturity = c(1, 3))),
    run(function(t) (1 + pmin(pmax(0.02 + 0.01 * (t - 1), 0.02), 0.04))^(-t)),
    tolerance = 1e-12
  )
  expect_stored(
    list(cashflows = list(pv = run(sm_discount(0.03)))),
    "result",
    "pv_flat",
    parts = "cashflows"
  )
  expect_stored(
    list(cashflows = list(pv = run(sm_discount(c(0.02, 0.04), maturity = c(1, 3))))),
    "result",
    "pv_curve",
    parts = "cashflows"
  )
})

test_that("discount weights hold their numbers in their code, so they can be compiled", {
  # a function reading a number from its environment is evaluated in R
  # (tier C in sm_report()); one with literals is planned like any other
  v <- sm_discount(c(0.01, 0.02, 0.02, 0.03))
  expect_identical(environment(v), baseenv())
  expect_identical(
    all.names(body(v)),
    c(
      "exp",
      "*",
      "-",
      "t",
      "log1p",
      "+",
      "+",
      "*",
      "-",
      "pmin",
      "pmax",
      "t",
      "*",
      "-",
      "pmin",
      "pmax",
      "t"
    )
  )
  expect_identical(sm_discount(0.03), sm_discount(0.03))
  # an integer force is written as a double literal
  expect_true(is.double(body(sm_discount(force = 1L))[[2L]][[2L]]))
  expect_identical(sm_discount(force = 1L), sm_discount(force = 1))
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_compiled()
  withr::local_options(smkov.report = TRUE)
  local_test_cache()
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  m <- build_model(
    ss,
    transitions = list("alive -> dead" = function(t, age) 0.001 * exp(0.08 * (age + t - 40)))
  )
  cf <- cashflows(ss, annuity = cf_state_rate(alive = 1))
  for (w in list(sm_discount(0.03), v)) {
    res <- solve_model(
      m,
      "alive",
      3,
      4,
      data = data.frame(age = c(40, 50)),
      probability = NULL,
      cashflows = cf,
      views = list(pv = view_total(weight = w, cumulate = TRUE))
    )
    tab <- sm_report(res)$table
    expect_identical(tab$tier[tab$leaf == "Weight of view 'pv'"], "A")
    expect_identical(tab$code[tab$leaf == "Weight of view 'pv'"], "")
  }
})

test_that("identifiers must name each individual uniquely", {
  # as.data.frame() and dimnames look individuals up by `id`; a repeated or
  # missing identifier merged two individuals into one table entry.
  m <- result_model()
  data <- data.frame(age = c(50, 60))
  for (id in list(c("a", "a"), c("a", NA), c("a", ""), list("a", "b"), c(1, 1))) {
    expect_error(
      solve_model(m$model, "alive", 1, 1, data = data, id = id, threads = 1),
      "`id` must be a vector of unique, non-missing, non-empty identifiers"
    )
    expect_error(
      sm_check(m$model, "alive", 1, 1, data = data, id = id),
      "`id` must be a vector of unique"
    )
  }
  r <- solve_model(m$model, "alive", 1, 1, data = data, id = factor(c("x", "y")), threads = 1)
  expect_identical(dimnames(r$probability)[[2L]], c("x", "y"))
})

test_that("as.data.frame() keeps its probability table by default", {
  r <- result_solve(id = c("a", "b", "c"))
  df <- as.data.frame(r)
  expect_named(df, c("time", "id", "state", "probability"))
  expect_equal(
    df$probability[df$time == 2 & df$id == "b" & df$state == "dead"],
    unname(r$probability[3, "b", "dead"])
  )
  expect_stored(r, "result", "pension")
})

test_that("as.data.frame() gives cashflows per individual and per portfolio", {
  r <- result_solve(id = c("a", "b", "c"))
  df <- as.data.frame(r, what = "cashflows")
  expect_named(df, c("view", "component", "from", "to", "id", "value"))
  # every streamed value in its place
  y <- df[df$view == "yearly" & df$component == "pension", ]
  expect_equal(y$value, as.vector(r$cashflows$yearly$pension), tolerance = 0)
  expect_equal(y$from[y$id == "c"], 0:3)
  expect_equal(y$to[y$id == "c"], 1:4)
  expect_equal(y$value[y$id == "b" & y$to == 3], unname(r$cashflows$yearly$pension["3", "b"]))
  tot <- df[df$view == "total", ]
  expect_equal(unique(tot$component), "total")
  expect_equal(tot$value, as.vector(r$cashflows$total), tolerance = 0)
  # cumulated views cover the whole horizon
  pv <- df[df$view == "pv", ]
  expect_equal(pv$value, unname(r$cashflows$pv), tolerance = 0)
  expect_true(all(pv$from == 0 & pv$to == 4))
  expect_setequal(df$component[df$view == "by_kind"], names(r$cashflows$by_kind))

  w <- c(2, 0.5, 10)
  port <- as.data.frame(r, what = "cashflows", view = c("yearly", "pv"), weights = w)
  expect_named(port, c("view", "component", "from", "to", "value"))
  expect_equal(
    port$value[port$view == "yearly" & port$component == "death"],
    as.vector(r$cashflows$yearly$death %*% w),
    tolerance = 1e-14
  )
  expect_equal(port$value[port$view == "pv"], sum(r$cashflows$pv * w), tolerance = 1e-14)
  plain <- as.data.frame(r, what = "cashflows", view = "total", portfolio = TRUE)
  expect_equal(plain$value, unname(colSums(t(r$cashflows$total))), tolerance = 1e-14)
  # weights without summing scale each individual's rows
  scaled <- as.data.frame(r, what = "cashflows", view = "total", portfolio = FALSE, weights = w)
  expect_equal(scaled$value, as.vector(sweep(r$cashflows$total, 2L, w, `*`)), tolerance = 1e-14)
})

test_that("portfolio probabilities are expected numbers in each state", {
  r <- result_solve()
  w <- c(1, 2, 3)
  df <- as.data.frame(r, weights = w)
  expect_named(df, c("time", "state", "expected"))
  by_time <- as.vector(tapply(df$expected, df$time, sum))
  expect_equal(by_time, rep(6, 5), tolerance = 1e-12)
  expect_equal(
    df$expected[df$time == 4 & df$state == "dead"],
    sum(r$probability[5, , "dead"] * w),
    tolerance = 1e-14
  )
  ids <- as.data.frame(r)$id
  expect_equal(unique(ids), 1:3)
})

test_that("cumulated cashflow tables use the exact projection horizons", {
  ss <- state_space("alive", NULL)
  model <- build_model(ss)
  cf <- cashflows(ss, payment = cf_state_rate(alive = 2))
  run <- function(aggregate = FALSE) {
    solve_model(
      model,
      "alive",
      horizon = c(0.5, 1.5),
      steps_per_unit = 2,
      record_interval = 1,
      probability = NULL,
      cashflows = cf,
      views = list(total = view_total(cumulate = TRUE)),
      aggregate = aggregate
    )
  }
  result <- run()
  individual <- as.data.frame(result)
  expect_equal(individual$to, c(0.5, 1.5))
  expect_equal(individual$value, c(1, 3))

  portfolio <- as.data.frame(result, portfolio = TRUE)
  aggregated <- as.data.frame(run(aggregate = TRUE))
  expect_equal(portfolio$to, 1.5)
  expect_equal(portfolio$value, 4)
  expect_equal(aggregated$to, portfolio$to)
  expect_equal(aggregated$value, portfolio$value)
})

test_that("summary() sums the portfolio and prints it", {
  r <- result_solve()
  w <- c(1, 2, 3)
  s <- summary(r, weights = w)
  expect_s3_class(s, "sm_result_summary")
  expect_equal(s$individuals, 3L)
  expect_equal(s$weight, 6)
  expect_equal(unname(s$occupancy[, "alive"] + s$occupancy[, "dead"]), rep(6, 5), tolerance = 1e-12)
  row <- s$cashflows$view == "yearly" & s$cashflows$component == "pension"
  expect_equal(s$cashflows$total[row], sum(r$cashflows$yearly$pension %*% w), tolerance = 1e-12)
  expect_equal(s$cashflows$type[s$cashflows$view == "pv"], "cumulated")
  # a streamed total and the cumulated sums of its components agree
  expect_equal(
    s$cashflows$total[s$cashflows$view == "total"],
    sum(s$cashflows$total[s$cashflows$view == "by_kind"]),
    tolerance = 1e-12
  )
  expect_output(print(s), "total weight 6")
  expect_output(print(s), "Expected number in each state")
  expect_output(print(summary(r)), "3 individuals, 2 states, horizon 4")
})

test_that("print() names each view's shape and components", {
  r <- result_solve()
  expect_output(
    print(r),
    "yearly: streamed [4 intervals x 3 individuals]: pension, death",
    fixed = TRUE
  )
  expect_output(print(r), "pv: cumulated [3 individuals]", fixed = TRUE)
})

test_that("tables and summaries work without probabilities", {
  r <- result_solve(probability = NULL)
  df <- as.data.frame(r)
  expect_true("view" %in% names(df))
  s <- summary(r)
  expect_null(s$occupancy)
  expect_equal(s$individuals, 3L)
})

test_that("tables and summaries reject wrong use", {
  r <- result_solve()
  expect_error(as.data.frame(r, what = "money"), "\"probability\" or \"cashflows\"")
  expect_error(as.data.frame(r, what = "cashflows", view = "nope"), "Unknown view 'nope'")
  expect_error(as.data.frame(r, view = "pv"), "with `what = \"cashflows\"`")
  expect_error(as.data.frame(r, weights = c(1, 2)), "one number per individual \\(3\\)")
  expect_error(summary(r, weights = c(1, NA, 3)), "finite")
  expect_error(as.data.frame(r, portfolio = NA), "TRUE or FALSE")
  m <- result_model()
  bare <- solve_model(m$model, "alive", 1, 4, data = data.frame(age = 50), threads = 1)
  expect_error(as.data.frame(bare, what = "cashflows"), "no cashflows")
  dens <- solve_model(
    m$model,
    "alive",
    1,
    4,
    data = data.frame(age = 50),
    probability = prob_density(),
    threads = 1
  )
  expect_error(as.data.frame(dens), "probability array")
  expect_null(summary(dens)$occupancy)
})

test_that("as.data.frame() filters match subset() for probabilities and cashflows", {
  r <- result_solve(id = c("a", "b", "c"))
  full_p <- as.data.frame(r)
  sel_p <- as.data.frame(r, time = c(4, 2), state = "dead", id = c("c", "a"))
  ref_p <- full_p[full_p$time %in% c(2, 4) & full_p$state == "dead" & full_p$id %in% c("a", "c"), ]
  rownames(ref_p) <- NULL
  expect_identical(sel_p, ref_p)

  # Weighted portfolio probability filter.
  w <- c(2, 5, 10)
  port_p <- as.data.frame(r, weights = w)
  sel_port_p <- as.data.frame(r, time = 3, state = "dead", weights = w)
  ref_port_p <- port_p[port_p$time == 3 & port_p$state == "dead", ]
  rownames(ref_port_p) <- NULL
  expect_equal(sel_port_p, ref_port_p, tolerance = 1e-14)

  # Cashflows: view, component, id, from/to window, and weights.
  full_c <- as.data.frame(r, what = "cashflows")
  sel_c <- as.data.frame(
    r,
    what = "cashflows",
    view = "yearly",
    component = "pension",
    id = "b",
    from = 1,
    to = 3
  )
  ref_c <- full_c[
    full_c$view == "yearly" &
      full_c$component == "pension" &
      full_c$id == "b" &
      full_c$from >= 1 &
      full_c$to <= 3,
  ]
  rownames(ref_c) <- NULL
  expect_identical(sel_c, ref_c)

  port_c <- as.data.frame(r, what = "cashflows", view = "yearly", weights = w)
  sel_port_c <- as.data.frame(
    r,
    what = "cashflows",
    view = "yearly",
    component = "death",
    from = 1,
    to = 3,
    weights = w
  )
  ref_port_c <- port_c[port_c$component == "death" & port_c$from >= 1 & port_c$to <= 3, ]
  rownames(ref_port_c) <- NULL
  expect_equal(sel_port_c, ref_port_c, tolerance = 1e-14)

  # Grid-snap matching on non-binary steps (0.1 * 3 vs 0.3).
  m <- result_model()
  cf <- cashflows(m$ss, p = cf_state_rate(alive = 100))
  dec <- solve_model(
    m$model,
    "alive",
    horizon = 0.5,
    steps_per_unit = 10,
    record_interval = 0.1,
    data = data.frame(age = 50),
    cashflows = cf,
    views = list(y = view_raw()),
    threads = 1
  )
  expect_identical(
    as.data.frame(dec, time = 0.3),
    as.data.frame(dec, time = 0.1 * 3)
  )
  expect_identical(
    as.data.frame(dec, what = "cashflows", from = 0.3, to = 0.4),
    as.data.frame(dec, what = "cashflows", from = 0.1 * 3, to = 0.4)
  )
  expect_equal(
    as.data.frame(dec, what = "cashflows", from = 0.1 * 3, to = 0.4)$from,
    0.3,
    tolerance = 1e-15
  )

  # Misplaced or invalid filters fail clearly.
  expect_error(as.data.frame(r, from = 1), "use `time` for probabilities")
  expect_error(as.data.frame(r, component = "pension"), "what = \"cashflows\"")
  expect_error(as.data.frame(r, what = "cashflows", time = 1), "use `from` and `to`")
  expect_error(as.data.frame(r, what = "cashflows", state = "dead"), "what = \"probability\"")
  expect_error(as.data.frame(r, what = "cashflows", component = "nope"), "Unknown component 'nope'")
  expect_error(as.data.frame(r, what = "cashflows", from = 3, to = 1), "less than or equal")
  expect_error(as.data.frame(r, state = "nope"), "Unknown state 'nope'")
  expect_error(as.data.frame(r, id = "nope"), "Unknown `id` 'nope'")
})

test_that("plot() draws the numbers summary() and the result hold", {
  r <- result_solve(id = c("p1", "p2", "p3"))
  path <- withr::local_tempfile(fileext = ".pdf")
  grDevices::pdf(path)
  withr::defer(grDevices::dev.off())
  occ <- plot(r)
  expect_equal(unname(occ), unname(summary(r)$occupancy))
  one <- plot(r, individual = "p2")
  expect_equal(unname(one), unname(r$probability[, 2, ]))
  pay <- plot(r, what = "cashflows", view = "yearly", weights = c(1, 2, 3))
  expect_equal(
    unname(pay[, "pension"]),
    unname(as.vector(r$cashflows$yearly$pension %*% c(1, 2, 3)))
  )
  expect_error(plot(r, what = "cashflows", view = "pv"), "cumulated")
  expect_error(plot(r, individual = 4), "position")
  expect_error(plot(r, individual = 1, weights = 2), "portfolio")
})
