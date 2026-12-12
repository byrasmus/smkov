# Formula views and tables: what a formula adds, which names it may use, which
# expressions are refused and what a table returns.

formula_states <- function() {
  state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
  )
}

formula_model <- function() {
  build_model(
    formula_states(),
    transitions = list(
      "healthy -> disabled" = function(t, age) 0.001 + exp(-9 + 0.07 * (age + t)),
      "healthy -> dead" = function(t, age) 0.0005 + exp(-10 + 0.09 * (age + t)),
      "disabled -> dead" = function(d) 0.03 + 0.05 * exp(-d)
    )
  )
}

formula_flows <- function() {
  cashflows(
    formula_states(),
    disability = cf_state_rate(disabled = 100000),
    death_active = cf_transition_lump("healthy -> dead" = 500000),
    death_disabled = cf_transition_lump("disabled -> dead" = 250000),
    premium = cf_state_rate(healthy = -1200)
  )
}

formula_people <- data.frame(age = c(35, 50))

formula_arguments <- function(horizon = 10) {
  list(
    formula_model(),
    "healthy",
    horizon = horizon,
    steps_per_unit = 12,
    data = formula_people,
    record_interval = 1,
    cashflows = formula_flows()
  )
}

solve_formulas <- function(..., horizon = 10) {
  do.call(solve_model, c(formula_arguments(horizon), list(...)))
}

deaths <- c("death_active", "death_disabled")
insured <- c("disability", deaths)

test_that("a formula output adds components and the formulas above it", {
  r <- solve_formulas(
    outputs = list(
      occupancy = prob_state(),
      death = ~ death_active + death_disabled,
      benefits = ~ disability + death,
      net = ~ (benefits) + premium,
      death_pv = view_pv(0.02, members = ~death),
      raw = view_raw(cumulate = TRUE)
    )
  )
  spelled <- solve_formulas(
    outputs = list(
      occupancy = prob_state(),
      death = view_group(deaths),
      benefits = view_group(insured),
      net = view_group(c(insured, "premium")),
      death_pv = view_pv(0.02, members = deaths),
      raw = view_raw(cumulate = TRUE)
    )
  )
  expect_identical(r$outputs, spelled$outputs)
  expect_equal(
    unname(colSums(r$outputs$net)),
    unname(Reduce(`+`, r$outputs$raw)),
    tolerance = 1e-12
  )
  expect_stored(r, "view-formula", "formulas")
})

test_that("a formula in a variable is expanded and not returned on its own", {
  paid <- ~ disability + death_active
  everything <- ~ paid + death_disabled
  premium <- "an R variable named like a component is ignored"
  r <- solve_formulas(outputs = list(net = ~ everything + premium))
  expect_named(r$outputs, "net")
  expect_identical(
    r$cashflows$net,
    solve_formulas(views = list(net = view_group(c(insured, "premium"))))$cashflows$net
  )
})

test_that("the plan follows the components a formula names, not its text", {
  paid <- ~disability
  first <- solve_formulas(views = list(v = ~paid))$cashflows$v
  paid <- ~premium
  second <- solve_formulas(views = list(v = ~paid))$cashflows$v
  expect_lt(max(second), 0)
  expect_gt(min(first), 0)
})

test_that("preflight, prepared, aggregated and portfolio solves take formulas", {
  views <- list(death = ~ death_active + death_disabled, pv = view_pv(0.02, members = ~death))
  spelled <- list(death = view_group(deaths), pv = view_pv(0.02, members = deaths))
  direct <- solve_formulas(views = spelled)
  checked <- do.call(sm_check, c(formula_arguments(), list(outputs = views)))
  expect_identical(checked$outputs$output, names(views))
  prepared <- do.call(sm_prepare, c(formula_arguments(), list(outputs = views)))
  expect_equal(
    solve_model(prepared, data = formula_people)$outputs,
    direct$cashflows,
    tolerance = 1e-12
  )
  total <- solve_formulas(views = views, aggregate = TRUE, weights = c(2, 3))
  expect_equal(
    unname(total$cashflows$pv),
    sum(c(2, 3) * direct$cashflows$pv),
    tolerance = 1e-12
  )
  expect_equal(
    solve_formulas(views = views, horizon = c(10, 5))$cashflows,
    solve_formulas(views = spelled, horizon = c(10, 5))$cashflows,
    tolerance = 1e-12
  )
})

test_that("a formula supports linear combinations with signs and scalar factors", {
  r <- solve_formulas(
    outputs = list(
      raw = view_raw(),
      raw_pv = view_raw(weight = sm_discount(0.02), cumulate = TRUE),
      benefits = ~ disability + death_active + death_disabled,
      net = ~ benefits - premium,
      neg = ~ -premium,
      scaled = ~ 0.5 * benefits - 2 * premium,
      divided = ~ (disability - premium) / 4,
      combined = ~ disability + disability - 0.5 * disability,
      cancel = ~ disability - disability,
      net_pv = view_pv(0.02, members = ~ benefits - 1.5 * premium),
      tbl = view_table(
        b = ~ disability + death_active,
        net = ~ b - premium,
        half = ~ 0.5 * (b - premium)
      )
    )
  )
  raw <- r$cashflows$raw
  benefits <- raw$disability + raw$death_active + raw$death_disabled
  expect_equal(r$outputs$net, benefits - raw$premium, tolerance = 1e-12)
  expect_equal(r$outputs$neg, -raw$premium, tolerance = 1e-12)
  expect_equal(r$outputs$scaled, 0.5 * benefits - 2 * raw$premium, tolerance = 1e-12)
  expect_equal(r$outputs$divided, (raw$disability - raw$premium) / 4, tolerance = 1e-12)
  expect_equal(r$outputs$combined, 1.5 * raw$disability, tolerance = 1e-12)
  expect_equal(r$outputs$cancel, 0 * raw$disability, tolerance = 1e-12)
  rpv <- r$cashflows$raw_pv
  expect_equal(
    r$outputs$net_pv,
    (rpv$disability + rpv$death_active + rpv$death_disabled) - 1.5 * rpv$premium,
    tolerance = 1e-12
  )
  expect_equal(
    r$cashflows$tbl$net,
    raw$disability + raw$death_active - raw$premium,
    tolerance = 1e-12
  )
  expect_equal(
    r$cashflows$tbl$half,
    0.5 * (raw$disability + raw$death_active - raw$premium),
    tolerance = 1e-12
  )
})

test_that("a formula refuses non-linear expressions, bad divisors and unknown names", {
  refused <- function(formula, message) {
    expect_error(solve_formulas(outputs = list(net = formula)), message)
  }
  refused(~ disability + 1, "contains `1`")
  refused(~ disability * premium, "linearly")
  refused(~ 1 / disability, "linearly")
  refused(~ disability / 0, "divides by zero")
  refused(~ pmax(disability, 0), "linearly")
  refused(~ stop("evaluated"), "linearly")
  refused(y ~ disability, "must be one-sided")
  refused(~dissability, "'dissability', which is not a component or a formula. Components:")
  loop <- ~ loop + premium
  refused(~loop, "formula 'loop' refers to itself")
})

test_that("a formula refuses later outputs, view outputs and ambiguous names", {
  refused <- function(outputs, message) {
    expect_error(solve_formulas(outputs = outputs), message)
  }
  refused(list(net = ~benefits, benefits = ~disability), "not a formula above it")
  refused(list(pv = view_pv(0.02), net = ~pv), "not a formula above it")
  refused(list(net = ~net), "not a formula above it")
  refused(list(premium = ~disability, net = ~premium), "both a component and a formula")
  premium <- ~disability
  refused(list(net = ~premium), "both a component and a formula")
  # an output may be named like a component as long as no formula has to choose
  named <- solve_formulas(outputs = list(premium = view_pv(0.02, members = "premium")))
  expect_length(named$outputs$premium, 2L)
  expect_error(view_group(1), "or be a formula")
})

yearly_table <- function(...) {
  view_table(
    deaths = ~ death_active + death_disabled,
    benefits = ~ disability + deaths,
    net = ~ benefits + premium,
    ...
  )
}

test_that("a table sums each column, building on the columns before it", {
  r <- solve_formulas(
    outputs = list(
      occupancy = prob_state(),
      yearly = yearly_table(keep = c("benefits", "net")),
      pv = yearly_table(
        weight = function(t) (1 + 0.02)^(-t),
        cumulate = TRUE,
        keep = c("benefits", "net")
      ),
      alone = view_group(c(insured, "premium"))
    )
  )
  yearly <- r$cashflows$yearly
  pv <- r$cashflows$pv
  expect_identical(yearly$net, r$cashflows$alone)
  expect_stored(
    list(
      states = r$states,
      probability = r$probability,
      cashflows = list(
        benefits = yearly$benefits,
        pv_benefits = pv$benefits,
        net = yearly$net,
        pv_net = pv$net
      )
    ),
    "view-formula",
    "tables"
  )

  table <- r$outputs$yearly
  expect_s3_class(table, "data.frame")
  expect_named(table, c("id", "from", "to", "benefits", "net"))
  expect_identical(table$id, rep(1:2, each = 10L))
  expect_equal(table$from, rep(0:9, 2))
  expect_equal(table$to, rep(1:10, 2))
  expect_identical(table$net, as.vector(unname(yearly$net)))
  expect_identical(table$benefits[11:20], unname(yearly$benefits[, 2L]))
  expect_named(r$outputs$pv, c("id", "benefits", "net"))
  expect_identical(r$outputs$pv$net, unname(pv$net))
})

test_that("keep chooses and orders the columns, and only those are planned", {
  r <- solve_formulas(
    outputs = list(all = yearly_table(), some = yearly_table(keep = c("net", "deaths")))
  )
  expect_named(r$cashflows$all, c("deaths", "benefits", "net"))
  expect_named(r$cashflows$some, c("net", "deaths"))
  expect_identical(r$cashflows$some$net, r$cashflows$all$net)
  expect_named(r$outputs$some, c("id", "from", "to", "net", "deaths"))
  checked <- do.call(
    sm_check,
    c(formula_arguments(), list(outputs = list(some = yearly_table(keep = "net"))))
  )
  expect_match(checked$outputs$shape, "^streamed: 1 x ")
})

test_that("table columns name components, earlier columns and formulas above", {
  paid <- ~disability
  r <- solve_formulas(
    outputs = list(
      deaths = ~ death_active + death_disabled,
      tab = view_table(
        premium = ~premium,
        benefits = ~ paid + deaths,
        net = ~ benefits + premium,
        cumulate = TRUE
      ),
      spelled = view_group(c(insured, "premium"), cumulate = TRUE)
    )
  )
  expect_identical(r$cashflows$tab$net, r$cashflows$spelled)
  expect_lt(max(r$outputs$tab$premium), 0)
})

test_that("tables work prepared, aggregated, per policy horizon and through views", {
  outputs <- list(tab = yearly_table(keep = "net"))
  direct <- solve_formulas(outputs = outputs, id = c("anna", "bo"))
  expect_identical(unique(direct$outputs$tab$id), c("anna", "bo"))
  prepared <- do.call(sm_prepare, c(formula_arguments(), list(outputs = outputs)))
  again <- solve_model(prepared, data = formula_people, id = c("anna", "bo"))
  expect_equal(again$outputs$tab, direct$outputs$tab, tolerance = 1e-12)
  total <- solve_formulas(outputs = outputs, aggregate = TRUE, weights = c(2, 3))
  expect_named(total$outputs$tab, c("from", "to", "net"))
  expect_equal(
    total$outputs$tab$net,
    as.vector(direct$cashflows$tab$net %*% c(2, 3)),
    tolerance = 1e-12
  )
  plain <- list(net = view_group(c(insured, "premium")))
  mixed <- solve_formulas(outputs = outputs, horizon = c(10, 5))
  alone <- solve_formulas(outputs = plain, horizon = c(10, 5))
  expect_identical(mixed$outputs$tab$net, as.vector(unname(alone$outputs$net)))
  listed <- solve_formulas(views = outputs)
  expect_named(listed$cashflows$tab, "net")
  long <- as.data.frame(direct, what = "cashflows", view = "tab")
  expect_identical(unique(long$component), "net")
})

test_that("table declarations and columns are validated", {
  expect_error(view_table(), "needs named columns")
  expect_error(view_table(~disability), "needs named columns")
  expect_error(view_table(~disability, from = ~premium), "needs named columns")
  expect_error(view_table(a = ~disability, a = ~premium), "two columns named 'a'")
  expect_error(view_table(a = "disability"), "column 'a' must be a formula")
  expect_error(view_table(a = ~disability, keep = "b"), "'b', which is not a column. Columns: a")
  expect_error(view_table(a = ~disability, keep = character()), "must name columns")
  expect_error(view_table(a = ~disability, from = 3, to = 1), "less than or equal")
  expect_error(view_table(a = ~disability, cumulate = TRUE, from = 1), "streamed views")
  expect_error(view_raw(from = 1), "set `as_df = TRUE`")
  expect_error(view_pv(0.03, id = 1), "set `as_df = TRUE`")
  expect_error(
    solve_formulas(views = list(t = view_table(a = ~disability, from = 1))),
    "only `outputs` returns"
  )
  refused <- function(outputs, message) {
    expect_error(solve_formulas(outputs = outputs), message)
  }
  refused(
    list(t = view_table(a = ~b, b = ~disability)),
    "Column 'a' of output 't' names column 'b', which does not come before it"
  )
  refused(list(t = view_table(a = ~a)), "names column 'a'")
  refused(
    list(t = view_table(premium = ~disability, b = ~premium)),
    "both a component and a formula"
  )
  refused(list(t = view_table(a = ~ disability * premium)), "linearly")
  refused(list(t = view_table(a = ~ disability / 0)), "divides by zero")
  refused(list(t = view_table(a = ~disability), u = ~t), "not a formula above it")
  # a column left out is still checked
  refused(list(t = view_table(a = ~nothing, b = ~disability, keep = "b")), "'nothing'")
})

test_that("as_df returns any view as a data frame and keeps the arrays", {
  views <- function(as_df) {
    list(
      net = view_group(~ disability + premium, as_df = as_df),
      parts = view_raw(cumulate = TRUE, as_df = as_df),
      one = view_raw("premium", as_df = as_df),
      states = view_by_state(cumulate = TRUE, as_df = as_df),
      kinds = view_by_kind(cumulate = TRUE, as_df = as_df),
      total = view_total(as_df = as_df),
      pv = view_pv(0.02, as_df = as_df),
      death = view_pv(0.02, members = "death_active", as_df = as_df)
    )
  }
  framed <- solve_formulas(outputs = views(TRUE))
  arrays <- solve_formulas(outputs = views(FALSE))
  expect_identical(framed$cashflows, arrays$cashflows)
  expect_named(framed$outputs$net, c("id", "from", "to", "net"))
  expect_identical(framed$outputs$net$net, as.vector(unname(arrays$outputs$net)))
  expect_named(framed$outputs$parts, c("id", insured, "premium"))
  expect_identical(framed$outputs$parts$premium, unname(arrays$outputs$parts$premium))
  expect_named(framed$outputs$one, c("id", "from", "to", "one"))
  expect_named(framed$outputs$states, c("id", "healthy", "disabled", "dead"))
  expect_identical(names(framed$outputs$kinds)[1L], "id")
  expect_named(framed$outputs$total, c("id", "from", "to", "total"))
  expect_identical(framed$outputs$pv$pv, unname(arrays$outputs$pv))
  expect_identical(framed$outputs$death$id, 1:2)
  listed <- solve_formulas(views = list(parts = view_raw(as_df = TRUE)))
  expect_named(listed$cashflows$parts, c(insured, "premium"))
})

test_that("as_df is checked before solving", {
  expect_error(view_total(as_df = NA), "`as_df` must be TRUE or FALSE")
  expect_error(
    solve_formulas(outputs = list(from = view_total(as_df = TRUE))),
    "Output 'from' would have two columns named 'from'"
  )
  expect_length(solve_formulas(outputs = list(from = view_total(cumulate = TRUE)))$outputs$from, 2L)
  framed <- function(...) solve_formulas(outputs = list(t = view_table(...)), horizon = 2)$outputs$t
  expect_error(framed(id = ~disability), "Output 't' would have two columns named 'id'")
  expect_error(framed(to = ~disability), "Output 't' would have two columns named 'to'")
  # a cumulated frame has no interval keys, and a column left out is not returned
  expect_named(framed(from = ~disability, cumulate = TRUE), c("id", "from"))
  expect_named(framed(id = ~disability, a = ~ id + premium, keep = "a"), c("id", "from", "to", "a"))
})

test_that("a view frame has a row per individual and interval, in that order", {
  r <- solve_formulas(
    outputs = list(
      net = ~ disability + premium,
      f = view_group(~ disability + premium, as_df = TRUE)
    ),
    id = c("a", "b"),
    horizon = 3
  )
  f <- r$outputs$f
  expect_s3_class(f, "data.frame")
  expect_identical(nrow(f), 6L)
  expect_identical(f$id, rep(c("a", "b"), each = 3L))
  expect_identical(f$from, rep(c(0, 1, 2), times = 2L))
  expect_identical(f$to, rep(c(1, 2, 3), times = 2L))
  expect_identical(f$f, as.vector(unname(r$outputs$net)))
  expect_identical(r$cashflows$f, r$outputs$net)
})

test_that("the plan follows the columns of a table, not their names", {
  solve_column <- function(formula) {
    solve_formulas(views = list(t = view_table(a = formula)))$cashflows$t$a
  }
  expect_gt(min(solve_column(~disability)), 0)
  expect_lt(max(solve_column(~premium)), 0)
  expect_gt(min(solve_column(~disability)), 0)
})

test_that("view_table() and view_*(as_df = TRUE) filter by from, to and id without re-planning", {
  withr::local_options(smkov.device = "cpu")
  ids <- c("p1", "p2")
  full <- solve_formulas(
    outputs = list(
      tab = view_table(benefits = ~ disability + death_active, net = ~ benefits + premium),
      pv = view_pv(0.03, as_df = TRUE)
    ),
    horizon = 4,
    id = ids
  )
  filtered <- solve_formulas(
    outputs = list(
      tab = view_table(
        benefits = ~ disability + death_active,
        net = ~ benefits + premium,
        from = 1,
        to = 3,
        id = "p2"
      ),
      pv = view_pv(0.03, as_df = TRUE, id = "p2")
    ),
    horizon = 4,
    id = ids
  )
  ref_tab <- full$outputs$tab[
    full$outputs$tab$from >= 1 & full$outputs$tab$to <= 3 & full$outputs$tab$id == "p2",
  ]
  rownames(ref_tab) <- NULL
  expect_identical(filtered$outputs$tab, ref_tab)

  ref_pv <- full$outputs$pv[full$outputs$pv$id == "p2", ]
  rownames(ref_pv) <- NULL
  expect_identical(filtered$outputs$pv, ref_pv)

  # Underlying arrays are still kept in full.
  expect_identical(filtered$cashflows$tab, full$cashflows$tab)

  # Plan cache is reused across different view filters.
  old_plans <- .sm_env$plans
  withr::defer(.sm_env$plans <- old_plans)
  .sm_env$plans <- list()
  solve_formulas(outputs = list(tab = view_table(a = ~disability)), horizon = 3)
  planned <- length(.sm_env$plans)
  solve_formulas(
    outputs = list(tab = view_table(a = ~disability, from = 1, to = 2, id = 1)),
    horizon = 3
  )
  expect_length(.sm_env$plans, planned)

  # sm_prepare() preserves view filters.
  prep <- sm_prepare(
    formula_model(),
    "healthy",
    horizon = 4,
    steps_per_unit = 4,
    record_interval = 1,
    data = data.frame(age = c(40, 50, 60)),
    cashflows = formula_flows(),
    threads = 1,
    outputs = list(
      tab = view_table(
        benefits = ~ disability + death_active,
        net = ~ benefits + premium,
        from = 1,
        to = 3,
        id = 2
      )
    )
  )
  p_res <- solve_model(prep, data = data.frame(age = c(40, 50, 60)))$outputs$tab
  expect_identical(unique(p_res$id), 2L)
  expect_identical(p_res$from, c(1, 2))
  expect_identical(p_res$to, c(2, 3))
})
