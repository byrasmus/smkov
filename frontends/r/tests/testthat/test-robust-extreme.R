# Extreme robustness, compiler-contract, and parity tests:
# - 20-state Danish-FSA-inspired semi-Markov model over 40 years x 12 steps/yr (480 steps)
# - O(1) runtime table references (sm_lookup, sm_interp, tbl[idx], mat[i, j], mat[cbind(i, j)])
# - Direct vs runtime table lookup vs split-expression element-wise parity per stream & profile
# - A -> B -> A prepared plan reuse against fresh plans + explicit dimension/static rejection
# Lookup edge cases, fallback guard and GPU parity live in test-robust-lookups.R.

test_that("20-state 40y x 12/yr model matches direct and table-lookup rates exactly", {
  old <- options(
    smkov.kernel = "auto",
    smkov.device = "cpu",
    smkov.report = TRUE,
    smkov.strict = FALSE,
    smkov.allow_fallback = FALSE
  )
  on.exit(options(old), add = TRUE)

  sc <- make_danish_fsa_20state(n_profiles = 8L, horizon = 40L, steps_per_unit = 12L)

  # Instant non-blocking prepare under default kernel = "auto"
  prep_direct <- sm_prepare(
    sc$model,
    "active",
    horizon = sc$horizon,
    steps_per_unit = sc$steps_per_unit,
    data = sc$data,
    params = sc$params[c("recovery_tbl", "surrender_tbl")],
    cashflows = sc$cf_direct,
    views = sc$views,
    record_interval = 1,
    threads = 1
  )
  prep_table <- sm_prepare(
    sc$model,
    "active",
    horizon = sc$horizon,
    steps_per_unit = sc$steps_per_unit,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_table,
    views = sc$views,
    record_interval = 1,
    threads = 1
  )

  # Wait for background fused kernel compilations, then verify fused / strict
  sm_kernels(wait = TRUE)
  options(smkov.strict = TRUE)

  res_direct <- solve_model(
    prep_direct,
    data = sc$data,
    params = sc$params[c("recovery_tbl", "surrender_tbl")]
  )
  res_table <- solve_model(prep_table, data = sc$data, params = sc$params)

  rep_direct <- sm_report(res_direct)
  rep_table <- sm_report(res_table)
  expect_true(isTRUE(rep_direct$optimal))
  expect_true(isTRUE(rep_table$optimal))
  expect_identical(attr(res_direct, "kernel"), "compiled")
  expect_identical(attr(res_table, "kernel"), "compiled")
  expect_true(all(rep_direct$table$tier == "A"))
  expect_true(all(rep_table$table$tier == "A"))
  expect_true(all(rep_table$table$code == ""))

  # Probability mass conservation at every recorded time and every profile
  mass_direct <- apply(res_direct$probability, c(1, 2), sum)
  mass_table <- apply(res_table$probability, c(1, 2), sum)
  expect_lt(max(abs(mass_direct - 1)), 1e-11)
  expect_lt(max(abs(mass_table - 1)), 1e-11)

  # Element-wise max deviation per stream and per profile (not just global all.equal)
  devs_yearly <- max_stream_dev(res_direct$cashflows$yearly, res_table$cashflows$yearly)
  for (nm in names(devs_yearly)) {
    scale <- max(abs(res_direct$cashflows$yearly[[nm]]), 1)
    expect_lt(devs_yearly[[nm]] / scale, 1e-11)
  }
  expect_lt(
    max(abs(res_direct$cashflows$pv_low - res_table$cashflows$pv_low)) /
      max(abs(res_direct$cashflows$pv_low), 1),
    1e-11
  )
  expect_lt(
    max(abs(res_direct$cashflows$pv_high - res_table$cashflows$pv_high)) /
      max(abs(res_direct$cashflows$pv_high), 1),
    1e-11
  )

  # Independent reference (generic kernel, auto_r = FALSE) on a 5y horizon for fast CI
  sc_short <- make_danish_fsa_20state(n_profiles = 4L, horizon = 5L, steps_per_unit = 12L)
  options(smkov.strict = FALSE, smkov.kernel = "generic", smkov.auto_r = FALSE)
  ref <- solve_model(
    sc_short$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_short$data,
    params = sc_short$params,
    cashflows = sc_short$cf_table,
    views = sc_short$views,
    record_interval = 1,
    threads = 1
  )
  options(smkov.auto_r = TRUE, smkov.kernel = "auto", smkov.strict = TRUE)
  got <- solve_model(
    sc_short$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_short$data,
    params = sc_short$params,
    cashflows = sc_short$cf_table,
    views = sc_short$views,
    record_interval = 1,
    threads = 1
  )
  expect_lt(max(abs(got$probability - ref$probability)), 1e-11)
  for (nm in names(ref$cashflows$yearly)) {
    scale <- max(abs(ref$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(got$cashflows$yearly[[nm]] - ref$cashflows$yearly[[nm]])) / scale, 1e-11)
  }
})

test_that("sm_prepare() A -> B -> A reuse matches fresh plans and checks shapes", {
  old <- options(
    smkov.kernel = "generic",
    smkov.device = "cpu",
    smkov.allow_fallback = FALSE
  )
  on.exit(options(old), add = TRUE)

  sc_a <- make_danish_fsa_20state(n_profiles = 6L, horizon = 5L, steps_per_unit = 12L)
  sc_b <- make_danish_fsa_20state(n_profiles = 6L, horizon = 5L, steps_per_unit = 12L)
  sc_b$data$age <- sc_a$data$age + 7
  sc_b$data$salary <- sc_a$data$salary * 1.45
  sc_b$data$risk_mult <- sc_a$data$risk_mult * 1.6
  sc_b$params$recovery_tbl <- sc_a$params$recovery_tbl * 0.65
  sc_b$params$surrender_tbl <- sc_a$params$surrender_tbl * 1.8
  sc_b$params$benefit_mat <- sc_a$params$benefit_mat * 1.35 + 5000

  prep <- sm_prepare(
    sc_a$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_a$data,
    params = sc_a$params,
    cashflows = sc_a$cf_table,
    views = sc_a$views,
    record_interval = 1,
    threads = 1
  )

  # A -> B -> A using the exact same prepared handle
  r_a1 <- solve_model(prep, data = sc_a$data, params = sc_a$params)
  r_b <- solve_model(prep, data = sc_b$data, params = sc_b$params)
  r_a2 <- solve_model(prep, data = sc_a$data, params = sc_a$params)

  fresh_a <- solve_model(
    sc_a$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_a$data,
    params = sc_a$params,
    cashflows = sc_a$cf_table,
    views = sc_a$views,
    record_interval = 1,
    threads = 1
  )
  fresh_b <- solve_model(
    sc_b$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_b$data,
    params = sc_b$params,
    cashflows = sc_b$cf_table,
    views = sc_b$views,
    record_interval = 1,
    threads = 1
  )

  expect_lt(max(abs(r_a1$probability - fresh_a$probability)), 1e-13)
  expect_lt(max(abs(r_b$probability - fresh_b$probability)), 1e-13)
  expect_lt(max(abs(r_a2$probability - fresh_a$probability)), 1e-13)
  expect_lt(max(abs(r_a1$cashflows$pv_low - r_a2$cashflows$pv_low)), 1e-13)
  expect_gt(max(abs(r_b$cashflows$pv_low - r_a1$cashflows$pv_low)), 1e4)
  for (nm in names(fresh_b$cashflows$yearly)) {
    scale <- max(abs(fresh_b$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(r_b$cashflows$yearly[[nm]] - fresh_b$cashflows$yearly[[nm]])) / scale, 1e-12)
  }

  # Matrix dimension change MUST be rejected explicitly
  bad_params_dim <- sc_a$params
  bad_params_dim$benefit_mat <- cbind(sc_a$params$benefit_mat, 0)
  expect_error(
    solve_model(prep, data = sc_a$data, params = bad_params_dim),
    "changed dimensions"
  )

  # 1D runtime table length change (shorter AND longer) MUST match fresh plans exactly!
  params_short <- sc_a$params
  params_short$recovery_tbl <- seq(0.4, 0.1, length.out = 10L)
  params_long <- sc_a$params
  params_long$recovery_tbl <- seq(0.7, 0.02, length.out = 120L)

  r_short <- solve_model(prep, data = sc_a$data, params = params_short)
  fresh_short <- solve_model(
    sc_a$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_a$data,
    params = params_short,
    cashflows = sc_a$cf_table,
    views = sc_a$views,
    record_interval = 1,
    threads = 1
  )
  expect_lt(max(abs(r_short$probability - fresh_short$probability)), 1e-13)
  expect_lt(max(abs(r_short$cashflows$pv_low - fresh_short$cashflows$pv_low)), 1e-9)

  r_long <- solve_model(prep, data = sc_a$data, params = params_long)
  fresh_long <- solve_model(
    sc_a$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc_a$data,
    params = params_long,
    cashflows = sc_a$cf_table,
    views = sc_a$views,
    record_interval = 1,
    threads = 1
  )
  expect_lt(max(abs(r_long$probability - fresh_long$probability)), 1e-13)
  expect_lt(max(abs(r_long$cashflows$pv_low - fresh_long$cashflows$pv_low)), 1e-9)

  # Fixed-shape parameter (indexed p[2]) length change MUST be rejected
  ss2 <- state_space(c("a", "b"), "a -> b")
  m_fixed <- build_model(
    ss2,
    transitions = list("a -> b" = function(t, age, w) w[1] + w[2] * 0.001 * (age + t))
  )
  p_fixed <- sm_prepare(
    m_fixed,
    "a",
    horizon = 2,
    steps_per_unit = 4,
    data = data.frame(age = c(30, 40)),
    params = list(w = c(0.01, 0.02)),
    threads = 1
  )
  expect_error(
    solve_model(
      p_fixed,
      data = data.frame(age = c(30, 40)),
      params = list(w = c(0.01, 0.02, 0.03))
    ),
    "changed length"
  )

  # Specialized static loop-bound parameter change MUST be rejected
  m_stat <- build_model(
    ss2,
    transitions = list(
      "a -> b" = function(t, age, n_terms) {
        acc <- 0
        for (k in seq_len(n_terms)) {
          acc <- acc + 0.001 * k * (age + t) / 100
        }
        acc
      }
    )
  )
  p_stat <- sm_prepare(
    m_stat,
    "a",
    horizon = 2,
    steps_per_unit = 4,
    data = data.frame(age = c(30, 40)),
    params = list(n_terms = 3),
    threads = 1
  )
  expect_error(
    solve_model(p_stat, data = data.frame(age = c(30, 40)), params = list(n_terms = 4)),
    "specialized at prepare time"
  )
})
