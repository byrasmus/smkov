# Extreme robustness, compiler-contract, and parity tests:
# - 20-state Danish-FSA-inspired semi-Markov model over 40 years x 12 steps/yr (480 steps)
# - O(1) runtime table references (sm_lookup, sm_interp, tbl[idx], mat[i, j], mat[cbind(i, j)])
# - Native O(log M) findInterval, arbitrary-knot approx(), and stats::approxfun() closures
# - Direct vs runtime table lookup vs split-expression element-wise parity per stream & profile
# - A -> B -> A prepared plan reuse against fresh plans + explicit dimension/static rejection
# - Boundary indices, NaN/Inf/empty inputs, default fallback guard + opt-out, CPU vs GPU parity

make_danish_fsa_20state <- function(n_profiles = 8L, horizon = 40L, steps_per_unit = 12L) {
  states <- c(
    "active", "free_policy", "surrender", "dead",
    "disabled_1", "disabled_2", "disabled_3", "rehab",
    "retired_early", "retired_normal", "retired_deferred", "critical_illness",
    "ltc_1", "ltc_2", "spouse_pension", "orphan_pension",
    "waiver_active", "deferred_annuity", "unemployed_waiver", "terminal_care"
  )
  edges <- c(
    "active -> dead", "active -> disabled_1", "active -> free_policy",
    "active -> surrender", "active -> retired_early", "active -> retired_normal",
    "active -> critical_illness", "active -> waiver_active", "active -> unemployed_waiver",
    "waiver_active -> active", "waiver_active -> disabled_1", "waiver_active -> dead",
    "unemployed_waiver -> active", "unemployed_waiver -> free_policy", "unemployed_waiver -> dead",
    "free_policy -> dead", "free_policy -> surrender", "free_policy -> deferred_annuity",
    "free_policy -> retired_normal", "deferred_annuity -> retired_normal", "deferred_annuity -> dead",
    "disabled_1 -> active", "disabled_1 -> disabled_2", "disabled_1 -> rehab", "disabled_1 -> dead",
    "disabled_2 -> disabled_3", "disabled_2 -> rehab", "disabled_2 -> dead",
    "disabled_3 -> ltc_1", "disabled_3 -> dead",
    "rehab -> active", "rehab -> disabled_2", "rehab -> dead",
    "critical_illness -> disabled_2", "critical_illness -> terminal_care", "critical_illness -> dead",
    "retired_early -> retired_normal", "retired_early -> ltc_1", "retired_early -> dead",
    "retired_normal -> retired_deferred", "retired_normal -> ltc_1",
    "retired_normal -> spouse_pension", "retired_normal -> dead",
    "retired_deferred -> ltc_1", "retired_deferred -> dead",
    "ltc_1 -> ltc_2", "ltc_1 -> dead", "ltc_2 -> terminal_care", "ltc_2 -> dead",
    "terminal_care -> dead", "spouse_pension -> orphan_pension", "spouse_pension -> dead",
    "orphan_pension -> dead"
  )
  ss <- state_space(states, edges)

  # 481-knot Danish-FSA-style mortality improvement curve (approxfun closure)
  t_knots <- seq(0, horizon, length.out = horizon * steps_per_unit + 1L)
  mort_impr_vals <- exp(-0.012 * t_knots) * (1 + 0.03 * sin(0.25 * t_knots))
  mort_impr_fn <- stats::approxfun(t_knots, mort_impr_vals, method = "linear", rule = 2)

  # 600-knot attained-age disability onset curve (exceeds kMaxCompiled = 400 if expanded!)
  age_knots <- seq(18, 110, length.out = 600L)
  onset_vals <- 0.0005 + 0.018 / (1 + exp(-0.11 * (age_knots - 54)))
  infl_vals <- exp(0.018 * t_knots)
  infl_fn <- stats::approxfun(t_knots, infl_vals, method = "linear", rule = 2)

  # Duration breaks for findInterval() in recovery & step-down payments
  dur_breaks <- c(0, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 40)

  # Runtime tables passed in params
  recovery_tbl <- 0.55 * exp(-0.45 * seq(0, horizon * steps_per_unit) / steps_per_unit) + 0.04
  surrender_tbl <- 0.015 + 0.025 * exp(-0.18 * seq(0, 80))

  # Profile data
  idx <- seq_len(n_profiles)
  df <- data.frame(
    profile_idx = as.double(idx),
    age = seq(28, 62, length.out = n_profiles),
    salary = seq(320000, 950000, length.out = n_profiles),
    risk_mult = seq(0.85, 1.35, length.out = n_profiles),
    waiting_y = rep(c(0.25, 0.5, 1.0, 0.25), length.out = n_profiles),
    cap_ratio = seq(0.55, 0.80, length.out = n_profiles),
    bonus_tier = as.double(rep(c(1, 2, 3, 2), length.out = n_profiles))
  )

  # Exact (profile, duration) payment schedule matrix on solver midpoint grid:
  # cell k has midpoint d = (k + 0.5) / steps_per_unit, indexed by floor(d * 12) + 1.
  n_dur <- horizon * steps_per_unit + 1L
  d_grid <- (seq_len(n_dur) - 0.5) / steps_per_unit
  benefit_mat <- matrix(0, nrow = n_profiles, ncol = n_dur)
  for (i in seq_len(n_profiles)) {
    w <- df$waiting_y[i]
    sal <- df$salary[i]
    cap <- df$cap_ratio[i]
    tier <- df$bonus_tier[i]
    step_down <- ifelse(d_grid < 2, 1.0, ifelse(d_grid < 5, 0.88, 0.76))
    tier_add <- 1 + 0.04 * tier * exp(-0.2 * d_grid)
    benefit_mat[i, ] <- ifelse(d_grid >= w, sal * cap * step_down * tier_add, 0)
  }

  # Transitions mixing approxfun (481 knots), approx (600 knots), sm_interp, sm_lookup, findInterval
  trans <- list(
    "active -> dead" = function(t, age, risk_mult) {
      risk_mult * 0.0003 * exp(0.085 * (age + t - 30)) * mort_impr_fn(t)
    },
    "active -> disabled_1" = function(t, age, risk_mult) {
      risk_mult * stats::approx(age_knots, onset_vals, xout = age + t, rule = 2)$y
    },
    "active -> free_policy" = function(t, age, surrender_tbl) {
      0.012 + 0.4 * sm_lookup(surrender_tbl, age + t - 20)
    },
    "active -> surrender" = function(t, age, surrender_tbl) {
      sm_lookup(surrender_tbl, age + t - 20) * (1 + 0.05 * exp(-0.1 * t))
    },
    "active -> retired_early" = function(t, age) ifelse(age + t >= 60, 0.08, 0.0),
    "active -> retired_normal" = function(t, age) ifelse(age + t >= 67, 0.45, 0.0),
    "active -> critical_illness" = function(t, age) 0.0012 * exp(0.045 * (age + t - 30)),
    "active -> waiver_active" = 0.006,
    "active -> unemployed_waiver" = 0.010,
    "waiver_active -> active" = function(d) 0.65 * exp(-0.5 * d) + 0.10,
    "waiver_active -> disabled_1" = 0.025,
    "waiver_active -> dead" = function(t, age) 0.0006 * exp(0.085 * (age + t - 30)),
    "unemployed_waiver -> active" = 0.45,
    "unemployed_waiver -> free_policy" = 0.08,
    "unemployed_waiver -> dead" = function(t, age) 0.0005 * exp(0.085 * (age + t - 30)),
    "free_policy -> dead" = function(t, age) 0.00035 * exp(0.085 * (age + t - 30)),
    "free_policy -> surrender" = 0.02,
    "free_policy -> deferred_annuity" = 0.03,
    "free_policy -> retired_normal" = function(t, age) ifelse(age + t >= 67, 0.5, 0.0),
    "deferred_annuity -> retired_normal" = function(t, age) ifelse(age + t >= 67, 0.6, 0.0),
    "deferred_annuity -> dead" = function(t, age) 0.0004 * exp(0.085 * (age + t - 30)),
    "disabled_1 -> active" = function(d, recovery_tbl) sm_interp(recovery_tbl, d * 12),
    "disabled_1 -> disabled_2" = function(d) 0.12 + 0.04 * findInterval(d, dur_breaks),
    "disabled_1 -> rehab" = 0.09,
    "disabled_1 -> dead" = function(t, d, age) {
      0.004 * exp(0.06 * (age + t - 30)) * (1 + 0.8 * exp(-0.8 * d))
    },
    "disabled_2 -> disabled_3" = 0.10,
    "disabled_2 -> rehab" = 0.05,
    "disabled_2 -> dead" = function(t, d, age) {
      0.008 * exp(0.055 * (age + t - 30)) * (1 + 0.5 * exp(-0.5 * d))
    },
    "disabled_3 -> ltc_1" = 0.06,
    "disabled_3 -> dead" = function(t, age) 0.015 * exp(0.05 * (age + t - 30)),
    "rehab -> active" = 0.40,
    "rehab -> disabled_2" = 0.12,
    "rehab -> dead" = function(t, age) 0.002 * exp(0.07 * (age + t - 30)),
    "critical_illness -> disabled_2" = 0.25,
    "critical_illness -> terminal_care" = 0.08,
    "critical_illness -> dead" = 0.09,
    "retired_early -> retired_normal" = function(t, age) ifelse(age + t >= 67, 0.7, 0.0),
    "retired_early -> ltc_1" = 0.015,
    "retired_early -> dead" = function(t, age) 0.0005 * exp(0.085 * (age + t - 30)),
    "retired_normal -> retired_deferred" = 0.01,
    "retired_normal -> ltc_1" = 0.025,
    "retired_normal -> spouse_pension" = 0.012,
    "retired_normal -> dead" = function(t, age) 0.0005 * exp(0.085 * (age + t - 30)),
    "retired_deferred -> ltc_1" = 0.03,
    "retired_deferred -> dead" = function(t, age) 0.0006 * exp(0.085 * (age + t - 30)),
    "ltc_1 -> ltc_2" = 0.14,
    "ltc_1 -> dead" = 0.07,
    "ltc_2 -> terminal_care" = 0.18,
    "ltc_2 -> dead" = 0.16,
    "terminal_care -> dead" = 0.85,
    "spouse_pension -> orphan_pension" = 0.005,
    "spouse_pension -> dead" = function(t, age) 0.0004 * exp(0.08 * (age + t - 30)),
    "orphan_pension -> dead" = 0.02
  )

  model <- build_model(ss, transitions = trans)

  # Payment Formulation A: direct 3-axis R expression (auto-staged by IR)
  cf_direct <- cashflows(
    ss,
    disability_benefit = cf_state_rate(
      disabled_1 = function(t, d, salary, waiting_y, cap_ratio, bonus_tier) {
        step_down <- ifelse(d < 2, 1.0, ifelse(d < 5, 0.88, 0.76))
        tier_add <- 1 + 0.04 * bonus_tier * exp(-0.2 * d)
        base_pay <- ifelse(d >= waiting_y, salary * cap_ratio * step_down * tier_add, 0)
        base_pay * infl_fn(t)
      },
      disabled_2 = function(t, d, salary, cap_ratio) {
        0.9 * salary * cap_ratio * infl_fn(t) * (1 + 0.02 * findInterval(d, dur_breaks))
      }
    ),
    premium = cf_state_rate(
      active = function(t, age, salary) {
        band <- findInterval(age + t, c(25, 35, 45, 55, 65))
        -salary * (0.08 + 0.01 * band) * (1 + 0.005 * t)
      }
    ),
    retirement = cf_state_rate(
      retired_normal = function(t, d, salary) 0.55 * salary * infl_fn(t) * (1 + 0.01 * pmin(d, 15))
    ),
    death_lump = cf_transition_lump(
      "active -> dead" = function(salary) 2.5 * salary,
      "disabled_1 -> dead" = function(salary) 1.5 * salary
    )
  )

  # Payment Formulation B: runtime (profile, duration) matrix lookup + native time factor
  cf_table <- cashflows(
    ss,
    disability_benefit = cf_state_rate(
      disabled_1 = function(t, d, profile_idx, benefit_mat) {
        dur_idx <- floor(d * 12) + 1
        benefit_mat[cbind(profile_idx, dur_idx)] * infl_fn(t)
      },
      disabled_2 = function(t, d, salary, cap_ratio) {
        0.9 * salary * cap_ratio * infl_fn(t) * (1 + 0.02 * findInterval(d, dur_breaks))
      }
    ),
    premium = cf_state_rate(
      active = function(t, age, salary) {
        band <- findInterval(age + t, c(25, 35, 45, 55, 65))
        -salary * (0.08 + 0.01 * band) * (1 + 0.005 * t)
      }
    ),
    retirement = cf_state_rate(
      retired_normal = function(t, d, salary) 0.55 * salary * infl_fn(t) * (1 + 0.01 * pmin(d, 15))
    ),
    death_lump = cf_transition_lump(
      "active -> dead" = function(salary) 2.5 * salary,
      "disabled_1 -> dead" = function(salary) 1.5 * salary
    )
  )

  params <- list(
    recovery_tbl = recovery_tbl,
    surrender_tbl = surrender_tbl,
    benefit_mat = benefit_mat
  )
  views <- list(
    yearly = view_raw(),
    pv_low = view_pv(0.015),
    pv_high = view_pv(0.04)
  )
  list(
    ss = ss,
    model = model,
    cf_direct = cf_direct,
    cf_table = cf_table,
    data = df,
    params = params,
    views = views,
    horizon = horizon,
    steps_per_unit = steps_per_unit
  )
}

max_stream_dev <- function(a, b) {
  out <- numeric(length(a))
  names(out) <- names(a)
  for (nm in names(a)) {
    out[[nm]] <- max(abs(a[[nm]] - b[[nm]]))
  }
  out
}

test_that("20-state 40y x 12/yr Danish-FSA model runs optimal fused/strict with exact direct vs table-lookup parity", {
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
    sc$model, "active",
    horizon = sc$horizon, steps_per_unit = sc$steps_per_unit,
    data = sc$data, params = sc$params[c("recovery_tbl", "surrender_tbl")],
    cashflows = sc$cf_direct, views = sc$views,
    record_interval = 1, threads = 1
  )
  prep_table <- sm_prepare(
    sc$model, "active",
    horizon = sc$horizon, steps_per_unit = sc$steps_per_unit,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_table, views = sc$views,
    record_interval = 1, threads = 1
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
  expect_identical(attr(res_direct, "kernel"), "fused")
  expect_identical(attr(res_table, "kernel"), "fused")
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
    sc_short$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = sc_short$data, params = sc_short$params,
    cashflows = sc_short$cf_table, views = sc_short$views,
    record_interval = 1, threads = 1
  )
  options(smkov.auto_r = TRUE, smkov.kernel = "auto", smkov.strict = TRUE)
  got <- solve_model(
    sc_short$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = sc_short$data, params = sc_short$params,
    cashflows = sc_short$cf_table, views = sc_short$views,
    record_interval = 1, threads = 1
  )
  expect_lt(max(abs(got$probability - ref$probability)), 1e-11)
  for (nm in names(ref$cashflows$yearly)) {
    scale <- max(abs(ref$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(got$cashflows$yearly[[nm]] - ref$cashflows$yearly[[nm]])) / scale, 1e-11)
  }
})

test_that("sm_prepare() A -> B -> A reuse matches fresh plans and enforces shape/static contracts", {
  old <- options(
    smkov.kernel = "generic",
    smkov.device = "cpu",
    smkov.allow_fallback = FALSE
  )
  on.exit(options(old), add = TRUE)

  scA <- make_danish_fsa_20state(n_profiles = 6L, horizon = 5L, steps_per_unit = 12L)
  scB <- make_danish_fsa_20state(n_profiles = 6L, horizon = 5L, steps_per_unit = 12L)
  scB$data$age <- scA$data$age + 7
  scB$data$salary <- scA$data$salary * 1.45
  scB$data$risk_mult <- scA$data$risk_mult * 1.6
  scB$params$recovery_tbl <- scA$params$recovery_tbl * 0.65
  scB$params$surrender_tbl <- scA$params$surrender_tbl * 1.8
  scB$params$benefit_mat <- scA$params$benefit_mat * 1.35 + 5000

  prep <- sm_prepare(
    scA$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = scA$data, params = scA$params,
    cashflows = scA$cf_table, views = scA$views,
    record_interval = 1, threads = 1
  )

  # A -> B -> A using the exact same prepared handle
  r_A1 <- solve_model(prep, data = scA$data, params = scA$params)
  r_B <- solve_model(prep, data = scB$data, params = scB$params)
  r_A2 <- solve_model(prep, data = scA$data, params = scA$params)

  fresh_A <- solve_model(
    scA$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = scA$data, params = scA$params,
    cashflows = scA$cf_table, views = scA$views,
    record_interval = 1, threads = 1
  )
  fresh_B <- solve_model(
    scB$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = scB$data, params = scB$params,
    cashflows = scB$cf_table, views = scB$views,
    record_interval = 1, threads = 1
  )

  expect_lt(max(abs(r_A1$probability - fresh_A$probability)), 1e-13)
  expect_lt(max(abs(r_B$probability - fresh_B$probability)), 1e-13)
  expect_lt(max(abs(r_A2$probability - fresh_A$probability)), 1e-13)
  expect_lt(max(abs(r_A1$cashflows$pv_low - r_A2$cashflows$pv_low)), 1e-13)
  expect_gt(max(abs(r_B$cashflows$pv_low - r_A1$cashflows$pv_low)), 1e4)
  for (nm in names(fresh_B$cashflows$yearly)) {
    scale <- max(abs(fresh_B$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(r_B$cashflows$yearly[[nm]] - fresh_B$cashflows$yearly[[nm]])) / scale, 1e-12)
  }

  # Matrix dimension change MUST be rejected explicitly
  bad_params_dim <- scA$params
  bad_params_dim$benefit_mat <- cbind(scA$params$benefit_mat, 0)
  expect_error(
    solve_model(prep, data = scA$data, params = bad_params_dim),
    "changed dimensions"
  )

  # 1D runtime table length change (shorter AND longer) MUST match fresh plans exactly!
  params_short <- scA$params
  params_short$recovery_tbl <- seq(0.4, 0.1, length.out = 10L)
  params_long <- scA$params
  params_long$recovery_tbl <- seq(0.7, 0.02, length.out = 120L)

  r_short <- solve_model(prep, data = scA$data, params = params_short)
  fresh_short <- solve_model(
    scA$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = scA$data, params = params_short,
    cashflows = scA$cf_table, views = scA$views,
    record_interval = 1, threads = 1
  )
  expect_lt(max(abs(r_short$probability - fresh_short$probability)), 1e-13)
  expect_lt(max(abs(r_short$cashflows$pv_low - fresh_short$cashflows$pv_low)), 1e-9)

  r_long <- solve_model(prep, data = scA$data, params = params_long)
  fresh_long <- solve_model(
    scA$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = scA$data, params = params_long,
    cashflows = scA$cf_table, views = scA$views,
    record_interval = 1, threads = 1
  )
  expect_lt(max(abs(r_long$probability - fresh_long$probability)), 1e-13)
  expect_lt(max(abs(r_long$cashflows$pv_low - fresh_long$cashflows$pv_low)), 1e-9)

  # Fixed-shape parameter (indexed p[2]) length change MUST be rejected
  ss2 <- state_space(c("a", "b"), "a -> b")
  m_fixed <- build_model(ss2, transitions = list("a -> b" = function(t, age, w) w[1] + w[2] * 0.001 * (age + t)))
  p_fixed <- sm_prepare(
    m_fixed, "a", horizon = 2, steps_per_unit = 4,
    data = data.frame(age = c(30, 40)), params = list(w = c(0.01, 0.02)), threads = 1
  )
  expect_error(
    solve_model(p_fixed, data = data.frame(age = c(30, 40)), params = list(w = c(0.01, 0.02, 0.03))),
    "changed length"
  )

  # Specialized static loop-bound parameter change MUST be rejected
  m_stat <- build_model(ss2, transitions = list(
    "a -> b" = function(t, age, n_terms) {
      acc <- 0
      for (k in seq_len(n_terms)) acc <- acc + 0.001 * k * (age + t) / 100
      acc
    }
  ))
  p_stat <- sm_prepare(
    m_stat, "a", horizon = 2, steps_per_unit = 4,
    data = data.frame(age = c(30, 40)), params = list(n_terms = 3), threads = 1
  )
  expect_error(
    solve_model(p_stat, data = data.frame(age = c(30, 40)), params = list(n_terms = 4)),
    "specialized at prepare time"
  )
})

test_that("findInterval, approx, approxfun, and runtime table lookups handle boundary indices and edge cases", {
  old <- options(smkov.kernel = "generic", smkov.device = "cpu", smkov.allow_fallback = FALSE)
  on.exit(options(old), add = TRUE)

  # Test all 8 flag combinations of findInterval via trace_eval + trace_function
  knots <- c(0.0, 1.0, 1.0, 2.5, 5.0, 10.0)
  xs <- c(-Inf, -1.0, 0.0, 0.5, 1.0, 1.5, 2.5, 5.0, 10.0, 15.0, Inf, NaN)
  for (rc in c(FALSE, TRUE)) {
    for (ai in c(FALSE, TRUE)) {
      for (lo in c(FALSE, TRUE)) {
        fn <- function(t, v) {
          findInterval(t, v, rightmost.closed = rc, all.inside = ai, left.open = lo)
        }
        tr <- smkov:::trace_function(fn, list(t = "t", v = length(knots)), param_values = list(v = knots))
        expect_true(isTRUE(tr$ok))
        got <- smkov:::trace_eval(tr, list(t = xs, params = list(v = knots)), length(xs))
        want <- as.numeric(findInterval(xs, knots, rightmost.closed = rc, all.inside = ai, left.open = lo))
        expect_identical(is.na(got), is.na(want))
        fin <- !is.na(want)
        expect_identical(got[fin], want[fin])
      }
    }
  }

  # Boundary indices (first, last, out-of-bounds clamped) in a real solve
  ss <- state_space(c("a", "b"), "a -> b")
  af_lin <- stats::approxfun(seq(0, 10, length.out = 500), seq(0.01, 0.25, length.out = 500), rule = 2)
  af_const <- stats::approxfun(c(0, 1, 3, 5), c(0.02, 0.05, 0.09, 0.14), method = "constant", f = 0.5, rule = 2)
  m <- build_model(ss, transitions = list(
    "a -> b" = function(t, age, q_tbl) {
      # Deliberately hits negative (-1), first (0), middle, last (length-1), and >length indices
      0.5 * af_lin(t + age - 50) + 0.3 * af_const(t) + 0.2 * sm_lookup(q_tbl, age - 50)
    }
  ))
  df <- data.frame(age = c(48, 50, 52, 55, 65))
  q_tbl <- c(0.01, 0.02, 0.03, 0.04, 0.05)

  options(smkov.auto_r = FALSE)
  ref <- solve_model(m, "a", horizon = 3, steps_per_unit = 6, data = df, params = list(q_tbl = q_tbl), threads = 1)
  options(smkov.auto_r = TRUE, smkov.report = TRUE)
  got <- solve_model(m, "a", horizon = 3, steps_per_unit = 6, data = df, params = list(q_tbl = q_tbl), threads = 1)

  expect_lt(max(abs(got$probability - ref$probability)), 1e-12)
  expect_true(all(sm_report(got)$table$tier == "A"))
})

test_that("Default mode rejects unintended slow R fallbacks with rewrite advice and opt-out", {
  old <- options(
    smkov.kernel = "generic",
    smkov.device = "cpu",
    smkov.auto_r = TRUE,
    smkov.allow_fallback = FALSE,
    smkov.strict = FALSE
  )
  on.exit(options(old), add = TRUE)

  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  # 3-axis function with non-vectorized R `if ()` control flow -> fails tracing (N01)
  m_bad <- build_model(ss, transitions = list(
    "a -> b" = 0.1,
    "b -> c" = function(t, d, age) {
      if (d[1] > 1) 0.05 + 0.001 * (age + t) else 0.02 + 0.001 * (age + t)
    }
  ))
  df <- data.frame(age = c(40, 50))

  expect_error(
    solve_model(m_bad, "a", horizon = 2, steps_per_unit = 4, data = df, threads = 1),
    "smkov\\.allow_fallback = TRUE"
  )

  # Opt-out via smkov.allow_fallback = TRUE succeeds
  options(smkov.allow_fallback = TRUE)
  r_opt <- solve_model(m_bad, "a", horizon = 2, steps_per_unit = 4, data = df, threads = 1)
  expect_s3_class(r_opt, "sm_result")

  # Opt-out via smkov.auto_r = FALSE succeeds
  options(smkov.allow_fallback = FALSE, smkov.auto_r = FALSE)
  r_noauto <- solve_model(m_bad, "a", horizon = 2, steps_per_unit = 4, data = df, threads = 1)
  expect_equal(r_opt$probability, r_noauto$probability, tolerance = 1e-13)

  # Explicit callbacks (custom probability function) still work by default
  options(smkov.allow_fallback = FALSE, smkov.auto_r = TRUE)
  m_good <- build_model(ss, transitions = list("a -> b" = 0.1, "b -> c" = 0.05))
  r_cb <- solve_model(
    m_good, "a", horizon = 2, steps_per_unit = 4, data = df, threads = 1,
    probability = function(state) {
      vapply(state, function(s) sum(s$density) + sum(s$point_mass$value), 0)
    }
  )
  expect_s3_class(r_cb, "sm_result")
})

test_that("20-state model with runtime tables and approxfun matches between CPU and OpenCL GPU", {
  if (!isTRUE(tryCatch(has_fp64_test_gpu(), error = function(e) FALSE))) {
    skip("No OpenCL FP64 GPU device available")
  }
  old <- options(
    smkov.kernel = "generic",
    smkov.gpu_fallback = FALSE,
    smkov.allow_fallback = FALSE
  )
  on.exit(options(old), add = TRUE)

  sc <- make_danish_fsa_20state(n_profiles = 8L, horizon = 5L, steps_per_unit = 12L)
  r_cpu <- solve_model(
    sc$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_table, views = sc$views,
    record_interval = 1, threads = 1, device = "cpu"
  )
  r_gpu <- solve_model(
    sc$model, "active",
    horizon = 5, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_table, views = sc$views,
    record_interval = 1, threads = 1, device = "gpu"
  )
  expect_true(startsWith(attr(r_gpu, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_gpu$probability)), 1e-11)
  for (nm in names(r_cpu$cashflows$yearly)) {
    scale <- max(abs(r_cpu$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(r_cpu$cashflows$yearly[[nm]] - r_gpu$cashflows$yearly[[nm]])) / scale, 1e-11)
  }
})
