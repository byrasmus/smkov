# 20-state semi-Markov model shared by the robustness tests. Rates mix closed forms,
# interpolated curves and runtime tables.

make_model_20state <- function(n_profiles = 8L, horizon = 40L, steps_per_unit = 12L) {
  states <- c(
    "active",
    "free_policy",
    "surrender",
    "dead",
    "disabled_1",
    "disabled_2",
    "disabled_3",
    "rehab",
    "retired_early",
    "retired_normal",
    "retired_deferred",
    "critical_illness",
    "ltc_1",
    "ltc_2",
    "spouse_pension",
    "orphan_pension",
    "waiver_active",
    "deferred_annuity",
    "unemployed_waiver",
    "terminal_care"
  )
  edges <- c(
    "active -> dead",
    "active -> disabled_1",
    "active -> free_policy",
    "active -> surrender",
    "active -> retired_early",
    "active -> retired_normal",
    "active -> critical_illness",
    "active -> waiver_active",
    "active -> unemployed_waiver",
    "waiver_active -> active",
    "waiver_active -> disabled_1",
    "waiver_active -> dead",
    "unemployed_waiver -> active",
    "unemployed_waiver -> free_policy",
    "unemployed_waiver -> dead",
    "free_policy -> dead",
    "free_policy -> surrender",
    "free_policy -> deferred_annuity",
    "free_policy -> retired_normal",
    "deferred_annuity -> retired_normal",
    "deferred_annuity -> dead",
    "disabled_1 -> active",
    "disabled_1 -> disabled_2",
    "disabled_1 -> rehab",
    "disabled_1 -> dead",
    "disabled_2 -> disabled_3",
    "disabled_2 -> rehab",
    "disabled_2 -> dead",
    "disabled_3 -> ltc_1",
    "disabled_3 -> dead",
    "rehab -> active",
    "rehab -> disabled_2",
    "rehab -> dead",
    "critical_illness -> disabled_2",
    "critical_illness -> terminal_care",
    "critical_illness -> dead",
    "retired_early -> retired_normal",
    "retired_early -> ltc_1",
    "retired_early -> dead",
    "retired_normal -> retired_deferred",
    "retired_normal -> ltc_1",
    "retired_normal -> spouse_pension",
    "retired_normal -> dead",
    "retired_deferred -> ltc_1",
    "retired_deferred -> dead",
    "ltc_1 -> ltc_2",
    "ltc_1 -> dead",
    "ltc_2 -> terminal_care",
    "ltc_2 -> dead",
    "terminal_care -> dead",
    "spouse_pension -> orphan_pension",
    "spouse_pension -> dead",
    "orphan_pension -> dead"
  )
  ss <- state_space(states, edges)

  # 481-knot mortality improvement curve (approxfun closure)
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
