# Extreme robustness, compiler-contract, and parity tests:
# - 20-state Danish-FSA-inspired semi-Markov model over 40 years x 12 steps/yr (480 steps)
# - O(1) runtime table references (sm_lookup, sm_interp, tbl[idx], mat[i, j], mat[cbind(i, j)])
# - Native O(log M) findInterval, arbitrary-knot approx(), and stats::approxfun() closures
# - Direct vs runtime table lookup vs split-expression element-wise parity per stream & profile
# - A -> B -> A prepared plan reuse against fresh plans + explicit dimension/static rejection
# - Boundary indices, NaN/Inf/empty inputs, default fallback guard + opt-out, CPU vs GPU parity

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
  old <- options(
    smkov.kernel = "generic",
    smkov.device = "cpu",
    smkov.allow_fallback = FALSE,
    smkov.auto_r = TRUE,
    smkov.report = FALSE
  )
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

test_that("IR table splitting handles exp overflow safely, shares hoisted ifelse tables, and lowers uniform approx", {
  old <- options(
    smkov.kernel = "generic",
    smkov.device = "cpu",
    smkov.allow_fallback = FALSE,
    smkov.auto_r = TRUE,
    smkov.report = TRUE
  )
  on.exit(options(old), add = TRUE)

  # 1. Adversarial exp(u + v) where individual factors overflow double (~exp(1000)),
  #    must retry unsplit compiled leaf cleanly without falling back to R.
  ss_ov <- state_space(c("a", "b"), c("a -> b"))
  m_ov <- build_model(ss_ov, transitions = list(
    "a -> b" = function(t, age) 0.05 * exp((age + 1000) + (t - 1000) - 40)
  ))
  df_ov <- data.frame(age = c(35, 45, 55))
  options(smkov.auto_r = FALSE)
  ref_ov <- solve_model(m_ov, "a", horizon = 2, steps_per_unit = 6, data = df_ov, threads = 1)
  options(smkov.auto_r = TRUE)
  got_ov <- solve_model(m_ov, "a", horizon = 2, steps_per_unit = 6, data = df_ov, threads = 1)
  expect_true(all(is.finite(got_ov$probability)))
  expect_lt(max(abs(got_ov$probability - ref_ov$probability)), 1e-13)
  expect_true(all(sm_report(got_ov)$table$tier == "A"))

  # 2. Uniform-grid stats::approx() and stats::approxfun() lower to O(1) sm_interp
  #    with exact parity across rule = 2, custom yleft/yright, and boundary values.
  xs <- seq(20, 80, length.out = 61L)
  ys <- 0.002 + 0.015 / (1 + exp(-0.12 * (xs - 55)))
  af_r2 <- stats::approxfun(xs, ys, rule = 2)
  af_custom <- stats::approxfun(xs, ys, yleft = 0.001, yright = 0.03)
  ss_ap <- state_space(c("a", "b", "c"), c("a -> b", "a -> c", "b -> c"))
  m_ap <- build_model(ss_ap, transitions = list(
    "a -> b" = function(t, age) stats::approx(xs, ys, xout = age + t, rule = 2)$y,
    "a -> c" = function(t, age) af_r2(age + t),
    "b -> c" = function(t, age) af_custom(age + t)
  ))
  # Include below-range (15), exact knot (20, 80), interior, and above-range (85)
  df_ap <- data.frame(age = c(15, 20, 42.3, 79.5, 85))
  options(smkov.auto_r = FALSE)
  ref_ap <- solve_model(m_ap, "a", horizon = 2, steps_per_unit = 6, data = df_ap, threads = 1)
  options(smkov.auto_r = TRUE)
  got_ap <- solve_model(m_ap, "a", horizon = 2, steps_per_unit = 6, data = df_ap, threads = 1)
  expect_lt(max(abs(got_ap$probability - ref_ap$probability)), 1e-13)
  expect_true(all(sm_report(got_ap)$table$tier == "A"))

  # 3. Multiple ifelse(age + t >= 65, c, 0) transitions hoist positive constants and share one table
  ss_sh <- state_space(c("a", "b", "c", "d"), c("a -> b", "a -> c", "b -> d", "c -> d"))
  m_sh <- build_model(ss_sh, transitions = list(
    "a -> b" = function(t, age) ifelse(age + t >= 65, 0.35, 0.0),
    "a -> c" = function(t, age) ifelse(age + t >= 65, 0.50, 0.0),
    "b -> d" = function(t, age) ifelse(age + t >= 65, 0.65, 0.0),
    "c -> d" = function(t, age) 0.001 * exp(0.08 * (age + t - 30))
  ))
  df_sh <- data.frame(age = c(63, 64.5, 66))
  options(smkov.auto_r = FALSE)
  ref_sh <- solve_model(m_sh, "a", horizon = 3, steps_per_unit = 6, data = df_sh, threads = 1)
  options(smkov.auto_r = TRUE)
  got_sh <- solve_model(m_sh, "a", horizon = 3, steps_per_unit = 6, data = df_sh, threads = 1)
  expect_lt(max(abs(got_sh$probability - ref_sh$probability)), 1e-13)
  expect_true(all(sm_report(got_sh)$table$tier == "A"))
})

test_that("20-state model with B >= 32 exercises tiled GPU SoA 1D kernel across float64, mixed, and float32", {
  if (!isTRUE(tryCatch(has_fp64_test_gpu(), error = function(e) FALSE))) {
    skip("No OpenCL FP64 GPU device available")
  }
  old <- options(
    smkov.kernel = "generic",
    smkov.gpu_fallback = FALSE,
    smkov.allow_fallback = FALSE,
    smkov.gpu_precision = "float64"
  )
  on.exit(options(old), add = TRUE)

  sc <- make_danish_fsa_20state(n_profiles = 64L, horizon = 3L, steps_per_unit = 12L)
  dlim <- duration_limits(2, 2, 2)
  r_cpu <- solve_model(
    sc$model, "active",
    horizon = 3, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_direct, views = list(pv = view_pv(0.02)),
    duration_limits = dlim, record_interval = 1, threads = 1, device = "cpu"
  )

  # GPU float64 (tiled FP64 SoA + register-reduced 1D kernel)
  options(smkov.gpu_precision = "float64")
  r_g64 <- solve_model(
    sc$model, "active",
    horizon = 3, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_direct, views = list(pv = view_pv(0.02)),
    duration_limits = dlim, record_interval = 1, threads = 1, device = "gpu"
  )
  expect_true(startsWith(attr(r_g64, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_g64$probability)), 1e-12)
  expect_lt(
    max(abs(r_cpu$cashflows$pv - r_g64$cashflows$pv)) / max(1, max(abs(r_cpu$cashflows$pv))),
    1e-12
  )

  # GPU mixed (FP32 survival/half-survival polynomial + FP64 state/PV accumulation)
  options(smkov.gpu_precision = "mixed")
  r_gmx <- solve_model(
    sc$model, "active",
    horizon = 3, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_direct, views = list(pv = view_pv(0.02)),
    duration_limits = dlim, record_interval = 1, threads = 1, device = "gpu"
  )
  expect_true(startsWith(attr(r_gmx, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_gmx$probability)), 1e-6)
  expect_lt(
    max(abs(r_cpu$cashflows$pv - r_gmx$cashflows$pv)) / max(1, max(abs(r_cpu$cashflows$pv))),
    1e-6
  )

  # GPU float32 (direct FP32 tiled SoA pack)
  options(smkov.gpu_precision = "float32")
  r_g32 <- solve_model(
    sc$model, "active",
    horizon = 3, steps_per_unit = 12,
    data = sc$data, params = sc$params,
    cashflows = sc$cf_direct, views = list(pv = view_pv(0.02)),
    duration_limits = dlim, record_interval = 1, threads = 1, device = "gpu"
  )
  expect_true(startsWith(attr(r_g32, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_g32$probability)), 1e-4)
  expect_lt(
    max(abs(r_cpu$cashflows$pv - r_g32$cashflows$pv)) / max(1, max(abs(r_cpu$cashflows$pv))),
    1e-4
  )
})
