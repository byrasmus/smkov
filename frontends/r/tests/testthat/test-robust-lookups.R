# Extreme robustness tests for runtime table lookups on the 20-state model:
# - Boundary indices, NaN/Inf/empty inputs for findInterval, approx() and approxfun()
# - Default fallback guard with rewrite advice and opt-out
# - IR table splitting with exp overflow, hoisted ifelse tables and uniform approx
# - CPU vs OpenCL GPU parity, including the tiled SoA kernel across precisions

test_that("findInterval, approx, approxfun and table lookups handle boundaries and edge cases", {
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
        tr <- smkov:::trace_function(
          fn,
          list(t = "t", v = length(knots)),
          param_values = list(v = knots)
        )
        expect_true(isTRUE(tr$ok))
        got <- smkov:::trace_eval(tr, list(t = xs, params = list(v = knots)), length(xs))
        want <- as.numeric(findInterval(
          xs,
          knots,
          rightmost.closed = rc,
          all.inside = ai,
          left.open = lo
        ))
        expect_identical(is.na(got), is.na(want))
        fin <- !is.na(want)
        expect_identical(got[fin], want[fin])
      }
    }
  }

  # Boundary indices (first, last, out-of-bounds clamped) in a real solve
  ss <- state_space(c("a", "b"), "a -> b")
  af_lin <- stats::approxfun(
    seq(0, 10, length.out = 500),
    seq(0.01, 0.25, length.out = 500),
    rule = 2
  )
  af_const <- stats::approxfun(
    c(0, 1, 3, 5),
    c(0.02, 0.05, 0.09, 0.14),
    method = "constant",
    f = 0.5,
    rule = 2
  )
  m <- build_model(
    ss,
    transitions = list(
      "a -> b" = function(t, age, q_tbl) {
        # Deliberately hits negative (-1), first (0), middle, last (length-1), and >length indices
        0.5 * af_lin(t + age - 50) + 0.3 * af_const(t) + 0.2 * sm_lookup(q_tbl, age - 50)
      }
    )
  )
  df <- data.frame(age = c(48, 50, 52, 55, 65))
  q_tbl <- c(0.01, 0.02, 0.03, 0.04, 0.05)

  options(smkov.auto_r = FALSE)
  ref <- solve_model(
    m,
    "a",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = list(q_tbl = q_tbl),
    threads = 1
  )
  options(smkov.auto_r = TRUE, smkov.report = TRUE)
  got <- solve_model(
    m,
    "a",
    horizon = 3,
    steps_per_unit = 6,
    data = df,
    params = list(q_tbl = q_tbl),
    threads = 1
  )

  expect_lt(max(abs(got$probability - ref$probability)), 1e-12)
  expect_identical(unique(sm_report(got)$table$tier), "A")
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
  m_bad <- build_model(
    ss,
    transitions = list(
      "a -> b" = 0.1,
      "b -> c" = function(t, d, age) {
        if (d[1] > 1) 0.05 + 0.001 * (age + t) else 0.02 + 0.001 * (age + t)
      }
    )
  )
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
    m_good,
    "a",
    horizon = 2,
    steps_per_unit = 4,
    data = df,
    threads = 1,
    probability = function(state) {
      vapply(state, function(s) sum(s$density) + sum(s$point_mass$value), 0)
    }
  )
  expect_s3_class(r_cb, "sm_result")
  # The callback adds up everybody. With constant intensities that has a closed form.
  in_a <- exp(-0.1 * r_cb$times)
  in_b <- 0.1 / (0.1 - 0.05) * (exp(-0.05 * r_cb$times) - in_a)
  expect_equal(r_cb$probability[, 1L], nrow(df) * in_a, tolerance = 1e-12)
  expect_equal(r_cb$probability[, 2L], nrow(df) * in_b, tolerance = 1e-3)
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

  sc <- make_model_20state(n_profiles = 8L, horizon = 5L, steps_per_unit = 12L)
  r_cpu <- solve_model(
    sc$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_table,
    views = sc$views,
    record_interval = 1,
    threads = 1,
    device = "cpu"
  )
  r_gpu <- solve_model(
    sc$model,
    "active",
    horizon = 5,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_table,
    views = sc$views,
    record_interval = 1,
    threads = 1,
    device = "gpu"
  )
  expect_true(startsWith(attr(r_gpu, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_gpu$probability)), 1e-11)
  for (nm in names(r_cpu$cashflows$yearly)) {
    scale <- max(abs(r_cpu$cashflows$yearly[[nm]]), 1)
    expect_lt(max(abs(r_cpu$cashflows$yearly[[nm]] - r_gpu$cashflows$yearly[[nm]])) / scale, 1e-11)
  }
})

test_that("IR table splitting handles exp overflow, hoisted ifelse tables and uniform approx", {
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
  m_ov <- build_model(
    ss_ov,
    transitions = list(
      "a -> b" = function(t, age) 0.05 * exp((age + 1000) + (t - 1000) - 40)
    )
  )
  df_ov <- data.frame(age = c(35, 45, 55))
  options(smkov.auto_r = FALSE)
  ref_ov <- solve_model(m_ov, "a", horizon = 2, steps_per_unit = 6, data = df_ov, threads = 1)
  options(smkov.auto_r = TRUE)
  got_ov <- solve_model(m_ov, "a", horizon = 2, steps_per_unit = 6, data = df_ov, threads = 1)
  expect_true(all(is.finite(got_ov$probability)))
  expect_lt(max(abs(got_ov$probability - ref_ov$probability)), 1e-13)
  expect_identical(unique(sm_report(got_ov)$table$tier), "A")

  # 2. Uniform-grid stats::approx() and stats::approxfun() lower to O(1) sm_interp
  #    with exact parity across rule = 2, custom yleft/yright, and boundary values.
  xs <- seq(20, 80, length.out = 61L)
  ys <- 0.002 + 0.015 / (1 + exp(-0.12 * (xs - 55)))
  af_r2 <- stats::approxfun(xs, ys, rule = 2)
  af_custom <- stats::approxfun(xs, ys, yleft = 0.001, yright = 0.03)
  ss_ap <- state_space(c("a", "b", "c"), c("a -> b", "a -> c", "b -> c"))
  m_ap <- build_model(
    ss_ap,
    transitions = list(
      "a -> b" = function(t, age) stats::approx(xs, ys, xout = age + t, rule = 2)$y,
      "a -> c" = function(t, age) af_r2(age + t),
      "b -> c" = function(t, age) af_custom(age + t)
    )
  )
  # Include below-range (15), exact knot (20, 80), interior, and above-range (85)
  df_ap <- data.frame(age = c(15, 20, 42.3, 79.5, 85))
  options(smkov.auto_r = FALSE)
  ref_ap <- solve_model(m_ap, "a", horizon = 2, steps_per_unit = 6, data = df_ap, threads = 1)
  options(smkov.auto_r = TRUE)
  got_ap <- solve_model(m_ap, "a", horizon = 2, steps_per_unit = 6, data = df_ap, threads = 1)
  expect_lt(max(abs(got_ap$probability - ref_ap$probability)), 1e-13)
  expect_identical(unique(sm_report(got_ap)$table$tier), "A")

  # 3. Multiple ifelse(age + t >= 65, c, 0) transitions hoist positive constants and share one table
  ss_sh <- state_space(c("a", "b", "c", "d"), c("a -> b", "a -> c", "b -> d", "c -> d"))
  m_sh <- build_model(
    ss_sh,
    transitions = list(
      "a -> b" = function(t, age) ifelse(age + t >= 65, 0.35, 0.0),
      "a -> c" = function(t, age) ifelse(age + t >= 65, 0.50, 0.0),
      "b -> d" = function(t, age) ifelse(age + t >= 65, 0.65, 0.0),
      "c -> d" = function(t, age) 0.001 * exp(0.08 * (age + t - 30))
    )
  )
  df_sh <- data.frame(age = c(63, 64.5, 66))
  options(smkov.auto_r = FALSE)
  ref_sh <- solve_model(m_sh, "a", horizon = 3, steps_per_unit = 6, data = df_sh, threads = 1)
  options(smkov.auto_r = TRUE)
  got_sh <- solve_model(m_sh, "a", horizon = 3, steps_per_unit = 6, data = df_sh, threads = 1)
  expect_lt(max(abs(got_sh$probability - ref_sh$probability)), 1e-13)
  expect_identical(unique(sm_report(got_sh)$table$tier), "A")
})

test_that("20-state model with B >= 32 runs the tiled GPU SoA kernel in every precision", {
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

  sc <- make_model_20state(n_profiles = 64L, horizon = 3L, steps_per_unit = 12L)
  dlim <- duration_limits(2, 2, 2)
  r_cpu <- solve_model(
    sc$model,
    "active",
    horizon = 3,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_direct,
    views = list(pv = view_pv(0.02)),
    duration_limits = dlim,
    record_interval = 1,
    threads = 1,
    device = "cpu"
  )

  # GPU float64 (tiled FP64 SoA + register-reduced 1D kernel)
  options(smkov.gpu_precision = "float64")
  r_g64 <- solve_model(
    sc$model,
    "active",
    horizon = 3,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_direct,
    views = list(pv = view_pv(0.02)),
    duration_limits = dlim,
    record_interval = 1,
    threads = 1,
    device = "gpu"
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
    sc$model,
    "active",
    horizon = 3,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_direct,
    views = list(pv = view_pv(0.02)),
    duration_limits = dlim,
    record_interval = 1,
    threads = 1,
    device = "gpu"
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
    sc$model,
    "active",
    horizon = 3,
    steps_per_unit = 12,
    data = sc$data,
    params = sc$params,
    cashflows = sc$cf_direct,
    views = list(pv = view_pv(0.02)),
    duration_limits = dlim,
    record_interval = 1,
    threads = 1,
    device = "gpu"
  )
  expect_true(startsWith(attr(r_g32, "device"), "gpu"))
  expect_lt(max(abs(r_cpu$probability - r_g32$probability)), 1e-4)
  expect_lt(
    max(abs(r_cpu$cashflows$pv - r_g32$cashflows$pv)) / max(1, max(abs(r_cpu$cashflows$pv))),
    1e-4
  )
})
