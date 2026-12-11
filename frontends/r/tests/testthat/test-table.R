# Independent 2D rectangular interpolation reference in plain R (no C++).
ref_1d <- function(knots, vals, q, method, continuity, extrapolate) {
  n <- length(knots)
  out <- numeric(length(q))
  for (i in seq_along(q)) {
    x <- q[i]
    if (is.na(x)) {
      out[i] <- NA_real_
      next
    }
    if (n == 1L) {
      if (x == knots[1L] || extrapolate %in% c("clamp", "linear")) {
        out[i] <- vals[1L]
      } else if (extrapolate == "zero") {
        out[i] <- 0
      } else {
        out[i] <- NA_real_
      }
      next
    }
    if (x < knots[1L]) {
      if (extrapolate == "clamp" || (extrapolate == "linear" && method == "constant")) {
        out[i] <- vals[1L]
      } else if (extrapolate == "zero") {
        out[i] <- 0
      } else if (extrapolate == "linear") {
        out[i] <- vals[1L] + (x - knots[1L]) / (knots[2L] - knots[1L]) * (vals[2L] - vals[1L])
      } else {
        out[i] <- NA_real_
      }
      next
    }
    if (x > knots[n]) {
      if (extrapolate == "clamp" || (extrapolate == "linear" && method == "constant")) {
        out[i] <- vals[n]
      } else if (extrapolate == "zero") {
        out[i] <- 0
      } else if (extrapolate == "linear") {
        out[i] <- vals[n - 1L] +
          (x - knots[n - 1L]) / (knots[n] - knots[n - 1L]) * (vals[n] - vals[n - 1L])
      } else {
        out[i] <- NA_real_
      }
      next
    }
    if (method == "linear") {
      out[i] <- stats::approx(knots, vals, xout = x, method = "linear")$y
    } else {
      f_val <- if (continuity == "left") 1 else 0
      out[i] <- stats::approx(knots, vals, xout = x, method = "constant", f = f_val)$y
    }
  }
  out
}

ref_2d <- function(t_knots, d_knots, mat, tq, dq, method, continuity, extrapolate) {
  out <- numeric(length(tq))
  for (i in seq_along(tq)) {
    # Interpolate each t-row along d, then interpolate along t.
    row_vals <- vapply(
      seq_along(t_knots),
      function(it) {
        ref_1d(d_knots, mat[it, ], dq[i], method[["d"]], continuity[["d"]], extrapolate[["d"]])
      },
      numeric(1)
    )
    if (anyNA(row_vals)) {
      out[i] <- NA_real_
    } else if (
      all(row_vals == 0) &&
        (dq[i] < min(d_knots) || dq[i] > max(d_knots)) &&
        extrapolate[["d"]] == "zero"
    ) {
      out[i] <- 0
    } else {
      out[i] <- ref_1d(
        t_knots,
        row_vals,
        tq[i],
        method[["t"]],
        continuity[["t"]],
        extrapolate[["t"]]
      )
    }
  }
  out
}

test_that("sm_table 1D matches stats::approx across regular/irregular knots and rules", {
  grids <- list(
    regular = c(0, 0.1, 0.2, 0.3, 0.4),
    irregular = c(0, 0.15, 0.5, 1.0, 2.5)
  )
  vals <- c(0.01, 0.025, 0.04, 0.018, 0.055)
  q_base <- c(-0.5, 0, 0.05, 0.1, 0.15, 0.2, 0.2999999999, 0.3, 0.35, 0.4, 0.75, 1.0, 2.5, 3.2)

  for (gname in names(grids)) {
    knots <- grids[[gname]]
    df <- data.frame(t = knots, rate = vals)
    for (meth in c("linear", "constant")) {
      for (cont in c("right", "left")) {
        for (ext in c("clamp", "zero", "linear")) {
          tbl <- sm_table(
            df,
            value = "rate",
            t = "t",
            method = meth,
            continuity = cont,
            extrapolate = ext
          )
          got <- predict(tbl, t = q_base, threads = 1)
          want <- ref_1d(knots, vals, q_base, meth, cont, ext)
          expect_equal(got, want, tolerance = 1e-12, info = paste(gname, meth, cont, ext))
        }
      }
    }
  }

  # Single-knot table and extrapolate = "error"
  df1 <- data.frame(d = 2.0, value = 0.07)
  t1_clamp <- sm_table(df1, d = "d", extrapolate = "clamp")
  expect_equal(predict(t1_clamp, d = c(0, 2, 5)), c(0.07, 0.07, 0.07))
  t1_zero <- sm_table(df1, d = "d", extrapolate = "zero")
  expect_equal(predict(t1_zero, d = c(0, 2, 5)), c(0, 0.07, 0))
  t1_err <- sm_table(df1, d = "d", extrapolate = "error")
  expect_equal(predict(t1_err, d = 2), 0.07)
  expect_error(predict(t1_err, d = 2.5), "outside the table range")
})

test_that("grouped 2D tables match the reference across interpolation methods and offsets", {
  # Group A: irregular t and d; Group B: regular t and d
  time_a <- c(0, 1, 3.5)
  duration_a <- c(0, 0.5, 2.0)
  table_a <- outer(time_a, duration_a, function(t, d) 0.01 + 0.02 * t + 0.03 * d + 0.005 * t * d)

  time_b <- c(0, 1, 2, 3)
  duration_b <- c(0, 0.25, 0.5, 0.75)
  table_b <- outer(time_b, duration_b, function(t, d) 0.05 + 0.01 * t - 0.02 * d)

  df <- rbind(
    data.frame(
      grp = "A",
      tier = 1L,
      t = rep(time_a, each = length(duration_a)),
      d = rep(duration_a, times = length(time_a)),
      rate = as.vector(t(table_a))
    ),
    data.frame(
      grp = "B",
      tier = 2L,
      t = rep(time_b, each = length(duration_b)),
      d = rep(duration_b, times = length(time_b)),
      rate = as.vector(t(table_b))
    )
  )
  # Shuffle input rows to verify internal sorting by (by, t, d)
  set.seed(42)
  df <- df[sample.int(nrow(df)), , drop = FALSE]

  combos <- list(
    list(
      method = c(t = "linear", d = "linear"),
      cont = c(t = "right", d = "right"),
      ext = c(t = "clamp", d = "clamp")
    ),
    list(
      method = c(t = "constant", d = "linear"),
      cont = c(t = "right", d = "right"),
      ext = c(t = "clamp", d = "linear")
    ),
    list(
      method = c(t = "linear", d = "constant"),
      cont = c(t = "right", d = "left"),
      ext = c(t = "zero", d = "clamp")
    ),
    list(
      method = c(t = "constant", d = "constant"),
      cont = c(t = "left", d = "right"),
      ext = c(t = "clamp", d = "zero")
    )
  )

  nd <- data.frame(
    grp = factor(c("A", "A", "A", "B", "B", "B")),
    tier = c(1, 1, 1, 2, 2, 2),
    age = c(0.2, 1.5, 4.0, -0.3, 1.25, 2.8),
    t = c(0.3, 0.5, 0.1, 0.1, 0.75, 0.5),
    d = c(0.0, 1.25, 2.5, 0.25, 0.4, 1.0)
  )

  for (cfg in combos) {
    tbl <- sm_table(
      df,
      value = "rate",
      t = "t",
      d = "d",
      by = c("grp", "tier"),
      t_offset = "age",
      method = cfg$method,
      continuity = cfg$cont,
      extrapolate = cfg$ext
    )
    got <- predict(tbl, nd, threads = 1)
    want <- c(
      ref_2d(
        time_a,
        duration_a,
        table_a,
        nd$t[1:3] + nd$age[1:3],
        nd$d[1:3],
        cfg$method,
        cfg$cont,
        cfg$ext
      ),
      ref_2d(
        time_b,
        duration_b,
        table_b,
        nd$t[4:6] + nd$age[4:6],
        nd$d[4:6],
        cfg$method,
        cfg$cont,
        cfg$ext
      )
    )
    expect_equal(got, want, tolerance = 1e-12)
  }

  # Grid recycling convenience in predict(): single-row data + vector t + scalar d
  tbl <- sm_table(df, value = "rate", t = "t", d = "d", by = c("grp", "tier"), method = "linear")
  ts <- seq(0, 3.5, by = 0.5)
  got_grid <- predict(tbl, data = data.frame(grp = "A", tier = 1L), t = ts, d = 0.5)
  want_grid <- ref_2d(
    time_a,
    duration_a,
    table_a,
    ts,
    rep(0.5, length(ts)),
    c(t = "linear", d = "linear"),
    c(t = "right", d = "right"),
    c(t = "clamp", d = "clamp")
  )
  expect_equal(got_grid, want_grid, tolerance = 1e-12)
})

test_that("sm_table handles 0D grouped lookup, missing_group, and input validation", {
  df0 <- data.frame(
    seg = c("std", "vip", "std"),
    flag = c(FALSE, FALSE, TRUE),
    value = c(0.01, 0.005, 0.02)
  )
  t0 <- sm_table(df0, by = c("seg", "flag"))
  expect_equal(
    predict(t0, data.frame(seg = c("vip", "std", "std"), flag = c(FALSE, TRUE, FALSE))),
    c(0.005, 0.02, 0.01)
  )
  expect_error(
    predict(t0, data.frame(seg = "vip", flag = TRUE)),
    "unknown group"
  )

  t0_fb <- sm_table(df0, by = c("seg", "flag"), missing_group = 0.09)
  expect_equal(
    predict(t0_fb, data.frame(seg = c("vip", "other"), flag = c(TRUE, FALSE))),
    c(0.09, 0.09)
  )

  # Validation catches incomplete 2D grids and duplicate knots
  bad_2d <- data.frame(t = c(0, 0, 1), d = c(0, 1, 0), value = c(1, 2, 3))
  expect_error(sm_table(bad_2d, t = "t", d = "d"), "complete rectangular")

  dup_1d <- data.frame(t = c(0, 1, 1), value = c(1, 2, 3))
  expect_error(sm_table(dup_1d, t = "t"), "duplicate `t` knots")

  # Missing queries stay NA and NaN stays NaN, as in stats::approx().
  rates <- sm_table(data.frame(t = c(0, 1), value = c(0.1, 0.3)), t = "t")
  got <- predict(rates, t = c(NA, NaN, 0.5))
  expect_identical(is.nan(got), c(FALSE, TRUE, FALSE))
  expect_identical(is.na(got), c(TRUE, TRUE, FALSE))
  expect_equal(got[[3L]], 0.2)

  expect_error(sm_table(df0, t_offset = "age"), "requires `t`")
  expect_output(print(t0), "<sm_table>")
})

test_that("sm_table in solve_model matches plain-R approxfun oracle across all CPU paths", {
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "disabled -> healthy", "healthy -> dead", "disabled -> dead")
  )

  # 1. Grouped 1D time table with t_offset = "age" (attained age)
  onset_df <- data.frame(
    sex = rep(c("F", "M"), each = 4),
    t = rep(c(30, 40, 50, 60), 2),
    rate = c(0.01, 0.02, 0.04, 0.07, 0.015, 0.03, 0.055, 0.09)
  )
  # 2. Grouped 2D (t, d) table with mixed methods (constant right in t, linear in d)
  rec_df <- expand.grid(
    sex = c("F", "M"),
    prod = c(1L, 2L),
    t = c(0, 1.5, 3.0),
    d = c(0, 0.5, 2.0),
    stringsAsFactors = FALSE
  )
  rec_df$rate <- with(
    rec_df,
    (ifelse(sex == "F", 0.18, 0.14) + 0.03 * prod) * exp(-0.4 * d) * (1 - 0.05 * t)
  )
  # 3. 1D duration-only table combined with sm_product()
  mort_d_df <- data.frame(d = c(0, 0.5, 1.5, 3.0), mult = c(2.0, 1.6, 1.2, 1.0))
  # 4. Grouped 1D time table for cashflows (step left-continuous)
  pay_df <- data.frame(
    prod = rep(c(1L, 2L), each = 3),
    t = rep(c(0, 1.5, 3.0), 2),
    pay = c(100, 120, 140, 200, 220, 260)
  )

  tbl_onset <- sm_table(
    onset_df,
    value = "rate",
    t = "t",
    by = "sex",
    t_offset = "age",
    method = "linear"
  )
  tbl_rec <- sm_table(
    rec_df,
    value = "rate",
    t = "t",
    d = "d",
    by = c("sex", "prod"),
    method = c(t = "constant", d = "linear"),
    continuity = c(t = "right", d = "right")
  )
  tbl_mort_d <- sm_table(mort_d_df, value = "mult", d = "d", method = "linear")
  tbl_pay <- sm_table(
    pay_df,
    value = "pay",
    t = "t",
    by = "prod",
    method = "constant",
    continuity = "left"
  )

  m_tbl <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = tbl_onset,
      "disabled -> healthy" = tbl_rec,
      "healthy -> dead" = 0.005,
      "disabled -> dead" = sm_product(tbl_mort_d, function(t, age) {
        0.005 * exp(0.03 * (age + t - 35))
      })
    )
  )
  cf_tbl <- cashflows(ss, benefit = cf_state_rate(disabled = tbl_pay))

  # Independent plain-R reference functions using ref_1d / ref_2d (zero sm_table code)
  fn_onset <- function(t, sex, age) {
    n <- max(length(t), length(sex), length(age))
    tv <- rep_len(t, n)
    sv <- rep_len(sex, n)
    av <- rep_len(age, n)
    out <- numeric(n)
    for (sx in unique(sv)) {
      idx <- which(sv == sx)
      sub <- onset_df[onset_df$sex == sx, ]
      o <- order(sub$t)
      out[idx] <- ref_1d(sub$t[o], sub$rate[o], tv[idx] + av[idx], "linear", "right", "clamp")
    }
    out
  }
  fn_rec <- function(t, d, sex, prod) {
    n <- max(length(t), length(d), length(sex), length(prod))
    tv <- rep_len(t, n)
    dv <- rep_len(d, n)
    sv <- rep_len(sex, n)
    pv <- rep_len(prod, n)
    out <- numeric(n)
    keys <- paste(sv, pv, sep = "|")
    for (k in unique(keys)) {
      idx <- which(keys == k)
      parts <- strsplit(k, "|", fixed = TRUE)[[1L]]
      sub <- rec_df[rec_df$sex == parts[1L] & rec_df$prod == as.integer(parts[2L]), ]
      tk <- sort(unique(sub$t))
      dk <- sort(unique(sub$d))
      o <- order(sub$t, sub$d)
      mat <- matrix(sub$rate[o], nrow = length(tk), ncol = length(dk), byrow = TRUE)
      out[idx] <- ref_2d(
        tk,
        dk,
        mat,
        tv[idx],
        dv[idx],
        c(t = "constant", d = "linear"),
        c(t = "right", d = "right"),
        c(t = "clamp", d = "clamp")
      )
    }
    out
  }
  fn_mort_d <- function(d) ref_1d(mort_d_df$d, mort_d_df$mult, d, "linear", "right", "clamp")
  fn_pay <- function(t, prod) {
    n <- max(length(t), length(prod))
    tv <- rep_len(t, n)
    pv <- rep_len(prod, n)
    out <- numeric(n)
    for (pr in unique(pv)) {
      idx <- which(pv == pr)
      sub <- pay_df[pay_df$prod == pr, ]
      o <- order(sub$t)
      out[idx] <- ref_1d(sub$t[o], sub$pay[o], tv[idx], "constant", "left", "clamp")
    }
    out
  }

  old <- options(smkov.kernel = "generic", smkov.auto_r = FALSE, smkov.hints = FALSE)
  on.exit(options(old), add = TRUE)

  m_ref <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = fn_onset,
      "disabled -> healthy" = fn_rec,
      "healthy -> dead" = 0.005,
      "disabled -> dead" = sm_product(fn_mort_d, function(t, age) {
        0.005 * exp(0.03 * (age + t - 35))
      })
    )
  )
  cf_ref <- cashflows(ss, benefit = cf_state_rate(disabled = fn_pay))

  # Portfolio with repeated groups (exercises group-deduplicated tabulation too)
  pop <- data.frame(
    sex = rep(c("F", "M", "F", "M", "M", "F"), 2),
    prod = rep(c(1L, 1L, 2L, 2L, 1L, 2L), 2),
    age = rep(c(32, 41, 48, 55, 38, 45), 2)
  )
  views <- list(pv = view_pv(0.02))

  res_ref <- solve_model(
    m_ref,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_ref,
    views = views,
    record_interval = 1,
    threads = 1
  )
  res_gen <- solve_model(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    threads = 1
  )
  expect_equal(res_gen$probability, res_ref$probability, tolerance = 1e-12)
  expect_equal(res_gen$cashflows$pv, res_ref$cashflows$pv, tolerance = 1e-12)

  # Fused kernel parity (uses built-in or compiled fused kernel)
  old_fused <- options(smkov.kernel = "auto")
  local_compiled()
  res_fused <- solve_model(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    threads = 1
  )
  options(old_fused)
  expect_equal(res_fused$probability, res_ref$probability, tolerance = 1e-12)
  expect_equal(res_fused$cashflows$pv, res_ref$cashflows$pv, tolerance = 1e-12)

  # Multi-thread + multi-batch
  res_par <- solve_model(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    batch_size = 4,
    threads = 2
  )
  expect_equal(res_par$probability, res_ref$probability, tolerance = 1e-12)
  expect_equal(res_par$cashflows$pv, res_ref$cashflows$pv, tolerance = 1e-12)

  # Aggregate = TRUE with weights (verifies character/integer by-column aggregation)
  w <- seq_len(nrow(pop)) * 0.5
  res_agg <- solve_model(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    aggregate = TRUE,
    weights = w,
    threads = 1
  )
  expect_equal(
    as.numeric(res_agg$cashflows$pv),
    as.numeric(sum(w * res_ref$cashflows$pv)),
    tolerance = 1e-12
  )

  # sm_prepare() with fresh portfolio data
  prep <- sm_prepare(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop,
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    threads = 1
  )
  pop2 <- pop[c(4, 2, 1), , drop = FALSE]
  res_prep <- solve_model(prep, data = pop2)
  expect_equal(
    res_prep$probability,
    res_ref$probability[, c(4, 2, 1), , drop = FALSE],
    tolerance = 1e-12
  )
  expect_equal(res_prep$cashflows$pv, res_ref$cashflows$pv[c(4, 2, 1)], tolerance = 1e-12)

  # Report classifies sm_table as tier A (no R fallback)
  old_rep <- options(smkov.report = TRUE)
  res_rep <- solve_model(
    m_tbl,
    "healthy",
    horizon = 3,
    steps_per_unit = 8,
    data = pop[1:4, , drop = FALSE],
    cashflows = cf_tbl,
    views = views,
    record_interval = 1,
    threads = 1
  )
  options(old_rep)
  rep_df <- sm_report(res_rep)
  expect_true(all(rep_df$tier == "A"))

  # Out-of-range abort in solve_model() when extrapolate = "error"
  tbl_err <- sm_table(
    data.frame(t = c(0, 1), rate = c(0.01, 0.02)),
    value = "rate",
    t = "t",
    extrapolate = "error"
  )
  m_err <- build_model(
    state_space(c("alive", "dead"), "alive -> dead"),
    transitions = list("alive -> dead" = tbl_err)
  )
  expect_error(
    solve_model(m_err, "alive", horizon = 2, steps_per_unit = 4, record_interval = 1, threads = 1),
    "extrapolate"
  )
})
