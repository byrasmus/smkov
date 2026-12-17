test_that("unified solver preserves sparse events in duration rows with constant hazards", {
  skip_on_cran()
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> a", "b -> c"))
  model <- build_model(
    ss,
    list("a -> b" = 0.1, "b -> a" = function(age) 0.1 + age * 0.001, "b -> c" = 0.05)
  )
  pay <- function(d, age) (1 + d) * age
  cf <- cashflows(
    ss,
    rate = cf_state_rate(b = pay, c = pay),
    jump = cf_transition_lump("b -> a" = pay),
    scheduled = cf_scheduled_event(when = function(event) event, b = pay, c = pay),
    duration = cf_duration_event(at = list(b = 0.75, c = 0.75), b = pay, c = pay)
  )
  data <- data.frame(age = 40:50, event = rep(c(0.5, 1, 1.5), length.out = 11L))
  initial <- initial_distribution(list(
    a = list(mass = 0.8, duration = 0),
    b = list(mass = 0.2, duration = 0.25)
  ))
  run <- function(d, threads) {
    solve_model(
      model,
      initial,
      3,
      4,
      data = d,
      probability = prob_full(),
      cashflows = cf,
      duration_limits = duration_limits(probability = 1),
      threads = threads,
      device = "cpu"
    )
  }
  one <- run(data, 1L)
  two <- run(data, 2L)
  expect_identical(attr(two, "kernel"), "compiled")
  expect_equal(two$probability, one$probability, tolerance = 1e-12)
  expect_equal(two$cashflows, one$cashflows, tolerance = 1e-12)
  for (b in c(1L, 6L, 11L)) {
    alone <- run(data[b, , drop = FALSE], 1L)
    expect_equal(alone$probability$density[, 1, , ], two$probability$density[, b, , ], tolerance = 1e-12)
  }
})

test_that("duration lump payments scale exit mass before multiplying large amounts", {
  skip_on_cran()
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  model <- build_model(ss, list("a -> b" = 100, "b -> c" = 0.01))
  init <- initial_distribution(list(a = list(mass = 10, duration = 0)), normalise = FALSE)
  cf <- cashflows(
    ss,
    jump = cf_transition_lump("b -> c" = function(d, amount) amount * (1 + 0.1 * d))
  )
  data <- data.frame(amount = rep(.Machine$double.xmax / 4, 4))
  res <- solve_model(
    model,
    init,
    1,
    4,
    data = data,
    cashflows = cf,
    threads = 1L,
    device = "cpu"
  )
  expect_identical(attr(res, "kernel"), "compiled")
  expect_true(all(is.finite(res$cashflows$raw$jump)))
  # Linear scaling in amount: comparing against unit amount confirms exact scaling without overflow.
  unit <- solve_model(
    model,
    init,
    1,
    4,
    data = data.frame(amount = rep(1, 4)),
    cashflows = cf,
    threads = 1L,
    device = "cpu"
  )
  expect_equal(
    res$cashflows$raw$jump / (.Machine$double.xmax / 4),
    unit$cashflows$raw$jump,
    tolerance = 1e-12
  )
})

test_that("duration-row tables solve with lane-independent bits", {
  skip_on_cran()
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  base <- sm_sum(function(x) 0.1 + 0.02 * x, function(d) 0.02 * d, function(t) 0.0002 * t)
  model <- build_model(ss, transitions = list("a -> b" = base, "b -> a" = base))
  pay <- sm_sum(1, sm_product(5, base))
  cf <- cashflows(
    ss,
    rate = cf_state_rate(a = pay, b = pay),
    jump = cf_transition_lump("a -> b" = pay, "b -> a" = pay)
  )
  views <- list(
    total = view_total(weight = function(t) exp(-0.02 * t), cumulate = TRUE),
    raw = view_raw()
  )
  data <- data.frame(x = c(0.1, 0.5, 1.2, 2.3, 0.8, 1.7, 3.1))
  run <- function(d, limit = NULL, threads = 2L) {
    solve_model(
      model,
      "a",
      3,
      6,
      data = d,
      cashflows = cf,
      views = views,
      probability = prob_full(),
      record_interval = 1,
      duration_limits = duration_limits(probability = limit),
      threads = threads
    )
  }
  for (limit in list(NULL, 1)) {
    compiled <- run(data, limit = limit, threads = 2L)
    one_t <- run(data, limit = limit, threads = 1L)
    expect_identical(one_t$probability, compiled$probability)
    expect_identical(one_t$cashflows, compiled$cashflows)
    for (b in c(1L, 2L, 4L, 7L)) {
      alone <- run(data[b, , drop = FALSE], limit = limit, threads = 1L)
      expect_identical(unname(alone$cashflows$total), unname(compiled$cashflows$total[b]))
      expect_identical(
        unname(alone$probability$density[, 1, , ]),
        unname(compiled$probability$density[, b, , ])
      )
      expect_identical(
        unname(alone$probability$point_mass$value[, 1, ]),
        unname(compiled$probability$point_mass$value[, b, ])
      )
      if (!is.null(limit)) {
        expect_identical(
          unname(alone$probability$tail$value[, 1, ]),
          unname(compiled$probability$tail$value[, b, ])
        )
      }
    }
    mixed <- run(data.frame(x = c(0.1, 200.0, 0.5, 500.0)), limit = limit, threads = 1L)
    alone1 <- run(data.frame(x = 0.1), limit = limit, threads = 1L)
    expect_identical(unname(mixed$cashflows$total[1]), unname(alone1$cashflows$total[1]))
    expect_identical(
      unname(mixed$probability$density[, 1, , ]),
      unname(alone1$probability$density[, 1, , ])
    )
  }
})

test_that("unified compiled solver covers Markov states, dual packs and sparse events", {
  skip_on_cran()
  ss3 <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "active -> dead", "disabled -> active", "disabled -> dead")
  )
  m_dur <- build_model(
    ss3,
    transitions = list(
      "active -> disabled" = function(t, age) 0.01 * (1 + 0.02 * (age + t)),
      "active -> dead" = function(t, age) 0.004 * (1 + 0.01 * (age + t)),
      "disabled -> active" = function(d) 0.35 * exp(-0.6 * d),
      "disabled -> dead" = function(d, age) (0.02 + 0.03 * exp(-0.4 * d)) * (1 + 0.005 * age)
    )
  )
  cf_dur <- cashflows(
    ss3,
    prem = cf_state_rate(active = -100),
    ben = cf_state_rate(disabled = function(d) 1000 * (d >= 0.25)),
    death = cf_transition_lump("active -> dead" = 5000, "disabled -> dead" = 5000)
  )
  views3 <- list(
    raw = view_raw(),
    pv = view_total(weight = function(t) exp(-0.02 * t), cumulate = TRUE)
  )
  port11 <- data.frame(age = seq(35, 65, length.out = 11))
  res_dur <- solve_model(
    m_dur,
    "active",
    3,
    6,
    data = port11,
    cashflows = cf_dur,
    views = views3,
    probability = prob_state(),
    record_interval = 1,
    threads = 2L
  )
  for (b in c(1L, 5L, 8L, 11L)) {
    alone <- solve_model(
      m_dur,
      "active",
      3,
      6,
      data = port11[b, , drop = FALSE],
      cashflows = cf_dur,
      views = views3,
      probability = prob_state(),
      record_interval = 1,
      threads = 1L
    )
    expect_identical(unname(alone$cashflows$pv), unname(res_dur$cashflows$pv[b]))
    expect_identical(unname(alone$probability[, 1, ]), unname(res_dur$probability[, b, ]))
  }

  m_mk <- build_model(
    ss3,
    transitions = list(
      "active -> disabled" = function(t, age) 0.04 + 0.002 * t + 0.0005 * age,
      "active -> dead" = function(t, age) 0.015 + 0.001 * t + 0.0002 * age,
      "disabled -> active" = function(t, age) 0.03 + 0.001 * t + 0.0001 * age,
      "disabled -> dead" = function(t, age) 0.025 + 0.001 * t + 0.0003 * age
    )
  )
  init_mk <- initial_distribution(list(
    active = list(mass = 0.85, duration = 0),
    disabled = list(mass = 0.15, duration = 1.0)
  ))
  cf_mk <- cashflows(
    ss3,
    ben = cf_state_rate(disabled = function(age) 500 + 2 * age),
    death = cf_transition_lump("active -> dead" = 2000, "disabled -> dead" = 2000)
  )
  res_mk <- solve_model(
    m_mk,
    init_mk,
    4,
    6,
    data = port11,
    cashflows = cf_mk,
    views = views3,
    probability = prob_state(),
    record_interval = 1 / 6,
    threads = 2L
  )
  for (b in c(1L, 6L, 11L)) {
    alone <- solve_model(
      m_mk,
      init_mk,
      4,
      6,
      data = port11[b, , drop = FALSE],
      cashflows = cf_mk,
      views = views3,
      probability = prob_state(),
      record_interval = 1 / 6,
      threads = 1L
    )
    expect_equal(unname(alone$cashflows$pv), unname(res_mk$cashflows$pv[b]), tolerance = 1e-14)
    expect_equal(unname(alone$probability[, 1, ]), unname(res_mk$probability[, b, ]), tolerance = 1e-14)
  }

  ss7 <- state_space(
    paste0("s", 0:6),
    c("s0 -> s1", "s1 -> s2", "s2 -> s3", "s3 -> s4", "s4 -> s5", "s5 -> s6")
  )
  tr7 <- list(
    "s0 -> s1" = 0.08,
    "s1 -> s2" = function(d) 0.12 * exp(-0.3 * d),
    "s2 -> s3" = 0.10,
    "s3 -> s4" = 0.09,
    "s4 -> s5" = 0.07,
    "s5 -> s6" = 0.05
  )
  m7 <- build_model(ss7, transitions = tr7)
  cf7 <- cashflows(
    ss7,
    rate = cf_state_rate(s0 = -1, s1 = -1, s2 = -1),
    lump = cf_transition_lump("s0 -> s1" = 5, "s1 -> s2" = 5),
    bonus = cf_scheduled_event(when = function(ev_t) ev_t, s0 = 3, s1 = 4)
  )
  views7 <- list(raw = view_raw(), total = view_total(), term = view_total(cumulate = TRUE))
  d7 <- data.frame(ev_t = c(0.5, 1.0, 1.5, 0.5, 2.0, 2.5, 1.0, 3.0, 3.5))
  res7 <- solve_model(
    m7,
    "s0",
    4,
    6,
    data = d7,
    cashflows = cf7,
    views = views7,
    probability = prob_state(),
    record_interval = 1 / 6,
    threads = 2L
  )
  ref7 <- withr::with_options(
    list(smkov.reuse = FALSE),
    solve_model(
      m7,
      "s0",
      4,
      6,
      data = d7,
      cashflows = cf7,
      views = views7,
      probability = prob_state(),
      record_interval = 1 / 6,
      threads = 1L
    )
  )
  expect_lt(worst_diff(res7$probability, ref7$probability), 1e-12)
  expect_lt(worst_diff(res7$cashflows, ref7$cashflows), 1e-12)
})

test_that("constant-hazard point lanes and scaled terminal groups match solo solves", {
  skip_on_cran()
  ss_ch <- state_space(c("alive", "dead"), "alive -> dead")
  m_ch <- build_model(ss_ch, transitions = list("alive -> dead" = function(mu) mu))
  cf_ch <- cashflows(ss_ch, annuity = cf_state_rate(alive = 1000))
  d_ch <- data.frame(mu = seq(0.005, 0.08, length.out = 11))
  views_ch <- list(pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE))
  res_ch <- solve_model(
    m_ch,
    "alive",
    10,
    20,
    data = d_ch,
    record_interval = 0.5,
    probability = NULL,
    cashflows = cf_ch,
    views = views_ch,
    threads = 2L
  )
  for (b in c(1L, 8L, 11L)) {
    alone <- solve_model(
      m_ch,
      "alive",
      10,
      20,
      data = d_ch[b, , drop = FALSE],
      record_interval = 0.5,
      probability = NULL,
      cashflows = cf_ch,
      views = views_ch,
      threads = 1L
    )
    expect_identical(unname(alone$cashflows$pv), unname(res_ch$cashflows$pv[b]))
  }

  ss_s <- state_space(c("active", "disabled"), "active -> disabled")
  m_s <- build_model(ss_s, transitions = list("active -> disabled" = 0.15))
  core <- sm_product(function(d) exp(-0.2 * d), function(t) 1 + 0.01 * t)
  cf_s <- cashflows(
    ss_s,
    c1 = cf_state_rate(disabled = cf_scaled("base", weight = function(t, a1) a1 * (1 + 0.03 * t))),
    c2 = cf_state_rate(disabled = cf_scaled("base", weight = function(t, a2) a2 * (1 + 0.02 * t))),
    cores = list(base = core)
  )
  d_s <- data.frame(a1 = seq(0.5, 2.0, length.out = 13), a2 = seq(2.0, 0.5, length.out = 13))
  v_s <- list(
    raw = view_raw(cumulate = TRUE),
    tot = view_total(weight = function(t) exp(-0.01 * t), cumulate = TRUE)
  )
  res_s <- solve_model(
    m_s,
    "active",
    4,
    6,
    data = d_s,
    probability = NULL,
    cashflows = cf_s,
    views = v_s,
    threads = 2L
  )
  ref_s <- withr::with_options(
    list(smkov.reuse = FALSE),
    solve_model(
      m_s,
      "active",
      4,
      6,
      data = d_s,
      probability = NULL,
      cashflows = cf_s,
      views = v_s,
      threads = 1L
    )
  )
  expect_lt(worst_diff(res_s$cashflows, ref_s$cashflows), 1e-12)
})

test_that("unified compiled kernel runs without an external C++ compiler", {
  withr::local_options(
    smkov.device = "cpu",
    smkov.hints = FALSE,
    smkov.report = TRUE
  )
  local_mocked_bindings(
    build_module = function(...) stop("external compiler must not be called"),
    .package = "smkov"
  )

  dat <- data.frame(age = c(35, 50, 65))
  ss2 <- state_space(c("alive", "dead"), "alive -> dead")
  m2 <- build_model(
    ss2,
    transitions = list(
      "alive -> dead" = function(t, age) 0.002 * exp(0.05 * (age + t - 40))
    )
  )
  r2 <- solve_model(m2, "alive", 5, 4, data = dat, threads = 2L)
  g2 <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m2, "alive", 5, 4, data = dat, threads = 1L)
  )
  expect_identical(attr(r2, "kernel"), "compiled")
  expect_true(sm_report(r2)$optimal)
  expect_lt(worst_diff(r2$probability, g2$probability), 1e-12)

  ss3 <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "active -> dead", "disabled -> active", "disabled -> dead")
  )
  m3 <- build_model(
    ss3,
    transitions = list(
      "active -> disabled" = function(t, age) 0.01 * exp(0.04 * (age + t - 40)),
      "active -> dead" = function(t, age) 0.002 * exp(0.08 * (age + t - 40)),
      "disabled -> active" = function(d) 0.08 * exp(-0.5 * d),
      "disabled -> dead" = function(t, d, age) {
        0.005 * exp(0.06 * (age + t - 40) - 0.3 * sqrt(d + 0.1))
      }
    )
  )
  r3 <- solve_model(m3, "active", 5, 4, data = dat, threads = 2L)
  g3 <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m3, "active", 5, 4, data = dat, threads = 1L)
  )
  expect_identical(attr(r3, "kernel"), "compiled")
  expect_true(sm_report(r3)$optimal)
  expect_lt(worst_diff(r3$probability, g3$probability), 1e-12)
})

test_that("unified compiled solver covers native compiled sm_cpp() leaves", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_test_cache()
  ss <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "active -> dead", "disabled -> active", "disabled -> dead")
  )
  inc_cpp <- sm_cpp("0.02 * std::exp(0.03 * (age + t - 40.0))", data = "age")
  pay_cpp <- sm_cpp("100.0 + 2.0 * age + 5.0 * t", data = "age")
  m <- build_model(
    ss,
    transitions = list(
      "active -> disabled" = inc_cpp,
      "active -> dead" = function(t, age) 0.005 * exp(0.04 * (age + t - 40)),
      "disabled -> active" = function(d) 0.25 * exp(-0.5 * d),
      "disabled -> dead" = function(d) 0.03 * (1 + 0.1 * d)
    )
  )
  cf <- cashflows(
    ss,
    prem = cf_state_rate(active = -100, disabled = pay_cpp),
    death = cf_transition_lump("active -> dead" = 5000, "disabled -> dead" = 5000)
  )
  views <- list(pv = view_total(weight = function(t) exp(-0.02 * t), cumulate = TRUE))
  df <- data.frame(age = seq(35, 65, length.out = 11))
  res <- solve_model(
    m,
    "active",
    3,
    6,
    data = df,
    cashflows = cf,
    views = views,
    probability = prob_state(),
    record_interval = 1,
    threads = 2L
  )
  expect_identical(attr(res, "kernel"), "compiled")
  for (b in c(1L, 5L, 11L)) {
    alone <- solve_model(
      m,
      "active",
      3,
      6,
      data = df[b, , drop = FALSE],
      cashflows = cf,
      views = views,
      probability = prob_state(),
      record_interval = 1,
      threads = 1L
    )
    expect_identical(unname(alone$cashflows$pv), unname(res$cashflows$pv[b]))
    expect_identical(unname(alone$probability[, 1, ]), unname(res$probability[, b, ]))
  }
})
