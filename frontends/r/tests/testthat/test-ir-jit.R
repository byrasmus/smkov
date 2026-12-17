test_that("the model graph shares live expressions and omits unreachable output work", {
  ns <- asNamespace("smkov")
  withr::local_options(smkov.reuse = TRUE, smkov.auto_r = TRUE)
  ss <- state_space(c("a", "b", "side", "end"), c("a -> b", "a -> side", "b -> end", "side -> end"))
  shared <- function(level) 0.001 * (level + 1)
  dead <- function(dead_field) dead_field
  m <- build_model(
    ss,
    transitions = list(
      "a -> b" = shared,
      "a -> side" = 0.02,
      "b -> end" = shared,
      "side -> end" = dead
    ),
    derived = list(
      base = function(age) age / 2,
      level = function(base) 1 + base,
      dead_field = function(age) stop("dead field")
    )
  )
  cf <- cashflows(
    ss,
    paid = cf_state_rate(b = shared),
    scaled = cf_state_rate(b = cf_scaled("core", weight = shared)),
    ignored = cf_scheduled_event(when = function(dead_field) dead_field, side = dead),
    cores = list(core = 1)
  )
  views <- list(
    paid = view_raw("paid"),
    scaled = view_raw("scaled"),
    weighted = view_group("paid", weight = shared)
  )
  data <- data.frame(age = c(40, 50))
  run <- function() {
    solve_model(
      m,
      "a",
      2,
      4,
      data = data,
      cashflows = cf,
      views = views,
      probability = NULL,
      batch_size = 1L
    )
  }
  used <- run()
  independent <- withr::with_options(list(smkov.reuse = FALSE), run())
  expect_identical(used$cashflows, independent$cashflows)
})

test_that("normalized programs keep independent bindings and preserve operand order", {
  withr::local_options(smkov.reuse = TRUE, smkov.auto_r = TRUE)
  ss <- state_space(c("a", "b"), "a -> b")
  f <- function(t) t + 0.01
  g <- function(t) ((t + 0.01))
  h <- function(t) 0.01 + t
  for (sp in list(f, g, h, sm_product(f, h), sm_product(h, f))) {
    m <- build_model(ss, transitions = list("a -> b" = sp))
    r1 <- solve_model(m, "a", 2, 4)
    r2 <- withr::with_options(list(smkov.auto_r = FALSE), solve_model(m, "a", 2, 4))
    expect_equal(r1$probability, r2$probability, tolerance = 1e-12)
  }
})

test_that("scheduled and duration targets can reference the same live input", {
  withr::local_options(smkov.reuse = TRUE)
  ss <- state_space(c("a", "b"), "a -> b")
  model <- build_model(ss, transitions = list("a -> b" = 0.05))
  event <- function(target) target
  cf <- cashflows(
    ss,
    calendar = cf_scheduled_event(event, a = 2),
    waiting = cf_duration_event(at = list(a = event), a = 3)
  )
  data <- data.frame(age = c(40, 60))
  derived <- list(target = function(age) age / 40)
  views <- list(raw = view_raw())
  run <- function() {
    solve_model(
      model,
      "a",
      2,
      4,
      data = data,
      cashflows = cf,
      views = views,
      probability = NULL,
      derived = derived,
      batch_size = 1L
    )
  }
  expect_identical(
    run()$cashflows,
    withr::with_options(list(smkov.reuse = FALSE), run())$cashflows
  )
})

test_that("axis tables handle captures, indexed params and scalar tables without N02", {
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), "a -> b")

  e <- new.env(parent = baseenv())
  e$b0 <- 0.005
  f1 <- function(d, w) {
    u <- d^2 + w[1]
    z <- floor(d) + ceiling(d) + trunc(d)
    cond <- !(d < 1) & ((d %% 2) > 0.5 | (d %/% 2) >= 1)
    pmin(0.1, 0.08, ifelse(cond, b0 + 0.001 * u + 1e-4 * pi, 0.002 + 1e-4 * z))
  }
  environment(f1) <- e

  m1 <- build_model(ss, transitions = list("a -> b" = f1))
  r1 <- solve_model(m1, "a", 3, 4, params = list(w = c(0.1, 0.2)))
  r1_ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m1, "a", 3, 4, params = list(w = c(0.1, 0.2)))
  )
  expect_identical(sm_report(r1)$table$tier, "A")
  expect_false(sm_report(r1_ref)$table$tier == "A")
  expect_tree_equal(r1$probability, r1_ref$probability, tol = 1e-12)

  # Updated environment binding takes effect on rebuild
  e$b0 <- 0.04
  m1b <- build_model(ss, transitions = list("a -> b" = f1))
  r1b <- solve_model(m1b, "a", 3, 4, params = list(w = c(0.1, 0.2)))
  expect_gt(
    r1b$probability[dim(r1b$probability)[1], 1, "b"],
    r1$probability[dim(r1$probability)[1], 1, "b"] + 0.01
  )

  # 0/2-axis plain R with unused arguments stays native
  m0 <- build_model(ss, transitions = list("a -> b" = function(t, d, age) 0.01))
  r0 <- solve_model(m0, "a", 2, 4, params = list(age = 40))
  expect_identical(sm_report(r0)$table$tier, "A")

  # Length-1 parameter table in sm_interp stays native
  m_len1 <- build_model(ss, transitions = list("a -> b" = function(d, tab) sm_interp(tab, d)))
  r_len1 <- solve_model(m_len1, "a", 2, 4, params = list(tab = 0.02))
  r_len1_ref <- solve_model(build_model(ss, transitions = list("a -> b" = 0.02)), "a", 2, 4)
  expect_identical(sm_report(r_len1)$table$tier, "A")
  expect_tree_equal(r_len1$probability, r_len1_ref$probability, tol = 1e-12)
})

test_that("in-process IR JIT compiles 2-axis and 3-axis R functions without a C++ compiler", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.report = TRUE,
    smkov.hints = FALSE
  )
  local_mocked_bindings(
    build_module = function(...) stop("external compiler must not be called"),
    .package = "smkov"
  )
  ss <- state_space(
    c("active", "disabled", "dead"),
    c("active -> disabled", "disabled -> active", "disabled -> dead", "active -> dead")
  )
  shift <- 45
  rate_2d <- function(t, age) 0.002 * exp(0.04 * pmax(0, age + t - shift))
  rate_3d <- function(t, d, age, w, q) {
    lin <- as.vector(cbind(age / 50, t / 10, d) %*% w)
    0.01 * exp(tanh(lin)) + sm_interp(q, d * 2) + ifelse(age > 50 & d >= 0.5, 0.005, 0)
  }
  pay_3d <- function(t, d, age) {
    100 *
      (1 + 0.01 * ((age + t) %% 5) + 0.02 * (d %/% 0.5) + 0.005 * pmin(d^2, 4)) *
      ifelse(!(d < 0.25) | age >= 60, 1, 0.5)
  }
  m <- build_model(
    ss,
    transitions = list(
      "active -> disabled" = rate_2d,
      "disabled -> active" = 0.05,
      "disabled -> dead" = rate_3d,
      "active -> dead" = 0.01
    )
  )
  cf <- cashflows(ss, benefit = cf_state_rate(disabled = pay_3d))
  dat <- data.frame(age = c(38, 46, 54, 62, 70))
  par <- list(w = c(0.2, 0.1, -0.3), q = c(0.002, 0.004, 0.008, 0.012))
  run_mode <- function(mode, auto = TRUE) {
    withr::with_options(
      list(smkov.ir_jit = mode, smkov.auto_r = auto),
      solve_model(
        m,
        "active",
        3,
        6,
        data = dat,
        params = par,
        cashflows = cf,
        batch_size = 3L,
        threads = 2L,
        duration_limits = duration_limits(intensity = 1.5)
      )
    )
  }
  ref <- run_mode("auto", auto = FALSE)
  res_jit <- run_mode("jit")
  res_int <- run_mode("interpret")
  expect_identical(unique(sm_report(res_jit)$table$tier), "A")
  expect_identical(unique(sm_report(res_int)$table$tier), "A")
  expect_equal(res_jit$probability, ref$probability, tolerance = 1e-12)
  expect_equal(res_int$probability, ref$probability, tolerance = 1e-12)
  expect_equal(res_jit$cashflows, ref$cashflows, tolerance = 1e-12)
  expect_equal(res_int$cashflows, ref$cashflows, tolerance = 1e-12)
  expect_equal(res_jit$probability, res_int$probability, tolerance = 1e-12)
  expect_error(run_mode("bogus"), "smkov.ir_jit")
})

test_that("in-process JIT stages 3-axis subexpressions and re-specializes static control flow", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.report = TRUE,
    smkov.hints = FALSE
  )
  local_mocked_bindings(
    build_module = function(...) stop("external compiler must not be called"),
    .package = "smkov"
  )

  # (a) 3-axis function with staged (b,n) and (b,k) subexpressions (Wt >= 16)
  ss <- state_space(c("active", "disabled", "dead"), c("active -> disabled", "disabled -> dead"))
  rate_staged <- function(t, d, age) {
    bn <- 0.005 * exp(0.03 * (age + t)) + 0.001 * log1p(age + t)
    bk <- 0.002 * (sin(cos(d)) + log1p(d)) * (age / 50)
    bn + bk + 0.001 * (t * d / 100)
  }
  m_st <- build_model(
    ss,
    transitions = list("active -> disabled" = 0.08, "disabled -> dead" = rate_staged)
  )
  dat <- data.frame(age = c(40, 50, 60, 70))
  run_st <- function(mode, auto = TRUE) {
    withr::with_options(
      list(smkov.ir_jit = mode, smkov.auto_r = auto),
      solve_model(m_st, "active", 2, 10, data = dat, threads = 2L)
    )
  }
  # Without this, a failing shared table would only show as a slower solve.
  assign("fast_path_failures", NULL, envir = smkov:::.sm_env)
  ref_st <- run_st("auto", auto = FALSE)
  jit_st <- run_st("jit")
  int_st <- run_st("interpret")
  expect_identical(unique(sm_report(jit_st)$table$tier), "A")
  expect_identical(unique(sm_report(int_st)$table$tier), "A")
  expect_equal(jit_st$probability, ref_st$probability, tolerance = 1e-12)
  expect_equal(int_st$probability, ref_st$probability, tolerance = 1e-12)
  expect_equal(jit_st$probability, int_st$probability, tolerance = 1e-12)
  expect_null(smkov:::.sm_env$fast_path_failures)

  # (b) Automatic static specialization for captured loop bounds & parameter flags
  env <- new.env(parent = asNamespace("stats"))
  env$n_layers <- 2L
  rate_ctrl <- function(t, d, age, flag, scale) {
    s <- 0.01 * (age + t) + 0.05 * d
    for (i in seq_len(n_layers)) {
      s <- tanh(s + 0.1 * i)
    }
    if (flag > 0L) scale * (1 + plogis(s)) else 0.01 * (1 + s * s)
  }
  environment(rate_ctrl) <- env
  m_ctrl <- build_model(
    ss,
    transitions = list("active -> disabled" = 0.06, "disabled -> dead" = rate_ctrl)
  )
  run_ctrl <- function(par, auto = TRUE) {
    withr::with_options(
      list(smkov.ir_jit = "jit", smkov.auto_r = auto),
      solve_model(m_ctrl, "active", 2, 4, data = dat, params = par)
    )
  }
  r_a <- run_ctrl(list(flag = 1L, scale = 0.04))
  r_a_ref <- run_ctrl(list(flag = 1L, scale = 0.04), auto = FALSE)
  expect_identical(unique(sm_report(r_a)$table$tier), "A")
  expect_equal(r_a$probability, r_a_ref$probability, tolerance = 1e-12)

  # Changing static capture + static param flag re-traces and re-JITs automatically
  env$n_layers <- 3L
  r_b <- run_ctrl(list(flag = 0L, scale = 0.04))
  r_b_ref <- run_ctrl(list(flag = 0L, scale = 0.04), auto = FALSE)
  expect_identical(unique(sm_report(r_b)$table$tier), "A")
  expect_equal(r_b$probability, r_b_ref$probability, tolerance = 1e-12)
  expect_false(isTRUE(all.equal(r_a$probability, r_b$probability)))

  # Changing continuous param `scale` reuses the specialized trace without failing
  r_c <- run_ctrl(list(flag = 1L, scale = 0.09))
  r_c_ref <- run_ctrl(list(flag = 1L, scale = 0.09), auto = FALSE)
  expect_equal(r_c$probability, r_c_ref$probability, tolerance = 1e-12)
})

test_that("CSE does not hoist branch-only subexpressions out of a lazy if condition", {
  skip_on_cran()
  withr::local_options(smkov.hints = FALSE)
  ss <- state_space(c("a", "b"), "a -> b")
  f <- sm_r(function(t, d, flag) {
    if (flag > 0) log1p(t + d) + log1p(t + d) else 0.01 + 0 * t + 0 * d
  })
  m <- build_model(ss, transitions = list("a -> b" = f))
  r0 <- solve_model(m, "a", 2, 4, params = list(flag = 0))
  r1 <- solve_model(m, "a", 2, 4, params = list(flag = 1))
  r0_ref <- solve_model(build_model(ss, transitions = list("a -> b" = 0.01)), "a", 2, 4)
  expect_tree_equal(r0$probability, r0_ref$probability, tol = 1e-12)
  expect_gt(
    r1$probability[dim(r1$probability)[1], 1, "b"],
    r0$probability[dim(r0$probability)[1], 1, "b"]
  )
})

test_that("sm_warm() pre-traces and JIT-compiles models and cashflows for instant warm solves", {
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.report = TRUE,
    smkov.hints = FALSE,
    smkov.ir_jit = "auto"
  )
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> healthy", "disabled -> dead")
  )
  exits_h <- function(t, age, w) {
    base <- 0.002 * exp(0.03 * (age + t - 35))
    cbind(base * (1 + w[1]), base * (0.3 + w[2]))
  }
  dis_mort <- function(t, d, age, w, mode) {
    s <- sum(w * seq_along(w)) * 0.001
    opt_part <- ifelse(d < 0, sin(cos(d)), (d + 1)^0.5) +
      (exp(0.1 * d) - 1) +
      log(1 + d) +
      (age + t) / 50 +
      (t + age) / 50
    if (mode > 0L) 0.005 * opt_part + s else 0.002 * opt_part + 2 * s
  }
  pay_dis <- function(t, d, age, w) {
    100 * (1 + 0.01 * (age + t) / 50 + 0.05 * (d + 1)^0.5 + w[1])
  }
  m <- build_model(
    ss,
    exits = list(healthy = exits_h),
    transitions = list(
      "disabled -> healthy" = function(d) 0.2 * exp(-0.5 * d),
      "disabled -> dead" = dis_mort
    )
  )
  cf <- cashflows(
    ss,
    annuity = cf_state_rate(disabled = pay_dis),
    scaled = cf_state_rate(
      disabled = cf_scaled("elig", weight = function(t, age) 1 + 0.01 * (age + t))
    ),
    cores = list(elig = function(t, d, age) as.numeric(d >= 0.25) * (1 + 0.001 * (age + t)))
  )
  dat <- data.frame(age = c(35, 48, 60))
  par <- list(w = c(0.2, 0.3, 0.4), mode = 1L)

  m_warm <- sm_warm(m, data = dat, params = par)
  cf_warm <- sm_warm(cf, data = dat, params = par)

  # Simulate loading serialized warmed objects in a fresh R session (empty caches)
  m_fresh <- unserialize(serialize(m_warm, NULL))
  cf_fresh <- unserialize(serialize(cf_warm, NULL))
  env <- asNamespace("smkov")$.sm_env
  old_caches <- list(
    traced = env$traced,
    multi_traced = env$multi_traced,
    lowered_ir = env$lowered_ir,
    ir_jit = env$ir_jit
  )
  on.exit(
    {
      env$traced <- old_caches$traced
      env$multi_traced <- old_caches$multi_traced
      env$lowered_ir <- old_caches$lowered_ir
      env$ir_jit <- old_caches$ir_jit
    },
    add = TRUE
  )
  env$traced <- list()
  env$multi_traced <- list()
  env$lowered_ir <- list()
  env$ir_jit <- new.env(parent = emptyenv())
  asNamespace("smkov")$.sm_ir_jit_cache_clear()

  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m, "healthy", 2, 6, data = dat, params = par, cashflows = cf, threads = 2L)
  )

  # Zero R tracing and zero external C++ compiler calls on warmed objects
  local({
    local_mocked_bindings(
      trace_function = function(...) stop("trace_function must not be called on warmed model"),
      build_module = function(...) stop("external compiler must not be called"),
      .package = "smkov"
    )
    res_fresh <- solve_model(
      m_fresh,
      "healthy",
      2,
      6,
      data = dat,
      params = par,
      cashflows = cf_fresh,
      threads = 2L
    )
    expect_identical(unique(sm_report(res_fresh)$table$tier), "A")
    expect_equal(res_fresh$probability, ref$probability, tolerance = 1e-12)
    expect_equal(res_fresh$cashflows, ref$cashflows, tolerance = 1e-12)

    # Different numeric parameter values reuse the warmed IR & JIT without re-tracing
    par2 <- list(w = c(0.5, 0.1, 0.8), mode = 1L)
    res2 <- solve_model(
      m_fresh,
      "healthy",
      2,
      6,
      data = dat,
      params = par2,
      cashflows = cf_fresh,
      threads = 2L
    )
    ref2 <- withr::with_options(
      list(smkov.auto_r = FALSE),
      solve_model(m, "healthy", 2, 6, data = dat, params = par2, cashflows = cf, threads = 2L)
    )
    expect_equal(res2$probability, ref2$probability, tolerance = 1e-12)
    expect_equal(res2$cashflows, ref2$cashflows, tolerance = 1e-12)
  })

  # Changed parameter length or static control-flow flag re-traces transparently
  local_mocked_bindings(
    build_module = function(...) stop("external compiler must not be called"),
    .package = "smkov"
  )
  par_changed <- list(w = c(0.2, 0.3, 0.4, 0.5), mode = 0L)
  res_chg <- solve_model(
    m_fresh,
    "healthy",
    2,
    6,
    data = dat,
    params = par_changed,
    cashflows = cf_fresh,
    threads = 2L
  )
  ref_chg <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m, "healthy", 2, 6, data = dat, params = par_changed, cashflows = cf, threads = 2L)
  )
  expect_identical(unique(sm_report(res_chg)$table$tier), "A")
  expect_equal(res_chg$probability, ref_chg$probability, tolerance = 1e-12)
  expect_equal(res_chg$cashflows, ref_chg$cashflows, tolerance = 1e-12)
})

test_that("pmin() and pmax() keep the first of two equal zeros, as in R", {
  withr::local_options(smkov.hints = FALSE, smkov.report = TRUE)
  zeros <- data.frame(x = c(0, -1 / Inf, 0, -1 / Inf), y = c(-1 / Inf, 0, 0, -1 / Inf))
  ss <- state_space(c("a", "b"), "a -> b")
  for (f in list(
    function(t, d, x, y) ifelse(1 / pmin(x * (1 + t * d), y * (1 + t * d)) < 0, 0.5, 0.1),
    function(t, d, x, y) ifelse(1 / pmax(x * (1 + t * d), y * (1 + t * d)) < 0, 0.5, 0.1)
  )) {
    result <- solve_model(build_model(ss, list("a -> b" = f)), "a", 2, 12, data = zeros)
    expect_identical(unique(sm_report(result)$table$tier), "A")
    rate <- f(0, 0, zeros$x, zeros$y)
    expect_equal(unname(result$probability[25L, , 1L]), exp(-2 * rate), tolerance = 1e-12)
  }
})

test_that("multi-exp (b, k) subexpressions stage automatically and share canonical JIT entries", {
  ns <- asNamespace("smkov")
  withr::local_options(smkov.hints = FALSE, smkov.report = TRUE, smkov.reuse = TRUE)
  payment_fraction <- function(d, wage) {
    0.4 / (1 + wage * exp(-0.5 * d)) +
      0.3 / (1 + wage * exp(-0.2 * d)) +
      0.2 / (1 + wage * exp(0.1 * d)) +
      0.1 / (1 + wage * exp(0.3 * d))
  }
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  m <- build_model(ss, transitions = list("a -> b" = 0.08, "b -> a" = 0.04))
  cf <- cashflows(
    ss,
    benefit = cf_state_rate(b = function(t, d, wage) pmax(0, (wage - t) * payment_fraction(d, wage))),
    reserve = cf_state_rate(b = function(t, d, wage) {
      0.25 * payment_fraction(d, wage) * exp(-0.02 * t)
    })
  )
  dat <- data.frame(wage = c(1.2, 2.5, 0.8, 3.1))
  res <- solve_model(m, "a", 3, 12, data = dat, cashflows = cf, threads = 1L)
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(m, "a", 3, 12, data = dat, cashflows = cf, threads = 1L)
  )
  expect_identical(unique(sm_report(res)$table$tier), "A")
  expect_equal(res$cashflows, ref$cashflows, tolerance = 1e-12)

  # Renamed data leaves at the same slot reuse one canonical JIT entry in core.
  ns$.sm_ir_jit_cache_clear()
  tr1 <- ns$trace_function(
    function(t, d, wage) wage * exp(-0.5 * d) + t,
    list(t = "t", d = "d", wage = "col")
  )
  tr2 <- ns$trace_function(
    function(t, d, salary) salary * exp(-0.5 * d) + t,
    list(t = "t", d = "d", salary = "col")
  )
  expect_true(isTRUE(tr1$ok) && isTRUE(tr2$ok))
  m1 <- ns$.sm_ir_function(ns$ir_graph_data(tr1$g), tr1$out, "wage", character(), TRUE, FALSE)
  m2 <- ns$.sm_ir_function(ns$ir_graph_data(tr2$g), tr2$out, "salary", character(), TRUE, FALSE)
  i1 <- ns$.sm_ir_function_info(m1)
  i2 <- ns$.sm_ir_function_info(m2)
  if (isTRUE(i1$is_jit) && isTRUE(i2$is_jit)) {
    expect_identical(i1$factor_keys, i2$factor_keys)
  }
})
