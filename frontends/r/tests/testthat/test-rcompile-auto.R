# ---- plain R functions: translated without asking (r_auto()) ------------------

rc_leaves <- function(f) smkov:::spec_leaves(smkov:::as_spec(f, "f"))

test_that("unused declared inputs do not force stepwise evaluation", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.kernel = "fused",
    smkov.report = TRUE,
    smkov.allow_fallback = TRUE
  )
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  data <- data.frame(x = 1:3)
  pmin <- base::pmin
  build <- function(f) build_model(ss, transitions = list("a -> b" = f, "b -> a" = 0.1))
  run <- function(model, data) solve_model(model, "a", 2, 4, data = data)
  model <- build(function(t, d, x) 0.1 + 0.05 * pmin(d, 1))
  actual <- run(model, data)
  expected <- run(build(function(d) 0.1 + 0.05 * pmin(d, 1)), data)
  expect_identical(attr(actual, "kernel"), "fused")
  expect_identical(sm_report(actual)$table$tier, "A")
  expect_identical(actual$probability, expected$probability)
  expect_error(run(model, data.frame(other = 1:3)), "unknown argument 'x'", fixed = TRUE)
  fallback <- withr::with_options(list(smkov.auto_r = FALSE), run(model, data))
  expect_identical(attr(fallback, "kernel"), "generic")
  expect_equal(fallback$probability, expected$probability, tolerance = 1e-12)
  # A replacement can inspect its caller's arguments. The earlier proof no
  # longer applies once this function stops calling the base primitive.
  pmin <- function(a, b) a + get("t", envir = parent.frame())
  changed <- run(model, data)
  reference <- run(build(function(t, d) 0.1 + 0.05 * (d + t)), data)
  expect_equal(changed$probability, reference$probability, tolerance = 1e-12)

  assign(
    "Ops.sm_unused_input",
    function(e1, e2) {
      unclass(e1) + e2 + get("t", envir = parent.frame())
    },
    envir = globalenv()
  )
  withr::defer(rm("Ops.sm_unused_input", envir = globalenv()))
  object <- build(function(t, d, z) 0.1 + 0.05 * (z + d))
  result <- solve_model(
    object,
    "a",
    2,
    4,
    data = data,
    params = list(z = structure(0, class = "sm_unused_input"))
  )
  expect_equal(result$probability, reference$probability, tolerance = 1e-12)
})

test_that("a plain R function is split by inputs, but exp() of a sum is not", {
  withr::local_options(smkov.auto_r = TRUE)
  # a product of a part of the covariate and a part of time: two factors
  lv <- rc_leaves(function(t, salary) salary * (1 + 0.03 * t))
  expect_length(lv, 2L)
  # as written by the user: one factor, where sm_r() would make two
  lv <- rc_leaves(function(t, age) exp(0.05 * age + 0.01 * t))
  expect_length(lv, 1L)
  expect_length(smkov:::spec_leaves(sm_r(function(t, age) exp(0.05 * age + 0.01 * t))), 2L)
  # what cannot be translated stays the function it was
  f <- function(t, age) stats::pgamma(age + t, 2)
  lv <- rc_leaves(f)
  expect_length(lv, 1L)
  expect_identical(lv[[1L]]$fn, f)
  expect_null(lv[[1L]]$rc)
  # so does a function with an argument it never reads (a misspelt name is reported at the solve)
  f <- function(t, agee) 0.1
  expect_identical(rc_leaves(f)[[1L]]$fn, f)
  # and every plain function when the option is off
  withr::local_options(smkov.auto_r = FALSE)
  f <- function(t, salary) salary * (1 + 0.03 * t)
  lv <- rc_leaves(f)
  expect_length(lv, 1L)
  expect_identical(lv[[1L]]$fn, f)
  withr::local_options(smkov.auto_r = NA)
  expect_error(rc_leaves(f), "smkov.auto_r = ) must be TRUE or FALSE", fixed = TRUE)
})

test_that("cached translations check the function's current environment", {
  withr::local_options(smkov.auto_r = TRUE)
  translated <- 0L
  r_spec0 <- smkov:::r_spec
  testthat::local_mocked_bindings(
    r_spec = function(...) {
      translated <<- translated + 1L
      r_spec0(...)
    },
    .package = "smkov"
  )
  make <- function(growth) function(t, salary) salary * (1 + growth * t)
  f1 <- make(0.03)
  lv1 <- rc_leaves(f1)
  expect_identical(translated, 1L)
  # the same function again, and the same code in the same environment: the same leaves
  expect_identical(rc_leaves(f1), lv1)
  twin <- f1
  body(twin) <- body(f1)
  expect_identical(rc_leaves(twin), lv1)
  # the same code in another environment: not translated again, but leaves of
  # its own, each reading the new environment
  f2 <- make(0.10)
  lv2 <- rc_leaves(f2)
  expect_identical(translated, 1L)
  expect_length(lv2, 2L)
  uid <- function(lv) vapply(lv, function(l) l$uid, 0L)
  expect_length(intersect(uid(lv1), uid(lv2)), 0L)
  for (l in lv2) {
    expect_identical(environment(l$fn), environment(f2))
  }
  for (l in lv1) {
    expect_identical(environment(l$fn), environment(f1))
  }
  # an environment where the translation does not hold: the function is
  # translated on its own, here to no avail, and stays the function it was
  translated <- 0L
  vec <- make(c(0.01, 0.02, 0.03))
  expect_identical(rc_leaves(vec)[[1L]]$fn, vec)
  shadow <- local({
    `*` <- function(e1, e2) e1 + e2
    function(t, salary) salary * (1 + growth * t)
  })
  expect_identical(rc_leaves(shadow)[[1L]]$fn, shadow)
  lost <- local(function(t, salary) salary * (1 + growth * t), envir = new.env(parent = baseenv()))
  expect_identical(rc_leaves(lost)[[1L]]$fn, lost)
  expect_identical(translated, 3L)
  # none of them replaced what is remembered, and each failure is remembered
  # for its own environment, so it is not tried again at every solve
  expect_length(rc_leaves(make(0.5)), 2L)
  expect_identical(rc_leaves(vec)[[1L]]$fn, vec)
  expect_identical(rc_leaves(shadow)[[1L]]$fn, shadow)
  expect_identical(translated, 3L)
  untranslatable <- function(t, age) stats::pgamma(age + t, 2)
  for (i in 1:3) {
    expect_identical(rc_leaves(untranslatable)[[1L]]$fn, untranslatable)
  }
  expect_identical(translated, 4L)
  # an environment that changes under a translation is noticed
  home <- new.env()
  home$growth <- 0.03
  moving <- local(function(t, salary) salary * (2 + growth * t), envir = home)
  expect_length(rc_leaves(moving), 2L)
  expect_length(rc_leaves(moving), 2L)
  expect_identical(translated, 5L)
  home$growth <- c(0.03, 0.04)
  expect_identical(rc_leaves(moving)[[1L]]$fn, moving)
  expect_identical(translated, 6L)
})

test_that("functions with the same code and different numbers keep their own numbers", {
  skip_on_cran()
  onset <- function(level) function(t, d, age) level * (1 + 0.02 * (age + t)) * (1 + 0.5 * exp(-d))
  pay <- function(growth) function(t, salary) salary * (1 + growth * t)
  run <- function() {
    ss <- ss_id()
    m <- build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = onset(0.004),
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = onset(0.011)
      )
    )
    cf <- cashflows(
      ss,
      a = cf_state_rate(disabled = pay(0.03)),
      b = cf_state_rate(disabled = pay(0.25)),
      c = cf_state_rate(healthy = pay(0.03))
    )
    solve_model(
      m,
      mix_initial(),
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = cf,
      views = list(raw = view_raw(), w = view_total(weight = pay(0.07)))
    )
  }
  ref <- withr::with_options(list(smkov.auto_r = FALSE, smkov.hints = FALSE), run())
  out <- withr::with_options(list(smkov.auto_r = TRUE), run())
  expect_same_solve(out, ref)
  # and again, now that every code has been seen
  expect_same_solve(withr::with_options(list(smkov.auto_r = TRUE), run()), ref)
})

test_that("plain R functions give the same results translated and as they are", {
  skip_on_cran()
  run <- function() {
    rc_solve(
      function(t, d, age) 0.002 * (1 + 0.02 * (age + t)) * (1 + 0.5 * exp(-d)),
      payment = function(d, salary) salary * (1 + 0.1 * d)
    )
  }
  ref <- withr::with_options(list(smkov.auto_r = FALSE, smkov.hints = FALSE), run())
  out <- withr::with_options(list(smkov.auto_r = TRUE), run())
  # products and sums are regrouped by inputs: the last bits can move
  expect_same_solve(out, ref)
})

test_that("a plain R function keeps its values when binding or compilation fails", {
  skip_on_cran()
  withr::local_options(smkov.auto_r = TRUE, smkov.hints = FALSE)
  ss <- ss_id()
  # an argument that is a derived field translates, but only R can evaluate it
  build <- function() {
    build_model(
      ss,
      derived = list(level = function(t, age) 0.001 * (age + t)),
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = function(d, level) level * (1 + 0.5 * exp(-d))
      )
    )
  }
  run <- function(m) solve_model(m, mix_initial(), 2, 4, data = portfolio, record_interval = 1)
  ref <- withr::with_options(list(smkov.auto_r = FALSE), run(build()))
  expect_message(out <- run(build()), NA)
  expect_tree_equal(out$probability, ref$probability, tol = 1e-12)
  # no compiler: the three-axis function is evaluated in R at every step, as before
  testthat::local_mocked_bindings(
    native_module = function(...) stop("no compiler"),
    .package = "smkov"
  )
  m <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = function(t, d, age) 0.002 * exp(0.01 * (age + t) - 0.1 * d)
    )
  )
  ref <- withr::with_options(list(smkov.auto_r = FALSE, smkov.hints = FALSE), {
    m0 <- build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = function(t, d, age) 0.002 * exp(0.01 * (age + t) - 0.1 * d)
      )
    )
    run(m0)
  })
  expect_message(out <- run(m), NA)
  expect_tree_equal(out$probability, ref$probability, tol = 1e-12)
})

test_that("smkov.auto_r disables translation even after the model was built", {
  skip_on_cran()
  ss <- ss_id()
  three_axes <- function(t, d, age) 0.002 * (1 + 0.02 * (age + t)) * (1 + 0.5 * exp(-d))
  build <- function() {
    build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f_mort_h,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = three_axes
      )
    )
  }
  run <- function(m) solve_model(m, mix_initial(), 2, 4, data = portfolio, record_interval = 1)
  compiled <- withr::with_options(list(smkov.auto_r = TRUE), run(build()))
  # from here on a compiled function would be an error
  testthat::local_mocked_bindings(
    native_module = function(...) stop("a function was compiled"),
    .package = "smkov"
  )
  withr::local_options(smkov.hints = FALSE)
  # off before the model is built: the function stays the user's function
  off_at_build <- withr::with_options(list(smkov.auto_r = FALSE), run(build()))
  # off only at the solve: the model was built with the option on
  m <- withr::with_options(list(smkov.auto_r = TRUE), build())
  off_at_solve <- withr::with_options(list(smkov.auto_r = FALSE), run(m))
  expect_tree_equal(off_at_build$probability, compiled$probability, tol = 1e-12)
  expect_tree_equal(off_at_solve$probability, compiled$probability, tol = 1e-12)
})

test_that("a product of derived fields with different inputs is split onto their grids", {
  # level reads time and a covariate, decay reads duration: a function of both
  # is split into tables, not called in R at every step, and gives the values
  # of the per-step R evaluation.
  withr::local_options(
    smkov.auto_r = TRUE,
    smkov.report = TRUE,
    smkov.hints = FALSE,
    smkov.kernel = "generic"
  )
  ss <- state_space(c("a", "b", "dead"), c("a -> b", "b -> a", "a -> dead", "b -> dead"))
  fields <- list(
    level = function(t, age) exp(0.04 * (age + t - 50)),
    decay = function(d) exp(-0.5 * d)
  )
  rates <- list(
    "a -> b" = function(level) 0.02 * level,
    "b -> a" = function(decay) 0.1 * (0.3 + 2 * decay),
    "a -> dead" = function(level, decay) 0.004 * level * (1 + 0.8 * decay),
    "b -> dead" = function(decay, level) 0.005 * (1 + 0.8 * decay) * level
  )
  data <- data.frame(age = c(35, 50, 65))
  run <- function(model, derived = NULL) {
    solve_model(model, "a", 3, 12, data = data, derived = derived, record_interval = 1)
  }
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    run(build_model(ss, transitions = rates, derived = fields))
  )
  in_model <- run(build_model(ss, transitions = rates, derived = fields))
  at_solve <- run(build_model(ss, transitions = rates), derived = fields)
  for (out in list(in_model, at_solve)) {
    expect_identical(unique(sm_report(out)$table$tier), "A")
    expect_tree_equal(out$probability, ref$probability, tol = 1e-12)
  }
})

test_that("plain multi-axis R functions lower directly to core IR without string translation", {
  withr::local_options(smkov.auto_r = TRUE, smkov.hints = FALSE, smkov.kernel = "generic")
  calls <- 0L
  r_translate0 <- smkov:::r_translate
  local_mocked_bindings(
    r_translate = function(...) {
      calls <<- calls + 1L
      r_translate0(...)
    },
    .package = "smkov"
  )
  f_2d <- function(t, age) 0.0004 * exp(0.06 * (age + t - 20))
  f_3d <- function(t, d, age) 0.002 * exp(0.05 * (age + t - 40) - 0.25 * d / (1 + 0.01 * age))
  s_2d <- smkov:::r_spec(f_2d, split_exp = FALSE, direct_ir = TRUE)
  s_3d <- smkov:::r_spec(f_3d, split_exp = FALSE, direct_ir = TRUE)
  leaf_2d <- Filter(function(l) !is.null(l$fn), s_2d$terms[[1L]])[[1L]]
  leaf_3d <- Filter(function(l) !is.null(l$fn), s_3d$terms[[1L]])[[1L]]
  expect_identical(calls, 0L)
  expect_false(is.null(leaf_2d$rc$ir_graph))
  expect_false(is.null(leaf_3d$rc$ir_graph))
  expect_false(is.null(leaf_3d$rc$gpu_ir))
  ss <- state_space(c("a", "b", "dead"), c("a -> b", "b -> dead"))
  m <- build_model(ss, transitions = list("a -> b" = f_2d, "b -> dead" = f_3d))
  dat <- data.frame(age = c(35, 50, 65))
  got <- solve_model(m, "a", 4, 8, data = dat)
  ref <- withr::with_options(
    list(smkov.auto_r = FALSE),
    solve_model(
      build_model(ss, transitions = list("a -> b" = f_2d, "b -> dead" = f_3d)),
      "a",
      4,
      8,
      data = dat
    )
  )
  expect_tree_equal(got$probability, ref$probability, tol = 1e-12)
})
