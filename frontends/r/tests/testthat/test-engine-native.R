test_that("sm_cpp() SIMD code, scalar code and R closures agree everywhere they are used", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  ss <- ss_id()
  code <- "
    const real level = scale * exp(0.08 * (age + t - 20.0));
    const real bump = select(d >= 0.5, 1.0 + 0.5 * exp(-d), 1.5 - 0.2 * tanh(d));
    return level * bump * (1.0 + 0.01 * log1p(d) + 0.01 * sin(t) * cos(d) + 0.01 * sigmoid(t - d));"
  r_fn <- function(t, d, age, scale) {
    scale *
      exp(0.08 * (age + t - 20)) *
      ifelse(d >= 0.5, 1 + 0.5 * exp(-d), 1.5 - 0.2 * tanh(d)) *
      (1 + 0.01 * log1p(d) + 0.01 * sin(t) * cos(d) + 0.01 / (1 + exp(-(t - d))))
  }
  simd <- sm_cpp(code, data = "age", params = c(scale = 1), simd = TRUE)
  scalar <- sm_cpp(code, data = "age", params = c(scale = 1), simd = FALSE)
  # used as an exit of the initial state (point masses, per-individual
  # durations), as an exit of a state with a density, and as a payment
  solve <- function(f) {
    m <- build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = f
      )
    )
    cf <- cashflows(
      ss,
      rate = cf_state_rate(healthy = f, disabled = sm_product(100, f)),
      lump = cf_transition_lump("disabled -> dead" = f, "healthy -> dead" = f),
      ev = cf_scheduled_event(when = 1.5, disabled = f, healthy = f)
    )
    lapply(list(NULL, 1), function(limit) {
      solve_model(
        m,
        mix_initial(),
        4,
        12,
        data = portfolio,
        params = list(scale = 0.002),
        record_interval = 0.5,
        cashflows = cf,
        probability = prob_full(),
        duration_limits = duration_limits(intensity = limit, probability = limit)
      )
    })
  }
  ref <- solve(r_fn)
  for (f in list(simd, scalar)) {
    out <- solve(f)
    for (i in seq_along(ref)) {
      expect_tree_equal(out[[i]]$probability, ref[[i]]$probability, tol = 1e-12)
      expect_tree_equal(out[[i]]$cashflows, ref[[i]]$cashflows, tol = 1e-12)
    }
  }
})

test_that("sm_r() functions and the same R functions agree everywhere they are used", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  # a fall-back to R would hide a difference, so it is an error here
  local_mocked_bindings(
    sm_hint = function(key, ...) if (startsWith(key, "r_")) stop("sm_r() fell back: ", ...),
    .package = "smkov"
  )
  ss <- ss_id()
  b <- c(0.08, 20)
  r_fn <- function(t, d, age, scale) {
    level <- scale * exp(b[1] * (age + t - b[2]))
    bump <- ifelse(d >= 0.5, 1 + 0.5 * exp(-d), 1.5 - 0.2 * tanh(d))
    level * bump * (1 + 0.01 * log1p(d) + 0.01 * sin(t) * cos(d) + 0.01 / (1 + exp(-(t - d))))
  }
  r_pay <- function(d, salary) (d >= 0.25) * 0.6 * salary + pmin(d, 1) * 10
  solve <- function(f, pay) {
    m <- build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = f
      )
    )
    cf <- cashflows(
      ss,
      rate = cf_state_rate(healthy = f, disabled = sm_product(100, f)),
      annuity = cf_state_rate(disabled = pay),
      lump = cf_transition_lump("disabled -> dead" = f, "healthy -> dead" = pay),
      ev = cf_scheduled_event(when = 1.5, disabled = pay, healthy = f)
    )
    lapply(list(NULL, 1), function(limit) {
      solve_model(
        m,
        mix_initial(),
        4,
        12,
        data = portfolio,
        params = list(scale = 0.002),
        record_interval = 0.5,
        cashflows = cf,
        probability = prob_full(),
        duration_limits = duration_limits(intensity = limit, payment = limit, probability = limit)
      )
    })
  }
  ref <- solve(r_fn, r_pay)
  for (threads in c(1L, 2L)) {
    withr::local_options(smkov.threads = threads)
    out <- solve(sm_r(r_fn), sm_r(r_pay))
    for (i in seq_along(ref)) {
      expect_tree_equal(out[[i]]$probability, ref[[i]]$probability, tol = 1e-12)
      expect_tree_equal(out[[i]]$cashflows, ref[[i]]$cashflows, tol = 1e-12)
    }
  }
})

test_that("sm_cpp() mistakes are caught when the function is created", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  expect_error(sm_cpp("return 0.01 * agee;", data = "age"), "Compiling.*agee")
  expect_error(sm_cpp("0.01", data = "t"), "reserved")
  expect_error(sm_cpp("0.01", data = "real"), "reserved")
  expect_error(sm_cpp("0.01", data = "a.b"), "not a valid C\\+\\+ identifier")
  expect_error(sm_cpp("0.01", data = "x", params = "x"), "unique")
  expect_error(sm_cpp("0.01", params = c(w = 0)), "positive lengths")
  expect_error(sm_cpp("0.01", params = c(1, 2)), "parameter names")
  expect_error(sm_cpp("0.01", simd = "yes"), "TRUE, FALSE or NA")
  expect_error(sm_cpp(c("a", "b")), "single non-empty string")
})

test_that("a single sm_cpp() expression is split at its top level, and only where that is safe", {
  parts <- function(code, data = "age") {
    p <- smkov:::cpp_split(code, data)
    if (is.null(p)) {
      return("whole")
    }
    paste(
      vapply(
        p,
        function(term) {
          paste(
            vapply(
              term,
              function(x) {
                if (!is.null(x$value)) format(x$value) else paste0("{", x$text, "}")
              },
              ""
            ),
            collapse = " * "
          )
        },
        ""
      ),
      collapse = " + "
    )
  }
  # sums and products, grouped by what the parts read; numbers stay with a part
  expect_equal(
    parts("0.03 + 0.0011 * (age + t - 45) + 0.02 * exp(-d / 2.5)"),
    "{(0.03) + (0.0011 * (age + t - 45))} + {(0.02) * (exp(-d / 2.5))}"
  )
  expect_equal(
    parts("0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))"),
    "{(0.0002) * (exp(0.08 * (age + t - 20)))} * {((1 + 0.5 * exp(-d)))}"
  )
  expect_equal(
    parts("return (1 + age / 120) * log1p(d) * sin(t + d) * (salary / 1e5);", c("age", "salary")),
    "{((1 + age / 120)) * ((salary / 1e5))} * {(log1p(d))} * {(sin(t + d))}"
  )
  expect_equal(parts("1 + age * exp(-d)"), "1 + {(age)} * {(exp(-d))}")
  expect_equal(parts("1 + rate + age * exp(-d)"), "{(1) + (rate)} + {(age)} * {(exp(-d))}")
  expect_equal(parts("-age * exp(-d) - t * 2 + 3"), "{(-age)} * {(exp(-d))} + {-(t * 2) + (3)}")
  expect_equal(parts("age * -exp(-d)"), "{(age)} * {(-exp(-d))}")
  expect_equal(parts("a_[2] * age * exp(-d) * w_[1]"), "{(a_[2]) * (age)} * {(exp(-d)) * (w_[1])}")
  expect_equal(parts("age * (d > 1 ? 2.0 : 3.0)"), "{(age)} * {((d > 1 ? 2.0 : 3.0))}")
  # a quotient is not a product of its parts: the term stays one factor
  expect_equal(parts("2 * 3 * t * age + 7 / 2 * d"), "{(2) * (3) * (t)} * {(age)} + {(7 / 2 * d)}")
  # nothing to split: one kind of input, or one part
  for (code in c(
    "0.005 + 0.0008 * (age + t - 50)",
    "0.1 + 0.0 * d",
    "select(d >= w, 0.6 * age, 0.0)",
    "age * t / d",
    "0.5"
  )) {
    expect_equal(parts(code), "whole", info = code)
  }
  # not understood, so left alone: statements, operators that bind more loosely
  # than +, casts, dereferences, two operands side by side, comments, ++
  for (code in c(
    "real x = d; return x * age;",
    "d >= 0.25 * age",
    "age ? d : t",
    "(double) age * d",
    "t * *w_",
    "age PLUS d * t",
    "exp(-d) * age // comment",
    "exp(-d) * age /* c */",
    "age++ + d",
    "age * d, t",
    "(age)(d) * t",
    "age * d)",
    "age * \"d\" + t"
  )) {
    expect_equal(parts(code), "whole", info = code)
  }
})

test_that("a split sm_cpp() function solves like the code as written", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  ss <- ss_id()
  shape <- function(f) vapply(f$terms, length, 1L)
  codes <- list(
    list("scale * exp(0.08 * (age + t - 20.0)) * (1.0 + 0.5 * exp(-d))", 2L),
    list("0.001 + scale * (age + t) + 0.002 * exp(-d / 4) - 0.0005 * tanh(d)", c(1L, 1L)),
    list("0.001 + (d >= 0.5) * scale * age * (1.0 + 0.01 * t)", c(1L, 3L))
  )
  solve <- function(f) {
    m <- build_model(
      ss,
      transitions = list(
        "healthy -> disabled" = f_onset,
        "healthy -> dead" = f,
        "disabled -> healthy" = f_recov,
        "disabled -> dead" = f
      )
    )
    cf <- cashflows(
      ss,
      rate = cf_state_rate(healthy = f, disabled = sm_product(100, f)),
      lump = cf_transition_lump("disabled -> dead" = f, "healthy -> dead" = f),
      ev = cf_scheduled_event(when = 1.5, disabled = f, healthy = f)
    )
    lapply(list(NULL, 1), function(limit) {
      solve_model(
        m,
        mix_initial(),
        4,
        12,
        data = portfolio,
        params = list(scale = 0.002),
        record_interval = 0.5,
        cashflows = cf,
        probability = prob_full(),
        duration_limits = duration_limits(intensity = limit, probability = limit)
      )
    })
  }
  for (case in codes) {
    split <- sm_cpp(case[[1L]], data = "age", params = c(scale = 1))
    whole <- sm_cpp(case[[1L]], data = "age", params = c(scale = 1), split = FALSE)
    expect_equal(shape(split), case[[2L]], info = case[[1L]])
    expect_equal(shape(whole), 1L)
    out <- solve(split)
    ref <- solve(whole)
    for (i in seq_along(ref)) {
      expect_tree_equal(out[[i]]$probability, ref[[i]]$probability, tol = 1e-12)
      expect_tree_equal(out[[i]]$cashflows, ref[[i]]$cashflows, tol = 1e-12)
    }
  }
  # code with statements is one function
  expect_equal(shape(sm_cpp("const real a = exp(-d); return a * age;", data = "age")), 1L)
  expect_error(sm_cpp("0.01", split = NA), "`split` must be TRUE or FALSE")
  # a split function is still refused where a compiled function cannot be used
  f <- sm_cpp("0.01 * age * exp(-d)", data = "age")
  expect_error(sm_loglinear(f), "cannot take sm_cpp\\(\\) functions")
  # a part that is not finite stops the solve, as the whole function does
  ab <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  k <- sm_cpp("0.01 / (x - 0.2) + 0.01 * d", data = "x")
  expect_equal(shape(k), c(1L, 1L))
  expect_error(
    solve_model(
      build_model(ab, transitions = list("a -> b" = k, "b -> a" = 0.1)),
      "a",
      1,
      4,
      data = data.frame(x = c(0.1, 0.2, 0.3))
    ),
    "returned (Inf|-Inf|NaN).*individual 2"
  )
})

test_that("a split that changes what the code means is caught before the solve", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  ab <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  dat <- data.frame(x = c(0.1, 0.2, 0.3))
  run <- function(f) {
    solve_model(
      build_model(ab, transitions = list("a -> b" = 0.3, "b -> a" = f)),
      "a",
      2,
      12,
      data = dat
    )
  }
  # ADD(...) * x is 0.01 * t + 0.1 * d * x as written, but (0.01 * t + 0.1 * d) * x in parts
  macro <- "#define ADD(a, b) a + b"
  f <- sm_cpp("ADD(0.01 * t, 0.1 * d) * x", data = "x", includes = macro)
  expect_equal(vapply(f$terms, length, 1L), 2L)
  expect_error(run(f), "other values than the code as written.*split = FALSE")
  whole <- run(sm_cpp("ADD(0.01 * t, 0.1 * d) * x", data = "x", includes = macro, split = FALSE))
  expect_true(all(is.finite(whole$probability)))
  # a part that does not compile leaves the function whole: x * kk(0.5) is a K
  # on its own, which is no number, but a number once it is multiplied on
  helper <- paste(
    "struct K { double v; };",
    "inline K kk(double v) { return K{v}; }",
    "inline K operator*(double a, K k) { return K{a * k.v}; }",
    "template <class R> inline R operator*(K k, R r) { return k.v * r; }",
    sep = "\n"
  )
  g <- sm_cpp("x * kk(0.5) * exp(-d)", data = "x", includes = helper)
  expect_equal(vapply(g$terms, length, 1L), 1L)
  expect_null(g$terms[[1L]][[1L]]$split)
  ref <- run(sm_product(function(x) 0.5 * x, function(d) exp(-d)))
  expect_equal(run(g)$probability, ref$probability, tolerance = 1e-12)
})

test_that("sm_cpp() mistakes in the inputs are caught before the solve runs", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  mk <- function(f) build_model(ss, transitions = list("a -> b" = f, "b -> a" = 0.1))
  dat <- data.frame(x = c(0.1, 0.2, 0.3))
  # declared parameter lengths are checked
  f <- sm_cpp(
    "real s = 0.0; for (int j = 0; j < 8; ++j) s += w_[j] * d; return 0.01 + 0.001 * s * x;",
    data = "x",
    params = c(w = 8)
  )
  expect_error(
    solve_model(mk(f), "a", 1, 4, data = dat, params = list(w = 1:4)),
    "parameter 'w' has 4 value\\(s\\) but the function was declared with 8"
  )
  expect_error(solve_model(mk(f), "a", 1, 4, data = dat, params = list()), "'w' is not in `params`")
  expect_error(
    solve_model(mk(f), "a", 1, 4, data = dat, params = list(w = c(1:7, NA))),
    "contain NA"
  )
  expect_error(
    solve_model(mk(f), "a", 1, 4, data = data.frame(y = 1), params = list(w = 1:8)),
    "'x' is not a data column"
  )
  expect_error(
    solve_model(mk(f), "a", 1, 4, data = data.frame(x = c("u", "v")), params = list(w = 1:8)),
    "must be numeric"
  )
  ok <- solve_model(mk(f), "a", 1, 4, data = dat, params = list(w = (1:8) / 10))
  expect_true(all(is.finite(ok$probability)))
  # reading past the end of an undeclared vector parameter hits the NaN guard
  g <- sm_cpp(
    "real s = 0.0; for (int j = 0; j < 8; ++j) s += w_[j] * d; return 0.01 + 0.001 * s * x;",
    data = "x",
    params = "w"
  )
  expect_error(
    solve_model(mk(g), "a", 1, 4, data = dat, params = list(w = 1:4)),
    "returned NaN.*not run.*past its end"
  )
  # a C++ exception inside the function is reported, never a crash
  h <- sm_cpp("if (x > 0.25) throw 1; return 0.01 * (1.0 + d);", data = "x")
  expect_error(solve_model(mk(h), "a", 1, 4, data = dat), "returned NaN.*individual 3")
  # non-finite values are reported with the place they occur
  k <- sm_cpp("return 0.01 / (x - 0.2) + 0.0 * d;", data = "x")
  expect_error(solve_model(mk(k), "a", 1, 4, data = dat), "returned (Inf|-Inf|NaN).*individual 2")
})

test_that("a function evaluated in R at every step is pointed out once, by name", {
  env <- smkov:::.sm_env
  old <- env$hinted
  withr::defer(env$hinted <- old)
  # as written: a function that could be translated would be compiled instead
  withr::local_options(smkov.auto_r = FALSE)
  slow <- function() solve_model(model_id(), "healthy", 1, 4, data = portfolio)
  env$hinted <- NULL
  withr::with_options(list(smkov.hints = FALSE), expect_message(slow(), NA))
  withr::local_options(smkov.hints = TRUE)
  expect_message(
    slow(),
    "Intensity 'disabled -> dead': evaluated in R at every time step.*sm_product"
  )
  expect_message(slow(), NA) # once per session
  # the same intensity in separable form is tabulated: nothing to point out
  env$hinted <- NULL
  ss <- ss_id()
  split <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        function(d) 1 + 0.5 * exp(-d)
      )
    )
  )
  # (on the generic kernel: a kernel compiled for the model may say once that
  # compiling took more than 2 s, which is not what this test is about)
  withr::with_options(
    list(),
    expect_message(fast <- solve_model(split, "healthy", 1, 4, data = portfolio), NA)
  )
  # ... and gives the same numbers (1e-12: a product of tables instead of one expression)
  expect_equal(fast$probability, slow()$probability, tolerance = 1e-12)
})

test_that("a duration target or event time used by several states gives what separate ones give", {
  ss <- ss_id()
  wait <- function(age) age / 40
  when <- function(age) (age - 28) / 10
  run <- function(at_h, at_d, when_h, when_d) {
    cf <- cashflows(
      ss,
      waiting = cf_duration_event(
        at = list(healthy = at_h, disabled = at_d),
        healthy = function(t) 10 + t,
        disabled = 7
      ),
      bonus = cf_scheduled_event(when = when_h, healthy = 5),
      bonus2 = cf_scheduled_event(when = when_d, disabled = function(d) 1 + d)
    )
    solve_model(
      model_id(ss),
      mix_events_initial(),
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = cf,
      views = list(raw = view_raw(), by_state = view_by_state(cumulate = TRUE))
    )
  }
  # one function for both states, and two functions with the same values
  shared <- run(wait, wait, when, when)
  apart <- run(wait, function(age) age / 40, when, function(age) (age - 28) / 10)
  expect_identical(shared$cashflows, apart$cashflows)
  expect_identical(shared$probability, apart$probability)
  # the same number for both states
  numbers <- run(0.5, 0.5, 1, 1)
  # and without any reuse inside the call
  withr::with_options(list(smkov.reuse = FALSE), {
    expect_tree_equal(run(wait, wait, when, when)$cashflows, shared$cashflows, tol = 1e-12)
    expect_tree_equal(run(0.5, 0.5, 1, 1)$cashflows, numbers$cashflows, tol = 1e-12)
  })
})
