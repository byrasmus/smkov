test_that("the inlining limit counts calls and skips missing and NULL arguments", {
  omitted <- as.list(quote(f(, NULL)))[-1L]
  arguments <- c(list(as.name("f")), rep(list(quote(g())), 2047L), omitted)
  expect_true(smkov:::.sm_r_ast_fits(as.call(arguments)))
  expect_false(smkov:::.sm_r_ast_fits(as.call(c(arguments, list(quote(g()))))))
})

test_that("sm_r() lowers base R arithmetic to core IR and lazy core C++", {
  # Default r_translate() produces an IR graph with no R-side C++ string building.
  tr0 <- smkov:::r_translate(function(t, d) t^2 + d^-1)
  expect_identical(tr0$code, "")
  expect_false(is.null(tr0$ir_graph))
  expect_false(is.null(tr0$gpu_ir))
  expect_false(is.null(tr0$ir_lazy_cpp))

  # Core's smkov::ir::to_cpp() emits optimized C++ on demand.
  expect_match(rc_code(function(t, d) t^2 + d^-1), "sm_r_ops::sq(t)", fixed = TRUE)
  expect_match(rc_code(function(t, d) t^2 + d^-1), "(1.0 / d)", fixed = TRUE)
  expect_match(rc_code(function(t) t^3), "sm_r_ops::ipow<3>(t)", fixed = TRUE)
  expect_match(rc_code(function(t) t^1.5), "pow(t, treal(1.5))", fixed = TRUE)
  expect_match(rc_code(function(d) ifelse(d > 1, 2, 3)), "sm_r_ops::ifelse<real>(", fixed = TRUE)
  expect_match(rc_code(function(age) if (age > 1) 2 else 3), "? 2.0 : 3.0)", fixed = TRUE)
  expect_match(rc_code(function(d, age) ifelse(age > 1, d, 3)), "real(3.0)", fixed = TRUE)
  expect_match(
    rc_code(function(d) (d >= 0.25) * 2),
    "sm_r_ops::compared<real>(d, real(0.25), d >= real(0.25))",
    fixed = TRUE
  )
  expect_match(rc_code(function(d, w) w[2] * d), "r_a2_[1]", fixed = TRUE)
  expect_match(rc_code(function(d) 5L / 2), "(5.0 / 2.0)", fixed = TRUE)
  expect_match(
    rc_code(function(d, age) d > 1 & age > 2),
    "sm_r_ops::logical_and<real>(",
    fixed = TRUE
  )
  expect_match(rc_code(function(d) log(d, base = 10)), "log(10.0)", fixed = TRUE)
  expect_match(rc_code(function(d) pmin(d, 1)), "sm_r_ops::pmin<real>", fixed = TRUE)
  # local variables are substituted where they are used, also when reassigned
  code_local <- rc_code(function(t, age) {
    x <- age + 1
    x <- x * t
    x
  })
  expect_match(code_local, "(r_a2 + 1.0)", fixed = TRUE)
  expect_match(code_local, "* t);", fixed = TRUE)
  # repeated subexpressions are hash-consed into one IR node (CSE)
  tr_cse <- smkov:::r_translate(function(t) {
    x <- exp(t)
    x * x
  })
  expect_identical(sum(tr_cse$ir_graph$op == "exp"), 1L)
  expect_s3_class(sm_r(function(d, salary) (d >= 1) * salary), "sm_spec")
})

test_that("sm_r() executes via in-process IR JIT without invoking an external C++ compiler", {
  local_mocked_bindings(
    native_module = function(...) stop("external compiler should not be invoked"),
    .package = "smkov"
  )
  no_r_fallback()
  kv <- c(0.5, 2)
  f_jit <- function(t, d, age, scale, w) {
    k <- if (scale > 1) kv[2] else kv[1]
    scale * w[2] * k * 0.002 * exp(0.04 * (age + t - 30) - 0.1 * d) * ifelse(d > 0.5, 1.1, 0.9)
  }
  pay_jit <- function(d, salary, scale) {
    base <- salary * ifelse(d < 0.5, 0, 0.6)
    if (scale > 3) base else base * (1 + (d >= 1) * 0.1)
  }
  params <- list(scale = 1.5, w = c(1, 1.1))
  ref <- rc_solve(f_jit, pay_jit, params = params)
  expect_same_solve(rc_solve(sm_r(f_jit), sm_r(pay_jit), params = params), ref)
})

test_that("sm_r() splits a function into parts by the inputs they read", {
  # each part as its number or the arguments of its function
  parts <- function(spec) {
    lapply(spec$terms, function(term) {
      vapply(
        term,
        function(l) {
          if (is.null(l$fn)) format(l$value) else paste(names(formals(l$fn)), collapse = ",")
        },
        ""
      )
    })
  }
  expect_identical(
    parts(sm_r(function(t, d, age) {
      level <- 0.0004 * exp(0.06 * (age + t - 20))
      level * ifelse(d < 2, 1 + 0.5 * exp(-d), 1.2)
    })),
    list(c("4e-04", "t,age", "d"))
  )
  # exp() of a sum is a product of exp() of its parts
  expect_identical(
    parts(sm_r(function(t, d, age, scale) exp(-9 + 0.08 * (age + t) - 0.3 * d) * scale)),
    list(c(format(exp(-9)), "t,age", "d", "scale"))
  )
  expect_identical(parts(sm_r(function(t, d) t / 2 + d)), list(c("t", "0.5"), "d"))
  # parts that read the same inputs stay together
  expect_identical(parts(sm_r(function(t, d, age) exp(t * d) * (1 + d * t))), list("t,d"))
  expect_identical(parts(sm_r(function(t, d) t * d + d * t)), list("t,d"))
  # each part is the R function it is checked against
  spec <- sm_r(function(t, d, age) 0.002 * exp(0.08 * (age + t)) * (1 + exp(-d)))
  f <- spec$terms[[1L]][[2L]]$fn
  expect_equal(f(t = 1, age = 40), exp(0.08 * 41))
})

test_that("sm_r() explains what cannot be compiled when it is called", {
  expect_error(sm_r(function(t, ...) t), "`...` is not allowed")
  expect_error(sm_r(function(t, a = 1) t * a), "argument 'a' has a default value")
  expect_error(sm_r(function(d) sum(d)), "`sum\\(\\)` cannot be compiled\\. sum\\(\\) combines")
  expect_error(
    sm_r(function(d) d * nowhere_defined_xyz),
    "'nowhere_defined_xyz' is neither an argument"
  )
  expect_error(sm_r(function(d) ifelse(d > 1, "a", "b")), "only numbers and TRUE/FALSE")
  expect_error(sm_r(function(d) d + NA), "NA cannot be compiled")
  expect_error(sm_r(function(d) if (d > 1) 1 else 2), "depend on `t` or `d`; use ifelse\\(\\)")
  expect_error(sm_r(function(d) if (TRUE) 1), "needs an else branch")
  expect_error(
    sm_r(function(d) {
      for (i in 1:2) {
        d
      }
    }),
    "`for\\(\\)` cannot be compiled"
  )
  expect_error(
    sm_r(function(d) {
      x <- d
      x[1]
    }),
    "`d` is one value at each point"
  )
  expect_error(sm_r(function(d, w) w[d]), "fixed whole number")
  expect_error(sm_r(function(t) t[1]), "`t` is one value at each point")
  expect_error(sm_r(function(age) age * d), "uses `d`, which is not an argument")
  expect_error(
    sm_r(function(d) {
      return(d)
      d
    }),
    "return\\(\\) can only be the last"
  )
  expect_error(
    sm_r(function(d) {
      d
      d
    }),
    "only assignments"
  )
  expect_error(sm_r(function(d) pmax(d, 1, na.rm = TRUE)), "na.rm cannot be compiled")
  expect_error(sm_r(function(d) stats::plogis(d)), "call base R functions by their name")
  g <- function(x) x
  expect_error(sm_r(function(d) g(d)), "`g\\(\\)` cannot be compiled")
  local({
    exp <- function(x) x
    expect_error(sm_r(function(d) exp(d)), "`exp` does not refer to base R's function")
  })
  h <- 1:3
  expect_error(sm_r(function(d) d * h), "'h' from the function's environment has 3 values")
  expect_error(sm_r(function(d) d * h[4]), "'h\\[4\\]' reads past the end")
  f <- mean
  expect_error(sm_r(function(d) d * f), "'f' is a function")
  s <- "a"
  expect_error(sm_r(function(d) d * s), "must be a number or a numeric vector")
  expect_error(sm_r(sum), "closure, not a primitive")
  expect_error(sm_r(1), "must be a function")
  expect_error(sm_loglinear(sm_r(function(d) d)), "sm_loglinear\\(\\) cannot take sm_r\\(\\)")
})

test_that("sm_r() mistakes that depend on the solve's inputs are caught before it runs", {
  expect_error(
    rc_solve(sm_r(function(d, age) age[1] * d)),
    "'age' is a data column.*cannot be indexed"
  )
  expect_error(
    rc_solve(sm_r(function(d, age) if (age > 40) d else 1)),
    "if \\(\\) tests the data column 'age'; use ifelse"
  )
  expect_error(
    rc_solve(sm_r(function(d, k) k * d), params = list(k = c(1, 2))),
    "parameter 'k' has 2 values"
  )
  expect_error(
    rc_solve(sm_r(function(d, k) k[3] * d), params = list(k = c(1, 2))),
    "'k\\[3\\]' reads past the end of parameter 'k'"
  )
  expect_error(
    rc_solve(sm_r(function(d, k) k * d), params = list(k = "a")),
    "parameter 'k' must be numeric"
  )
  expect_error(rc_solve(sm_r(function(d, nope) nope * d)), "unknown argument 'nope'")
  expect_error(
    rc_solve(sm_r(function(d, risk) risk * d), derived = list(risk = function(age) age / 100)),
    "'risk' is a derived field"
  )
  h <- 1
  f <- sm_r(function(d) h * d)
  h <- c(1, 2)
  expect_error(rc_solve(f), "'h' from the function's environment now has 2 values")
})

test_that("sm_r() compiles every supported operation to the values of the R function", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  kv <- c(0.5, 2)
  f_all <- function(t, d, age, scale, w) {
    a <- (age + t) %% 7 + (age %/% 10) * 0.1 + d %/% 0.5 + (t - 2) %% 1.5
    b <- pmax(0.1, pmin(d, 2, t + 0.5)) + abs(sin(t) - cos(d)) + tanh(d - 1)^2
    c0 <- log(1 + d, base = 10) +
      log(2 + t, 2) +
      log(3 + d, exp(1)) +
      log10(age) +
      log2(age) +
      sqrt(1 + d) +
      expm1(d * 0.1) +
      log1p(t) +
      exp(-age / 50)
    e <- floor(t * 3) +
      ceiling(d * 2) +
      trunc(age / 7) +
      (d + 1)^1.5 +
      (t + 1)^3 +
      (d + 1)^-2 +
      (1 + age / 100)^d -
      +1
    on <- (d > 0.5 & t < 3) | !(age > 50)
    k <- if (scale > 1 && TRUE) kv[2] else kv[1]
    scale *
      w[2] *
      k *
      exp(-5 + 0.01 * (a + b + c0 + e)) *
      ifelse(on, 1.2, 0.8) *
      (1 + (d >= 1)) *
      ifelse(age > 40, 1, 1.1) *
      pi /
      pi
  }
  pay <- function(d, salary, scale) {
    base <- salary * ifelse(d < 0.5, 0, 0.6)
    if (scale > 3) base else base * (1 + (d >= 2) * 0.1)
  }
  params <- list(scale = 1.5, w = c(1, 1.1))
  ref <- rc_solve(f_all, pay, params = params)
  no_r_fallback()
  expect_same_solve(rc_solve(sm_r(f_all), sm_r(pay), params = params), ref)
  # a product with sm_r() factors, and a parameter value that takes the
  # other branch of if ()
  params$scale <- 0.5
  ref <- rc_solve(sm_product(f_all, function(d) 1 + d), sm_sum(pay, 1), params = params)
  expect_same_solve(
    rc_solve(
      sm_product(sm_r(f_all), sm_r(function(d) 1 + d)),
      sm_sum(sm_r(pay), 1),
      params = params
    ),
    ref
  )
})

test_that("numbers an sm_r() function takes from its environment are read at each solve", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  cache <- withr::local_tempdir()
  withr::local_options(smkov.cpp_cache = cache)
  no_r_fallback()
  # `b` is read by the part of (t, age), which is compiled
  b <- 0.08
  f <- function(t, d, age) 0.002 * exp(b * (age + t - 20)) * (1 + 0.5 * exp(-d))
  compiled <- sm_r(f)
  expect_same_solve(rc_solve(compiled), rc_solve(f))
  modules <- list.files(cache)
  b <- 0.09
  expect_same_solve(rc_solve(compiled), rc_solve(f))
  # the new value is passed to the same compiled code
  expect_setequal(list.files(cache), modules)
})

test_that("an sm_r() function that differs from R when compiled is evaluated in R", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  withr::local_options(
    smkov.cpp_cache = withr::local_tempdir(),
    smkov.hints = TRUE,
    smkov.allow_fallback = TRUE
  )
  hints <- character()
  local_mocked_bindings(sm_hint = function(key, ...) hints <<- c(hints, key), .package = "smkov")
  # R's ifelse() gives one value for a condition of length 1, so the R
  # function does not depend on `t` and `d` the way its compiled form does
  f <- function(t, d, k) ifelse(k > 1, t * d, 0) * 0.01 + 0.01
  params <- list(k = 2)
  expect_same_solve(rc_solve(sm_r(f), params = params), rc_solve(f, params = params), tol = 1e-15)
  expect_true("N05" %in% hints)
})

test_that("an sm_r() function that cannot be compiled is evaluated in R", {
  withr::local_options(
    smkov.hints = TRUE,
    smkov.report = TRUE,
    smkov.ir_jit = "off",
    smkov.allow_fallback = TRUE
  )
  hints <- character()
  local_mocked_bindings(
    native_module = function(...) stop("compiler rejected the generated function"),
    sm_hint = function(key, ...) hints <<- c(hints, key),
    .package = "smkov"
  )
  ref <- rc_solve(f_mort_d)
  out <- rc_solve(sm_r(f_mort_d))
  expect_same_solve(out, ref, tol = 1e-15)
  expect_true("N16" %in% hints)
  row <- sm_report(out)$table
  advice <- row$advice[row$leaf == "Intensity 'disabled -> dead'" & row$code == "N16"]
  expect_length(advice, 1L)
  expect_match(advice, "compiler rejected the generated function", fixed = TRUE)
})

test_that("sm_r validates shadowed operators, unused arguments and dead local assignments", {
  f_shad <- local({
    `*` <- function(a, b) a + b
    function(t, age) 0.001 * (age + t)
  })
  expect_error(sm_r(f_shad), "base R")

  expect_error(sm_r(function(t, age) {
    bad <- stop("boom")
    0.01 + 0 * t + 0 * age
  }))

  ss <- state_space(c("a", "b"), "a -> b")
  m_shad <- build_model(ss, transitions = list("a -> b" = f_shad))
  m_ref <- build_model(ss, transitions = list("a -> b" = function(t, age) 0.001 + (age + t)))
  r_shad <- solve_model(m_shad, "a", 2, 4, params = list(age = 0.01))
  r_ref <- solve_model(m_ref, "a", 2, 4, params = list(age = 0.01))
  expect_tree_equal(r_shad$probability, r_ref$probability, tol = 1e-12)

  m_unused <- build_model(
    ss,
    transitions = list(
      "a -> b" = sm_r(function(d, bogus_arg) 0.01 + 0.001 * d)
    )
  )
  expect_error(solve_model(m_unused, "a", 2, 4), "bogus_arg")
})

test_that("sm_r supports -0.0, chained assignments, if/else locals, constant indices and casts", {
  skip_on_cran()
  ss <- state_space(c("a", "b"), "a -> b")
  neg0 <- -0.0
  m0 <- build_model(
    ss,
    transitions = list(
      "a -> b" = sm_r(function(t, age) -neg0 + 0.01 + 0 * t + 0 * age)
    )
  )
  m_ref <- build_model(ss, transitions = list("a -> b" = 0.01))
  r0 <- solve_model(m0, "a", 2, 4, params = list(age = 40))
  r_ref <- solve_model(m_ref, "a", 2, 4, params = list(age = 40))
  expect_tree_equal(r0$probability, r_ref$probability, tol = 1e-12)

  f_syn <- function(t, d, w, flag) {
    a <- b <- w[1 + 1] * 0.01
    if (flag > 0) {
      c1 <- a + b
      scale <- c1 * 2
    } else {
      scale <- a
    }
    scale * sm_exp(-0.1 * d) * as.numeric(t >= 0) + as.double(as.logical(flag)) * 0.001
  }
  m_syn <- build_model(ss, transitions = list("a -> b" = sm_r(f_syn)))
  m_plain <- build_model(
    ss,
    transitions = list("a -> b" = function(t, d, w, flag) f_syn(t, d, w, flag))
  )
  for (fl in c(0, 1)) {
    r_syn <- solve_model(m_syn, "a", 2, 4, params = list(w = c(1, 2), flag = fl))
    r_pl <- withr::with_options(
      list(smkov.auto_r = FALSE),
      solve_model(m_plain, "a", 2, 4, params = list(w = c(1, 2), flag = fl))
    )
    expect_tree_equal(r_syn$probability, r_pl$probability, tol = 1e-12)
  }

  # Deep repeated local doubling falls back to hash-consed tracing without exponential expansion
  f_dag <- function(t, d) {
    x <- 1e-5 * (t + d)
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x <- x + x
    x
  }
  m_dag <- build_model(ss, transitions = list("a -> b" = f_dag))
  r_dag <- solve_model(m_dag, "a", 2, 4)
  r_dag_r <- withr::with_options(list(smkov.auto_r = FALSE), solve_model(m_dag, "a", 2, 4))
  expect_tree_equal(r_dag$probability, r_dag_r$probability, tol = 1e-12)
})

test_that("external C++ sm_r() path preserves three-valued NaN semantics", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  cache <- withr::local_tempdir()
  withr::local_options(smkov.cpp_cache = cache, smkov.ir_jit = "off", smkov.hints = FALSE)

  ss <- state_space(c("a", "b"), "a -> b")
  check_nan_abort <- function(fn, params = list()) {
    m <- build_model(ss, transitions = list("a -> b" = sm_r(fn)))
    expect_error(
      solve_model(m, "a", 2, 4, params = params),
      "returned (NA or )?NaN"
    )
  }

  # Vector comparison + ifelse, !, &, | with intermediate NaN from log(t - 0.5)
  check_nan_abort(function(t) ifelse(log(t - 0.5) > 0, 0.02, 0.01))
  check_nan_abort(function(t) 0.01 + 0.01 * as.numeric(!(log(t - 0.5) > 0)))
  check_nan_abort(function(t) 0.01 + 0.01 * as.numeric((log(t - 0.5) > 0) & (t >= 0)))
  check_nan_abort(function(t) 0.01 + 0.01 * as.numeric((log(t - 0.5) > 0) | (t < 0)))

  # Lazy uniform if/else with branch-exclusive ops and NaN condition from log(flag)
  f_lazy <- function(t, d, flag) {
    ifelse(log(flag) > 0, 0.01 + 0.01 * log1p(d), 0.01 + 0.01 * exp(-t))
  }
  check_nan_abort(f_lazy, params = list(flag = -1.0))

  # Finite inputs match JIT and R within 1e-12.
  m_ok <- build_model(ss, transitions = list("a -> b" = sm_r(f_lazy)))
  r_cpp <- solve_model(m_ok, "a", 2, 4, params = list(flag = 2.0))
  r_jit <- withr::with_options(
    list(smkov.ir_jit = "jit"),
    solve_model(m_ok, "a", 2, 4, params = list(flag = 2.0))
  )
  expect_tree_equal(r_cpp$probability, r_jit$probability, tol = 1e-12)
})
