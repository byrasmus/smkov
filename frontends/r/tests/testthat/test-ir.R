# Passes over the IR (R/ir.R), tested on traces and their text form alone,
# without a kernel.

grid_axes <- list(t = "n", d = "k", age = "b", salary = "b")
trace_of <- function(f) {
  args <- lapply(stats::setNames(nm = names(formals(f))), function(nm) {
    if (nm %in% c("t", "d")) nm else "col"
  })
  tr <- smkov:::trace_function(f, args)
  expect_true(tr$ok)
  tr
}
parts_axes <- function(split) lapply(split, function(term) lapply(term, `[[`, "axes"))

# The value a split gives back: the sum over terms of the product of parts.
split_value <- function(tr, split, values, point_count) {
  Reduce(
    `+`,
    lapply(split, function(term) {
      Reduce(
        `*`,
        lapply(term, function(p) {
          Reduce(
            `*`,
            lapply(seq_along(p$ids), function(j) {
              sub <- tr
              sub$out <- p$ids[j]
              v <- smkov:::trace_eval(sub, values, point_count)
              if (p$inverse[j]) 1 / v else v
            })
          )
        })
      )
    })
  )
}
pts <- function(point_count = 30) {
  set.seed(11)
  list(
    t = runif(point_count, 0, 40),
    d = runif(point_count, 0, 20),
    age = runif(point_count, 20, 80),
    salary = runif(point_count, 1, 3)
  )
}

test_that("numbers in the text form are correctly rounded on every platform", {
  # The double nearest 2e-300 is 2.00000000000000005011...e-300, so 17 digits
  # round up; some C libraries' printf write 2e-300. The numbers are built
  # exactly (an integer times a power of two), because parsing a literal like
  # 2e-300 is not correctly rounded in every R.
  small <- 6032057205060441 * 2^-1048
  tenth <- 3602879701896397 * 2^-55
  f <- function(t) NULL
  body(f) <- bquote(t * .(small) + .(tenth))
  text <- smkov:::ir_text(trace_of(f))
  expect_true("%2 = const(2.0000000000000001e-300)" %in% text, info = paste(text, collapse = "; "))
  expect_true("%4 = const(0.10000000000000001)" %in% text, info = paste(text, collapse = "; "))
})

test_that("axis sets are the union of the arguments' in a context", {
  tr <- trace_of(function(t, d, age) 0.002 * exp(0.08 * (age + t - 20)) * (1 + exp(-d)))
  ax <- smkov:::ir_axes(tr, grid_axes)
  expect_identical(ax[[tr$out]], c("b", "n", "k"))
  # along the start masses d moves with t: both are (b, n)
  ax2 <- smkov:::ir_axes(tr, list(t = "n", d = c("b", "n"), age = "b"))
  expect_identical(ax2[[tr$out]], c("b", "n"))
})

test_that("a product is split into parts by axis set; a number joins the first part", {
  f <- function(t, d, age) 0.002 * exp(0.08 * (age + t - 20)) * (1 + exp(-d))
  tr <- trace_of(f)
  sp <- smkov:::ir_split(tr, grid_axes)
  expect_identical(parts_axes(sp), list(list(c("b", "n"), "k")))
  expect_lt(max(abs(split_value(tr, sp, pts(), 30) / f(pts()$t, pts()$d, pts()$age) - 1)), 1e-13)
  second <- sp[[1]][[2]]
  expect_false(any(second$inverse))
  tr$out <- second$ids
  expect_identical(
    utils::head(smkov:::ir_text(tr), -1L),
    c("%1 = const(1)", "%2 = leaf(d)", "%3 = neg(%2)", "%4 = exp(%3)", "%5 = +(%1, %4)")
  )
})

test_that("a sum is split into terms, and each term by axis set", {
  f <- function(t, d, age) 0.03 + 0.0011 * (age + t - 45) + 0.02 * exp(-d / 2.5)
  tr <- trace_of(f)
  sp <- smkov:::ir_split(tr, grid_axes)
  expect_identical(parts_axes(sp), list(list(character()), list(c("b", "n")), list("k")))
  expect_lt(max(abs(split_value(tr, sp, pts(), 30) / f(pts()$t, pts()$d, pts()$age) - 1)), 1e-13)
})

test_that("exp() of a sum stays whole; division and subtraction split", {
  sp <- smkov:::ir_split(trace_of(function(t, d) exp(0.1 * t + 0.2 * d)), grid_axes)
  expect_identical(parts_axes(sp), list(list(c("n", "k"))))
  f <- function(t, d, salary) salary * t / (1 + d) - d
  tr <- trace_of(f)
  sp <- smkov:::ir_split(tr, grid_axes)
  expect_identical(parts_axes(sp), list(list("b", "n", "k"), list("k")))
  expect_true(sp[[1]][[3]]$inverse)
  expect_lt(max(abs(split_value(tr, sp, pts(), 30) / f(pts()$t, pts()$d, pts()$salary) - 1)), 1e-13)
})

test_that("table operations clamp and interpolate at zero-based positions", {
  q <- c(1, 3, 7)
  x <- c(-Inf, 0, 0.5, 1, 1.5, 2, Inf, NA)
  expect_identical(sm_lookup(q, x), c(1, 1, 1, 3, 3, 7, 7, NA_real_))
  expect_identical(sm_interp(q, x), c(1, 1, 2, 3, 5, 7, 7, NA_real_))
  expect_identical(sm_interp(2, c(0, NA)), c(2, NA_real_))
  expect_identical(sm_lookup(q, numeric()), numeric())
  expect_error(sm_lookup(numeric(), 1), "non-empty numeric vector")
  expect_error(sm_interp(q, "1"), "must be numeric")
  f <- function(t, age) sm_interp(q, t + age) + smkov::sm_lookup(q, t - age)
  tr <- trace_of(f)
  expect_true(any(grepl("= sm_interp", smkov:::ir_text(tr), fixed = TRUE)))
  expect_true(smkov:::trace_check(tr, list(t = x, age = rep(1, length(x))), length(x)))
  expect_identical(smkov:::ir_axes(tr, grid_axes)[[tr$out]], c("b", "n"))
})

test_that("solves compile table operations and read current parameter and environment values", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  tab <- c(0.01, 0.02, 0.04)
  f <- function(t, age, q) sm_interp(q, t + age) + sm_lookup(tab, t + age)
  m <- build_model(ss, transitions = list("alive -> dead" = f))
  run <- function(q, auto = TRUE) {
    withr::with_options(
      list(smkov.auto_r = auto),
      solve_model(m, "alive", 2, 4, data = data.frame(age = c(-1, 0.25, 2)), params = list(q = q))
    )
  }
  check <- function(q) {
    out <- run(q)
    expect_identical(sm_report(out)$table$tier, "A")
    expect_equal(out$probability, run(q, auto = FALSE)$probability, tolerance = 1e-12)
    out$probability
  }
  old <- check(c(0.01, 0.02, 0.03))
  tab <- rev(tab)
  expect_false(identical(check(c(0.04, 0.08, 0.03)), old))
  # The table width is structural, so the old module must not clamp to it.
  tab <- c(tab, 0.1)
  check(c(0.04, 0.08, 0.03))
})

test_that("matrix products use loops over run-time vectors in compiled traces", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) || nzchar(Sys.getenv("RTOOLS44_HOME")) || nzchar(Sys.which("clang++")),
    "no toolchain"
  )
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  width <- 32L
  # A square weight matrix used to require more than 400 scalar IR nodes.
  rate <- function(t, d, age, w, v) {
    a <- outer((age + t) / 100, v) + outer((d + 0 * age) / 10, rev(v))
    h <- tanh(a %*% matrix(w, nrow = length(v)))
    0.01 * exp(as.vector(h %*% v))
  }
  params <- list(w = sin(seq_len(width^2L)) / width, v = seq(-0.1, 0.1, length.out = width))
  tr <- smkov:::trace_function(rate, list(t = "t", d = "d", age = "col", w = width^2L, v = width))
  expect_true(tr$ok, info = tr$reason)
  expect_true(any(tr$g$op == "dot"))
  expect_lt(smkov:::ir_size(tr), smkov:::engine_const("max_compiled"))
  cpp <- smkov:::ir_cpp(tr, rate)$code
  expect_match(cpp, "for (int j = 1; j < 32; ++j)", fixed = TRUE)
  ss <- state_space(c("well", "ill", "dead"), c("well -> ill", "ill -> dead"))
  m <- build_model(ss, transitions = list("well -> ill" = 0.1, "ill -> dead" = rate))
  run <- function() {
    solve_model(m, "well", 2, 4, data = data.frame(age = c(40, 55, 67)), params = params)
  }
  result <- run()
  expect_identical(sm_report(result)$table$tier, "A")
  expect_equal(
    result$probability,
    withr::with_options(list(smkov.auto_r = FALSE), run())$probability,
    tolerance = 1e-12
  )
})

test_that("rebuilt models reuse lowering for the same graph and bind current numbers", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.reuse = TRUE, smkov.report = TRUE)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  original_shape <- function(z) exp(-z)
  solve <- function(offset, w, shape = original_shape, auto = TRUE) {
    force(offset)
    force(shape)
    rate <- function(t, age, w) {
      z <- as.vector(cbind(t, age) %*% w[1:2])
      offset[1L] + shape(z) * sum(w)
    }
    withr::with_options(list(smkov.auto_r = auto), {
      model <- build_model(ss, transitions = list("alive -> dead" = rate))
      solve_model(model, "alive", 2, 4, data = data.frame(age = c(30, 60)), params = list(w = w))
    })
  }

  lowered <- 0L
  lower <- smkov:::ir_lower
  local_mocked_bindings(
    ir_lower = function(tr, fn) {
      if (isTRUE(tr$ok) && is.numeric(tr$args$w)) {
        lowered <<- lowered + 1L
      }
      lower(tr, fn)
    },
    .package = "smkov"
  )
  check <- function(offset, w, shape = original_shape) {
    actual <- solve(offset, w, shape)
    expect_identical(sm_report(actual)$table$tier, "A")
    expect_equal(
      actual$probability,
      solve(offset, w, shape, auto = FALSE)$probability,
      tolerance = 1e-12
    )
    actual$probability
  }
  first <- check(0.01, c(0.03, 0.02))
  expect_identical(lowered, 1L)
  expect_false(identical(check(0.04, c(0.06, 0.01)), first))
  expect_identical(lowered, 1L)
  check(0.04, c(0.06, 0.01), function(z) exp(-z / 2))
  expect_identical(lowered, 2L)
  check(0.04, c(0.06, 0.01, 0.02))
  expect_identical(lowered, 3L)
  check(c(0.04, 0), c(0.06, 0.01))
  expect_identical(lowered, 4L)
})

test_that("traced factors are tabulated on smaller grids and shared between intensities", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  floor_rate <- function(x) pmax(x, 0.001)
  rates <- list(
    "well -> ill" = 0.05,
    "ill -> dead" = function(t, d, age) floor_rate((age + t - 35) / 100) * exp(-d) + 0.003,
    "ill -> well" = function(t, d, age) floor_rate((age + t - 45) / 110) * exp(-d)
  )
  ss <- state_space(c("well", "ill", "dead"), names(rates))
  m <- build_model(ss, transitions = rates)
  run <- function() solve_model(m, "well", 2, 4, data = data.frame(age = c(40, 55, 67)))

  duration_tables <- integer()
  native_table <- smkov:::.sm_native_table
  local_mocked_bindings(
    .sm_native_table = function(
      ptr,
      points,
      tco,
      dco,
      x,
      nx,
      par,
      nb,
      nn,
      nk,
      threads,
      k_map = NULL
    ) {
      if (nb == 1L && nn == 1L && nk > 1L) {
        duration_tables <<- c(duration_tables, nk)
      }
      native_table(ptr, points, tco, dco, x, nx, par, nb, nn, nk, threads, k_map)
    },
    .package = "smkov"
  )

  result <- run()
  tab <- sm_report(result)$table
  expect_setequal(tab$axes, c("b,n", "k"))
  expect_true(all(tab$tier == "A"))
  expect_length(duration_tables, 1L)
  expect_equal(tab$evaluations[tab$axes == "k"], duration_tables)
  separate <- withr::with_options(list(smkov.reuse = FALSE), run())
  expect_length(duration_tables, 3L)
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_equal(result$probability, expected$probability, tolerance = 1e-12)
  expect_equal(separate$probability, result$probability, tolerance = 1e-12)
})

test_that("table placement preserves the association of binary operations", {
  tr <- trace_of(function(t, d, age) (t + age) * (d / 2) + 0.01)
  p <- smkov:::ir_table_roots(tr, grid_axes)
  expect_identical(lapply(p, function(term) tr$g$op[term]), list(c("+", "/"), "const"))
  tr <- trace_of(function(t, d, age) exp(t + d + age) * (1 + d))
  expect_null(smkov:::ir_table_roots(tr, grid_axes))
})

test_that("table code is independent of the order of local definitions and formals", {
  f <- function(d, t) {
    x <- sin(d + t)
    y <- cos(d - t)
    x + y
  }
  g <- function(t, d) {
    y <- cos(d - t)
    x <- sin(d + t)
    x + y
  }
  code <- function(fn) smkov:::ir_cpp(trace_of(fn), fn, part = TRUE)
  expect_identical(code(f), code(g))
})

test_that("shared IR tables bind the same inputs, including the source of captured values", {
  share <- smkov:::r_table_interner()
  native <- list(
    code = "return r_a1 + r_c1;",
    data = "age",
    params = ".r_c1",
    values = list(.r_c1 = 0)
  )
  env <- new.env()
  initial <- share(native, "offset", env)
  expect_identical(share(native, "offset", env), initial)
  expect_false(identical(share(native, "offset", new.env()), initial))
  expect_false(identical(share(native, "another_offset", env), initial))
  native$values$.r_c1 <- -0
  expect_false(identical(share(native, "offset", env), initial))
})

test_that("nested duration-independent calculations share a table inside compiled rows", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  shape <- function(a) sin(a) + log1p(a)
  rates <- list(
    "well -> ill" = 0.05,
    "ill -> dead" = function(t, d, age) exp((shape(age + t) - 0.5 * d) / 6) / 100,
    "ill -> well" = function(t, d, age) 0.01 * exp((shape(age + t) + d / 4) / 7) + t / 1000
  )
  ss <- state_space(c("well", "ill", "dead"), names(rates))
  m <- build_model(ss, transitions = rates)
  run <- function(age = c(40, 55, 67)) {
    solve_model(
      m,
      "well",
      3,
      8,
      data = data.frame(age = age),
      duration_limits = duration_limits(intensity = 1)
    )
  }
  result <- run()
  tab <- sm_report(result)$table
  expect_setequal(tab$axes, c("b,n", "b,n,k"))
  expect_equal(tab$evaluations[tab$axes == "b,n"], 3 * 24)
  expect_true(all(tab$tier == "A"))
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_equal(result$probability, expected$probability, tolerance = 1e-12)
  expect_setequal(sm_report(run(rep(55, 3)))$table$axes, "b,n,k")
})

test_that("a staged non-finite intermediate can yield a valid intensity", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  withr::local_options(smkov.report = TRUE)
  growth <- function(a) exp(a + sin(a))
  rates <- list("well -> ill" = 0.05, "ill -> dead" = function(t, d, age) {
    exp(-growth(age + t) - d) + 0.01
  })
  ss <- state_space(c("well", "ill", "dead"), names(rates))
  m <- build_model(ss, transitions = rates)
  run <- function() solve_model(m, "well", 3, 8, data = data.frame(age = c(0, 5, 1000)))
  result <- run()
  expect_setequal(sm_report(result)$table$axes, c("b,n", "b,n,k"))
  expected <- withr::with_options(list(smkov.auto_r = FALSE), run())
  expect_equal(result$probability, expected$probability, tolerance = 1e-12)
})

test_that("duration-dependent branch and index decisions keep their expression intact", {
  tr <- trace_of(function(t, d, age) ifelse(exp(sin(t + age)) + d > 1, 0.01, 0.02))
  expect_length(smkov:::ir_stage_roots(tr, grid_axes), 0L)
})

test_that("small subexpressions alone do not start a staged row", {
  tr <- trace_of(function(t, d, age) exp(exp(t + age / 100) + d))
  expect_length(smkov:::ir_stage_roots(tr, grid_axes), 0L)
  tr <- trace_of(function(t, d, age) exp(t + age / 100 + sin(d)))
  expect_length(smkov:::ir_stage_roots(tr, grid_axes), 0L)
})

test_that("a long polynomial in duration is staged without a costly function", {
  # x * q1(y) + q0(y) with two degree-16 polynomials in y = d / 10 (Horner,
  # 32 operations each): each q is worth a duration table, the x part is not.
  f <- function(t, d, age) {
    y <- d / 10
    q0 <- 0
    for (c in seq(1, 0.1, length.out = 17)) {
      q0 <- q0 * y + c
    }
    q1 <- 0
    for (c in seq(2, 0.2, length.out = 17)) {
      q1 <- q1 * y + c
    }
    exp(((age + t - 50) / 30) * q1 + q0)
  }
  tr <- trace_of(f)
  roots <- smkov:::ir_stage_roots(tr, grid_axes)
  expect_length(roots, 2L)
  expect_null(attr(roots, "optional"))
  axes <- smkov:::ir_axes(tr, grid_axes)
  expect_true(all(vapply(axes[roots], identical, TRUE, "k")))
  # Work is counted once per operation, however often its value is used: six
  # squarings are six operations, not a table's worth.
  g <- function(t, d, age) {
    y <- d / 10
    for (i in 1:6) {
      y <- y * y
    }
    exp((age + t) / 30 + y)
  }
  expect_length(smkov:::ir_stage_roots(trace_of(g), grid_axes), 0L)
  # A long chain of squarings stays a finite count.
  h <- function(t, d, age) {
    y <- d / 10
    for (i in 1:40) {
      y <- y * y + 1
    }
    exp((age + t) / 30 + y)
  }
  expect_length(smkov:::ir_stage_roots(trace_of(h), grid_axes), 1L)
})

test_that("emitted IR counts operations separately in tables and shared kernel rows", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no toolchain")
  local_test_cache()
  local_compiled()
  withr::local_options(
    smkov.cpp_native_isa = FALSE,
    smkov.kernel_counters = TRUE,
    smkov.allow_fallback = TRUE
  )
  nonlinear <- function(x) x * x + x
  rate <- function(t, d, age) 0.001 + 0.001 * nonlinear((t + d + 0.01 * age) / 10)
  ss <- state_space(c("a", "b", "c", "d"), c("a -> b", "b -> c", "b -> d"))
  m <- build_model(ss, transitions = list("a -> b" = rate, "b -> c" = rate, "b -> d" = rate))
  cf <- cashflows(ss, benefit = cf_state_rate(b = rate))
  run <- function(model = m, pay_limit = 0.5, horizon = 2L, steps_per_year = 4L) {
    solve_model(
      model,
      "a",
      horizon,
      steps_per_year,
      data = data.frame(age = c(41, 53, 67)),
      cashflows = cf,
      probability = NULL,
      threads = 2,
      duration_limits = duration_limits(intensity = 0.5, payment = pay_limit, probability = 0.75)
    )
  }
  result <- run()
  expect_identical(attr(result, "kernel"), "compiled")
  count <- attr(result, "ir_counts")[[1L]]
  expect_length(count$kernel, 1L)
  expect_length(count$tables, 2L)
  expect_equal(sum(attr(result, "kernel_counts")[[1L]]$native_points), 69)

  trace <- trace_of(rate)
  axes <- smkov:::ir_axes(trace, grid_axes)
  nodes <- smkov:::ir_reachable(trace)
  nodes <- nodes[!trace$g$op[nodes] %in% c("const", "leaf", "ext")]
  varies <- vapply(axes[nodes], function(x) any(x %in% c("n", "k")), logical(1))
  # The active grid needs 2 distinct durations in the first step and 3
  # thereafter. Each row is only evaluated once despite its three uses.
  kernel_packs <- function(width) 3 * sum(ceiling(c(2, rep(3, 7)) / width))
  table_packs <- function(width) 3 * ceiling(8 / width)
  visits <- function(packs, width) packs * ifelse(varies, width, 1)
  # Lanes per pack depend on the instruction set the compiler used for the
  # run-time modules (two doubles for SSE2 and NEON; GCC on Linux also uses
  # four, from the AVX2 copy chosen at run time), so the test finds the width
  # the kernel's counts fit and requires the tables to fit the same one.
  widths <- if (smkov:::.sm_simd_available()) c(2, 4, 8) else 1
  fits <- vapply(
    widths,
    function(w) {
      isTRUE(all.equal(count$kernel[[1L]]$visits, visits(kernel_packs(w), w)))
    },
    logical(1)
  )
  expect_true(any(fits))
  width <- widths[c(which(fits), 1L)[1L]]
  check <- function(actual, packs, points) {
    expect_identical(actual$node, nodes)
    expect_identical(actual$op, trace$g$op[nodes])
    expect_equal(actual$visits, visits(packs, width))
    expect_equal(actual$padding, ifelse(varies, packs * width - points, 0))
  }
  check(count$kernel[[1L]], kernel_packs(width), 69)
  required <- function(time_cells) {
    vapply(
      axes[nodes],
      function(a) {
        people <- if ("b" %in% a) 3 else 1
        if ("n" %in% a) people * time_cells else people
      },
      0
    )
  }
  expect_equal(count$kernel[[1L]]$required, required(23))
  # The 0.25 payment cutoff contributes a new duration at every time step.
  # The hazard grid's 0.5 endpoint is still used by both exits.
  unequal <- attr(run(pay_limit = 0.25), "ir_counts")[[1L]]$kernel[[1L]]
  expect_equal(unequal$required, required(31))
  for (tab in count$tables) {
    expect_identical(tab$axes, c("b", "n"))
    check(tab$nodes, table_packs(width), 24)
    expect_equal(tab$nodes$required, required(8))
  }
  # An odd number of time steps pads every individual's point list on SIMD.
  odd_tables <- attr(run(horizon = 3L, steps_per_year = 3L), "ir_counts")[[1L]]$tables
  expect_length(odd_tables, 2L)
  for (tab in odd_tables) {
    check(tab$nodes, 3 * ceiling(9 / width), 27)
    expect_equal(tab$nodes$required, required(9))
  }

  # An untraceable function on one edge forces the R stepper. The other
  # hazard and the payment still execute the same shared native row.
  slow <- function(t, d, age) 0.0001 * lgamma(age + t + d)
  stepped_model <- build_model(
    ss,
    transitions = list("a -> b" = rate, "b -> c" = rate, "b -> d" = slow)
  )
  stepped <- run(stepped_model)
  expect_identical(attr(stepped, "kernel"), "generic")
  expect_equal(attr(stepped, "ir_counts")[[1L]]$kernel, count$kernel)
  stepped_plain <- withr::with_options(list(smkov.kernel_counters = FALSE), run(stepped_model))
  expect_equal(stepped_plain$cashflows, stepped$cashflows, tolerance = 1e-12)
  native_table <- smkov:::.sm_native_table
  fail <- TRUE
  local_mocked_bindings(
    .sm_native_table = function(...) {
      if (fail) {
        stop("table execution interrupted")
      }
      native_table(...)
    },
    .package = "smkov"
  )
  expect_error(run(), "table execution interrupted")
  fail <- FALSE
  repeated <- run()
  expect_identical(attr(repeated, "ir_counts"), attr(result, "ir_counts"))
  ordinary <- withr::with_options(list(smkov.kernel_counters = FALSE), run())
  expect_null(attr(ordinary, "ir_counts"))
  # The kernel with counters is other generated code, so the compiler may
  # contract a multiply and an add into one FMA in other places (the AVX2
  # copy is compiled with FMA): equal to rounding, not bit for bit.
  expect_equal(ordinary$cashflows, result$cashflows, tolerance = 1e-12)
})
