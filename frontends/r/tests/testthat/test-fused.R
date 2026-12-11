# Kernels compiled for a model's structure (R/kernel_cache.R,
# smkov/fused.h) against the generic kernel, the key of a
# compiled kernel, and every way back to the generic kernel.

# A random whole-horizon model (no leaf varies over individual, time and
# duration together): 3-5 states, leaves on every axis set, every cashflow
# kind, every view, starting durations, duration limits.
fused_draw <- function(seed) {
  set.seed(seed)
  state_count <- sample(3:5, 1)
  states <- paste0("s", seq_len(state_count))
  pairs <- cbind(seq_len(state_count - 1), 2:state_count)
  extra <- expand.grid(from = seq_len(state_count), to = seq_len(state_count))
  extra <- extra[extra$from != extra$to & extra$from < state_count, , drop = FALSE]
  extra <- extra[sample(nrow(extra), min(nrow(extra), state_count)), , drop = FALSE]
  pairs <- unique(rbind(pairs, as.matrix(extra)))
  labels <- paste(states[pairs[, 1]], "->", states[pairs[, 2]])
  ss <- state_space(states, labels)
  leaf <- function() {
    a <- runif(1, 0.01, 0.15)
    g <- runif(1, -0.03, 0.06)
    k <- runif(1, 0.2, 1.5)
    switch(
      sample(5, 1),
      function(t, age) a * exp(g * (age + t - 50) / 10),
      function(d) a * (1 + exp(-k * d)),
      sm_product(function(t, age) a * exp(g * (age + t - 50) / 10), function(d) {
        1 + 0.5 * exp(-k * d)
      }),
      a,
      sm_sum(function(t) a * (1 + 0.1 * t), function(d) 0.5 * a * exp(-k * d))
    )
  }
  model <- build_model(
    ss,
    transitions = stats::setNames(lapply(labels, function(x) leaf()), labels)
  )
  individuals <- sample(c(1L, 3L, 7L), 1)
  data <- data.frame(age = runif(individuals, 30, 60), salary = runif(individuals, 0.5, 2))
  m1 <- runif(individuals, 0.3, 1)
  init <- stats::setNames(
    list(list(mass = m1, duration = runif(individuals, 0, 1)), list(mass = 1 - m1, duration = 0.3)),
    states[1:2]
  )
  lp <- labels[sample(length(labels), 2)]
  cf <- do.call(
    cashflows,
    c(
      list(ss),
      list(
        r1 = do.call(
          cf_state_rate,
          stats::setNames(list(cf_scaled("c1", weight = function(salary) -salary)), states[1])
        ),
        r2 = do.call(
          cf_state_rate,
          stats::setNames(list(function(d, salary) ifelse(d >= 0.25, salary, 0)), states[2])
        ),
        l1 = do.call(
          cf_transition_lump,
          stats::setNames(list(function(salary) 2 * salary, cf_scaled("c1", 3)), lp)
        ),
        e1 = do.call(
          cf_scheduled_event,
          c(
            list(when = function(age) (age - 25) / 15),
            stats::setNames(list(function(t, d) 100 + 10 * t + d), states[2])
          )
        ),
        w1 = do.call(
          cf_duration_event,
          c(
            list(at = stats::setNames(list(0.25, function(age) age / 40), states[1:2])),
            stats::setNames(list(function(t) 10 * (1 + t), 7), states[1:2])
          )
        )
      ),
      list(cores = list(c1 = function(d) 1 + 0.1 * d))
    )
  )
  disc <- function(t) exp(-0.03 * t)
  views <- list(
    raw = view_raw(),
    pv = view_total(weight = disc, cumulate = TRUE),
    by_state = view_by_state(),
    by_kind = view_by_kind(weight = disc, cumulate = TRUE),
    grp = view_group(c("r2", "l1"), weight = disc)
  )
  spu <- sample(c(2L, 3L, 4L), 1)
  lim <- list()
  if (runif(1) < 0.5) {
    lim$intensity <- 0.75
  }
  if (runif(1) < 0.5) {
    lim$payment <- 0.3
  }
  tail_on <- runif(1) < 0.5
  if (tail_on) {
    lim$probability <- 1
  }
  limits <- list(duration_limits = do.call(duration_limits, lim))
  prob <- list(
    prob_state(),
    prob_full(),
    prob_components(),
    prob_density(),
    if (tail_on) prob_tail() else prob_point_mass()
  )[[sample(5, 1)]]
  function() {
    do.call(
      solve_model,
      c(
        list(
          model = model,
          initial = initial_distribution(init),
          horizon = 2,
          steps_per_unit = spu,
          record_interval = 1,
          data = data,
          probability = prob,
          cashflows = cf,
          views = views
        ),
        limits
      )
    )
  }
}

test_that("compiled kernels give the generic kernel's results on random models", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  for (seed in 1:5) {
    run <- fused_draw(seed)
    generic <- with_kernel("generic", run())
    before <- n_fused()
    fused <- run()
    expect_equal(n_fused(), before + 1L, info = paste("seed", seed)) # a compiled kernel was used
    # Same arithmetic in the same order; fused multiply-add can move the last bits.
    expect_lt(
      worst_diff(fused$probability, generic$probability),
      1e-12,
      label = paste("probability, seed", seed)
    )
    expect_lt(
      worst_diff(fused$cashflows, generic$cashflows),
      1e-12,
      label = paste("cashflows, seed", seed)
    )
  }
})

test_that("shared-state kernels apply signed coefficients to scheduled and duration payments", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  ss <- state_space(c("active", "claim", "closed"), c("active -> claim", "claim -> closed"))
  model <- build_model(
    ss,
    transitions = list("active -> claim" = 0.25, "claim -> closed" = function(d) 0.05 + 0.01 * d)
  )
  people <- data.frame(delay = rep(c(0.25, 0.5, 0.75), 6L))
  scheduled <- cashflows(
    ss,
    a = cf_scheduled_event(when = function(delay) delay, active = 40),
    b = cf_scheduled_event(when = function(delay) 1 - delay, active = 25)
  )
  duration <- cashflows(
    ss,
    waiting = cf_duration_event(at = list(claim = function(delay) delay), claim = 100)
  )
  run <- function(cf, term) {
    solve_model(
      model,
      "active",
      horizon = 2,
      steps_per_unit = 8,
      data = people,
      cashflows = cf,
      outputs = list(payment = view_group(term, cumulate = TRUE)),
      threads = 1L
    )
  }
  for (case in list(list(scheduled, ~ -2.5 * a + 0.25 * b), list(duration, ~ -3.25 * waiting))) {
    generic <- with_kernel("generic", run(case[[1L]], case[[2L]]))
    fused <- run(case[[1L]], case[[2L]])
    expect_identical(attr(fused, "kernel"), "compiled")
    expect_true(all(generic$outputs$payment < 0))
    expect_equal(fused$outputs$payment, generic$outputs$payment, tolerance = 1e-12)
  }
})

test_that("a kernel with each state compiled separately gives the inlined kernel's numbers", {
  # Large models compile each state's code as a function of its own, so that
  # compile time grows about linearly; the arithmetic and its order are the
  # same, up to fused multiply-add. Forced here on small models, whose inlined
  # kernels the test above built.
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  expect_false(smkov:::.sm_fused_outlined(32L))
  expect_true(smkov:::.sm_fused_outlined(33L))
  for (seed in 1:2) {
    run <- fused_draw(seed)
    inlined <- withr::with_options(list(smkov.report = TRUE), run())
    separate <- withr::with_options(list(smkov.fused_outline = TRUE, smkov.report = TRUE), run())
    expect_identical(sm_report(inlined)$kernel_layout, "inlined")
    expect_identical(sm_report(separate)$kernel_layout, "separate")
    expect_match(
      paste(capture.output(print(sm_report(separate))), collapse = "\n"),
      "each state compiled separately"
    )
    # same arithmetic in the same order; fused multiply-add can move the last bit
    expect_lt(
      worst_diff(separate$probability, inlined$probability),
      1e-12,
      label = paste("probability, seed", seed)
    )
    expect_lt(
      worst_diff(separate$cashflows, inlined$cashflows),
      1e-12,
      label = paste("cashflows, seed", seed)
    )
  }
  expect_error(
    withr::with_options(list(smkov.fused_outline = "yes"), fused_draw(1)()),
    "smkov.fused_outline"
  )
})

test_that("compiled leaves and shared payment cores run in a compiled kernel", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  ss <- ss_id()
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = sm_cpp("0.004 * exp(0.06 * (age + t - 20))", data = "age"),
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        sm_cpp("1 + 0.5 * exp(-d)")
      )
    )
  )
  run <- function() {
    solve_model(
      model,
      mix_events_initial(),
      3,
      12,
      data = portfolio,
      record_interval = 1 / 3,
      probability = prob_full(),
      cashflows = event_cf(ss),
      views = event_views()
    )
  }
  generic <- with_kernel("generic", run())
  fused <- run()
  expect_equal(n_fused(), 1L)
  expect_lt(worst_diff(fused$probability, generic$probability), 1e-12)
  expect_lt(worst_diff(fused$cashflows, generic$cashflows), 1e-12)
})

test_that("run-time data never builds a new kernel; structure does", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_fused()
  ss <- ss_id()
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 20)),
        function(d) 1 + exp(-d)
      )
    )
  )
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
    bonus = cf_scheduled_event(when = function(age) (age - 28) / 10, healthy = 5000),
    waiting = cf_duration_event(at = list(disabled = 0.25), disabled = 100)
  )
  run <- function(data = portfolio, horizon = 3, init = mix_events_initial(), ...) {
    solve_model(
      model,
      init,
      horizon,
      12,
      data = data,
      cashflows = cf,
      duration_limits = duration_limits(intensity = 1.5),
      ...
    )
  }
  reference <- run()
  expect_equal(n_fused(), 1L)
  run(data = transform(portfolio, age = age + 3, salary = 2 * salary)) # data
  run(horizon = 5) # horizon
  run(record_interval = 1 / 3) # recording
  run(
    data = portfolio[1, ],
    init = initial_distribution(list(
      # one individual
      healthy = list(mass = 0.7, duration = 0),
      disabled = list(mass = 0.3, duration = 0.1)
    ))
  )
  run(
    init = initial_distribution(list(
      healthy = list(mass = c(0.7, 1, 0.2, 0.5), duration = 0.4),
      disabled = list(mass = c(0.3, 0, 0.8, 0.5), duration = 0.4)
    ))
  )
  solve_model(
    model,
    mix_events_initial(),
    3,
    12,
    data = portfolio,
    cashflows = cf,
    duration_limits = duration_limits(intensity = 0.5)
  ) # another limit value
  expect_equal(n_fused(), 1L)
  # A missing compiler for another structure must not hide this disk module.
  e <- sm_env()
  toolchain <- e$fused_no_toolchain
  withr::defer(e$fused_no_toolchain <- toolchain)
  e$fused <- NULL
  e$fused_no_toolchain <- TRUE
  cached <- run()
  expect_identical(attr(cached, "kernel"), "compiled")
  expect_identical(cached$probability, reference$probability)
  expect_identical(cached$cashflows, reference$cashflows)
  e$fused_no_toolchain <- toolchain
  # an output that needs the density is structure
  run(probability = prob_density())
  expect_equal(n_fused(), 2L)
  # so are a terminal view and a cashflow less, one kernel each, and data
  # under either gives no other
  run(views = list(pv = view_total(cumulate = TRUE)))
  expect_equal(n_fused(), 3L)
  run(
    views = list(pv = view_total(cumulate = TRUE)),
    data = transform(portfolio, salary = 3 * salary)
  )
  expect_equal(n_fused(), 3L)
  cf <- cashflows(
    ss,
    premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
    waiting = cf_duration_event(at = list(disabled = 0.25), disabled = 100)
  )
  run()
  expect_equal(n_fused(), 4L)
  run(data = transform(portfolio, age = age + 1))
  expect_equal(n_fused(), 4L)
})

test_that("every failure falls back to the generic kernel with one hint", {
  local_fused(fresh = TRUE)
  withr::local_options(smkov.hints = TRUE)
  e <- sm_env()
  old_hinted <- e$hinted
  old_toolchain <- e$fused_no_toolchain
  withr::defer({
    e$hinted <- old_hinted
    e$fused_no_toolchain <- old_toolchain
  })
  ss <- ss_id()
  sep <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = 0.05,
      "healthy -> dead" = 0.02,
      "disabled -> healthy" = 0.3,
      "disabled -> dead" = 0.03
    )
  )
  cf <- cashflows(ss, premium = cf_state_rate(healthy = -10, disabled = 20))
  run <- function() solve_model(sep, "healthy", 2, 12, data = portfolio, cashflows = cf)
  expected <- with_kernel("generic", run())
  reset <- function() {
    e$fused <- NULL
    e$fused_no_toolchain <- NULL
    e$hinted <- NULL
  }

  reset()
  withr::local_options(smkov.report = TRUE)
  check <- function(code, text, detail = text) {
    quiet <- withr::with_options(list(smkov.hints = FALSE), expect_silent(run()))
    expect_message(r <- run(), paste0(code, ": ", text), fixed = TRUE)
    expect_silent(again <- run())
    reason <- sm_report(r)$kernel_reason
    expect_identical(reason$code, code)
    expect_match(reason$advice, detail, fixed = TRUE)
    expect_identical(sm_report(quiet)$kernel_reason, reason)
    expect_identical(sm_report(again)$kernel_reason, reason)
    expect_identical(attr(r, "kernel"), "generic")
    expect_identical(r$cashflows, expected$cashflows)
    expect_identical(r$probability, expected$probability)
  }

  attempts <- 0L
  local_mocked_bindings(
    build_module = function(...) {
      attempts <<- attempts + 1L
      list(ok = FALSE, log = "make: g++: command not found")
    },
    .package = "smkov"
  )
  check("N12", "No working C++ compiler")
  expect_identical(attempts, 1L)

  reset()
  local_mocked_bindings(
    build_module = function(...) list(ok = FALSE, log = "make: *** Killed"),
    .package = "smkov"
  )
  check("N16", "Compiling a kernel for this model failed", "make: *** Killed")
  expect_null(e$fused_no_toolchain)
  withr::with_options(
    list(smkov.strict = TRUE),
    expect_error(run(), "fused kernel (N16)", fixed = TRUE)
  )

  reset()
  local_mocked_bindings(
    build_module = function(...) list(ok = TRUE, dll = tempfile(fileext = ".dll")),
    .package = "smkov"
  )
  check("N16", "Loading the kernel compiled for this model failed")

  reset()
  dll <- getLoadedDLLs()[["smkov"]][["path"]]
  local_mocked_bindings(
    build_module = function(...) list(ok = TRUE, dll = dll),
    .package = "smkov"
  )
  check("N16", "Loading the kernel compiled for this model failed", "sm_fused_solve")
  expect_identical(getLoadedDLLs()[["smkov"]][["path"]], dll)

  reset()
  oom <- "cc1plus.exe: out of memory allocating 65536 bytes after a total of 8589934592 bytes"
  local_mocked_bindings(
    build_module = function(...) list(ok = FALSE, log = oom),
    .package = "smkov"
  )
  check("N17", "The compiler ran out of memory compiling a kernel for this model", oom)
})

test_that("the kernel option chooses the kernel and is validated", {
  local_fused()
  withr::local_options(smkov.kernel = "generic")
  local_mocked_bindings(build_module = function(...) stop("must not build"), .package = "smkov")
  ss <- ss_id()
  sep <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = function(t, age) 0.002 * exp(0.08 * (age + t - 20))
    )
  )
  expect_no_error(solve_model(sep, "healthy", 2, 12, data = portfolio))
  expect_equal(n_fused(), 0L)
  withr::local_options(smkov.kernel = "fast")
  expect_error(
    solve_model(sep, "healthy", 2, 12, data = portfolio),
    "options(smkov.kernel = ) must be \"auto\" or \"generic\".",
    fixed = TRUE
  )
})

test_that("a structure longer than an R variable name is handled", {
  # The structure text is the key of a compiled kernel. For large models it is
  # longer than R allows for a variable name (10,000 bytes); it must never be
  # used as one. The build is mocked to fail, so nothing is compiled here.
  local_fused(fresh = TRUE)
  states <- paste0("s", 1:13)
  pairs <- utils::combn(13, 2)
  labels <- paste(states[pairs[1, ]], "->", states[pairs[2, ]])
  ss <- state_space(states, labels)
  model <- build_model(
    ss,
    transitions = stats::setNames(as.list(seq(0.01, 0.2, length.out = length(labels))), labels)
  )
  cf <- do.call(
    cashflows,
    c(
      list(ss),
      list(
        rate = do.call(cf_state_rate, stats::setNames(as.list(seq_along(states)), states)),
        lump = do.call(cf_transition_lump, stats::setNames(as.list(seq_along(labels)), labels))
      )
    )
  )
  seen <- integer()
  local_mocked_bindings(
    build_module = function(source, ...) {
      seen <<- c(seen, nchar(source))
      list(ok = FALSE, log = "x.cpp:1:1: error: mocked")
    },
    .package = "smkov"
  )
  run <- function() {
    solve_model(
      model,
      "s1",
      2,
      4,
      cashflows = cf,
      views = list(raw = view_raw(), by_state = view_by_state(), by_kind = view_by_kind())
    )
  }
  expected <- with_kernel("generic", run())
  expect_identical(run()$cashflows, expected$cashflows)
  expect_identical(run()$cashflows, expected$cashflows)
  expect_length(seen, 1L) # tried once, then remembered as failed
  expect_gt(seen, 2 * 10000) # the source holds the structure twice
})

test_that("the same model gives the same kernel source in two fresh sessions", {
  skip_on_cran()
  # The build is replaced so that each session prints the hash of the kernel
  # source it would compile, and compiles nothing.
  code <- paste(
    "library(smkov); options(smkov.kernel = 'auto', smkov.hints = FALSE);",
    "ns <- asNamespace('smkov'); wk <- ns$whole_kernel;",
    "waiting <- function(ptr, counters = FALSE, wait = FALSE) wk(ptr, counters, wait = TRUE);",
    "unlockBinding('whole_kernel', ns); assign('whole_kernel', waiting, ns);",
    "unlockBinding('build_module', ns);",
    "assign('build_module', function(source, ...) {",
    "  if (grepl('SM_FUSED_KERNEL', source, fixed = TRUE)) cat(ns$source_hash(source), '\\n');",
    "  list(ok = FALSE, log = 'x.cpp:1:1: error: mocked') }, ns);",
    "ss <- state_space(c('a', 'b', 'c'), c('a -> b', 'b -> a', 'b -> c'));",
    "m <- build_model(ss, transitions = list('a -> b' = 0.05,",
    "'b -> a' = function(d) 0.3 * exp(-d),",
    "  'b -> c' = function(t, age) 0.01 * exp(0.05 * (age + t - 40))));",
    "cf <- cashflows(ss, ann = cf_state_rate(b = function(d) 1 + d),",
    "death = cf_transition_lump('b -> c' = 2));",
    "invisible(solve_model(m, 'a', 2, 12, data = data.frame(age = c(40, 50)), cashflows = cf,",
    "  views = list(pv = view_total(cumulate = TRUE))))"
  )
  rs <- file.path(R.home("bin"), "Rscript")
  hashes <- lapply(1:2, function(i) {
    grep("^[0-9a-f]+ *$", system2(rs, c("-e", shQuote(code)), stdout = TRUE), value = TRUE)
  })
  expect_length(hashes[[1L]], 1L)
  expect_identical(hashes[[1L]], hashes[[2L]])
})

test_that("limit values never change the structure, also with shared compiled rows", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  # A compiled function of t, d and data used as intensity and as payment has
  # one row slot per grid in the structure, whatever the limit values; when the
  # two limits are equal, the host maps both slots to one cache slot at run
  # time, so the row is still evaluated once (sm_kernel_io::slot_cache).
  ss <- ss_id()
  full <- sm_cpp("0.002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))", data = "age")
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = full
    )
  )
  cf <- cashflows(ss, annuity = cf_state_rate(disabled = full))
  seen <- character()
  local_mocked_bindings(
    whole_kernel = function(ptr, counters = FALSE) {
      seen <<- c(seen, smkov:::.sm_structure(ptr))
      NULL
    },
    .package = "smkov"
  )
  run <- function(...) solve_model(model, "healthy", 2, 12, data = portfolio, cashflows = cf, ...)
  run(duration_limits = duration_limits(intensity = 1, payment = 1))
  run(duration_limits = duration_limits(intensity = 1, payment = 0.5))
  run(duration_limits = duration_limits(intensity = 0.5, payment = 0.25))
  expect_length(unique(seen), 1L)
})
