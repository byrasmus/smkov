test_that("translated parts with the same code and the same numbers are one leaf within a solve", {
  withr::local_options(smkov.auto_r = TRUE)
  # (code of its own: the translation memory is shared by the whole session, and
  # test-rcompile.R counts translations of other code)
  pay <- function(growth) function(t, salary) salary * (0.5 + growth * t)
  keep <- function(k) function(t) stats::pnorm(t) * k
  k1 <- keep(2)
  functions <- list(pay(0.03), pay(0.03), pay(0.25), k1, k1, keep(2))
  exits <- lapply(functions, function(f) list(spec = smkov:::as_spec(f)))
  ir <- smkov:::ir_bind_model(list(exits = list(exits)))
  ids <- lapply(ir$exits[[1L]], function(e) {
    products <- ir$nodes[[e$spec$id]]$args
    unlist(lapply(ir$nodes[products], `[[`, "args"), use.names = FALSE)
  })
  expect_length(ids[[1L]], 2L)
  expect_identical(ids[[1L]], ids[[2L]])
  expect_length(intersect(ids[[1L]], ids[[3L]]), 1L)
  expect_identical(ids[[4L]], ids[[5L]])
  expect_length(intersect(ids[[4L]], ids[[6L]]), 0L)
  # and the solve gives what it gives with every function on its own
  ss <- ss_id()
  run <- function() {
    cf <- cashflows(
      ss,
      a = cf_state_rate(disabled = pay(0.03)),
      b = cf_state_rate(disabled = pay(0.03)),
      c = cf_state_rate(healthy = pay(0.25))
    )
    solve_model(
      model_id(ss),
      mix_initial(),
      4,
      12,
      data = portfolio,
      record_interval = 0.5,
      cashflows = cf,
      views = list(raw = view_raw(), w = view_total(weight = pay(0.07)))
    )
  }
  ref <- withr::with_options(list(smkov.reuse = FALSE), run())
  expect_tree_equal(run()$cashflows, ref$cashflows, tol = 1e-12)
})

test_that("the limit of the compile cache is a positive finite number of bytes", {
  withr::local_options(smkov.cpp_cache_limit = -1)
  expect_error(smkov:::cpp_cache_limit(), "positive number of bytes")
  withr::local_options(smkov.cpp_cache_limit = Inf)
  expect_error(smkov:::cpp_cache_limit(), "finite")
})

test_that("the fused cache evicts old entries while retaining recent results and diagnostics", {
  env <- smkov:::.sm_env
  previous <- env$fused
  withr::defer(env$fused <- previous)
  env$fused <- NULL
  keys <- sprintf("kernel-%d", seq_len(256L))
  for (key in keys) {
    smkov:::fused_store(key, list(reason = key))
  }
  expect_null(smkov:::fused_lookup(keys[[1L]]))
  expect_identical(smkov:::fused_lookup(tail(keys, 1L)), list(reason = tail(keys, 1L)))
})

test_that("runtime kernel symbols keep libraries loaded only while a handle still uses them", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  withr::local_options(smkov.cpp_cache = withr::local_tempdir())
  source <- paste(
    'extern "C" void sm_fused_solve() {}',
    'extern "C" void sm_fused_work() {}',
    'extern "C" void sm_fused_check() {}',
    'extern "C" int sm_fused_lanes() { static int calls = 0; return ++calls; }',
    sep = "\n"
  )
  module <- smkov:::build_module(source, "")
  expect_true(module$ok)
  withr::defer({
    paths <- vapply(getLoadedDLLs(), function(dll) dll[["path"]], "")
    if (normalizePath(module$dll, winslash = "/") %in% paths) {
      dyn.unload(module$dll)
    }
  })
  call <- function(lanes) smkov:::.sm_kernel_lanes(list(lanes = lanes))
  first <- smkov:::fused_load(module$dll, FALSE)$lanes
  second <- smkov:::fused_load(module$dll, FALSE)$lanes
  expect_identical(call(first), 1L)
  rm(first)
  gc()
  expect_identical(call(second), 2L)
  rm(second)
  gc()
  expect_identical(call(smkov:::fused_load(module$dll, FALSE)$lanes), 1L)
  gc()
})

test_that("failed native splits are retried after eviction from the session cache", {
  env <- smkov:::.sm_env
  previous <- env$cpp_split
  withr::defer(env$cpp_split <- previous)
  env$cpp_split <- NULL
  attempts <- new.env(parent = emptyenv())
  attempts$count <- 0L
  local_mocked_bindings(
    cpp_split_build = function(...) {
      attempts$count <- attempts$count + 1L
      NULL
    },
    .package = "smkov"
  )
  split <- function(id) smkov:::cpp_split_spec(list(code = id), list(), FALSE, FALSE)
  keys <- sprintf("split-%d", seq_len(256L))
  for (key in keys) {
    split(key)
  }
  split(tail(keys, 1L))
  expect_identical(attempts$count, length(keys))
  split(keys[[1L]])
  expect_identical(attempts$count, length(keys) + 1L)
})

test_that("group thread counts persist only for the same machine and headers", {
  dir <- withr::local_tempdir()
  withr::local_options(smkov.cpp_cache = dir)
  env <- smkov:::.sm_env
  old <- env$threads
  withr::defer(env$threads <- old)
  old_hash <- env$headers_hash
  withr::defer(env$headers_hash <- old_hash)
  env$threads <- NULL
  choice <- smkov:::thread_choice
  record <- smkov:::thread_record
  file <- file.path(dir, "threads.tsv")
  secs <- c(`12` = 0.008, `6` = 0.006, `4` = 0.004, `3` = 0.005, `2` = 0.0055, `1` = 0.008)
  calls <- 0L
  while (!file.exists(file) && calls < 12L) {
    k <- choice("p", 12L)
    expect_false(file.exists(file)) # nothing is written while measuring
    record("p", 12L, k, secs[[as.character(k)]])
    calls <- calls + 1L
  }
  expect_lt(calls, 12L)
  expect_identical(choice("p", 12L), 4L)
  expect_true(file.exists(file))
  # the file holds format header, machine id, thread counts and times only
  lines <- readLines(file, warn = FALSE)
  expect_true(startsWith(lines[1L], "smkov-cal-v1\tthreads\t"))
  saved <- smkov:::thread_saved()
  e <- saved[[1L]]
  expect_named(e, c("best", "cand", "times", "at"))
  expect_identical(e$best, 4L)
  expect_equal(unname(e$times), unname(secs[as.character(e$cand)]))
  # a new session: no measuring, the count comes from the file
  env$threads <- NULL
  expect_identical(choice("p", 12L), 4L)
  record("p", 12L, 4L, 1)
  expect_identical(choice("p", 12L), 4L)
  # A key with the same prefix and another build each require new calibration.
  expect_identical(choice("portfolio", 12L), 12L)
  env$headers_hash <- "a different solver build"
  env$threads <- NULL
  expect_identical(choice("p", 12L), 12L)
  env$headers_hash <- old_hash
  # another machine: the file is ignored and the count measured again
  lines[1L] <- "smkov-cal-v1\tthreads\tanother machine"
  writeLines(lines, file)
  env$threads <- NULL
  expect_identical(choice("p", 12L), 12L)
  # a file that cannot be read is ignored as well, and a solve never fails because of it
  writeLines("not a calibration file", file)
  env$threads <- NULL
  expect_identical(choice("p", 12L), 12L)
  calls2 <- 0L
  while (calls2 < 12L && length(smkov:::thread_saved()) == 0L) {
    k <- choice("p", 12L)
    record("p", 12L, k, secs[[as.character(k)]])
    calls2 <- calls2 + 1L
  }
  expect_identical(smkov:::thread_saved()[[1L]]$best, 4L) # written anew
})

test_that("a model built again reuses the plan and reads its new numbers", {
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  build <- function(k, shared = TRUE) {
    f <- function(t) 0.05 + k * 0.001 * t # k is read from the environment
    g <- if (shared) f else function(t) 0.05 + k * 0.001 * t
    environment(g) <- list2env(list(k = 2 * k))
    if (shared) {
      g <- f
    }
    list(
      model = build_model(
        ss,
        transitions = list("a -> b" = sm_sum(f, function(x) 0.01 * x), "b -> a" = g)
      ),
      cf = cashflows(ss, rate = cf_state_rate(a = sm_product(2, function(d) 1 + d)))
    )
  }
  run <- function(m, data = data.frame(x = c(0.5, 1, 2))) {
    solve_model(
      m$model,
      "a",
      2,
      4,
      data = data,
      cashflows = m$cf,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(m, ...) withr::with_options(list(smkov.reuse = FALSE), run(m, ...))
  lookups <- 0L
  lookup <- smkov:::plan_lookup
  local_mocked_bindings(
    plan_lookup = function(key) {
      out <- lookup(key)
      if (!is.null(out)) {
        lookups <<- lookups + 1L
      }
      out
    },
    .package = "smkov"
  )
  first <- run(build(1))
  # the same code with another value in the environment: the plan is reused,
  # the new value is used
  second <- build(3)
  out <- run(second)
  expect_identical(lookups, 1L)
  expect_identical(out$probability, fresh(second)$probability)
  expect_identical(out$cashflows, fresh(second)$cashflows)
  expect_false(identical(out$probability, first$probability))
  # one function in two places is not the same structure as two functions
  # with the same code that read different numbers
  apart <- build(3, shared = FALSE)
  out <- run(apart)
  expect_identical(out$probability, fresh(apart)$probability)
  # new data of the same shape reuse the plan; another type of column does not
  before <- lookups
  out <- run(second, data.frame(x = c(1, 2, 3)))
  expect_identical(lookups, before + 1L)
  expect_identical(out$probability, fresh(second, data.frame(x = c(1, 2, 3)))$probability)
  out <- run(second, data.frame(x = 1:3))
  expect_identical(lookups, before + 1L)
  expect_identical(out$probability, fresh(second, data.frame(x = 1:3))$probability)
})

test_that("a later solve or batch of the same structure gets the numbers of a fresh solve", {
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  model <- build_model(
    ss,
    transitions = list(
      "a -> b" = sm_sum(function(t) 0.05 + 0.001 * t, function(x) 0.01 * x),
      "b -> a" = function(d) 0.1 + 0.02 * d
    )
  )
  cf <- cashflows(
    ss,
    rate = cf_state_rate(a = sm_product(2, function(d) 1 + d)),
    bonus = cf_scheduled_event(when = function(x) 0.5 + x, a = 3)
  )
  run <- function(x, batch_size = 2000L) {
    solve_model(
      model,
      "a",
      2,
      4,
      data = data.frame(x = x),
      cashflows = cf,
      batch_size = batch_size,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(...) withr::with_options(list(smkov.reuse = FALSE), run(...))
  x <- c(0.1, 0.4, 0.4, 0.9)
  expect_identical(run(x)$cashflows, fresh(x)$cashflows)
  # the next solve of the same structure, with the bonus at the same steps
  out <- run(x + 1e-9)
  expect_identical(out$cashflows, fresh(x + 1e-9)$cashflows)
  # the bonus at other steps: the event times are this batch's, and so are
  # the tables computed on them
  out <- run(x + 0.3)
  expect_identical(out$cashflows, fresh(x + 0.3)$cashflows)
  # another number of individuals, and batches of two
  out <- run(c(x, 0.2))
  expect_identical(out$cashflows, fresh(c(x, 0.2))$cashflows)
  out <- run(c(0.1, 0.4, 0.1, 0.4), batch_size = 2L)
  expect_identical(out$cashflows, fresh(c(0.1, 0.4, 0.1, 0.4), batch_size = 2L)$cashflows)
})

test_that("a rebuilt model's event times, durations and derived fields are its own", {
  withr::local_options(smkov.hints = FALSE, smkov.kernel = "generic")
  # a state named like a field of the package's objects
  ss <- state_space(c("id", "b"), c("id -> b", "b -> id"))
  build <- function(k, at = 1.5) {
    model <- build_model(
      ss,
      transitions = list("id -> b" = function(t, z) 0.05 + 0.001 * t * z, "b -> id" = function(d) {
        0.1 + 0.02 * d
      }),
      derived = list(z = function(x) k * x)
    )
    cf <- cashflows(
      ss,
      rate = cf_state_rate(id = function(d) 1 + d),
      bonus = cf_scheduled_event(when = function(x) k / 4 + x, id = 3),
      anniversary = cf_duration_event(at = list(id = at), id = 7)
    )
    list(model = model, cf = cf)
  }
  run <- function(m) {
    solve_model(
      m$model,
      "id",
      2,
      4,
      data = data.frame(x = c(0.1, 0.4, 0.9)),
      cashflows = m$cf,
      views = list(pv = view_total(cumulate = TRUE)),
      duration_limits = duration_limits(probability = 1)
    )
  }
  fresh <- function(m) withr::with_options(list(smkov.reuse = FALSE), run(m))
  hits <- 0L
  lookup <- smkov:::plan_lookup
  local_mocked_bindings(
    plan_lookup = function(key) {
      out <- lookup(key)
      if (!is.null(out)) {
        hits <<- hits + 1L
      }
      out
    },
    .package = "smkov"
  )
  first <- run(build(1))
  for (m in list(build(2), build(2, at = 0.75), build(1))) {
    out <- run(m)
    expect_identical(out$probability, fresh(m)$probability)
    expect_identical(out$cashflows, fresh(m)$cashflows)
  }
  # the same structure with other numbers from the environment is reused;
  # another duration target is another model
  expect_identical(hits, 2L)
  expect_false(identical(run(build(2))$cashflows, first$cashflows))
})
