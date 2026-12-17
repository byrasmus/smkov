# Run-time data: nothing numeric survives between
# calls, and a number a function reads from its environment is read again at
# every call without a new kernel.

runtime_model <- function() {
  ss <- state_space(
    c("healthy", "disabled", "dead"),
    c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
  )
  model <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = function(t, age) level * 0.004 * exp(0.06 * (age + t - 40)),
      "healthy -> dead" = function(t, age, bump) 0.0005 * exp(0.09 * (age + t - 40)) + bump,
      "disabled -> dead" = sm_product(
        function(t, age) 0.002 * exp(0.08 * (age + t - 40)),
        function(d) 1 + exp(-d)
      )
    )
  )
  cf <- cashflows(ss, annuity = cf_state_rate(disabled = function(salary) salary))
  list(model = model, cf = cf)
}
runtime_solve <- function(m, ages, bump) {
  solve_model(
    m$model,
    "healthy",
    4,
    6,
    data = data.frame(age = ages, salary = seq(1, 2, length.out = length(ages))),
    params = list(bump = bump),
    cashflows = m$cf,
    probability = NULL,
    views = list(pv = view_total(weight = function(t) exp(-0.03 * t), cumulate = TRUE))
  )$cashflows$pv
}

# The same solve in a fresh R process, with this session's options.
fresh_solve <- function(ages, bump, level) {
  out <- tempfile(fileext = ".rds")
  inputs <- tempfile(fileext = ".rds")
  saveRDS(
    list(
      ages = ages,
      bump = bump,
      level = level,
      options = options()[c("smkov.threads", "smkov.cpp_cache")]
    ),
    inputs
  )
  script <- tempfile(fileext = ".R")
  writeLines(
    c(
      sprintf("runtime_model <- %s", paste(deparse(runtime_model), collapse = "\n")),
      sprintf("runtime_solve <- %s", paste(deparse(runtime_solve), collapse = "\n")),
      "suppressPackageStartupMessages(library(smkov))",
      sprintf("x <- readRDS('%s')", normalizePath(inputs, winslash = "/", mustWork = TRUE)),
      "options(x$options); options(smkov.hints = FALSE); level <- x$level",
      "environment(runtime_model) <- globalenv()",
      sprintf(
        "saveRDS(runtime_solve(runtime_model(), x$ages, x$bump), '%s')",
        normalizePath(out, winslash = "/", mustWork = FALSE)
      )
    ),
    script
  )
  system2(file.path(R.home("bin"), "Rscript"), script, stdout = FALSE, stderr = FALSE)
  readRDS(out)
}

test_that("two calls in a row give what each gives in a fresh process", {
  skip_on_cran()
  level <- 1
  environment(runtime_model) <- environment()
  m <- runtime_model()
  a <- runtime_solve(m, seq(35, 60, length.out = 9), 0.001)
  b <- runtime_solve(m, seq(40, 70, length.out = 7), 0.004) # other data and parameters
  expect_identical(a, fresh_solve(seq(35, 60, length.out = 9), 0.001, 1))
  expect_identical(b, fresh_solve(seq(40, 70, length.out = 7), 0.004, 1))
})

test_that("a number read from the environment is run-time data: no new kernel", {
  skip_on_cran()
  withr::local_options(smkov.cpp_cache = withr::local_tempdir())
  level <- 1
  environment(runtime_model) <- environment()
  m <- runtime_model()
  ages <- seq(35, 60, length.out = 9)
  first <- runtime_solve(m, ages, 0.001)
  files <- length(list.files(getOption("smkov.cpp_cache", tempdir()), recursive = TRUE))
  level <- 1.5 # the intensity reads `level` from its environment
  second <- runtime_solve(m, ages, 0.001)
  expect_identical(
    length(list.files(getOption("smkov.cpp_cache", tempdir()), recursive = TRUE)),
    files
  )
  expect_false(identical(first, second))
  expect_identical(second, fresh_solve(ages, 0.001, 1.5))
})

cache_race_worker <- function(config, worker) {
  .libPaths(config$libraries)
  library(smkov)
  options(smkov.cpp_cache = config$cache, smkov.hints = FALSE)
  # Wait after the cache miss so both workers enter the build for the same module.
  synchronize <- function() {
    if (worker == 3L) {
      stop("the published module should be reused without compiling")
    }
    file.create(file.path(config$dir, paste0("ready-", worker)))
    deadline <- Sys.time() + 12
    while (!all(file.exists(file.path(config$dir, paste0("ready-", 1:2))))) {
      if (Sys.time() > deadline) {
        stop("the other worker did not reach the cold module build")
      }
      Sys.sleep(0.02)
    }
  }
  do.call(
    trace,
    list(
      what = "build_module_direct",
      tracer = synchronize,
      print = FALSE,
      where = asNamespace("smkov")
    )
  )
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  rate <- sm_cpp("0.01 * age + 0.02 * t", data = "age", simd = FALSE, split = FALSE)
  model <- build_model(ss, list("alive -> dead" = rate))
  result <- solve_model(
    model,
    "alive",
    1,
    4,
    data = data.frame(age = config$ages[worker]),
    device = "cpu",
    threads = 1L
  )
  result$probability[, 1L, "alive"]
}

test_that("two processes can publish the same cold native module and a third can reuse it", {
  skip_if_not(slow_tests(), "starts three R processes with SM_TEST_SLOW=1")
  skip_if_not(has_compiler(), "no C++ toolchain")
  dir <- withr::local_tempdir()
  cache <- file.path(dir, "cache")
  ages <- c(30, 40, 50)
  config <- file.path(dir, "config.rds")
  saveRDS(list(dir = dir, cache = cache, ages = ages, libraries = .libPaths()), config)
  script <- file.path(dir, "worker.R")
  writeLines(
    c(
      "args <- commandArgs(TRUE)",
      sprintf("worker <- %s", paste(deparse(cache_race_worker), collapse = "\n")),
      "saveRDS(worker(readRDS(args[1L]), as.integer(args[2L])), args[3L])"
    ),
    script
  )
  results <- file.path(dir, paste0(1:3, ".rds"))
  logs <- file.path(dir, paste0(1:3, ".log"))
  children <- vector("list", 3L)
  withr::defer(
    for (child in children) {
      if (!is.null(child) && child$is_alive()) {
        child$kill_tree()
      }
    }
  )
  launch <- function(i) {
    processx::process$new(
      file.path(R.home("bin"), "Rscript"),
      c("--vanilla", script, config, as.character(i), results[i]),
      stdout = logs[i],
      stderr = "2>&1",
      cleanup_tree = TRUE
    )
  }
  deadline <- Sys.time() + 25
  children[[1L]] <- launch(1L)
  children[[2L]] <- launch(2L)
  times <- (0:4) / 4
  for (i in seq_along(children)) {
    if (i == 3L) {
      children[[i]] <- launch(i)
    }
    remaining <- max(0, as.numeric(difftime(deadline, Sys.time(), units = "secs")))
    children[[i]]$wait(as.integer(1000 * remaining))
    log <- paste(readLines(logs[i], warn = FALSE), collapse = "\n")
    status <- children[[i]]$get_exit_status()
    expect_identical(status, 0L, info = log)
    if (!identical(status, 0L)) {
      return(invisible())
    }
    expected <- exp(-0.01 * (ages[i] * times + times^2))
    expect_tree_equal(readRDS(results[i]), expected, tol = 1e-12)
  }
  files <- list.files(cache, all.files = TRUE, no.. = TRUE)
  modules <- files[!grepl("^sm_toolchain_.*\\.rds$", files)]
  expect_length(modules, 1L)
  expect_true(all(endsWith(modules, .Platform$dynlib.ext)))
})
