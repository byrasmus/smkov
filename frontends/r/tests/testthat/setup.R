# CRAN allows at most two cores during checks; users get all cores by default.
# SM_TEST_THREADS overrides the count, so the suite can run with one thread
# and with all of them. Hints about slow paths are shown once per
# session; the tests that check them switch them on.
#
# The suite runs on the generic kernel by default, so it does not compile a
# kernel for each of its models; SM_TEST_KERNEL=fused runs it on kernels
# compiled for each model instead. test-fused.R
# tests the compiled kernels either way.
# GPU tests select the backend explicitly. CPU tests must give the same results
# on machines with different devices or previously calibrated workloads.
#
# SM_TEST_CACHE keeps modules between runs. The installed headers are part
# of each key, so changed headers trigger a rebuild. R CMD check uses a
# temporary directory when SM_TEST_CACHE is unset.
sm_test_cache <- function() {
  dir <- Sys.getenv("SM_TEST_CACHE", file.path(tempdir(), "smkov-test-cache"))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  dir
}
local({
  threads <- suppressWarnings(as.integer(Sys.getenv("SM_TEST_THREADS", "2")))
  if (is.na(threads) || threads < 1L) {
    threads <- 2L
  }
  # SM_TEST_KERNEL: "generic" (the default) or "compiled", which runs the suite
  # on compiled kernels by waiting for each one.
  kernel <- Sys.getenv("SM_TEST_KERNEL", "generic")
  if (!kernel %in% c("generic", "compiled")) {
    stop("SM_TEST_KERNEL must be \"generic\" or \"compiled\".", call. = FALSE)
  }
  withr::local_options(
    smkov.device = "cpu",
    smkov.threads = threads,
    smkov.hints = FALSE,
    smkov.kernel = "generic",
    .local_envir = teardown_env()
  )
  if (identical(kernel, "compiled")) {
    local_compiled(teardown_env())
    if (is.null(getOption("smkov.cpp_cache"))) {
      withr::local_options(smkov.cpp_cache = sm_test_cache(), .local_envir = teardown_env())
    }
  }
})
# The suite's cache for a test that compiles but does not test the compiling
# itself (a test of a hint shown when compiling, or of the cache, uses an
# empty folder of its own).
local_test_cache <- function(env = parent.frame()) {
  withr::local_options(smkov.cpp_cache = sm_test_cache(), .local_envir = env)
}
# Whole-package builds and the cold multi-process cache test run only with SM_TEST_SLOW=1.
slow_tests <- function() identical(Sys.getenv("SM_TEST_SLOW"), "1")
# Compare complete numerical output without execution metadata.
without_report <- function(x) {
  attr(x, "report") <- NULL
  attr(x, "kernel") <- NULL
  x
}

has_fp64_test_gpu <- function() {
  devices <- sm_devices()
  any(devices$type == "gpu" & devices$fp64_ok & devices$usable)
}
