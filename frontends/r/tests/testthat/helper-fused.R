has_toolchain <- function() {
  nzchar(Sys.which("g++")) ||
    nzchar(Sys.which("clang++")) ||
    nzchar(Sys.getenv("RTOOLS44_HOME")) ||
    nzchar(Sys.getenv("RTOOLS45_HOME"))
}

# the package's session state (an environment, so it can be changed in place)
sm_env <- function() smkov:::.sm_env

# The default kernel choice, with every solve waiting for the compiled kernel
# instead of starting with the generic one while it compiles. No kernel mode
# forces a compile; tests wait for the kernel and read which one ran.
local_compiled <- function(env = parent.frame()) {
  withr::local_options(smkov.kernel = "auto", .local_envir = env)
  whole_kernel <- smkov:::whole_kernel
  testthat::local_mocked_bindings(
    whole_kernel = function(ptr, counters = FALSE, wait = FALSE) {
      whole_kernel(ptr, counters, wait = TRUE)
    },
    .package = "smkov",
    .env = env
  )
}

# Evaluate `code` with local_compiled().
with_compiled <- function(code) {
  local_compiled()
  code
}

# A kernel choice by name: "generic", "auto", or "compiled" for local_compiled().
local_kernel <- function(kernel, env = parent.frame()) {
  if (identical(kernel, "compiled")) {
    local_compiled(env)
  } else {
    withr::local_options(smkov.kernel = kernel, .local_envir = env)
  }
}

# Compiled CPU kernels with a fresh record of loaded modules. Pin the backend
# so device calibration cannot bypass the kernel or its diagnostic counters.
# Use the suite's kernel cache so each kernel compiles once per header change.
# `fresh = TRUE` gives an empty cache for tests of the build and its failures.
# In other tests a kernel that does not build is an error: the generic kernel
# gives the same numbers, so the fallback would hide it.
local_fused <- function(env = parent.frame(), fresh = FALSE) {
  cache <- if (fresh) withr::local_tempdir(.local_envir = env) else sm_test_cache()
  local_compiled(env)
  withr::local_options(
    smkov.device = "cpu",
    smkov.cpp_cache = cache,
    smkov.builtin_kernels = !fresh,
    .local_envir = env
  )
  e <- sm_env()
  old <- e$fused
  e$fused <- NULL
  withr::defer(e$fused <- old, envir = env)
  if (!fresh) {
    testthat::local_mocked_bindings(
      report_kernel_failure = function(what, detail, ...) {
        stop(what, ":\n", detail, call. = FALSE)
      },
      .package = "smkov",
      .env = env
    )
  }
}
n_fused <- function() {
  reg <- sm_env()$fused
  if (is.null(reg)) {
    return(0L)
  }
  sum(vapply(reg$values, function(x) is.list(x) && !is.null(x$solve), TRUE))
}
worst_diff <- function(a, e) {
  if (is.list(e)) {
    if (length(a) != length(e) || !identical(names(a), names(e))) {
      return(Inf)
    }
    return(max(0, vapply(seq_along(e), function(i) worst_diff(a[[i]], e[[i]]), 0)))
  }
  a <- as.numeric(a)
  e <- as.numeric(e)
  if (length(a) != length(e)) {
    return(Inf)
  }
  if (!length(e)) {
    return(0)
  }
  max(abs(a - e)) / max(1e-300, max(abs(e)))
}
with_kernel <- function(kernel, expr) withr::with_options(list(smkov.kernel = kernel), expr)
