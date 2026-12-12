# Kernels generated for a model's structure.
#
# A whole-horizon solve calls its kernel through the kernel interface
# (smkov/kernel.h). The host describes the model's
# structure as text (`.sm_structure()`): states and their flags, exits and
# targets, every expression's terms and factors with their kind and axes,
# tasks, attachments and views, and nothing that is run-time data. That text
# is a C++ type of smkov/fused.h; the module generated for
# it is two lines, and the compiler unfolds the header for the model.
#
# A module is built once per structure, compiler flags and installed headers
# into the sm_cpp() cache (machine code only, never results). Loaded modules
# are retained in a bounded session index. A package built with sm_precompile()
# can hold the module already compiled (R/precompile.R); it is taken from there. Whatever
# goes wrong on the way (no compiler, a failed build or load, a compiler that
# runs out of memory on a very large model) gives the generic kernel and one
# hint; a solve never fails because of it. There is no size limit: the build
# runs in its own process, so a model too large for the compiler only falls
# back.

# The kernel for the whole-horizon solver `ptr`: NULL (the generic kernel in
# src/kernel.cpp), list(pending = TRUE, key = ...) when a background compile
# is running under `options(smkov.kernel = "auto")`, list(waiting = TRUE,
# key = ...) while the structure's solves have taken too little time to be
# worth a compile (the solve then adds its seconds), or list(solve, work,
# check, lanes, group) of a compiled kernel. A failed attempt returns a list
# with its `reason`.
whole_kernel <- function(ptr, counters = FALSE, wait = FALSE) {
  choice <- kernel_choice()
  if (identical(choice, "generic")) {
    return(NULL)
  }
  structure <- .sm_structure(ptr)
  # a forced layout (development checks) is a module of its own, never a
  # precompiled one
  force <- fused_outline_option()
  plain <- !counters && is.null(force)
  native_isa <- isTRUE(getOption("smkov.cpp_native_isa", TRUE))
  key <- paste0(
    if (!native_isa) {
      "no_native_isa:"
    },
    if (counters) {
      "counters:"
    },
    if (!is.null(force)) {
      paste0("outline", as.integer(force), ":")
    },
    structure
  )
  out <- fused_lookup(key)
  # a kernel from a package that was unloaded or loaded again is looked up anew
  if (is.list(out) && !precompiled_alive(out$pkg)) {
    out <- NULL
  }
  if (is.null(out)) {
    if (plain && isTRUE(getOption("smkov.builtin_kernels", TRUE)) && is.null(.sm_env$recording)) {
      out <- .sm_builtin_kernel(structure)
    }
    out <- out %||%
      if (plain) {
        precompiled_kernel(structure)
      }
    async_ok <- identical(choice, "auto") &&
      !isTRUE(wait) &&
      !counters &&
      is.null(force) &&
      is.null(.sm_env$recording)
    if (is.null(out) && async_ok) {
      out <- fused_try_async(key, structure)
      if (is.list(out) && (isTRUE(out$pending) || isTRUE(out$waiting))) {
        return(out)
      }
    }
    if (is.null(out)) {
      if (identical(choice, "auto") && isTRUE(wait)) {
        out <- fused_wait_bg(key, structure, counters)
      }
      out <- out %||% fused_build(structure, counters)
    }
    if (!is.list(out) || !isFALSE(out$cacheable)) {
      fused_store(
        key,
        if (is.null(out)) {
          FALSE
        } else {
          out
        }
      )
    }
  }
  if (is.null(out) || isFALSE(out)) {
    return(NULL)
  }
  if (!is.null(out$reason)) {
    return(out)
  }
  if (plain) {
    precompile_note_kernel(structure)
  }
  c(out, list(group = reuse_enabled()))
}

# options(smkov.kernel = "auto" | "generic"); "auto" is the default:
# loads built-in or disk-cached kernels immediately and compiles a new
# structure on a background worker thread once its solves have taken
# smkov::runtime::kCompileAfterSeconds, without blocking any solve.
kernel_choice <- function() {
  k <- getOption("smkov.kernel", "auto")
  if (!is.character(k) || length(k) != 1L || !k %in% c("auto", "generic")) {
    sm_abort("options(smkov.kernel = ) must be \"auto\" or \"generic\".")
  }
  k
}

fused_flags <- function(counters = FALSE) {
  flags <- cpp_compile_flags()
  if (counters) {
    flags <- paste(flags, "-DSMKOV_COUNTERS")
  }
  force <- fused_outline_option()
  if (!is.null(force)) {
    flags <- paste0(flags, " -DSMKOV_FUSED_OUTLINE=", as.integer(force))
  }
  flags
}

fused_bg_result_to_kernel <- function(bg, counters = FALSE) {
  if (identical(bg$state, "ready") && nzchar(bg$dll %||% "")) {
    loaded <- tryCatch(fused_load(bg$dll, counters), error = identity)
    if (!inherits(loaded, "error")) {
      return(loaded)
    }
    return(list(
      reason = report_kernel_failure(
        "Loading the kernel compiled for this model failed",
        conditionMessage(loaded)
      ),
      cacheable = TRUE
    ))
  }
  if (identical(bg$state, "failed")) {
    log <- as.character(bg$log %||% character())
    if (identical(bg$status, "no_toolchain") || cpp_toolchain_missing(log)) {
      .sm_env$fused_no_toolchain <- TRUE
      return(list(reason = report_no_toolchain(), cacheable = TRUE))
    }
    if (identical(bg$status, "oom") || compiler_out_of_memory(log)) {
      return(list(reason = report_kernel_memory(compiler_errors(log)), cacheable = TRUE))
    }
    err_text <- compiler_errors(log)
    return(list(
      reason = report_kernel_failure("Compiling a kernel for this model failed", err_text),
      cacheable = nzchar(err_text)
    ))
  }
  NULL
}

# Non-blocking check for `auto` mode: load from disk cache if already built,
# check a finished background compile, return list(waiting = TRUE, key = key)
# while the structure is not yet worth a compile, or submit a background build
# and return list(pending = TRUE, key = key) immediately.
fused_try_async <- function(key, structure) {
  bg <- .sm_bg_kernel_poll(key)
  if (identical(bg$state, "ready") || identical(bg$state, "failed")) {
    return(fused_bg_result_to_kernel(bg, FALSE))
  }
  if (identical(bg$state, "compiling")) {
    return(list(pending = TRUE, key = key))
  }
  waiting <- list(waiting = TRUE, key = key)
  probed <- .sm_env$kernel_probed %||% character()
  if (key %in% probed && !.sm_kernel_due(key)) {
    return(waiting)
  }
  flags <- fused_flags(FALSE)
  src <- fused_source(structure, flags)
  # Fast disk-cache probe (zero compiler invocation), once per structure until
  # it is worth a compile.
  if (!key %in% probed) {
    cached <- tryCatch(build_module(src, flags, cached_only = TRUE), error = function(e) NULL)
    if (is.list(cached) && isTRUE(cached$ok) && nzchar(cached$dll %||% "")) {
      loaded <- tryCatch(fused_load(cached$dll, FALSE), error = identity)
      if (!inherits(loaded, "error")) {
        return(loaded)
      }
    }
    # as many as the engine's ledger keeps (CompileLedger::kMaxStructures)
    probed <- c(probed, key)
    .sm_env$kernel_probed <- probed[max(1L, length(probed) - 1023L):length(probed)]
  }
  if (!.sm_kernel_due(key)) {
    return(waiting)
  }
  if (isTRUE(.sm_env$fused_no_toolchain)) {
    return(list(reason = report_no_toolchain(), cacheable = TRUE))
  }
  inc <- system.file("include", package = "smkov")
  if (!nzchar(inc)) {
    return(NULL)
  }
  inc_norm <- normalizePath(inc, winslash = "/")
  spec <- cpp_direct_compile_spec(inc_norm, flags)
  if (is.null(spec)) {
    return(NULL)
  }
  src_text <- paste(as.character(src), collapse = "\n")
  res <- .sm_bg_kernel_submit(
    key,
    structure,
    src_text,
    as.character(flags %||% "")[1L],
    cpp_cache_dir(),
    .Platform$dynlib.ext,
    system.file("DESCRIPTION", package = "smkov"),
    .sm_plugin_abi(),
    cpp_cache_limit(),
    spec$cxx_bin,
    spec$cxx_bin,
    spec$prefix_args,
    spec$path_prefix
  )
  if (identical(res$state, "ready") || identical(res$state, "failed")) {
    return(fused_bg_result_to_kernel(res, FALSE))
  }
  list(pending = TRUE, key = key)
}

fused_wait_bg <- function(key, structure, counters = FALSE) {
  bg <- .sm_bg_kernel_poll(key)
  if (identical(bg$state, "compiling")) {
    .sm_bg_kernel_wait(key, -1L)
    bg <- .sm_bg_kernel_poll(key)
  }
  if (identical(bg$state, "ready") || identical(bg$state, "failed")) {
    return(fused_bg_result_to_kernel(bg, counters))
  }
  NULL
}

#' Inspect or wait for background-compiled model kernels
#'
#' Under the default `options(smkov.kernel = "auto")`, [sm_prepare()] and
#' [solve_model()] use a built-in or disk-cached kernel at once and otherwise
#' the generic kernel. Once the solves of a model structure have taken 0.5
#' seconds, its kernel compiles on a background worker thread, so short
#' sessions compile nothing they would not gain from. Once ready, later solves
#' switch automatically to the compiled kernel and reuse it from the disk cache
#' across sessions.
#'
#' Call `sm_kernels(wait = TRUE)` in benchmarks or tests to wait until in-flight
#' background compilations finish before measuring warm solves.
#'
#' @param wait If `TRUE`, wait until all currently compiling background kernels
#'   finish (or until `timeout` seconds elapse).
#' @param timeout Optional positive number of seconds to wait when `wait = TRUE`.
#'   `NULL` waits without a time limit.
#' @return A data frame with columns `state` (`"waiting"` while the
#'   structure's solves have taken too little time to compile it,
#'   `"compiling"`, `"ready"` or `"failed"`), `status`, `dll`, `reason`,
#'   `structure`, and `seconds`, the time its solves took with the generic
#'   kernel.
#' @examples
#' sm_kernels()
#' @export
sm_kernels <- function(wait = FALSE, timeout = NULL) {
  check_flag(wait, "`wait`")
  timeout_ms <- -1L
  if (!is.null(timeout)) {
    if (!is_scalar_number(timeout) || !is.finite(timeout) || timeout < 0) {
      sm_abort("`timeout` must be NULL or a finite non-negative number of seconds.")
    }
    timeout_ms <- as.integer(min(timeout * 1000, .Machine$integer.max))
  }
  if (isTRUE(wait)) {
    .sm_bg_kernel_wait("", timeout_ms)
  }
  items <- .sm_bg_kernel_list()
  seconds <- .sm_kernel_seconds()
  started <- vapply(items, function(x) as.character(x$key %||% ""), "")
  waiting <- setdiff(names(seconds), started)
  items <- c(
    items,
    lapply(waiting, function(key) list(state = "waiting", status = "", key = key, structure = key))
  )
  if (!length(items)) {
    return(data.frame(
      state = character(),
      status = character(),
      dll = character(),
      reason = character(),
      structure = character(),
      seconds = numeric(),
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    state = vapply(items, function(x) as.character(x$state %||% ""), ""),
    status = vapply(items, function(x) as.character(x$status %||% ""), ""),
    dll = vapply(items, function(x) as.character(x$dll %||% ""), ""),
    reason = vapply(
      items,
      function(x) {
        if (identical(x$state, "failed") && length(x$log)) {
          compiler_errors(x$log)
        } else {
          ""
        }
      },
      ""
    ),
    structure = vapply(items, function(x) as.character(x$structure %||% ""), ""),
    seconds = vapply(
      items,
      function(x) {
        s <- unname(seconds[as.character(x$key %||% "")])
        if (is.na(s)) 0 else s
      },
      0
    ),
    stringsAsFactors = FALSE
  )
}

# Match strings because structures can exceed R's variable name limit.
fused_lookup <- function(structure) {
  reg <- .sm_env$fused
  i <- if (is.null(reg)) {
    NA_integer_
  } else {
    match(structure, reg$keys)
  }
  if (is.na(i)) {
    NULL
  } else {
    reg$values[[i]]
  }
}
fused_store <- function(structure, value) {
  .sm_env$fused <- remember_compiled_module(.sm_env$fused, structure, value)
  invisible(value)
}

remember_compiled_module <- function(registry, key, value) {
  cost <- nchar(key, type = "bytes") +
    as.numeric(utils::object.size(value)) +
    (attr(value, "compiled_bytes", exact = TRUE) %||% 0)
  old <- match(key, registry$keys)
  if (!is.na(old)) {
    registry <- lapply(registry, function(entries) entries[-old])
  }
  costs <- c(registry$costs, cost)
  retained <- .sm_retained_module_count(costs)
  if (!retained) {
    return(registry)
  }
  keys <- c(registry$keys, key)
  values <- c(registry$values, list(value))
  if (retained < length(costs)) {
    keep <- seq.int(length(costs) - retained + 1L, length(costs))
    return(list(keys = keys[keep], values = values[keep], costs = costs[keep]))
  }
  list(keys = keys, values = values, costs = costs)
}

# How a generated kernel for S states lays out its passes: "inlined" (every
# state in one function per pass) or "separate" (each state, task,
# attachment and view a function of its own), by the engine's rule
# (smkov::fused_outlined()). Development checks can force either with
# options(smkov.fused_outline = TRUE or FALSE).
fused_layout <- function(state_count) {
  force <- fused_outline_option()
  outlined <- if (is.null(force)) {
    .sm_fused_outlined(as.integer(state_count))
  } else {
    force
  }
  if (outlined) {
    "separate"
  } else {
    "inlined"
  }
}

fused_outline_option <- function() {
  force <- getOption("smkov.fused_outline")
  if (!is.null(force) && !(is.logical(force) && length(force) == 1L && !is.na(force))) {
    sm_abort("`options(smkov.fused_outline)` must be NULL, TRUE or FALSE.")
  }
  force
}

fused_source <- function(structure, flags = cpp_compile_flags()) {
  .sm_emit_fused_module(structure, flags, headers_hash("fused"))
}

# Build (or take from the cache) and load the module for `structure`.
fused_build <- function(structure, counters = FALSE) {
  t0 <- Sys.time()
  flags <- cpp_compile_flags()
  if (counters) {
    flags <- paste(flags, "-DSMKOV_COUNTERS")
  }
  force <- fused_outline_option()
  if (!is.null(force)) {
    flags <- paste0(flags, " -DSMKOV_FUSED_OUTLINE=", as.integer(force))
  }
  res <- tryCatch(
    build_module(
      fused_source(structure, flags),
      flags,
      cached_only = isTRUE(.sm_env$fused_no_toolchain)
    ),
    error = identity
  )
  if (inherits(res, "error")) {
    return(list(
      reason = report_kernel_failure(
        "Compiling a kernel for this model failed",
        conditionMessage(res)
      ),
      cacheable = FALSE
    ))
  }
  if (!isTRUE(res$ok)) {
    if (isTRUE(res$no_toolchain) || cpp_toolchain_missing(res$log)) {
      .sm_env$fused_no_toolchain <- TRUE
      return(list(reason = report_no_toolchain(), cacheable = TRUE))
    }
    if (compiler_out_of_memory(res$log)) {
      return(list(reason = report_kernel_memory(compiler_errors(res$log)), cacheable = TRUE))
    }
    err_text <- compiler_errors(res$log)
    return(list(
      reason = report_kernel_failure(
        "Compiling a kernel for this model failed",
        err_text
      ),
      cacheable = nzchar(err_text)
    ))
  }
  out <- tryCatch(fused_load(res$dll, counters), error = identity)
  if (inherits(out, "error") && isTRUE(res$from_cache) && !isTRUE(.sm_env$fused_no_toolchain)) {
    try(unlink(res$dll), silent = TRUE)
    res <- tryCatch(
      build_module(fused_source(structure, flags), flags, rebuild = TRUE),
      error = identity
    )
    if (is.list(res) && isTRUE(res$ok)) {
      out <- tryCatch(fused_load(res$dll, counters), error = identity)
    }
  }
  if (inherits(out, "error")) {
    return(list(
      reason = report_kernel_failure(
        "Loading the kernel compiled for this model failed",
        conditionMessage(out)
      ),
      cacheable = TRUE
    ))
  }
  dt <- as.numeric(Sys.time()) - as.numeric(t0)
  if (dt > 2) {
    sm_hint(
      "fused_compile",
      sprintf("Compiling a kernel for this model structure took %.1f s. ", dt),
      "It is reused by every later solve of a model with the same structure, also in later ",
      "sessions; options(smkov.kernel = \"generic\") switches compilation off."
    )
  }
  out
}

fused_load <- function(dll, counters) {
  entries <- c(
    solve = "sm_fused_solve",
    work = "sm_fused_work",
    check = "sm_fused_check",
    lanes = "sm_fused_lanes"
  )
  if (counters) {
    entries <- c(entries, counter_offset = "sm_fused_counter_offset")
  }
  runtime_symbols(dll, entries)
}

runtime_symbols <- function(dll, entries) {
  symbols <- .sm_load_runtime_symbols(dll, entries)
  names(symbols) <- names(entries)
  bytes <- file.size(dll)
  attr(symbols, "compiled_bytes") <- if (is.na(bytes)) {
    Inf
  } else {
    bytes
  }
  symbols
}
