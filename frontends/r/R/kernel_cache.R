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
# src/kernel.cpp) or list(solve, work, check, lanes) of a generated kernel's
# entry points, as `.sm_run_whole()` takes them, with `group`: whether individuals
# who share everything that drives the states may be solved as one group.
# A failed attempt instead returns a list with its reason.
whole_kernel <- function(ptr, counters = FALSE) {
  if (!identical(kernel_choice(), "fused")) {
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
    out <- out %||% fused_build(structure, counters)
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

# options(smkov.kernel = "fused" | "generic"); "fused" is the default.
kernel_choice <- function() {
  k <- getOption("smkov.kernel", "fused")
  if (!is.character(k) || length(k) != 1L || !k %in% c("fused", "generic")) {
    sm_abort("options(smkov.kernel = ) must be \"fused\" or \"generic\".")
  }
  k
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
      cacheable = FALSE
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
