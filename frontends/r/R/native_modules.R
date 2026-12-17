# Build the C++ spec passed to smkov/module/module_source.h.
native_module_spec <- function(native, headers = NULL) {
  hdr_scope <- if (length(native$includes) && any(grepl("smkov", native$includes, fixed = TRUE))) "all" else "native"
  list(
    code = as.character(native$code %||% "")[1L],
    data_names = as.character(native$cpp_data %||% native$data %||% character()),
    param_names = as.character(native$cpp_params %||% native$params %||% character()),
    includes = as.character(native$includes %||% character()),
    flags = as.character(native$flags %||% "")[1L],
    headers_hash = as.character(headers %||% headers_hash(hdr_scope))[1L],
    xgb_specialized = isTRUE(native$xgb_specialized)
  )
}

native_source <- function(native, simd) .sm_emit_native_module(native_module_spec(native), isTRUE(simd))

# Directory for compiled modules (sm_cpp() functions). Modules are keyed by a hash
# of their generated source so later sessions load them without recompiling.
cpp_cache_dir <- function() {
  default <- if (nzchar(Sys.getenv("_R_CHECK_PACKAGE_NAME_"))) {
    file.path(tempdir(), "smkov-cache")
  } else {
    tools::R_user_dir("smkov", "cache")
  }
  dir <- getOption("smkov.cpp_cache", default)
  if (!dir.exists(dir)) {
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  }
  if (!dir.exists(dir)) {
    sm_abort("Cannot create the sm_cpp() cache directory '", dir, "'.")
  }
  normalizePath(dir, winslash = "/", mustWork = TRUE)
}

source_hash <- function(source) {
  .sm_md5_lines(as.character(source))
}

# Collect all headers under `inc` transitively included by `roots`.
header_deps <- function(inc, roots) {
  # Keep the existing R collation order in persisted module fingerprints.
  sort(.sm_header_dependencies(inc, roots))
}

# Hash of the contents of the installed headers used by a module scope. It is
# written into every module's source, and so into its cache key: a module
# compiled against changed headers it includes is never loaded from the cache,
# while edits to unrelated headers leave cached modules valid. Computed once
# per scope and session.
headers_hash <- function(scope = c("all", "native", "compiled", "solver")) {
  scope <- match.arg(scope)
  if (
    is.character(.sm_env$headers_hash) &&
      length(.sm_env$headers_hash) == 1L &&
      nzchar(.sm_env$headers_hash)
  ) {
    return(.sm_env$headers_hash)
  }
  if (!is.null(.sm_env$headers_hashes[[scope]])) {
    return(.sm_env$headers_hashes[[scope]])
  }
  inc <- system.file("include", package = "smkov")
  if (!nzchar(inc)) {
    sm_abort("Cannot find the smkov headers; reinstall the package.")
  }
  rel <- if (scope == "all") {
    sort(list.files(inc, pattern = "\\.h$", recursive = TRUE))
  } else {
    header_deps(inc, .sm_header_scope_roots(scope))
  }
  if (!length(rel)) {
    sm_abort("Cannot find the smkov headers; reinstall the package.")
  }
  h <- .sm_header_fingerprint(inc, rel)
  if (is.null(.sm_env$headers_hashes)) {
    .sm_env$headers_hashes <- list()
  }
  .sm_env$headers_hashes[[scope]] <- h
  h
}

# Assemble direct compiler binary, prefix flags (before `src_file -o out_dll`),
# and optional Windows MinGW PATH prefix. Shared by synchronous direct builds
# and non-blocking background kernel compilation.
cpp_direct_compile_spec <- function(inc, flags) {
  if (isFALSE(getOption("smkov.direct_compile", TRUE))) {
    return(NULL)
  }
  cfg <- tryCatch(cpp_toolchain_config(), error = function(e) NULL)
  if (is.null(cfg) || !nzchar(cfg$cxx_bin) || !length(cfg$shlib_ldflags)) {
    return(NULL)
  }
  ftoks <- if (nzchar(flags %||% "")) {
    t <- strsplit(flags, "[[:space:]]+", perl = TRUE)[[1L]]
    t[nzchar(t)]
  } else {
    character()
  }
  std_args <- if (any(grepl("^-std=", c(cfg$cxx_extra, cfg$cxx_flags)))) {
    character()
  } else {
    if (length(cfg$cxx_std)) {
      cfg$cxx_std
    } else {
      "-std=c++17"
    }
  }
  r_inc <- normalizePath(R.home("include"), winslash = "/", mustWork = FALSE)
  list(
    cxx_bin = cfg$cxx_bin,
    path_prefix = if (.Platform$OS.type == "windows") dirname(cfg$cxx_bin) else "",
    prefix_args = c(
      cfg$cxx_extra,
      std_args,
      cfg$cxx_flags,
      cfg$pic_flags,
      ftoks,
      paste0("-I", r_inc),
      paste0("-I", inc),
      cfg$shlib_ldflags
    )
  )
}

# Compile directly with R's configured CXX17 compiler in a single process spawn
# (skipping R CMD SHLIB -> sh -> make -> dlltool overhead, ~1.2 s faster on
# Windows). Returns NULL to request a transparent fallback to R CMD SHLIB on
# unusual toolchains or non-code build failures.
build_module_direct <- function(src_file, out_dll, inc, flags) {
  spec <- cpp_direct_compile_spec(inc, flags)
  if (is.null(spec)) {
    return(NULL)
  }
  # Ensure MinGW toolchain bin dir is on PATH on Windows so g++ finds `as` and `ld`.
  if (nzchar(spec$path_prefix)) {
    old_path <- Sys.getenv("PATH")
    if (!grepl(spec$path_prefix, old_path, fixed = TRUE)) {
      Sys.setenv(PATH = paste0(spec$path_prefix, ";", old_path))
      on.exit(Sys.setenv(PATH = old_path), add = TRUE)
    }
  }
  quoted_prefix <- vapply(
    spec$prefix_args,
    function(a) {
      if (startsWith(a, "-I")) paste0("-I", shQuote(substring(a, 3L))) else a
    },
    character(1),
    USE.NAMES = FALSE
  )
  args <- c(quoted_prefix, shQuote(src_file), "-o", shQuote(out_dll))
  out <- tryCatch(
    suppressWarnings(system2(spec$cxx_bin, args, stdout = TRUE, stderr = TRUE)),
    error = function(e) NULL
  )
  if (is.null(out)) {
    return(NULL)
  }
  status <- attr(out, "status")
  ok <- (is.null(status) || identical(as.integer(status), 0L)) && file.exists(out_dll)
  action <- .sm_classify_direct_build(ok, as.character(out))
  if (identical(action, "ok")) {
    return(list(ok = TRUE, log = out))
  }
  if (identical(action, "error")) {
    return(list(ok = FALSE, log = out))
  }
  NULL
}

# Build `source` into a shared library in the cache (unless it is there
# already) and return list(ok, dll, log). With cached_only, skip the build.
# Delegates hashing, disk cache lookup, negative failure caching, atomic
# publication, and LRU eviction to smkov::runtime::build_module_artifact().
build_module <- function(source, flags, verbose = FALSE, cached_only = FALSE, rebuild = FALSE) {
  dir <- cpp_cache_dir()
  source_text <- paste(as.character(source), collapse = "\n")
  loaded_paths <- function() {
    vapply(getLoadedDLLs(), function(dll) dll[["path"]], "")
  }
  compile_cb <- function(src_file, built, norm_flags) {
    inc <- system.file("include", package = "smkov")
    if (!nzchar(inc)) {
      sm_abort("Cannot find the smkov headers; reinstall the package.")
    }
    inc_norm <- normalizePath(inc, winslash = "/")
    direct <- build_module_direct(src_file, built, inc_norm, norm_flags)
    if (!is.null(direct)) {
      out <- direct$log
      if (verbose) {
        cat(out, sep = "\n")
      }
      return(list(ok = isTRUE(direct$ok), log = as.character(out)))
    }
    build_dir <- dirname(src_file)
    old <- getwd()
    on.exit(setwd(old), add = TRUE)
    writeLines(
      c(
        "CXX_STD = CXX17",
        paste0("PKG_CPPFLAGS = -I\"", inc_norm, "\""),
        paste0("PKG_CXXFLAGS = ", norm_flags)
      ),
      file.path(build_dir, "Makevars")
    )
    setwd(build_dir)
    out <- tryCatch(
      suppressWarnings(system2(
        file.path(R.home("bin"), "R"),
        c("CMD", "SHLIB", "-o", basename(built), basename(src_file)),
        stdout = TRUE,
        stderr = TRUE
      )),
      error = function(e) structure(conditionMessage(e), status = 1L)
    )
    setwd(old)
    if (verbose) {
      cat(out, sep = "\n")
    }
    status <- attr(out, "status")
    ok_build <- (is.null(status) || status == 0L) && file.exists(built)
    list(ok = ok_build, log = as.character(out))
  }
  compiler_bin <- if (isTRUE(cached_only)) {
    ""
  } else {
    tryCatch(cpp_toolchain_config()$cxx_bin %||% "", error = function(e) "")
  }
  res <- .sm_build_module_artifact(
    source_text,
    as.character(flags %||% "")[1L],
    dir,
    .Platform$dynlib.ext,
    system.file("DESCRIPTION", package = "smkov"),
    .sm_plugin_abi(),
    isTRUE(rebuild) || isTRUE(getOption("smkov.rebuild", FALSE)),
    isTRUE(cached_only),
    cpp_cache_limit(),
    compile_cb,
    loaded_paths,
    as.character(compiler_bin)[1L]
  )
  if (!isTRUE(res$ok) && identical(res$status, "publish_error")) {
    sm_abort("Cannot write the compiled module to '", dir, "'.")
  }
  if (isTRUE(cached_only) && !isTRUE(res$ok)) {
    return(list(ok = FALSE, from_cache = FALSE, no_toolchain = TRUE))
  }
  list(ok = isTRUE(res$ok), from_cache = isTRUE(res$from_cache), dll = res$dll, log = res$log)
}

# Largest size of the compile cache in bytes; the
# option can only lower it in practice, a module is rarely above 1 MB.
cpp_cache_limit <- function() {
  x <- getOption("smkov.cpp_cache_limit", 1e9)
  if (!is_scalar_number(x) || x <= 0) {
    sm_abort("options(smkov.cpp_cache_limit = ) must be a positive number of bytes and finite.")
  }
  as.numeric(x)
}

compiler_errors <- function(log) {
  .sm_compiler_errors(as.character(log))
}

# Toolchain absence has a specific diagnostic. Other failed attempts can be
# specific to one module (for example a linker error or a killed compiler).
cpp_toolchain_missing <- function(log) {
  .sm_toolchain_missing(as.character(log))
}

# Compile (or load from the cache, or take from a package built with
# sm_precompile()) and return list(ptr, simd, points). A solve inside
# sm_precompile() records the module it gets.
native_module <- function(native, simd = NA, verbose = FALSE) {
  if (is.null(native$flags)) {
    native$flags <- cpp_compile_flags()
  }
  mod <- native_module_load(native, simd, verbose)
  precompile_note_native(native, mod$simd)
  mod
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

remember_compiled_module <- function(cache, key, value, limit = 128L) {
  if (is.null(cache)) {
    cache <- list(keys = character(), values = list())
  }
  i <- match(key, cache$keys)
  if (!is.na(i)) {
    cache$values[i] <- list(value)
    return(cache)
  }
  cache$keys <- c(cache$keys, key)
  cache$values[length(cache$keys)] <- list(value)
  if (length(cache$keys) > limit) {
    drop <- length(cache$keys) - limit
    cache$keys <- cache$keys[-seq_len(drop)]
    cache$values <- cache$values[-seq_len(drop)]
  }
  cache
}

native_module_load <- function(native, simd, verbose) {
  load_module <- function(use_simd) {
    source <- native_source(native, use_simd)
    # Modules loaded in this session are found by their source first: hashing
    # writes a file, which costs milliseconds per function and solve (sm_r()
    # functions are bound in every solve). Matched as strings, as in
    # fused_lookup(), because a source can be longer than a variable name.
    seen <- .sm_env$native_src
    i <- if (is.null(seen)) {
      NA_integer_
    } else {
      match(source, seen$keys)
    }
    if (!is.na(i)) {
      if (precompiled_alive(seen$values[[i]]$pkg)) {
        return(seen$values[[i]])
      }
    }
    remember <- function(mod) {
      .sm_env$native_src <- remember_compiled_module(.sm_env$native_src, source, mod)
      mod
    }
    # the same code compiled when a loaded package was installed
    pre <- precompiled_find("native", precompile_body(source))
    if (!is.null(pre)) {
      return(remember(list(
        ok = TRUE,
        ptr = pre$ptr,
        simd = use_simd,
        points = pre$points,
        pkg = pre$pkg
      )))
    }
    res <- build_module(source, native$flags, verbose)
    if (!res$ok) {
      return(res)
    }
    entries <- c(ptr = "sm_user_row", points = "sm_user_points")
    symbols <- tryCatch(runtime_symbols(res$dll, entries), error = identity)
    if (inherits(symbols, "error") && isTRUE(res$from_cache)) {
      try(unlink(res$dll), silent = TRUE)
      res <- build_module(source, native$flags, verbose, rebuild = TRUE)
      if (!res$ok) {
        return(res)
      }
      symbols <- tryCatch(runtime_symbols(res$dll, entries), error = identity)
    }
    if (inherits(symbols, "error")) {
      sm_abort("Loading the compiled sm_cpp() module failed: ", conditionMessage(symbols))
    }
    out <- list(ok = TRUE, ptr = symbols$ptr, simd = use_simd, points = symbols$points)
    attr(out, "compiled_bytes") <- attr(symbols, "compiled_bytes", exact = TRUE)
    remember(out)
  }
  fail <- function(log, what) {
    if (cpp_toolchain_missing(log)) {
      msg <- paste0(
        "sm_cpp() could not run the C++ compiler; it needs a working toolchain ",
        "(Rtools on Windows). Output:\n",
        paste(utils::tail(log, 8L), collapse = "\n")
      )
      stop(errorCondition(msg, class = "sm_cpp_toolchain"))
    }
    sm_abort("Compiling the sm_cpp() function", what, " failed:\n", compiler_errors(log))
  }
  if (!isFALSE(simd) && .sm_simd_available()) {
    mod <- load_module(TRUE)
    if (isTRUE(mod$ok)) {
      return(mod)
    }
    if (isTRUE(simd)) {
      fail(
        mod$log,
        paste0(
          " as SIMD code (declare values that depend on `t` or `d` as `real` ",
          "and use select(cond, a, b) instead of ?: and if)"
        )
      )
    }
    # Without a compiler the scalar form is still looked up: a package may
    # hold it precompiled. If not, building it fails with the same message.
  } else if (isTRUE(simd)) {
    sm_abort("SIMD code is not available with this compiler; use simd = NA.")
  }
  mod <- load_module(FALSE)
  if (!isTRUE(mod$ok)) {
    fail(mod$log, "")
  }
  mod
}

# list(ptr, points): the row function and, if there is one, its companion for
# lists of (t, d) points.
native_pointer <- function(native) {
  if (isTRUE(native$table)) {
    return(.sm_table_pointers())
  }
  if (isTRUE(native$xgboost)) {
    return(.sm_xgboost_pointers())
  }
  if (!is.null(native$ptr) && .sm_ptr_valid(native$ptr) && precompiled_alive(native$pkg)) {
    precompile_note_native(native, native$simd)
    pts <- native$points
    if (is.null(pts) || !.sm_ptr_valid(pts)) {
      pts <- NULL
    }
    return(list(ptr = native$ptr, points = pts))
  }
  if (isTRUE(native$module)) {
    # e.g. a model saved in one session and loaded in another: load the module again
    mod <- native_module(
      native,
      if (isTRUE(native$simd)) {
        NA
      } else {
        FALSE
      }
    )
    return(list(ptr = mod$ptr, points = mod$points))
  }
  sm_abort(
    "The sm_native() pointer is no longer valid (e.g. after saving and reloading); ",
    "create it again in this session."
  )
}
