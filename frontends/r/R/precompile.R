#' Compile a model's code when your package is installed
#'
#' `sm_precompile()` writes the C++ code that [solve_model()] would compile
#' for a model into the `src/` folder of your package, so it is compiled once,
#' when the package is installed, instead of the first time a model is solved
#' on each machine. That code is every compiled part of the intensities and
#' payments (from [sm_cpp()], [sm_r()] and plain R functions that are compiled
#' automatically) and the kernel compiled for each model structure. Users of
#' the installed package then need no C++ compiler, and the first solve does
#' not wait for one.
#'
#' The model itself stays written in R, in your package or anywhere else:
#' `solve_model()` finds the compiled code of every package that is loaded
#' and was built with `sm_precompile()`, and uses it where it would otherwise
#' compile the same code. The results are those of the code compiled at run
#' time.
#'
#' @section What is recorded:
#' `code` is evaluated once with the model's real solves, typically on a
#' small portfolio. Everything those solves compile, or load from the compile
#' cache, is written to `src/`. What is compiled depends on the model and on
#' how it is solved, not on the numbers: the data, parameters, horizon and
#' portfolio can be any, but each combination of model, cashflows, views and
#' outputs (a probability output that needs the density, say) that your
#' package solves should be among the calls in `code`. A solve that needs
#' code `sm_precompile()` did not record compiles it at run time, as without
#' it.
#'
#' Run `sm_precompile()` again after changing the model, and after installing
#' another version of smkov: code compiled against other smkov
#' headers is not used (with a message saying so), and the model is compiled
#' at run time instead.
#'
#' @section The package:
#' `path` is the folder of an existing package, or a new or empty folder, in
#' which a minimal package is created. An existing package needs
#' `LinkingTo: Rcpp, smkov`, `Imports: Rcpp, smkov`, and in its
#' `NAMESPACE` `useDynLib(<package>, .registration = TRUE)` and
#' `importFrom(Rcpp, sourceCpp)`; `sm_precompile()` says what is missing.
#' It writes the files `src/sm_pre_*.cpp` and `src/sm_precompiled.cpp`
#' (replacing those it wrote before) and runs [Rcpp::compileAttributes()].
#' If the package has no `src/Makevars` and `src/Makevars.win`, it writes
#' them with the compiler flags smkov compiles its own modules with;
#' if it has them, it says which of those flags they lack.
#'
#' The code is compiled for no particular CPU and picks a copy compiled for
#' AVX2 at run time on CPUs that have it, so a binary package works on any
#' x86-64 machine and runs about as fast as code compiled at run time.
#'
#' @param path The package's folder.
#' @param code Calls of [solve_model()] for the models the package solves,
#'   evaluated once.
#' @return The paths of the files written, invisibly.
#' @examples
#' \dontrun{
#' ss <- state_space(c("active", "disabled", "dead"),
#'                   c("active -> disabled", "active -> dead",
#'                     "disabled -> active", "disabled -> dead"))
#' model <- build_model(ss, transitions = list(
#'   "active -> disabled" = function(t, age) 0.0004 * exp(0.06 * (age + t - 20)),
#'   "active -> dead" = function(t, age) 0.0005 * exp(0.08 * (age + t - 20)),
#'   "disabled -> active" = function(d) 0.8 * exp(-0.7 * d),
#'   "disabled -> dead" = function(t, d, age) 0.002 * exp(0.08 * (age + t - 20)) * (1 + exp(-d))))
#' sm_precompile("mymodels", {
#'   solve_model(model, "active", horizon = 5, steps_per_unit = 12,
#'               data = data.frame(age = c(30, 50)))
#' })
#' # then install the package: R CMD INSTALL mymodels
#' }
#' @export
sm_precompile <- function(path, code) {
  check_name(path, "`path`")
  pkg <- precompile_package(path)
  rec <- new.env(parent = emptyenv())
  rec$native <- list(keys = character(), values = list())
  rec$kernel <- list(keys = character(), values = character())
  old <- .sm_env$recording
  .sm_env$recording <- rec
  on.exit(.sm_env$recording <- old, add = TRUE)
  force(code)
  .sm_env$recording <- old
  if (!length(rec$native$keys) && !length(rec$kernel$keys)) {
    sm_abort(
      "sm_precompile(): the solves in `code` compiled nothing, so there is nothing to ",
      "precompile. Only models with compiled code (sm_cpp(), sm_r(), R functions of more than ",
      "one kind of input) and solves over the whole horizon with options(smkov.kernel = ",
      "\"auto\"), the default, compile something."
    )
  }
  files <- precompile_write(pkg, rec)
  Rcpp::compileAttributes(pkg$path)
  message(sprintf(
    paste0(
      "sm_precompile(): wrote %d compiled function(s) and %d kernel(s) to '%s'. ",
      "Install the package to compile them."
    ),
    length(rec$native$keys),
    length(rec$kernel$keys),
    file.path(pkg$path, "src")
  ))
  invisible(files)
}

# ---- recording (while sm_precompile() evaluates `code`) ------------------------
#
# native_module(), native_pointer() and whole_kernel() note every module a
# solve uses here, also those already loaded in this session. A module is
# recorded by the text the run-time build would compile without its first
# line (flags and headers), which is also its key in the registry below.

precompile_body <- function(source) sub("^[^\n]*\n", "", source)

precompile_note_native <- function(native, simd) {
  rec <- .sm_env$recording
  if (is.null(rec) || !isTRUE(native$module)) {
    return(invisible())
  }
  native <- native_with_code(native)
  key <- source_hash(precompile_body(native_source(native, isTRUE(simd))))
  if (!key %in% rec$native$keys) {
    rec$native$keys <- c(rec$native$keys, key)
    rec$native$values <- c(rec$native$values, list(list(native = native, simd = isTRUE(simd))))
  }
  invisible()
}

precompile_note_kernel <- function(structure) {
  rec <- .sm_env$recording
  if (is.null(rec) || structure %in% rec$kernel$values) {
    return(invisible())
  }
  rec$kernel$keys <- c(rec$kernel$keys, source_hash(structure))
  rec$kernel$values <- c(rec$kernel$values, structure)
  invisible()
}

# ---- the package ---------------------------------------------------------------

# list(path, name) of the package in `path`, created if the folder is new or
# empty; an error saying what to add if the package lacks what the generated
# code needs.
precompile_package <- function(path) {
  if (file.exists(path) && !dir.exists(path)) {
    sm_abort("sm_precompile(): `path` ('", path, "') is a file; give the folder of a package.")
  }
  if (!dir.exists(path) || !length(list.files(path, all.files = TRUE, no.. = TRUE))) {
    return(precompile_create(path))
  }
  path <- normalizePath(path, winslash = "/", mustWork = TRUE)
  desc <- file.path(path, "DESCRIPTION")
  if (!file.exists(desc)) {
    sm_abort(
      "sm_precompile(): '",
      path,
      "' is not a package folder (it has no DESCRIPTION file). ",
      "Give the folder of your package, or a new or empty folder to create one in."
    )
  }
  d <- read.dcf(desc, fields = c("Package", "Imports", "Depends", "LinkingTo"))
  name <- unname(d[1L, "Package"])
  if (is.na(name)) {
    sm_abort("sm_precompile(): '", desc, "' has no Package field.")
  }
  deps <- function(field) {
    x <- d[1L, field]
    if (is.na(x)) {
      return(character())
    }
    trimws(sub("\\(.*$", "", strsplit(x, ",", fixed = TRUE)[[1L]]))
  }
  missing <- c(
    sprintf("LinkingTo: %s (DESCRIPTION)", setdiff(c("Rcpp", "smkov"), deps("LinkingTo"))),
    sprintf(
      "Imports: %s (DESCRIPTION)",
      setdiff(c("Rcpp", "smkov"), c(deps("Imports"), deps("Depends")))
    )
  )
  ns_file <- file.path(path, "NAMESPACE")
  ns <- if (file.exists(ns_file)) {
    readLines(ns_file, warn = FALSE)
  } else {
    character()
  }
  if (
    !any(grepl(
      paste0("^\\s*useDynLib\\(\\s*[\"']?", gsub(".", "\\.", name, fixed = TRUE), "[\"']?\\s*[,)]"),
      ns
    ))
  ) {
    missing <- c(missing, sprintf("useDynLib(%s, .registration = TRUE) (NAMESPACE)", name))
  }
  if (!any(grepl("^\\s*import(From)?\\(\\s*[\"']?Rcpp\\b", ns))) {
    missing <- c(missing, "importFrom(Rcpp, sourceCpp) (NAMESPACE)")
  }
  if (length(missing)) {
    sm_abort(
      "sm_precompile(): the package '",
      name,
      "' needs these entries for compiled code ",
      "that uses smkov:\n",
      paste0("  ", missing, collapse = "\n"),
      "\n(with roxygen2, write `#' @useDynLib ",
      name,
      ", .registration = TRUE` and ",
      "`#' @importFrom Rcpp sourceCpp` in one of its R files)."
    )
  }
  list(path = path, name = name)
}

precompile_create <- function(path) {
  name <- basename(path)
  if (!grepl("^[A-Za-z][A-Za-z0-9.]*[A-Za-z0-9]$", name)) {
    sm_abort(
      "sm_precompile(): '",
      name,
      "' is not a valid package name, so no package can be ",
      "created in '",
      path,
      "'. Use a folder named with letters, digits and dots, starting ",
      "with a letter."
    )
  }
  dir.create(file.path(path, "R"), recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(path, "src"), showWarnings = FALSE)
  writeLines(
    c(
      paste0("Package: ", name),
      "Type: Package",
      "Title: Precompiled Models for 'smkov'",
      "Version: 0.1.0",
      paste0(
        "Authors@R: person(\"Your\", \"Name\", email = \"you@example.com\", role = c(\"aut\", ",
        "\"cre\"))"
      ),
      paste0(
        "Description: Intensities, payments and kernels for 'smkov', compiled when ",
        "this package is installed."
      ),
      "License: file LICENSE",
      "Encoding: UTF-8",
      "Imports: Rcpp, smkov",
      "LinkingTo: Rcpp, smkov"
    ),
    file.path(path, "DESCRIPTION")
  )
  writeLines("Choose a license for this package.", file.path(path, "LICENSE"))
  writeLines(
    c(paste0("useDynLib(", name, ", .registration = TRUE)"), "importFrom(Rcpp, sourceCpp)"),
    file.path(path, "NAMESPACE")
  )
  list(path = normalizePath(path, winslash = "/", mustWork = TRUE), name = name)
}

# ---- the generated code --------------------------------------------------------

.precompile_mark <- "// Generated by smkov::sm_precompile(); do not edit (run it again instead)."

# Write the modules of `rec` into the package's src/ and return the paths.
precompile_write <- function(pkg, rec) {
  src <- file.path(pkg$path, "src")
  dir.create(src, showWarnings = FALSE)
  # files written by an earlier run are replaced: the model may have changed
  old <- list.files(src, pattern = "^sm_pre(compiled|_[A-Za-z0-9]+)\\.cpp$", full.names = TRUE)
  for (f in old) {
    marker <- readLines(f, n = 1L, warn = FALSE)
    if (identical(marker, .precompile_mark)) {
      unlink(f)
    }
  }
  files <- character()
  native <- vector("list", length(rec$native$keys))
  for (i in seq_along(native)) {
    item <- rec$native$values[[i]]
    name <- paste0("sm_pre_", substr(rec$native$keys[i], 1L, 16L))
    f <- file.path(src, paste0(name, ".cpp"))
    writeLines(precompile_native_source(name, item$native, item$simd), f, useBytes = TRUE)
    files <- c(files, f)
    native[[i]] <- list(name = name, key = rec$native$keys[i], simd = item$simd)
  }
  kernel <- vector("list", length(rec$kernel$keys))
  for (i in seq_along(kernel)) {
    name <- paste0("sm_pre_k", substr(rec$kernel$keys[i], 1L, 16L))
    f <- file.path(src, paste0(name, ".cpp"))
    writeLines(
      c(
        .precompile_mark,
        "// A kernel compiled for one model structure (see R/kernel_cache.R in smkov).",
        "#define SMKOV_FUSED_DISPATCH 1",
        "#include <smkov/cpu/fused.h>",
        sprintf(
          "SM_FUSED_KERNEL_AS(%s, \"%s\", %s)",
          name,
          rec$kernel$values[i],
          rec$kernel$values[i]
        )
      ),
      f,
      useBytes = TRUE
    )
    files <- c(files, f)
    kernel[[i]] <- list(name = name, key = rec$kernel$keys[i])
  }
  f <- file.path(src, "sm_precompiled.cpp")
  writeLines(precompile_table_source(native, kernel), f, useBytes = TRUE)
  files <- c(files, f, precompile_makevars(src))
  files
}

# A compiled function as the run-time module would build it (native_source()),
# with entry points of its own name and, for SIMD code, an AVX2 copy chosen at
# run time: a package is compiled with R's default flags, a run-time module
# with the flags of the CPU it runs on.
precompile_native_source <- function(name, native, simd) {
  src <- .sm_emit_precompiled_native_module(
    name,
    native_module_spec(native, headers = ""),
    isTRUE(simd),
    .precompile_mark
  )
  strsplit(src, "\n", fixed = TRUE)[[1L]]
}

# The table the package hands to smkov: what it was compiled against,
# and every module's key and entry points.
precompile_table_source <- function(native, kernel) {
  q <- function(x) paste0("\"", x, "\"")
  decl_native <- unlist(lapply(native, function(m) {
    one <- function(kind, suffix) {
      args <- if (kind == "row") {
        "double, const double*"
      } else {
        "const double*, const double*"
      }
      sprintf(
        "void %s_%s%s(%s, int, const double*, const double*, double*);",
        m$name,
        kind,
        suffix,
        args
      )
    }
    c(
      one("row", ""),
      one("points", ""),
      if (m$simd) {
        c("#if SM_X86_DISPATCH", one("row", "_avx2"), one("points", "_avx2"), "#endif")
      }
    )
  }))
  decl_kernel <- unlist(lapply(kernel, function(k) {
    c(
      sprintf("int %s_solve(const sm_kernel_io*, const int*, int, int, void*);", k$name),
      sprintf("std::size_t %s_work(const sm_kernel_io*);", k$name),
      sprintf("int %s_lanes(void);", k$name),
      sprintf("int %s_check(const sm_kernel_io*);", k$name)
    )
  }))
  fill_native <- unlist(lapply(seq_along(native), function(i) {
    m <- native[[i]]
    j <- i - 1L
    pick <- function(kind) {
      base <- sprintf("fn(&%s_%s)", m$name, kind)
      if (!m$simd) {
        return(base)
      }
      sprintf("SM_PRE_PICK(%s_%s)", m$name, kind)
    }
    c(
      sprintf("  SET_STRING_ELT(n_key, %d, Rf_mkChar(%s));", j, q(m$key)),
      sprintf("  LOGICAL(n_simd)[%d] = %d;", j, as.integer(m$simd)),
      sprintf("  SET_VECTOR_ELT(n_row, %d, %s);", j, pick("row")),
      sprintf("  SET_VECTOR_ELT(n_points, %d, %s);", j, pick("points"))
    )
  }))
  fill_kernel <- unlist(lapply(seq_along(kernel), function(i) {
    k <- kernel[[i]]
    j <- i - 1L
    c(
      sprintf("  SET_STRING_ELT(k_key, %d, Rf_mkChar(%s));", j, q(k$key)),
      sprintf("  SET_VECTOR_ELT(k_solve, %d, fn(&%s_solve));", j, k$name),
      sprintf("  SET_VECTOR_ELT(k_work, %d, fn(&%s_work));", j, k$name),
      sprintf("  SET_VECTOR_ELT(k_lanes, %d, fn(&%s_lanes));", j, k$name),
      sprintf("  SET_VECTOR_ELT(k_check, %d, fn(&%s_check));", j, k$name)
    )
  }))
  c(
    .precompile_mark,
    "// The table of this package's precompiled modules, read by smkov when a model is",
    "// solved (sm_precompile()). Keys are hashes of the code smkov would compile.",
    "#include <smkov_plugin.h>",
    "#include <smkov/cpu/kernel.h>",
    "#include <initializer_list>",
    "",
    "extern \"C\" {",
    decl_native,
    decl_kernel,
    "}",
    "",
    "namespace {",
    "template <class F> SEXP fn(F* f) {",
    "  return R_MakeExternalPtrFn(smkov::sm_dl_func(f), R_NilValue, R_NilValue);",
    "}",
    "#if SM_X86_DISPATCH",
    "#define SM_PRE_PICK(f) (avx2 ? fn(&f##_avx2) : fn(&f))",
    "#else",
    "#define SM_PRE_PICK(f) fn(&f)",
    "#endif",
    "SEXP named(SEXP x, std::initializer_list<const char*> names) {",
    "  PROTECT(x);",
    "  SEXP nm = PROTECT(Rf_allocVector(STRSXP, static_cast<R_xlen_t>(names.size())));",
    "  R_xlen_t i = 0;",
    "  for (const char* s : names) SET_STRING_ELT(nm, i++, Rf_mkChar(s));",
    "  Rf_setAttrib(x, R_NamesSymbol, nm);",
    "  UNPROTECT(2);",
    "  return x;",
    "}",
    "}  // namespace",
    "",
    "// [[Rcpp::export(.smkov_precompiled)]]",
    "SEXP smkov_precompiled() {",
    "  [[maybe_unused]] const bool avx2 = smkov::detail::cpu_has_avx2_fma();",
    sprintf("  SEXP n_key = PROTECT(Rf_allocVector(STRSXP, %d));", length(native)),
    sprintf("  SEXP n_simd = PROTECT(Rf_allocVector(LGLSXP, %d));", length(native)),
    sprintf("  SEXP n_row = PROTECT(Rf_allocVector(VECSXP, %d));", length(native)),
    sprintf("  SEXP n_points = PROTECT(Rf_allocVector(VECSXP, %d));", length(native)),
    sprintf("  SEXP k_key = PROTECT(Rf_allocVector(STRSXP, %d));", length(kernel)),
    sprintf("  SEXP k_solve = PROTECT(Rf_allocVector(VECSXP, %d));", length(kernel)),
    sprintf("  SEXP k_work = PROTECT(Rf_allocVector(VECSXP, %d));", length(kernel)),
    sprintf("  SEXP k_check = PROTECT(Rf_allocVector(VECSXP, %d));", length(kernel)),
    sprintf("  SEXP k_lanes = PROTECT(Rf_allocVector(VECSXP, %d));", length(kernel)),
    fill_native,
    fill_kernel,
    paste0(
      "  SEXP nat = PROTECT(named(Rf_allocVector(VECSXP, 4), {\"key\", \"simd\", \"row\", ",
      "\"points\"}));"
    ),
    "  SET_VECTOR_ELT(nat, 0, n_key);",
    "  SET_VECTOR_ELT(nat, 1, n_simd);",
    "  SET_VECTOR_ELT(nat, 2, n_row);",
    "  SET_VECTOR_ELT(nat, 3, n_points);",
    paste0(
      "  SEXP ker = PROTECT(named(Rf_allocVector(VECSXP, 5), {\"key\", \"solve\", \"work\", ",
      "\"check\", \"lanes\"}));"
    ),
    "  SET_VECTOR_ELT(ker, 0, k_key);",
    "  SET_VECTOR_ELT(ker, 1, k_solve);",
    "  SET_VECTOR_ELT(ker, 2, k_work);",
    "  SET_VECTOR_ELT(ker, 3, k_check);",
    "  SET_VECTOR_ELT(ker, 4, k_lanes);",
    paste0(
      "  SEXP out = PROTECT(named(Rf_allocVector(VECSXP, 7), {\"format\", \"headers\", ",
      "\"plugin_abi\","
    ),
    paste0(
      "                                                       \"kernel_abi\", \"dispatch\", ",
      "\"native\", \"kernel\"}));"
    ),
    "  SET_VECTOR_ELT(out, 0, Rf_ScalarInteger(1));",
    sprintf("  SET_VECTOR_ELT(out, 1, Rf_mkString(%s));", q(headers_hash("compiled"))),
    "  SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(smkov::kPluginAbi));",
    "  SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(SM_KERNEL_ABI));",
    "  SET_VECTOR_ELT(out, 4, Rf_ScalarLogical(SM_X86_DISPATCH));",
    "  SET_VECTOR_ELT(out, 5, nat);",
    "  SET_VECTOR_ELT(out, 6, ker);",
    "  UNPROTECT(12);",
    "  return out;",
    "}"
  )
}

# src/Makevars and src/Makevars.win, written only if the package has none.
# Returns the files written.
#
# The flags are those of a module compiled at run time without CPU-specific
# instruction sets (.cpp_base_flags; the kernel's loops are not vectorised
# without them), and on Windows those that let the headers build their AVX2
# copies (sm_package_flags()).
precompile_makevars <- function(src) {
  one <- function(file, flags, why, extra = character(), need = flags) {
    if (!file.exists(file)) {
      writeLines(c("CXX_STD = CXX17", extra, why, paste("PKG_CXXFLAGS =", flags)), file)
      return(file)
    }
    have <- paste(readLines(file, warn = FALSE), collapse = "\n")
    lack <- Filter(
      function(f) !grepl(f, have, fixed = TRUE),
      strsplit(need, " ", fixed = TRUE)[[1L]]
    )
    if (length(lack)) {
      message(
        "sm_precompile(): add ",
        paste(lack, collapse = " "),
        " to PKG_CXXFLAGS in '",
        file,
        "'; without it the precompiled code is slower than code compiled at run time."
      )
    }
    character()
  }
  why <- "# flags of smkov's run-time modules (see smkov::sm_precompile())"
  base_flags <- cpp_base_flags()
  c(
    one(file.path(src, "Makevars"), base_flags, why),
    one(
      file.path(src, "Makevars.win"),
      paste(base_flags, "$(SM_WIN_AVX2)"),
      paste(why, "and AVX2 copies chosen at run time"),
      extra = .win_avx2_lines,
      need = paste(base_flags, "-DSMKOV_WIN_AVX2")
    )
  )
}
