#' Write an intensity or payment in C++
#'
#' `sm_cpp()` compiles a small C++ function and lets the solver call it
#' directly from its parallel C++ kernel, with no R code run during the
#' solve. Use it for intensities or payments that depend on duration *and*
#' individual covariates and cannot be split into separable factors with
#' [sm_product()] and friends.
#'
#' The `code` is the body of a C++ function that returns the value at one
#' point: clock time `t` and duration `d`. It can use every name in `data`
#' (columns of the solve's `data`, one `double` per individual) and every
#' name in `params` (numeric entries of the solve's `params`; a vector
#' parameter `p` is also available as the array `p_`). A single expression
#' without `return` is allowed.
#'
#' @section Writing fast code:
#' `t` and `d` have the type `real`. The solver evaluates the function for
#' several durations at once with SIMD instructions when the code is written
#' for that: declare every value that depends on `t` or `d` as `real` (or
#' `auto`), and write `select(condition, a, b)` instead of
#' `condition ? a : b` or `if` on such values. Everything else (covariates,
#' parameters, loop counters) stays `double` or `int`. Loops with fixed
#' bounds and local arrays such as `real h[32];` are fine.
#'
#' Code that uses `double` for values depending on `t` or `d` (or `if` on
#' them) still works: `sm_cpp()` then compiles it as ordinary scalar code,
#' which is typically two to four times slower, and says so once per session
#' (`options(smkov.hints = FALSE)` switches that off). `simd = TRUE`
#' turns the fallback into an error that shows what the compiler objected
#' to; `simd = FALSE` skips the SIMD attempt.
#'
#' @section Split by inputs:
#' A compiled function is evaluated as a whole at every point `(t, d)` for
#' every individual. Code that is a single expression is therefore split at
#' its top-level `+`, `-` and `*` into parts by the inputs they read (data
#' columns, `t`, `d`), and each part is compiled on its own: a part that
#' reads `d` alone is then computed once per duration, and a part that reads
#' `t` and a data column once per individual and time step, instead of both
#' being recomputed at every point. The result is the `sm_spec` that
#' [sm_product()] and [sm_sum()] of the parts would give. The values are those
#' of the code as written up to rounding in the last bits, and every solve
#' compares the two at a few points and stops if they differ.
#'
#' Code with statements (local variables, loops, `return` after other
#' statements) is not split, and neither is a quotient, a comparison or a
#' cast outside parentheses; `split = FALSE` keeps any code whole. To have
#' code with statements split, write the parts as separate `sm_cpp()`
#' functions inside [sm_product()] or [sm_sum()].
#'
#' @section Functions and tables:
#' The functions `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sin`,
#' `cos`, `tanh`, `sigmoid`, `softplus`, `sqrt`, `fabs`, `fmin`, `fmax`,
#' `floor`, `ceil`, `round`, `trunc` and `pow` work on both `real` and
#' `double`. They are accurate to about one unit in the last place and much
#' faster than the C library (see [sm_exp()]).
#'
#' Indicator functions are written as in R: `(d >= 0.25) * amount` is the
#' amount where the condition holds and 0 elsewhere, `indicator(d >= 0.25)`
#' is 1 or 0, and conditions combine with `&&`, `||` and `!`. For piecewise
#' definitions use `select(condition, a, b)`.
#'
#' Tables: `sm_lookup(q_, age + t, 121)` is `q_[floor(age + t)]` with the
#' index limited to the table (a step function, e.g. a mortality table by
#' integer age), and `sm_interp(q_, x, n)` interpolates linearly between the
#' entries. Linear algebra on small fixed-size arrays: `sm_dot(x, w, n)` (the
#' sum of `x[i] * w[i]`) and `sm_affine(y, x, w, b, n_in, n_out)` (a dense
#' layer: `y[j] = b[j] + sum_i x[i] * w[i * n_out + j]`), where `x` and `y`
#' are arrays of `real` and `w`, `b` are parameter arrays.
#'
#' @section Safety:
#' The function is compiled and loaded when `sm_cpp()` is called, so syntax
#' errors surface immediately, with the compiler's message. Before each solve
#' the function is called for every individual; a result that is not finite
#' stops the solve with an error. The parameter block is followed by a guard
#' of `NaN` values, so reading past the end of a vector parameter gives such
#' an error instead of silently wrong numbers. Give the lengths of vector
#' parameters (`params = c(weights = 1024, rate = 1)`) to have them checked
#' against the solve's `params` as well.
#'
#' @section Compilation:
#' The module is compiled the first time it is used and cached on disk in
#' `tools::R_user_dir("smkov", "cache")` (change with
#' `options(smkov.cpp_cache = dir)`), so later R sessions load it
#' without recompiling. Only machine code is cached, never results. The cache
#' holds at most 1 GB: when a new module takes it over, the modules used
#' longest ago are removed (lower the limit with
#' `options(smkov.cpp_cache_limit = bytes)`).
#' Compilation needs a C++ toolchain (Rtools on Windows) and uses the
#' instruction-set extensions of the CPU it runs on. To compile intensities
#' when a package is installed instead, see [sm_native()].
#'
#' @param code C++ function body or expression.
#' @param data Names of data columns used by the code.
#' @param params Names of numeric parameters used by the code, or a named
#'   integer vector giving the required length of each parameter.
#' @param includes Optional extra `#include` lines.
#' @param simd `NA` (default) compiles SIMD code when the code allows it and
#'   scalar code otherwise; `TRUE` requires SIMD; `FALSE` forces scalar code.
#' @param verbose Show compiler output.
#' @param split `TRUE` (default) splits code that is a single expression into
#'   parts by the inputs they read (see the section "Split by inputs");
#'   `FALSE` keeps the code as one function.
#' @return An `sm_spec` usable as an intensity or payment.
#' @examples
#' \dontrun{
#' # one expression: split into a part of `age` and `t` and a part of `d`
#' mort_disabled <- sm_cpp(
#'   "0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))",
#'   data = "age"
#' )
#' # the same intensity with the parts written out
#' mort_disabled <- sm_product(
#'   sm_cpp("0.0002 * exp(0.08 * (age + t - 20))", data = "age"),
#'   sm_cpp("1 + 0.5 * exp(-d)")
#' )
#' # the benefit starts after a waiting period: select() instead of ?:
#' annuity <- sm_cpp("select(d >= waiting, 0.6 * salary, 0.0)",
#'                   data = "salary", params = c(waiting = 1))
#' }
#' @export
sm_cpp <- function(
  code,
  data = character(),
  params = character(),
  includes = character(),
  simd = NA,
  verbose = FALSE,
  split = TRUE
) {
  check_name(code, "`code`")
  if (!is.logical(simd) || length(simd) != 1L) {
    sm_abort("`simd` must be TRUE, FALSE or NA.")
  }
  if (!is.logical(split) || length(split) != 1L || is.na(split)) {
    sm_abort("`split` must be TRUE or FALSE.")
  }
  par <- parse_cpp_params(params)
  data <- as.character(data)
  includes <- as.character(includes)
  if (anyNA(data) || anyNA(includes)) {
    sm_abort("`data` and `includes` must not contain NA.")
  }
  .sm_validate_cpp_names(data, par$names)
  native <- cpp_native(code, data, par, includes)
  mod <- native_module(native, simd, verbose = verbose)
  native$scalar_fallback <- is.na(simd) && !isTRUE(mod$simd) && .sm_simd_available()
  if (native$scalar_fallback) {
    sm_hint(
      "N09",
      "N09: sm_cpp(): the code does not compile as SIMD code and was compiled as ",
      "scalar code, which is typically two to four times slower. Declare values that depend ",
      "on `t` or `d` as `real` and use select(cond, a, b) instead of ?: and if; ",
      "simd = TRUE shows what the compiler objected to. Code ",
      report_expression(code),
      ". See ?sm_cpp."
    )
  }
  native <- cpp_loaded(native, mod)
  if (split) {
    spec <- cpp_split_spec(native, par, simd, verbose)
    if (!is.null(spec)) {
      return(spec)
    }
  }
  spec_of_leaf(new_leaf(native = native, label = "sm_cpp() function"))
}

# The description of an sm_cpp() function: its code and what it reads.
cpp_native <- function(code, data, par, includes, axes = NULL) {
  bits <- if (is.null(axes)) .sm_cpp_code_axes(code, data) else as.integer(axes)
  list(
    code = code,
    data = data,
    params = par$names,
    param_lengths = par$lengths,
    includes = includes,
    uses_t = bitwAnd(bits, 1L) != 0L,
    uses_d = bitwAnd(bits, 2L) != 0L,
    flags = cpp_compile_flags(),
    module = TRUE
  )
}

cpp_loaded <- function(native, mod) {
  native$simd <- mod$simd
  native$ptr <- mod$ptr
  native$points <- mod$points
  native$pkg <- mod$pkg # set when the module comes from a package (R/precompile.R)
  attr(native, "compiled_bytes") <- attr(mod, "compiled_bytes", exact = TRUE)
  native
}

# `params` as names, or as a named vector of required lengths.
parse_cpp_params <- function(params) {
  msg <- paste0(
    "`params` must be parameter names, or a named vector of positive lengths ",
    "such as c(weights = 1024, rate = 1)."
  )
  if (is.null(params) || !length(params)) {
    return(list(names = character(), lengths = integer()))
  }
  if (is.numeric(params)) {
    nms <- names(params)
    if (
      is.null(nms) ||
        any(!nzchar(nms)) ||
        anyNA(params) ||
        any(params < 1 | params > .Machine$integer.max) ||
        any(params != round(params))
    ) {
      sm_abort(msg)
    }
    return(list(names = nms, lengths = as.integer(params)))
  }
  if (
    !is.character(params) ||
      anyNA(params) ||
      (!is.null(names(params)) && any(nzchar(names(params))))
  ) {
    sm_abort(msg)
  }
  list(names = as.character(params), lengths = rep(NA_integer_, length(params)))
}

#' Use a compiled function from another package
#'
#' `sm_native()` wraps a function pointer created in compiled code, typically
#' in your own package, so it is built once when that package is installed.
#' Add `LinkingTo: smkov, Rcpp` and `Imports: smkov, Rcpp` to
#' your package, include `<smkov_plugin.h>` and write the value at one
#' point `(t, d)` with `SM_POINT_SOURCE()` (which attaches the C++ source text
#' so [sm_report()] classifies the leaf as tier `A-opaque`, or use
#' `SM_POINT_FUNCTION()` for a pointer-only tier `B` leaf):
#'
#' ```cpp
#' // 1 data column (age), 3 parameters (a, b, c)
#' SM_POINT_SOURCE(disabled_mortality, 1, 3,
#'   SM_USING_MATH;
#'   return in.par<0>() * exp(in.par<1>() * (in.x<0>() + t - 20.0)) *
#'          (1.0 + in.par<2>() * exp(-d));
#' );
#' // [[Rcpp::export]]
#' SEXP disabled_mortality_pointer() {
#'   return smkov::sm_point<disabled_mortality>("age", "a", "b", "c");
#' }
#' ```
#'
#' and in R `sm_native(disabled_mortality_pointer())`. The header evaluates
#' the function for several durations at a time with SIMD instructions and,
#' on x86-64, also builds an AVX2 version that is used when the CPU running
#' the code supports it, so a binary package is both portable and fast. On
#' Windows add the lines that [sm_package_flags()] prints to
#' `src/Makevars.win` to enable that version.
#' The rules for the function body are those of [sm_cpp()]: values that
#' depend on `t` or `d` are declared `real`, and `select()` replaces `?:`.
#'
#' A complete example package ships with smkov in
#' `system.file("examples", "disabilityhazards", package = "smkov")`.
#' The lower-level row interface (`sm_pointer<N_DATA, N_PARAMS, &fn>()`, a
#' function that fills `out[k]` for the durations `d[0..n)`) is described in
#' the header.
#'
#' @param pointer An external pointer from `smkov::sm_point<>()`,
#'   `sm_pointer<>()` or `sm_row_pointer()`.
#' @param data Names of data columns passed to the function. Taken from the
#'   pointer when the names were compiled in; if given as well, they must
#'   match.
#' @param params Names of numeric parameters concatenated into the function's
#'   parameter block; as for `data`.
#' @param depends Which of `"t"` and `"d"` the function uses.
#' @return An `sm_spec` usable as an intensity or payment.
#' @examples
#' \dontrun{
#' mort <- sm_native(mypkg::mortality_pointer())
#' }
#' @export
sm_native <- function(pointer, data = NULL, params = NULL, depends = c("t", "d")) {
  if (!inherits(pointer, "externalptr")) {
    sm_abort("`pointer` must be an external pointer.")
  }
  if (!.sm_ptr_valid(pointer)) {
    sm_abort(
      "`pointer` is not a valid function pointer (pointers do not survive saving and ",
      "reloading; create it again in this session)."
    )
  }
  info <- .sm_ptr_info(pointer)
  if (is.null(info)) {
    sm_abort(
      "`pointer` was not created with smkov::sm_point(), sm_pointer() or ",
      "sm_row_pointer(); see system.file(\"examples\", \"disabilityhazards\", ",
      "package = \"smkov\")."
    )
  }
  if (info[2L] != .sm_plugin_abi()) {
    sm_abort(
      "`pointer` was built against plugin interface version ",
      info[2L],
      " but this smkov uses version ",
      .sm_plugin_abi(),
      "; reinstall the package that provides it."
    )
  }
  embedded <- .sm_ptr_names(pointer)
  if (!is.null(embedded)) {
    nd <- info[3L]
    e_data <- embedded[seq_len(nd)]
    e_params <- embedded[nd + seq_len(length(embedded) - nd)]
    if (!is.null(data) && !identical(as.character(data), e_data)) {
      sm_abort(
        "`data` (",
        paste(data, collapse = ", "),
        ") does not match the names compiled ",
        "into the function (",
        paste(e_data, collapse = ", "),
        ")."
      )
    }
    if (!is.null(params) && !identical(as.character(params), e_params)) {
      sm_abort(
        "`params` (",
        paste(params, collapse = ", "),
        ") does not match the names compiled ",
        "into the function (",
        paste(e_params, collapse = ", "),
        ")."
      )
    }
    data <- e_data
    params <- e_params
  }
  data <- as.character(data %||% character())
  params <- as.character(params %||% character())
  if (anyDuplicated(c(data, params)) > 0L) {
    sm_abort("`data` and `params` names must be unique.")
  }
  if (info[3L] != length(data)) {
    sm_abort(
      "The compiled function reads ",
      info[3L],
      " data column(s) but `data` names ",
      length(data),
      "."
    )
  }
  depends <- match.arg(depends, c("t", "d"), several.ok = TRUE)
  points <- attr(pointer, "sm_points", exact = TRUE)
  if (!inherits(points, "externalptr") || !.sm_ptr_valid(points)) {
    points <- NULL
  }
  src <- attr(pointer, "sm_source", exact = TRUE)
  has_source <- is.character(src) && length(src) == 1L && !is.na(src) && nzchar(src)
  native <- list(
    ptr = pointer,
    points = points,
    data = data,
    params = params,
    n_params = info[4L],
    uses_t = "t" %in% depends,
    uses_d = "d" %in% depends,
    has_source = has_source,
    code = if (has_source) {
      src
    }
  )
  spec_of_leaf(new_leaf(native = native, label = "sm_native() function"))
}

#' Compiler flags for packages with compiled intensities
#'
#' Prints the lines to put in `src/Makevars.win` of a package that provides
#' compiled intensities through `<smkov_plugin.h>` (see [sm_native()]).
#' They let the header build its run-time selected AVX2 code on Windows
#' x86-64, where the assembler has to be told to use unaligned moves for
#' 256-bit values. The lines add the flags only when the compiler targets
#' x86-64, so the same file also builds on Windows on ARM. No flags are needed
#' on other platforms.
#'
#' @return The x86-64 flags, invisibly; the `Makevars.win` lines are printed.
#' @examples
#' sm_package_flags()
#' @export
sm_package_flags <- function() {
  cat("# src/Makevars.win", .win_avx2_lines, "PKG_CXXFLAGS = $(SM_WIN_AVX2)", sep = "\n")
  cat("\n")
  invisible(.win_avx2_flags)
}

# Below 32 KiB a separate binding usually costs more than a copy.
.shared_parameter_min <- 4096L

# Covariate and parameter blocks for a native leaf (sm_cpp, sm_native, sm_xgboost).
native_block <- function(
  nat,
  data,
  params,
  individuals,
  label,
  extra = list(),
  rows = NULL,
  cache = NULL
) {
  cols <- list()
  if (length(nat$data)) {
    miss <- setdiff(nat$data, names(data))
    if (length(miss)) {
      sm_abort(label, ": '", miss[1L], "' is not a data column.")
    }
    cols <- lapply(nat$data, function(nm) {
      v <- data[[nm]]
      if (!is.numeric(v) && !is.logical(v)) {
        sm_abort(label, ": data column '", nm, "' must be numeric.")
      }
      if (is.double(v)) v else as.numeric(v)
    })
  }
  vals <- list()
  if (length(nat$params)) {
    miss <- setdiff(nat$params, c(names(params), names(nat$values)))
    if (length(miss)) {
      sm_abort(label, ": '", miss[1L], "' is not in `params`.")
    }
    vals <- lapply(seq_along(nat$params), function(i) {
      nm <- nat$params[i]
      captured <- nat$values[[nm]]
      v <- captured %||% params[[nm]]
      if (!(is.numeric(v) || is.logical(v)) || !length(v)) {
        sm_abort(label, ": parameter '", nm, "' must be numeric.")
      }
      want <- nat$param_lengths[i]
      if (!is.null(want) && !is.na(want) && length(v) != want) {
        sm_abort(
          label,
          ": parameter '",
          nm,
          "' has ",
          length(v),
          " value(s) but the function was declared with ",
          want,
          "."
        )
      }
      shared <- !is.null(cache) &&
        is.null(captured) &&
        !is.object(params) &&
        !is.object(v) &&
        length(v) >= .shared_parameter_min
      if (shared) {
        key <- paste0("parameter:", match(nm, names(params)))
        checked <- cache[[key]]
        if (!is.null(checked)) {
          return(checked)
        }
      }
      if (!is.double(v)) {
        v <- as.numeric(v)
      }
      if (anyNA(v)) {
        sm_abort(label, ": parameters contain NA.")
      }
      if (shared) {
        cache[[key]] <- v
      }
      v
    })
  }
  n_par <- sum(lengths(vals))
  if (!is.null(nat$n_params) && nat$n_params != n_par) {
    sm_abort(
      label,
      " reads ",
      nat$n_params,
      " parameter value(s) but `params` supplies ",
      n_par,
      "."
    )
  }
  if (length(extra)) {
    vals <- c(vals, extra)
  }
  constants <- engine_const()
  packed <- .sm_native_pack_block(
    cols,
    as.integer(individuals),
    isTRUE(nat$xgboost),
    vals,
    if (isTRUE(nat$module)) constants$par_layout[["module"]] else constants$par_layout[["raw"]],
    NULL
  )
  covariate_error <- constants$covariate_error
  if (packed$cov_error == covariate_error[["na"]]) {
    native_block_bad_value(label, nat$data, cols, rows, is.na, "NA")
  }
  if (packed$cov_error == covariate_error[["non_finite"]]) {
    native_block_bad_value(label, nat$data, cols, rows, is.infinite, "an infinite value")
  }
  if (packed$cov_error == covariate_error[["xgb_range"]]) {
    sm_abort(label, ": data columns must be missing or finite in single precision.")
  }
  list(x = packed$x, par = packed$par, binding = NULL)
}

native_block_bad_value <- function(label, names, cols, rows, bad, what) {
  for (j in seq_along(cols)) {
    row <- which(bad(cols[[j]]))
    if (length(row)) {
      row <- row[1L]
      if (!is.null(rows)) {
        row <- rows[row]
      }
      sm_abort(
        label,
        ": data column '",
        names[j],
        "' has ",
        what,
        " in row ",
        row,
        ". Remove or fill that row before solving."
      )
    }
  }
  sm_abort("internal: the covariate packer rejected a value no data column holds.")
}
