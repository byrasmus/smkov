# ---- splitting an sm_cpp() expression by its inputs ---------------------------
#
# Code that is one expression is split at its top-level `+`, `-` and `*` into
# parts by the inputs they read (data columns, `t`, `d`), like sm_r() splits an
# R function (R/rcompile.R): each part is a compiled function of its own, so
# the solver evaluates it on its own grid (a part of `d` alone once per
# duration, a part of `t` and a column once per individual and step) instead
# of evaluating the whole function at every (individual, step, duration)
# point. Parts with the same inputs stay together, and so do numbers and
# parameters with a part next to them, so nothing is split that the solver
# would not evaluate on a smaller grid.
#
# The split works on the text and never rewrites an operand: a part is made of
# pieces of the code as written, each in parentheses. Whatever the splitter
# does not understand (statements, a comparison or `/` outside parentheses,
# comments, casts) leaves the function whole, and so does a part that does not
# compile. The function as written is compiled as well: every solve compares
# it with its parts (cpp_split_checker()), because text from `includes` (a
# macro that expands to an expression without parentheses) can make a part
# mean something else than the same text does inside the whole.

# The terms of the sum of products `code` is, or NULL when it stays whole:
# list(term), a term list(part), a part list(text = ) or list(value = ).
# Implemented in the shared C++ engine (smkov/runtime/cpp_split.h).
cpp_split <- function(code, data) {
  .sm_cpp_split(as.character(code)[1L], as.character(data))
}

# The spec of the parts of the sm_cpp() function `whole`, or NULL when it is
# not split. Every compiled part carries `split`: the function as written and
# all its parts, for the comparison before a solve.
cpp_split_spec <- function(whole, par, simd, verbose) {
  # The same call again in this session (a model built anew for every solve)
  # gives the spec made the first time: no numbers, only code and pointers.
  key <- paste(
    c(
      whole$code,
      "|d",
      whole$data,
      "|p",
      par$names,
      par$lengths,
      "|i",
      whole$includes,
      "|s",
      simd,
      whole$flags
    ),
    collapse = "\r"
  )
  i <- match(key, .sm_env$cpp_split$keys)
  if (!is.na(i)) {
    return(.sm_env$cpp_split$values[[i]])
  }
  spec <- cpp_split_build(whole, par, simd, verbose)
  .sm_env$cpp_split <- remember_compiled_module(.sm_env$cpp_split, key, spec)
  spec
}

cpp_split_build <- function(whole, par, simd, verbose) {
  parts <- cpp_split(whole$code, whole$data)
  if (is.null(parts)) {
    return(NULL)
  }
  build <- function(part) {
    if (!is.null(part$value)) {
      return(part)
    }
    ids <- .sm_cpp_identifiers(part$text)
    used <- par$names %in% ids | paste0(par$names, "_") %in% ids
    nat <- cpp_native(
      part$text,
      whole$data[whole$data %in% ids],
      list(names = par$names[used], lengths = par$lengths[used]),
      whole$includes
    )
    mod <- native_module(nat, simd, verbose = verbose)
    nat$scalar_fallback <- is.na(simd) && !isTRUE(mod$simd) && .sm_simd_available()
    list(native = cpp_loaded(nat, mod))
  }
  built <- tryCatch(lapply(parts, function(term) lapply(term, build)), error = function(e) NULL)
  if (is.null(built)) {
    return(NULL)
  }
  split <- list(
    id = new_identity(),
    whole = whole,
    terms = lapply(built, function(term) lapply(term, function(p) p$native %||% p$value))
  )
  terms <- lapply(built, function(term) {
    lapply(term, function(p) {
      if (!is.null(p$value)) {
        return(new_leaf(value = p$value, label = "sm_cpp() function"))
      }
      leaf <- new_leaf(native = p$native, label = "sm_cpp() function")
      leaf$split <- split
      leaf
    })
  })
  sizes <- vapply(
    unlist(built, recursive = FALSE),
    function(part) attr(part$native, "compiled_bytes", exact = TRUE) %||% 0,
    0
  )
  structure(
    list(terms = terms),
    class = "sm_spec",
    compiled_bytes = sum(sizes) + (attr(whole, "compiled_bytes", exact = TRUE) %||% 0)
  )
}

# Returns a function that compares, once per solve, every split sm_cpp()
# function among the leaves of a spec with the function as written, with the
# engine's smkov::model::split_mismatch(): at a few points (t, d) for the
# first, a middle and the last individual. They agree up to rounding or the
# solve stops.
cpp_split_checker <- function(data, params, grid, n) {
  done <- new.env(parent = emptyenv())
  function(spec) {
    for (leaf in unlist(spec$terms, recursive = FALSE)) {
      sp <- leaf$split
      if (is.null(sp)) {
        next
      }
      key <- paste0("s", sp$id)
      if (isTRUE(done[[key]])) {
        next
      }
      assign(key, TRUE, envir = done)
      # a missing column or parameter is reported where the function is used
      bad <- tryCatch(cpp_split_check(sp, data, params, grid, n), error = function(e) NULL)
      if (!is.null(bad)) {
        sm_abort(
          "sm_cpp(): split by its inputs, the function gives other values than the code as ",
          "written (",
          bad,
          "). A macro from `includes` that expands to an expression ",
          "without parentheses can do that. Use sm_cpp(..., split = FALSE) to keep the ",
          "function whole."
        )
      }
    }
    invisible(spec)
  }
}

cpp_split_check <- function(split, data, params, grid, n) {
  rows <- unique(c(1L, (n + 1L) %/% 2L, n))
  part <- function(nat) {
    if (is.numeric(nat)) {
      return(nat)
    }
    blk <- native_block(
      nat,
      lapply(data[nat$data], function(v) v[rows]),
      params,
      length(rows),
      "sm_cpp() function",
      rows = data_origin_rows(data, rows)
    )
    list(ptr = native_pointer(nat)$ptr, x = blk$x, nx = length(nat$data), par = blk$par)
  }
  bad <- .sm_split_mismatch(
    part(split$whole),
    lapply(split$terms, function(term) lapply(term, part)),
    grid$N * grid$h,
    grid$h,
    rows
  )
  if (nzchar(bad)) bad else NULL
}
