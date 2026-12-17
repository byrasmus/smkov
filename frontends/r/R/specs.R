# Internal representation of intensities and payments.
#
# Every user value is normalised to a "spec": a sum of terms, each term a
# product of leaves. A leaf is either a constant or a user function (with an
# optional output column for grouped functions and an optional exp transform).
#
#   spec  = list(terms = list(term, ...))      class "sm_spec"
#   term  = list(leaf, ...)
#   leaf  = list(fn, value, uid, output, transform, label, native, rc)
#
# `native` is a compiled function (sm_cpp(), sm_native()); `rc` is the C++
# translation of an sm_r() function, compiled in solve_model() (R/rcompile.R).

new_leaf <- function(
  fn = NULL,
  value = NULL,
  uid = NULL,
  output = NULL,
  transform = "identity",
  label = NULL,
  native = NULL,
  rc = NULL,
  batch_predict = NULL,
  outputs = NULL
) {
  list(
    fn = fn,
    value = value,
    uid = uid %||% new_identity(),
    output = output,
    transform = transform,
    label = label,
    native = native,
    rc = rc,
    batch_predict = batch_predict,
    outputs = outputs
  )
}

spec_of_leaf <- function(leaf) structure(list(terms = list(list(leaf))), class = "sm_spec")

check_user_function <- function(fn, what) {
  if (!is.function(fn)) {
    sm_abort(what, " must be a function.")
  }
  if (is.primitive(fn)) {
    sm_abort(what, " must be a closure, not a primitive function.")
  }
  fn
}

#' Convert a function, constant or combinator to an internal spec
#' @noRd
as_spec <- function(
  x,
  what = "value",
  uid = NULL,
  output = NULL,
  auto = TRUE,
  table_only = FALSE,
  outputs = NULL
) {
  if (inherits(x, "sm_spec")) {
    x$label <- what
    if (table_only) {
      x <- spec_axis_tables(x)
    }
    return(x)
  }
  if (inherits(x, "sm_glm")) {
    x <- glm_to_r(x, type = "response")
  }
  if (is.function(x)) {
    check_user_function(x, what)
    domains <- attr(x, "sm_glm_domains", exact = TRUE)
    # a function that can be translated is split and compiled like sm_r() does
    if (
      auto &&
        is.null(uid) &&
        is.null(output) &&
        auto_r_enabled() &&
        !isTRUE(attr(x, "sm_fitted_model", exact = TRUE))
    ) {
      spec <- r_auto(x, what, table_only = table_only)
      if (!is.null(spec)) {
        if (length(domains)) {
          spec$glm_domains <- domains
        }
        return(spec)
      }
    }
    leaf <- new_leaf(fn = x, uid = uid, output = output, label = what, outputs = outputs)
    spec <- spec_of_leaf(leaf)
    if (length(domains)) {
      spec$glm_domains <- domains
    }
    return(spec)
  }
  if (is.numeric(x) && length(x) == 1L && !is.na(x)) {
    if (!is.finite(x)) {
      sm_abort(what, " is the constant ", format(x), "; use a finite number.")
    }
    return(spec_of_leaf(new_leaf(value = as.numeric(x), label = what)))
  }
  sm_abort(what, " must be a function, a single number or an sm_* combinator.")
}

# A weight is tabulated and never compiled per step (ir_bind_model()), so each
# R function part of a combinator or of sm_r() also gets its axis table, as a
# plain function weight does in r_auto(). Without one, the part runs in R.
spec_axis_tables <- function(spec) {
  spec
}

#' Separable intensities and payments
#'
#' Combine cheap functions into one intensity or payment so the solver can
#' tabulate each factor separately instead of evaluating a function of time,
#' duration and covariates at every step.
#'
#' * `sm_product(f, g, ...)` is `f * g * ...`.
#' * `sm_sum(f, g, ...)` is `f + g + ...`.
#' * `sm_loglinear(f, g, ...)` is `exp(f + g + ...)`, the usual form of a
#'   Poisson GLM or proportional hazards model.
#'
#' Each argument is a function (whose argument names declare its
#' dependencies, see [smkov-package]), a single number or another
#' combinator. For example a proportional hazards intensity with a
#' duration-dependent baseline,
#' `sm_loglinear(function(t, age, sex) b0 + b1 * (age + t) + b2 * sex, function(d) log(base(d)))`,
#' depends on time, duration and covariates as a whole, but the solver only
#' needs a table over (individual, time) and a vector over duration.
#'
#' @param ... Functions, numbers or combinators.
#' @return An object of class `sm_spec` usable anywhere an intensity or
#'   payment function is accepted.
#' @examples
#' onset <- sm_product(
#'   function(t, age) 0.0004 * exp(0.06 * (age + t - 20)),
#'   function(d) 1 + 0.5 * exp(-d)
#' )
#' hazard <- sm_loglinear(
#'   function(t, age) -9 + 0.08 * (age + t),
#'   function(d) -0.3 * pmin(d, 2)
#' )
#' @name sm_combinators
NULL

#' @rdname sm_combinators
#' @export
sm_product <- function(...) {
  parts <- lapply(list(...), as_spec, what = "sm_product() argument")
  if (!length(parts)) {
    sm_abort("sm_product() needs at least one argument.")
  }
  terms <- parts[[1L]]$terms
  for (p in parts[-1L]) {
    terms <- unlist(
      lapply(terms, function(a) lapply(p$terms, function(b) c(a, b))),
      recursive = FALSE
    )
  }
  domains <- unlist(lapply(parts, `[[`, "glm_domains"), recursive = FALSE)
  out <- structure(list(terms = terms), class = "sm_spec")
  if (length(domains)) {
    out$glm_domains <- domains
  }
  out
}

#' @rdname sm_combinators
#' @export
sm_sum <- function(...) {
  parts <- lapply(list(...), as_spec, what = "sm_sum() argument")
  if (!length(parts)) {
    sm_abort("sm_sum() needs at least one argument.")
  }
  domains <- unlist(lapply(parts, `[[`, "glm_domains"), recursive = FALSE)
  out <- structure(
    list(terms = unlist(lapply(parts, `[[`, "terms"), recursive = FALSE)),
    class = "sm_spec"
  )
  if (length(domains)) {
    out$glm_domains <- domains
  }
  out
}

#' @rdname sm_combinators
#' @export
sm_loglinear <- function(...) {
  # its arguments become exponents one by one, so they stay whole functions
  parts <- lapply(list(...), as_spec, what = "sm_loglinear() argument", auto = FALSE)
  if (!length(parts)) {
    sm_abort("sm_loglinear() needs at least one argument.")
  }
  leaves <- list()
  for (p in parts) {
    # (an sm_cpp() function can be several factors, split by its inputs)
    if (any(vapply(spec_leaves(p), function(l) !is.null(l$native), logical(1)))) {
      sm_abort("sm_loglinear() cannot take sm_cpp() functions; write exp() in the C++ code.")
    }
    if (any(vapply(spec_leaves(p), function(l) !is.null(l$batch_predict), logical(1)))) {
      sm_abort(
        "sm_loglinear() cannot take sm_predict() specs; return values on the response scale."
      )
    }
    for (term in p$terms) {
      if (length(term) != 1L || !identical(term[[1L]]$transform, "identity")) {
        sm_abort(
          "sm_loglinear() arguments must be plain functions, numbers or sm_sum() ",
          "of those; products cannot be split into separate exponentials."
        )
      }
      leaf <- term[[1L]]
      if (!is.null(leaf$rc)) {
        sm_abort("sm_loglinear() cannot take sm_r() functions; write exp() inside the function.")
      }
      if (!is.null(leaf$value)) {
        leaf$value <- exp(leaf$value)
      } else {
        leaf$transform <- "exp"
      }
      leaves[[length(leaves) + 1L]] <- leaf
    }
  }
  structure(list(terms = list(leaves)), class = "sm_spec")
}

#' @export
print.sm_spec <- function(x, ...) {
  n_leaf <- sum(lengths(x$terms))
  cat("<sm_spec> ", length(x$terms), " term(s), ", n_leaf, " factor(s)\n", sep = "")
  invisible(x)
}

spec_leaves <- function(spec) unlist(spec$terms, recursive = FALSE)
