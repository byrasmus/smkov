# Cashflow views: declarations, formula resolution, and data-frame extraction.

#' Cashflow views
#'
#' Views aggregate and weight the cashflow components at solve time.
#'
#' * `view_raw()`: every component (or one, with `name`).
#' * `view_group(members)`: the sum of the named components, or of those a
#'   formula adds.
#' * `view_total()`: the sum of all components.
#' * `view_by_state()`: one leaf per reachable state (state rates and events
#'   by occupied state, lump sums by source state).
#' * `view_by_kind()`: one leaf per component kind.
#' * `view_pv()`: the present value at time `0`, short for
#'   `view_total(weight = sm_discount(...), cumulate = TRUE)` (or
#'   `view_group()` with `members`).
#'
#' @section Formulas:
#' In `outputs` (or `views`), a one-sided formula such as `~ annuity + death`
#' or `~ annuity - 0.5 * premium` combines components linearly using `+`, `-`,
#' parentheses, and numeric scalar `*` or `/`, streamed like `view_group()`.
#' Give it to `view_group()` or `view_pv()` to cumulate, weight or discount the
#' linear combination. A formula can name components, formulas that stand on
#' their own earlier in the same list, and formulas held in a variable (which
#' are then not returned on their own). Formulas are read, never evaluated.
#'
#' @param name Optional single component name for `view_raw()`.
#' @param members Component names for `view_group()`, or a formula adding
#'   components; for `view_pv()`, optionally either of these to value instead
#'   of all components.
#' @param weight `NULL`, or what multiplies each step's contribution: a number,
#'   a function of `t` and individual inputs, e.g. a discount factor
#'   `function(t) exp(-0.03 * t)` or [sm_discount()], an object such as
#'   [sm_table()], [sm_product()], [sm_predict()], [sm_r()] or [sm_cpp()], or
#'   an [sm_glm()] fit. It cannot depend on `d`. Evaluated at the step midpoint
#'   for rates and lump sums and at the left end point for events.
#' @param cumulate If `TRUE`, sum over the whole horizon and return one value
#'   per individual; otherwise stream one value per recording interval.
#' @param rate,force,maturity The discount basis of `view_pv()`, passed to
#'   [sm_discount()].
#' @param as_df If `TRUE`, `result$outputs` holds the view as a data frame:
#'   `id`, `from`, `to` and a column per component of the view (named after the
#'   output when the view is one sum), one row per individual and recording
#'   interval; with `cumulate = TRUE`, no `from` and `to` and one row per
#'   individual. With `aggregate = TRUE` there is no `id`. `result$cashflows`
#'   keeps the arrays, and `as_df` does nothing to a view passed in `views`.
#' @param from,to With `as_df = TRUE` and `cumulate = FALSE`, optional lower
#'   and upper bounds of the recording intervals to keep (`from` >= bound and
#'   `to` <= bound, compared in grid steps); `NULL` for no bound.
#' @param id With `as_df = TRUE`, optional individual identifiers (or 1-based
#'   positions when the solve has no `id`) to keep; `NULL` for all.
#' @return An `sm_view`.
#' @examples
#' view_total(weight = function(t) exp(-0.02 * t), cumulate = TRUE)
#' view_group(c("premium", "annuity"))
#' view_pv(0.02)                              # present value of all components
#' view_pv(0.02, members = "annuity")         # of one component
#' view_pv(0.02, members = ~ annuity + death) # of their sum
#' view_raw(cumulate = TRUE, as_df = TRUE)    # a data frame in `outputs`
#' @name cashflow_views
NULL

as_fast_df <- function(columns) {
  structure(columns, class = "data.frame", row.names = .set_row_names(length(columns[[1L]])))
}

check_view_bound <- function(x, what, framed, cumulate) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 0) {
    sm_abort(what, " must be NULL or a single finite, non-negative number.")
  }
  if (!framed) sm_abort(what, " selects rows of a data frame; set `as_df = TRUE`.")
  if (cumulate) sm_abort(what, " applies to streamed views (`cumulate = FALSE`).")
  as.double(x)
}

new_view <- function(type, weight, cumulate, ..., as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  if (!is.null(weight) && !is_view_weight(weight)) {
    sm_abort("View `weight` must be NULL, a number, a function or an sm_* object such as sm_table().")
  }
  check_flag(cumulate, "`cumulate`")
  check_flag(as_df, "`as_df`")
  framed <- isTRUE(as_df) || identical(type, "table")
  from <- check_view_bound(from, "`from`", framed, cumulate)
  to <- check_view_bound(to, "`to`", framed, cumulate)
  if (!is.null(from) && !is.null(to) && from > to) {
    sm_abort("`from` (", from, ") must be less than or equal to `to` (", to, ").")
  }
  check_id_selection(id, framed)
  structure(
    list(type = type, weight = weight, cumulate = cumulate, ..., as_df = as_df, from = from, to = to, id = id),
    class = "sm_view"
  )
}

is_view_weight <- function(x) is.function(x) || inherits(x, c("sm_spec", "sm_glm")) || is_scalar_number(x)

#' @rdname cashflow_views
#' @export
view_raw <- function(name = NULL, weight = NULL, cumulate = FALSE, as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  if (!is.null(name)) check_name(name, "`name`")
  new_view("raw", weight, cumulate, name = name, as_df = as_df, from = from, to = to, id = id)
}

#' @rdname cashflow_views
#' @export
view_group <- function(members, weight = NULL, cumulate = FALSE, as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  if (!inherits(members, "formula")) {
    if (!is.character(members) || !length(members) || anyNA(members)) {
      sm_abort("`members` must name components, or be a formula such as ~ a + b.")
    }
    members <- unique(members)
  }
  new_view("group", weight, cumulate, members = members, as_df = as_df, from = from, to = to, id = id)
}

#' @rdname cashflow_views
#' @export
view_total <- function(weight = NULL, cumulate = FALSE, as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  new_view("total", weight, cumulate, as_df = as_df, from = from, to = to, id = id)
}

#' @rdname cashflow_views
#' @export
view_by_state <- function(weight = NULL, cumulate = FALSE, as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  new_view("by_state", weight, cumulate, as_df = as_df, from = from, to = to, id = id)
}

#' @rdname cashflow_views
#' @export
view_by_kind <- function(weight = NULL, cumulate = FALSE, as_df = FALSE, from = NULL, to = NULL, id = NULL) {
  new_view("by_kind", weight, cumulate, as_df = as_df, from = from, to = to, id = id)
}

#' @rdname cashflow_views
#' @export
view_pv <- function(rate = NULL, force = NULL, maturity = NULL, members = NULL, as_df = FALSE, id = NULL) {
  v <- sm_discount(rate = rate, force = force, maturity = maturity)
  if (is.null(members)) view_total(weight = v, cumulate = TRUE, as_df = as_df, id = id)
  else view_group(members, weight = v, cumulate = TRUE, as_df = as_df, id = id)
}

# ---- view_table() & view frames ---------------------------------------------

#' A table of sums of cashflow components
#'
#' `view_table()` computes several named sums in one view. Requested through
#' `outputs`, it comes back as a data frame with one column per sum.
#'
#' Each column is a linear combination formula of components (`+`, `-`,
#' parentheses, and numeric scalar `*` or `/`), as in [view_group()]. A column
#' can name the columns before it, formulas that stand on their own earlier in
#' `outputs`, and formulas held in a variable. `keep` leaves out columns that
#' only serve later ones; those are not computed on their own.
#'
#' @inheritParams cashflow_views
#' @param ... Named one-sided formulas, one per column, such as
#'   `insured = ~ annuity + death`. A returned column cannot be named `id`,
#'   nor `from` or `to` unless `cumulate = TRUE`.
#' @param keep `NULL` for every column, or the names of the columns to return,
#'   in the order to return them.
#' @param from,to With `cumulate = FALSE`, optional lower and upper bounds of
#'   the recording intervals to keep (`from` >= bound and `to` <= bound,
#'   compared in grid steps); `NULL` for no bound.
#' @param id Optional individual identifiers (or 1-based positions when the
#'   solve has no `id`) to keep; `NULL` for all.
#' @return An `sm_view`. In the result of a solve, `outputs` holds the data
#'   frame: `id`, `from`, `to` and the columns, one row per individual and
#'   recording interval; with `cumulate = TRUE`, `id` and the columns, one row
#'   per individual. With `aggregate = TRUE` there is no `id`. `cashflows`
#'   holds the columns as a named list of matrices (vectors when cumulated), as
#'   for [view_raw()]; that is also what a table in `views` returns.
#' @examples
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
#' cf <- cashflows(ss,
#'   pension = cf_state_rate(alive = 1000),
#'   death = cf_transition_lump("alive -> dead" = 5000),
#'   premium = cf_state_rate(alive = -400)
#' )
#' res <- solve_model(m, "alive", horizon = 3, steps_per_unit = 12, record_interval = 1,
#'   data = data.frame(age = c(60, 70)), cashflows = cf, threads = 1,
#'   outputs = list(yearly = view_table(
#'     benefits = ~ pension + death,
#'     net = ~ benefits + premium,
#'     keep = "net"
#'   )))
#' res$outputs$yearly
#' @export
view_table <- function(..., weight = NULL, cumulate = FALSE, keep = NULL, from = NULL, to = NULL, id = NULL) {
  raw_names <- names(as.list(sys.call())[-1L])
  columns <- list(...)
  if (length(columns)) check_table_columns(columns)
  extra <- list()
  if (inherits(from, "formula")) { extra$from <- from; from <- NULL }
  if (inherits(to, "formula")) { extra$to <- to; to <- NULL }
  if (inherits(id, "formula")) { extra$id <- id; id <- NULL }
  if (length(extra)) {
    if (all(names(extra) %in% raw_names) && all(names(columns) %in% raw_names)) {
      columns <- c(columns, extra)[intersect(raw_names, c(names(columns), names(extra)))]
    } else {
      for (nm in names(extra)) {
        used_by <- which(vapply(columns, function(f) nm %in% all.vars(f), TRUE))
        at <- if (length(used_by)) used_by[1L] - 1L else length(columns)
        columns <- append(columns, stats::setNames(list(extra[[nm]]), nm), after = at)
      }
    }
  }
  check_table_columns(columns)
  if (!is.null(keep)) {
    if (!is.character(keep) || !length(keep) || anyNA(keep)) sm_abort("`keep` must name columns of the table.")
    unknown <- setdiff(keep, names(columns))
    if (length(unknown)) sm_abort("`keep` names '", unknown[1L], "', which is not a column. Columns: ", paste(names(columns), collapse = ", "), ".")
    keep <- unique(keep)
  }
  new_view("table", weight, cumulate, columns = columns, keep = keep, from = from, to = to, id = id)
}

check_table_columns <- function(columns) {
  keys <- names(columns)
  if (!length(columns) || is.null(keys) || !all(nzchar(keys))) {
    sm_abort("view_table() needs named columns, such as insured = ~ annuity + death.")
  }
  twice <- anyDuplicated(keys)
  if (twice) sm_abort("view_table() has two columns named '", keys[twice], "'.")
  bad <- which(!vapply(columns, inherits, TRUE, what = "formula"))
  if (length(bad)) sm_abort("view_table(): column '", keys[bad[1L]], "' must be a formula such as ~ a + b.")
}

is_table_view <- function(x) inherits(x, "sm_view") && identical(x$type, "table")
wants_frame <- function(x) is_table_view(x) || (inherits(x, c("sm_view", "sm_prob")) && isTRUE(x$as_df))
has_view_filter <- function(x) inherits(x, "sm_view") && (!is.null(x$from) || !is.null(x$to) || !is.null(x$id))

strip_view_filters <- function(views) {
  lapply(views, function(v) {
    if (!inherits(v, "sm_view")) return(v)
    v$from <- NULL; v$to <- NULL; v$id <- NULL; v
  })
}

plan_views <- function(views) {
  for (v in views) {
    if (has_view_filter(v)) {
      sm_abort("`from`, `to` and `id` select rows of a data frame, which only `outputs` returns; pass the view in `outputs = list(...)`.")
    }
  }
  views
}

view_frame_context <- function(selection, grid, aggregate, n, ids) {
  filters <- selection$view_filters
  if (!length(filters)) return(NULL)
  steps_per_unit <- round(1 / grid$h)
  times <- (0:recording_intervals(grid$N, grid$record_every)) * as.double(grid$record_every) * grid$h
  lapply(filters, function(f) {
    if (!is.null(f$from) || !is.null(f$to)) .sm_view_window(times, f$from, f$to, steps_per_unit)
    list(from = f$from, to = f$to, individuals = resolve_id_selection(f$id, n, ids, aggregate), steps_per_unit = steps_per_unit)
  })
}

view_frame <- function(result, view, filter = NULL) {
  leaves <- result_leaves(result, view)
  first <- leaves[[1L]]
  streamed <- is.matrix(first)
  aggregated <- !is.null(attr(result, "aggregated", exact = TRUE))
  individuals <- if (streamed) ncol(first) else length(first)
  ids <- if (!aggregated) if (streamed) colnames(first) else names(first)
  if (!is.null(filter)) {
    return(as_fast_df(.sm_view_frame_slice(
      as.double(result$times), as.integer(individuals), ids, !aggregated, leaves, streamed,
      filter$from, filter$to, filter$individuals, filter$steps_per_unit
    )))
  }
  keys <- if (streamed) {
    times <- result$times
    if (length(times) != nrow(first) + 1L) {
      sm_abort("internal: a streamed view has ", nrow(first), " intervals but ", length(times), " times")
    }
    k <- .sm_view_frame_keys(as.double(times), individuals, ids)
    if (aggregated) k[-1L] else k
  } else if (!aggregated) {
    list(id = ids %||% seq_len(individuals))
  }
  as_fast_df(c(keys, lapply(leaves, function(x) { attributes(x) <- NULL; x })))
}

# ---- formula resolution -----------------------------------------------------

resolve_view_formulas <- function(views, components) {
  defined <- list()
  for (i in seq_along(views)) {
    view <- views[[i]]
    table <- is_table_view(view); bare <- inherits(view, "formula")
    if (!table && !bare && !(inherits(view, "sm_view") && inherits(view$members, "formula"))) next
    output <- names(views)[[i]]
    scope <- list(output = output, label = paste0("The formula in output '", output, "'"),
                  outputs = names(views), components = components, defined = defined)
    if (table) {
      views[[i]] <- resolve_table(view, scope)
    } else if (bare) {
      weights <- formula_weights(view, scope)
      views[[i]] <- apply_group_weights(new_view("group", NULL, FALSE, members = names(weights), as_df = FALSE), weights)
      defined[[output]] <- weights
    } else {
      views[[i]] <- apply_group_weights(view, formula_weights(view$members, scope))
    }
  }
  views
}

apply_group_weights <- function(view, weights) {
  view$members <- names(weights)
  view$coeffs <- if (any(weights != 1)) unname(weights)
  view
}

resolve_table <- function(view, scope) {
  columns <- view$columns
  scope$columns <- names(columns)
  for (name in names(columns)) {
    scope$label <- paste0("Column '", name, "' of output '", scope$output, "'")
    weights <- formula_weights(columns[[name]], scope)
    columns[[name]] <- if (any(weights != 1)) list(members = names(weights), coeffs = unname(weights)) else names(weights)
    same_comp <- length(weights) == 1L && identical(names(weights), name) && weights[[1L]] == 1
    scope$defined[[name]] <- if (!same_comp) weights
  }
  view$columns <- columns[view$keep %||% names(columns)]
  view$keep <- NULL
  view
}

formula_weights <- function(formula, scope, seen = character()) {
  if (length(formula) != 2L) sm_abort(scope$label, " must be one-sided, such as ~ a + b.")
  w <- formula_terms(formula[[2L]], environment(formula), scope, seen)
  if (!length(w)) return(stats::setNames(numeric(), character()))
  nms <- unique(names(w))
  out <- vapply(nms, function(nm) sum(w[names(w) == nm]), numeric(1L))
  out[out != 0]
}

formula_scalar <- function(expr) {
  if (is.numeric(expr) && length(expr) == 1L && is.finite(expr)) return(as.numeric(expr))
  if (!is.call(expr) || !is.name(expr[[1L]])) return(NULL)
  op <- as.character(expr[[1L]])
  if (op == "(" && length(expr) == 2L) return(formula_scalar(expr[[2L]]))
  if (length(expr) == 2L && op %in% c("+", "-")) {
    v <- formula_scalar(expr[[2L]])
    return(if (is.null(v)) NULL else if (op == "-") -v else v)
  }
  if (length(expr) == 3L && op %in% c("+", "-", "*", "/")) {
    a <- formula_scalar(expr[[2L]]); b <- formula_scalar(expr[[3L]])
    if (is.null(a) || is.null(b)) return(NULL)
    res <- switch(op, "+" = a + b, "-" = a - b, "*" = a * b, "/" = if (b != 0) a / b else NA_real_)
    if (is.finite(res)) return(res)
  }
  NULL
}

formula_bad_expr <- function(scope, expr) {
  sm_abort(
    scope$label, " can only combine components linearly with `+`, `-`, and numeric scalar `*` or `/`, ",
    "but it contains `", deparse1(expr), "`. Compute non-linear combinations from view_raw() results."
  )
}

formula_terms <- function(expr, env, scope, seen) {
  if (is.name(expr)) return(formula_name(as.character(expr), env, scope, seen))
  if (!is.call(expr) || !is.name(expr[[1L]])) formula_bad_expr(scope, expr)
  op <- as.character(expr[[1L]]); k <- length(expr)
  if (k == 2L && op %in% c("(", "+", "-")) {
    t1 <- formula_terms(expr[[2L]], env, scope, seen)
    return(if (op == "-") -t1 else t1)
  }
  if (k == 3L && op %in% c("+", "-")) {
    t1 <- formula_terms(expr[[2L]], env, scope, seen)
    t2 <- formula_terms(expr[[3L]], env, scope, seen)
    return(c(t1, if (op == "-") -t2 else t2))
  }
  if (k == 3L && op == "*") {
    lhs <- formula_scalar(expr[[2L]]); rhs <- formula_scalar(expr[[3L]])
    if (!is.null(lhs) && is.null(rhs)) return(lhs * formula_terms(expr[[3L]], env, scope, seen))
    if (is.null(lhs) && !is.null(rhs)) return(rhs * formula_terms(expr[[2L]], env, scope, seen))
  }
  if (k == 3L && op == "/") {
    rhs <- formula_scalar(expr[[3L]])
    if (is.null(rhs)) formula_bad_expr(scope, expr)
    if (rhs == 0) sm_abort(scope$label, " divides by zero in `", deparse1(expr), "`.")
    return(formula_terms(expr[[2L]], env, scope, seen) / rhs)
  }
  formula_bad_expr(scope, expr)
}

formula_name <- function(name, env, scope, seen) {
  component <- name %in% scope$components
  above <- name %in% names(scope$defined)
  held <- if (!above) get0(name, envir = env)
  if (component && (above || inherits(held, "formula"))) {
    sm_abort(scope$label, ": '", name, "' is both a component and a formula. Rename one of them.")
  }
  if (component) return(stats::setNames(1, name))
  if (above) return(scope$defined[[name]])
  if (name %in% scope$columns) sm_abort(scope$label, " names column '", name, "', which does not come before it.")
  if (name %in% scope$outputs) {
    sm_abort(scope$label, " names output '", name, "', which is not a formula above it. A formula can name components and formulas defined before it.")
  }
  if (!inherits(held, "formula")) {
    sm_abort(scope$label, " names '", name, "', which is not a component or a formula. Components: ", paste(scope$components, collapse = ", "), ".")
  }
  if (name %in% seen) sm_abort(scope$label, ": formula '", name, "' refers to itself.")
  formula_weights(held, scope, c(seen, name))
}
