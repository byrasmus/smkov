# Result S3 methods: print(), as.data.frame(), summary(), and portfolio totals.

#' @export
print.sm_result <- function(x, ...) {
  cat("<sm_result> ", length(x$states), " states, ", length(x$times) - 1L, " recording intervals\n", sep = "")
  cat("  states: ", paste(x$states, collapse = ", "), "\n", sep = "")
  if (!is.null(x$probability)) {
    if (is.array(x$probability)) cat("  probability: array [", paste(dim(x$probability), collapse = " x "), "]\n", sep = "")
    else cat("  probability: list (", paste(names(x$probability), collapse = ", "), ")\n", sep = "")
  }
  if (length(x$cashflows)) {
    cat("  cashflows:\n")
    for (vn in names(x$cashflows)) {
      leaves <- result_leaves(x, vn); first <- leaves[[1L]]
      shape <- if (is.matrix(first)) sprintf("streamed [%d intervals x %d individuals]", nrow(first), ncol(first))
               else sprintf("cumulated [%d individuals]", length(first))
      parts <- if (is.list(x$cashflows[[vn]])) paste0(": ", paste(names(leaves), collapse = ", "))
      cat("    ", vn, ": ", shape, parts, "\n", sep = "")
    }
  }
  agg <- attr(x, "aggregated", exact = TRUE)
  if (!is.null(agg)) {
    cat("  aggregated: ", agg$individuals, " individuals -> ", agg$groups, " groups",
        if (!isTRUE(all.equal(agg$weight, agg$individuals))) sprintf(" (weight %s)", format(agg$weight)), "\n", sep = "")
  }
  pplan <- attr(x, "portfolio_plan", exact = TRUE)
  if (!is.null(pplan) && is.data.frame(pplan)) {
    h_rng <- range(x$horizons %||% c(pplan$min_horizon, pplan$max_horizon))
    cat(sprintf("  portfolio: %d bucket%s (horizons %s..%s)\n", nrow(pplan), if (nrow(pplan) == 1L) "" else "s", format(h_rng[1L]), format(h_rng[2L])))
  }
  dev <- attr(x, "device", exact = TRUE)
  cat("  kernel: ", attr(x, "kernel", exact = TRUE) %||% "unknown", if (!is.null(dev) && nzchar(dev)) paste0(" | device: ", dev), "\n", sep = "")
  invisible(x)
}

#' Long tables of probabilities and cashflows
#'
#' Turns the arrays of a solve into one data frame, per individual or summed
#' over the portfolio. This is the usual way to export a projection, plot it
#' or join it to other tables.
#'
#' A cashflow row covers the period from `from` to `to`. A streamed view has
#' one row per recording interval: the expected payments in the interval
#' `(from, to]`, multiplied by the view's `weight` inside the solver, step by
#' step. A cumulated view ends at the individual's horizon, or at the longest
#' horizon for portfolio totals. Streamed views use the common recording grid,
#' including when the last payment interval is partial. A view with
#' several components ([view_raw()], [view_by_state()], [view_by_kind()])
#' gives one set of rows per component; a single-valued view
#' ([view_total()], [view_group()], `view_raw(name)`) uses the view's name
#' as its component.
#'
#' With `portfolio = TRUE` the rows are summed over individuals, each
#' multiplied by its entry in `weights` (for example the number of policies
#' a model point stands for). For probabilities the sum is the expected
#' number of individuals in each state, in a column `expected`.
#'
#' @param x An `sm_result` from [solve_model()].
#' @param row.names,optional Ignored.
#' @param ... Ignored.
#' @param what `"probability"` or `"cashflows"`. By default the probability
#'   output when the solve recorded one, otherwise the cashflows.
#' @param view For `what = "cashflows"`: names of the views to include. By
#'   default all of them.
#' @param portfolio If `TRUE`, sum over individuals. Defaults to `TRUE` when
#'   `weights` is given.
#' @param weights `NULL`, or one number, or one number per individual: each
#'   individual's values are multiplied by its weight.
#' @param time For `what = "probability"`: recording times to include (compared
#'   in grid steps); `NULL` for all.
#' @param state For `what = "probability"`: state names to include; `NULL` for
#'   all.
#' @param id Individual identifiers (or 1-based positions when the solve has no
#'   `id`) to include; `NULL` for all.
#' @param from,to For `what = "cashflows"`: optional lower and upper bounds of
#'   intervals to include (`from` >= bound and `to` <= bound, compared in grid
#'   steps); `NULL` for no bound.
#' @param component For `what = "cashflows"`: component names to include;
#'   `NULL` for all.
#' @return A data frame.
#'   * Probabilities: `time`, `id`, `state`, `probability`; with
#'     `portfolio = TRUE`: `time`, `state`, `expected`.
#'   * Cashflows: `view`, `component`, `from`, `to`, `id`, `value`; with
#'     `portfolio = TRUE` there is no `id` column.
#' @seealso [summary.sm_result()] for portfolio totals at a glance.
#' @examples
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
#' cf <- cashflows(ss, pension = cf_state_rate(alive = 1000),
#'                 death = cf_transition_lump("alive -> dead" = 5000))
#' res <- solve_model(m, "alive", horizon = 3, steps_per_unit = 12, record_interval = 1,
#'                    data = data.frame(policies = c(10, 25)), cashflows = cf,
#'                    views = list(yearly = view_raw(),
#'                                 pv = view_pv(0.03)),
#'                    threads = 1)
#' as.data.frame(res, time = 3, state = "dead")       # selected probabilities
#' as.data.frame(res, what = "cashflows", view = "yearly", from = 1, to = 3)
#' as.data.frame(res, what = "cashflows", view = "pv", weights = c(10, 25))
#' @export
as.data.frame.sm_result <- function(
  x,
  row.names = NULL, # nolint: object_name_linter. S3 generic argument.
  optional = FALSE,
  ...,
  what = NULL, view = NULL, portfolio = !is.null(weights), weights = NULL,
  time = NULL, state = NULL, id = NULL, from = NULL, to = NULL, component = NULL
) {
  what <- result_what(x, what)
  check_flag(portfolio, "`portfolio`")
  w <- check_weights(weights, result_size(x))
  if (what == "probability") {
    if (!is.null(view)) sm_abort("`view` selects cashflow views; use it with `what = \"cashflows\"`.")
    if (!is.null(from) || !is.null(to)) sm_abort("`from` and `to` select cashflow intervals; use `time` for probabilities.")
    if (!is.null(component)) sm_abort("`component` selects cashflow components; use it with `what = \"cashflows\"`.")
    return(probability_table(x, portfolio, w, time = time, state = state, id = id))
  }
  if (!is.null(time)) sm_abort("`time` selects probability times; use `from` and `to` for cashflow intervals.")
  if (!is.null(state)) sm_abort("`state` selects probability states; use it with `what = \"probability\"`.")
  cashflow_table(x, result_views(x, view), portfolio, w, from = from, to = to, id = id, component = component)
}

#' Portfolio totals of a solve
#'
#' `summary()` sums a solve over the portfolio: the expected number of
#' individuals in each state at each recording time, and each cashflow
#' component's total over the horizon. Individuals can be weighted, for
#' example by the number of policies a model point stands for.
#'
#' @param object An `sm_result` from [solve_model()].
#' @param weights `NULL`, or one number, or one number per individual.
#' @param ... Ignored.
#' @return An object of class `sm_result_summary`: a list with
#'   * `individuals`: the number of individuals, and `weight`, their summed
#'     weight,
#'   * `states`, `times` and `kernel` as in the result,
#'   * `occupancy`: a time x state matrix of expected numbers in each state
#'     (`NULL` unless the probability output is a time x individual x state
#'     array, as from [prob_state()]),
#'   * `cashflows`: a data frame with columns `view`, `component`, `type`
#'     (`"streamed"` or `"cumulated"`) and `total` (`NULL` without
#'     cashflows).
#' @examples
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
#' cf <- cashflows(ss, pension = cf_state_rate(alive = 1000))
#' res <- solve_model(m, "alive", horizon = 3, steps_per_unit = 12, record_interval = 1,
#'                    data = data.frame(age = c(60, 70)), cashflows = cf,
#'                    views = list(yearly = view_raw(),
#'                                 pv = view_pv(0.03)),
#'                    threads = 1)
#' s <- summary(res, weights = c(10, 25))
#' s
#' s$cashflows
#' @export
summary.sm_result <- function(object, weights = NULL, ...) {
  n <- result_size(object)
  w <- check_weights(weights, n)
  p <- object$probability
  occupancy <- if (is.array(p) && length(dim(p)) == 3L) {
    occ <- portfolio_occupancy(p, w)
    dimnames(occ) <- list(as.character(object$times), object$states)
    occ
  }
  cf <- if (length(object$cashflows)) {
    rows <- unlist(lapply(names(object$cashflows), function(vn) {
      leaves <- result_leaves(object, vn)
      lapply(names(leaves), function(cn) {
        v <- leaves[[cn]]
        list(vn, cn, if (is.matrix(v)) "streamed" else "cumulated", sum(portfolio_values(v, w)))
      })
    }), recursive = FALSE)
    data.frame(
      view = vapply(rows, `[[`, "", 1L), component = vapply(rows, `[[`, "", 2L),
      type = vapply(rows, `[[`, "", 3L), total = vapply(rows, `[[`, 0, 4L), stringsAsFactors = FALSE
    )
  }
  agg <- attr(object, "aggregated", exact = TRUE)
  ind_out <- if (!is.null(agg)) agg$individuals else n
  wt_out <- if (!is.null(agg)) {
    if (is.null(w)) agg$weight else agg$weight * w[1L]
  } else if (is.null(w)) n else sum(rep_len(w, n))
  structure(
    list(individuals = ind_out, weight = wt_out, states = object$states, times = object$times,
         occupancy = occupancy, cashflows = cf, kernel = attr(object, "kernel", exact = TRUE) %||% "unknown"),
    class = "sm_result_summary"
  )
}

#' @export
print.sm_result_summary <- function(x, digits = 4L, ...) {
  cat("<sm_result summary> ", x$individuals, " individuals",
      if (!isTRUE(all.equal(x$weight, x$individuals))) sprintf(" (total weight %s)", format(x$weight, digits = digits)),
      ", ", length(x$states), " states, horizon ", x$times[length(x$times)], "\n", sep = "")
  if (!is.null(x$occupancy)) {
    cat("\nExpected number in each state:\n")
    rows <- unique(round(seq(1, nrow(x$occupancy), length.out = min(6L, nrow(x$occupancy)))))
    print(x$occupancy[rows, , drop = FALSE], digits = digits)
  }
  if (!is.null(x$cashflows)) {
    cat("\nCashflow totals over the horizon:\n")
    print(x$cashflows, digits = digits, row.names = FALSE)
  }
  invisible(x)
}

# ---- helpers ----------------------------------------------------------------

check_flag <- function(x, what) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) sm_abort(what, " must be TRUE or FALSE.")
  invisible(x)
}

check_weights <- function(weights, n) {
  if (is.null(weights)) return(NULL)
  if (!is.numeric(weights) || !(length(weights) %in% c(1L, n))) sm_abort("`weights` must be one number or one number per individual (", n, ").")
  if (!all(is.finite(weights))) sm_abort("`weights` must be finite numbers.")
  as.numeric(weights)
}

result_what <- function(x, what) {
  if (is.null(what)) return(if (!is.null(x$probability)) "probability" else "cashflows")
  if (!is.character(what) || length(what) != 1L || !what %in% c("probability", "cashflows")) sm_abort("`what` must be \"probability\" or \"cashflows\".")
  what
}

result_size <- function(x) {
  n <- attr(x, "individuals", exact = TRUE)
  if (is.null(n)) sm_abort("`x` must be a result of solve_model().")
  n
}

result_views <- function(x, view) {
  if (!length(x$cashflows)) sm_abort("The solve has no cashflows; pass `cashflows` to solve_model().")
  if (is.null(view)) return(names(x$cashflows))
  if (!is.character(view) || !length(view) || anyNA(view)) sm_abort("`view` must name cashflow views.")
  bad <- setdiff(view, names(x$cashflows))
  if (length(bad)) sm_abort("Unknown view '", bad[1L], "'; the solve has ", paste(names(x$cashflows), collapse = ", "), ".")
  unique(view)
}

result_leaves <- function(x, vn) {
  v <- x$cashflows[[vn]]
  if (is.list(v)) v else stats::setNames(list(v), vn)
}

portfolio_values <- function(v, w, na_rm = FALSE) {
  res <- .sm_sum_individuals(v, w, isTRUE(na_rm))
  if (is.matrix(v)) as.vector(res) else res
}

portfolio_occupancy <- function(p, w) {
  d <- dim(p)
  matrix(.sm_sum_individuals(p, w, TRUE), d[1L], d[3L])
}

check_result_bound <- function(x, what) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 0) sm_abort(what, " must be NULL or a single finite, non-negative number.")
  as.double(x)
}

probability_table <- function(x, portfolio, w, time = NULL, state = NULL, id = NULL) {
  p <- x$probability
  if (!is.array(p) || length(dim(p)) != 3L) {
    sm_abort("as.data.frame() needs a time x individual x state probability array (prob_state() or prob_density_marginal()). For other probability outputs, use outputs = list(name = prob_full(as_df = TRUE)) in solve_model().")
  }
  d <- dim(p); times <- as.double(x$times); rows <- integer()
  if (!is.null(time)) {
    check_selection(time, "`time`", TRUE)
    rec <- .sm_prob_recordings(times, as.double(time), 0)
    times <- rec$time; rows <- rec$rows
  }
  ids <- dimnames(p)[[2L]]
  as_fast_df(.sm_state_frame(
    times, as.integer(d[2L]), x$states, ids, !portfolio, p, list(), w, portfolio, rows,
    resolve_id_selection(id, d[2L], ids, !is.null(attr(x, "aggregated", exact = TRUE))),
    resolve_state_selection(state, x$states), FALSE
  ))
}

cashflow_table <- function(x, views, portfolio, w, from = NULL, to = NULL, id = NULL, component = NULL) {
  from <- check_result_bound(from, "`from`")
  to <- check_result_bound(to, "`to`")
  if (!is.null(from) && !is.null(to) && from > to) sm_abort("`from` (", from, ") must be less than or equal to `to` (", to, ").")
  if (!is.null(component)) {
    if (!is.character(component) || !length(component) || anyNA(component)) sm_abort("`component` must be NULL or component names.")
    component <- unique(component)
  }
  times <- as.double(x$times)
  horizons <- as.double(x$horizons %||% times[length(times)])
  aggregated <- !is.null(attr(x, "aggregated", exact = TRUE))
  if (length(horizons) > 1L && aggregated) horizons <- max(horizons)
  leaf_vals <- list(); leaf_views <- character(); leaf_comps <- character()
  leaf_streamed <- logical(); available_comps <- character(); ids <- NULL
  individuals <- result_size(x)
  for (vn in views) {
    leaves <- result_leaves(x, vn)
    for (cn in names(leaves)) {
      v <- leaves[[cn]]; streamed <- is.matrix(v)
      if (is.null(ids)) ids <- if (streamed) colnames(v) else names(v)
      available_comps <- c(available_comps, cn)
      if (!is.null(component) && !(cn %in% component)) next
      leaf_vals[[length(leaf_vals) + 1L]] <- v
      leaf_views <- c(leaf_views, vn); leaf_comps <- c(leaf_comps, cn); leaf_streamed <- c(leaf_streamed, streamed)
    }
  }
  if (!is.null(component)) {
    bad <- setdiff(component, available_comps)
    if (length(bad)) sm_abort("Unknown component '", bad[1L], "'; available components: ", paste(unique(available_comps), collapse = ", "), ".")
  }
  as_fast_df(.sm_cashflow_frame(
    times, horizons, as.integer(individuals), ids, leaf_vals, leaf_views, leaf_comps, leaf_streamed,
    w, portfolio, from, to, resolve_id_selection(id, individuals, ids, aggregated), 0
  ))
}
