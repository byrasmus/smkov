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
#' old <- options(smkov.kernel = "generic")  # no compiling (see ?solve_model)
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
#' options(old)
#' @export
view_table <- function(
  ...,
  weight = NULL,
  cumulate = FALSE,
  keep = NULL,
  from = NULL,
  to = NULL,
  id = NULL
) {
  raw_names <- names(as.list(sys.call())[-1L])
  columns <- list(...)
  if (length(columns)) {
    check_table_columns(columns)
  }
  # Any of `from`, `to`, `id` passed as a formula is a table column, not a row filter.
  extra <- list()
  if (inherits(from, "formula")) {
    extra$from <- from
    from <- NULL
  }
  if (inherits(to, "formula")) {
    extra$to <- to
    to <- NULL
  }
  if (inherits(id, "formula")) {
    extra$id <- id
    id <- NULL
  }
  if (length(extra)) {
    if (all(names(extra) %in% raw_names) && all(names(columns) %in% raw_names)) {
      columns <- c(columns, extra)[intersect(raw_names, c(names(columns), names(extra)))]
    } else {
      # Forwarded through `...`: place any helper column before columns that reference it.
      for (nm in names(extra)) {
        used_by <- which(vapply(columns, function(f) nm %in% all.vars(f), TRUE))
        at <- if (length(used_by)) used_by[1L] - 1L else length(columns)
        columns <- append(columns, stats::setNames(list(extra[[nm]]), nm), after = at)
      }
    }
  }
  check_table_columns(columns)
  if (!is.null(keep)) {
    check_table_keep(keep, names(columns))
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
  if (twice) {
    sm_abort("view_table() has two columns named '", keys[twice], "'.")
  }
  bad <- which(!vapply(columns, inherits, TRUE, what = "formula"))
  if (length(bad)) {
    sm_abort("view_table(): column '", keys[bad[1L]], "' must be a formula such as ~ a + b.")
  }
}

check_table_keep <- function(keep, columns) {
  if (!is.character(keep) || !length(keep) || anyNA(keep)) {
    sm_abort("`keep` must name columns of the table.")
  }
  unknown <- setdiff(keep, columns)
  if (length(unknown)) {
    sm_abort(
      "`keep` names '",
      unknown[1L],
      "', which is not a column. Columns: ",
      paste(columns, collapse = ", "),
      "."
    )
  }
}

is_table_view <- function(x) {
  inherits(x, "sm_view") && identical(x$type, "table")
}

# Whether `outputs` returns this view or probability output as a data frame.
wants_frame <- function(x) {
  is_table_view(x) || (inherits(x, c("sm_view", "sm_prob")) && isTRUE(x$as_df))
}

# Whether a view carries data-frame row filters.
has_view_filter <- function(x) {
  inherits(x, "sm_view") && (!is.null(x$from) || !is.null(x$to) || !is.null(x$id))
}

# Strip data-frame row filters from views before planning so changing filters
# never invalidates a cached solve plan.
strip_view_filters <- function(views) {
  lapply(views, function(v) {
    if (!inherits(v, "sm_view")) {
      return(v)
    }
    v$from <- NULL
    v$to <- NULL
    v$id <- NULL
    v
  })
}

# Reject view row filters when passed through legacy `views = list(...)`.
plan_views <- function(views) {
  for (v in views) {
    if (has_view_filter(v)) {
      sm_abort(
        "`from`, `to` and `id` select rows of a data frame, which only `outputs` returns; ",
        "pass the view in `outputs = list(...)`."
      )
    }
  }
  views
}

# Validate view filters before running the solver and resolve individual
# selections once. Returns a named list of resolved filters, or NULL.
view_frame_context <- function(selection, grid, aggregate, n, ids) {
  filters <- selection$view_filters
  if (!length(filters)) {
    return(NULL)
  }
  steps_per_unit <- round(1 / grid$h)
  intervals <- recording_intervals(grid$N, grid$record_every)
  times <- (0:intervals) * as.double(grid$record_every) * grid$h
  lapply(filters, function(f) {
    if (!is.null(f$from) || !is.null(f$to)) {
      .sm_view_window(times, f$from, f$to, steps_per_unit)
    }
    list(
      from = f$from,
      to = f$to,
      individuals = resolve_id_selection(f$id, n, ids, aggregate),
      steps_per_unit = steps_per_unit
    )
  })
}

# A view's components as columns of one data frame: a row per individual and,
# when streamed, per recording interval (smkov/view_frame.h). Without row
# filters, the core writes only the keys and reuses each leaf without copying.
# With row filters (`from`, `to`, `id`), the core slices keys and leaves in C++.
view_frame <- function(result, view, filter = NULL) {
  leaves <- result_leaves(result, view)
  first <- leaves[[1L]]
  streamed <- is.matrix(first)
  aggregated <- !is.null(attr(result, "aggregated", exact = TRUE))
  individuals <- if (streamed) ncol(first) else length(first)
  ids <- if (!aggregated) {
    if (streamed) colnames(first) else names(first)
  }
  if (!is.null(filter)) {
    columns <- .sm_view_frame_slice(
      as.double(result$times),
      as.integer(individuals),
      ids,
      !aggregated,
      leaves,
      streamed,
      filter$from,
      filter$to,
      filter$individuals,
      filter$steps_per_unit
    )
    return(structure(
      columns,
      class = "data.frame",
      row.names = .set_row_names(length(columns[[1L]]))
    ))
  }
  keys <- if (streamed) {
    times <- result$times
    if (length(times) != nrow(first) + 1L) {
      sm_abort(
        "internal: a streamed view has ",
        nrow(first),
        " intervals but ",
        length(times),
        " times"
      )
    }
    keys <- .sm_view_frame_keys(as.double(times), individuals, ids)
    if (aggregated) keys[-1L] else keys
  } else if (!aggregated) {
    list(id = ids %||% seq_len(individuals))
  }
  values <- lapply(leaves, function(x) {
    attributes(x) <- NULL
    x
  })
  columns <- c(keys, values)
  structure(columns, class = "data.frame", row.names = .set_row_names(length(columns[[1L]])))
}
