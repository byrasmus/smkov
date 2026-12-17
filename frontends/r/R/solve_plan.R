# Solve planning helpers: grid settings, duration limits, portfolio planning,
# input validation, and custom probability result stacking.

as_int_param <- function(x, what) {
  if (!is_scalar_number(x) || x != round(x) || x <= 0) sm_abort(what, " must be a positive integer.")
  if (x > .Machine$integer.max) sm_abort(what, " must be at most ", .Machine$integer.max, ".")
  as.integer(x)
}

check_limit <- function(x, what) {
  if (is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || !is.finite(x) || x < 0) {
    sm_abort(what, " must be NULL or a finite non-negative number.")
  }
  as.numeric(x)
}

resolve_grid_settings <- function(steps_per_unit, record_interval, duration_limits) {
  every <- if (is.null(record_interval)) 1L else {
    if (!is_scalar_number(record_interval) || record_interval <= 0) {
      sm_abort("`record_interval` must be a single positive number of time units.")
    }
    .sm_resolve_record_every(as.integer(steps_per_unit), as.numeric(record_interval))
  }
  duration_limits <- duration_limits %||% duration_limits()
  if (!inherits(duration_limits, "sm_duration_limits")) {
    sm_abort("`duration_limits` must be NULL or come from duration_limits().")
  }
  list(record_every = every, limits = unclass(duration_limits))
}

horizon_steps <- function(horizon, steps_per_unit) {
  if (!is_scalar_number(horizon) || !is.finite(horizon) || horizon <= 0) {
    sm_abort("`horizon` must be a positive number, or one per individual.")
  }
  if (as.double(horizon) * steps_per_unit > .Machine$integer.max) {
    sm_abort("`horizon` spans too many steps. Reduce `horizon` or `steps_per_unit`.")
  }
  .sm_resolve_horizons(as.numeric(horizon), steps_per_unit, 1L)
}

solve_settings <- function(horizon, steps_per_unit, record_interval, duration_limits) {
  steps_per_unit <- as_int_param(steps_per_unit, "`steps_per_unit`")
  n_steps <- horizon_steps(horizon, steps_per_unit)
  settings <- resolve_grid_settings(steps_per_unit, record_interval, duration_limits)
  if (n_steps %% settings$record_every) {
    sm_abort("`record_interval` (", format(record_interval), ") must divide `horizon` (", horizon, ").")
  }
  settings
}

recording_intervals <- function(n_steps, record_every) .sm_recording_intervals(n_steps, record_every)

#' Duration limits of a solve
#'
#' Cutoffs in duration (time since entering the current state) that make
#' [solve_model()] cheaper at the price of an approximation. Each is `NULL`
#' (no limit) or a finite non-negative number in the model's time unit.
#'
#' * `intensity`, `payment`: intensities (payments) are evaluated at
#'   `min(d, L)`, i.e. held constant in duration above `L`. Fewer distinct
#'   durations are evaluated.
#' * `probability`: continuous probability older than `P` is merged into one
#'   tail cell at duration `P`, reducing work from quadratic to linear in
#'   the horizon. Initial point masses keep their exact durations.
#'
#' See `vignette("long-horizons")` for when the approximation is exact
#' and how to check its error.
#'
#' @param intensity,payment,probability The limits `L` and `P`.
#' @return An `sm_duration_limits` for the `duration_limits` argument of
#'   [solve_model()].
#' @examples
#' duration_limits(intensity = 5, probability = 10)
#' @export
duration_limits <- function(intensity = NULL, payment = NULL, probability = NULL) {
  structure(
    list(intensity = check_limit(intensity, "`intensity`"),
         payment = check_limit(payment, "`payment`"),
         probability = check_limit(probability, "`probability`")),
    class = "sm_duration_limits"
  )
}

#' @export
print.sm_duration_limits <- function(x, ...) {
  show <- function(v) if (is.null(v)) "none" else format(v)
  cat("<sm_duration_limits> intensity: ", show(x$intensity), ", payment: ", show(x$payment),
      ", probability: ", show(x$probability), "\n", sep = "")
  invisible(x)
}

same_state_space <- function(a, b) identical(a$states, b$states) && identical(a$keys, b$keys)

check_solve_input_names <- function(input, what) {
  if (!length(input)) return(invisible())
  nms <- names(input)
  if (is.null(nms) || anyNA(nms) || any(!nzchar(nms))) sm_abort(what, " must have non-empty names. Name every entry.")
  dup <- anyDuplicated(nms)
  if (dup > 0L) sm_abort("Duplicate name '", nms[[dup]], "' in ", what, ". Use unique names.")
}

normalize_solve_data <- function(data) {
  rows <- NA_integer_
  if (is.null(data)) {
    data <- list()
  } else if (is.data.frame(data)) {
    rows <- .row_names_info(data, 2L)
    data <- unclass(data)
    attributes(data) <- list(names = names(data))
  }
  if (!is.list(data)) sm_abort("`data` must be a data frame or a named list of vectors.")
  if (identical(rows, 0L)) sm_abort("`data` has no rows. Pass at least one individual.")
  if (!length(data)) return(list(data = data, n = rows))
  check_solve_input_names(data, "`data`")
  lens <- lengths(data, use.names = FALSE)
  individuals <- lens[[1L]]
  if (length(lens) > 1L && any(lens != individuals)) sm_abort("All `data` columns must have the same length.")
  if (!individuals) sm_abort("`data` has no rows. Pass at least one individual.")
  if (individuals > .Machine$integer.max) sm_abort("`data` has too many individuals. Split it into smaller sets.")
  for (i in seq_along(data)) {
    if (length(dim(data[[i]])) > 1L) sm_abort("`data` column '", names(data)[[i]], "' must be a vector. Use one value per policy.")
  }
  list(data = data, n = individuals)
}

check_views <- function(views) {
  if (is.list(views) && !inherits(views, "sm_view") && !length(views)) return(invisible(views))
  keys <- names(views)
  if (!is.list(views) || inherits(views, "sm_view") || is.null(keys) || anyNA(keys) || any(!nzchar(keys)) || anyDuplicated(keys) > 0L) {
    sm_abort("`views` must be a list of view_*() outputs with unique, non-empty names, for example list(pv = view_pv(0.02)).")
  }
  invisible(views)
}

check_solve_params <- function(params) {
  if (!is.list(params)) sm_abort("`params` must be a named list.")
  check_solve_input_names(params, "`params`")
}

check_initial_lengths <- function(init, n) {
  for (what in c("masses", "durations")) {
    if (!all(lengths(init[[what]]) %in% c(1L, n))) sm_abort("Initial ", what, " must have length 1 or ", n, ".")
  }
}

# ---- portfolio planning -----------------------------------------------------

is_portfolio_horizon <- function(horizon) is.numeric(horizon) && length(horizon) > 1L

resolve_portfolio_horizons <- function(horizon, steps_per_unit, n) {
  steps_per_unit <- as_int_param(steps_per_unit, "`steps_per_unit`")
  if (!is.numeric(horizon) || !length(horizon)) sm_abort("`horizon` must be a positive finite number or numeric vector without NA.")
  h_num <- as.numeric(horizon)
  n_steps <- .sm_resolve_horizons(h_num, steps_per_unit, as.integer(n))
  list(horizons = if (length(h_num) == 1L) rep(h_num, n) else h_num, n_steps = n_steps, steps_per_unit = steps_per_unit)
}

# ---- output size hint & custom probability result stacking ------------------

hint_large_output <- function(plan, limit = 2^30) {
  views <- plan$ir$cf$views
  streamed <- if (!length(views)) 0L else sum(vapply(views, function(v) if (isTRUE(v$terminal)) 0L else length(v$leaves), 0L))
  states <- if (is.null(plan$probability)) 0L else plan$S
  bytes <- 8 * (states + streamed) * as.double(plan$n) * plan$grid$N
  if (bytes > limit) {
    sm_hint("record_interval", "This solve records every step: about ", format_bytes(bytes),
            " of output. Set `record_interval` (1 records once per time unit), or ask for cumulated views; sm_check() shows the size of every output.")
  }
  invisible()
}

check_callback_list <- function(xs, first, context) {
  keys <- names(first); n <- length(first)
  if (!all(vapply(xs, function(x) is.list(x) && length(x) == n && identical(names(x), keys), TRUE))) {
    sm_abort("Custom `probability` must return the same list names and length across ", context, ".")
  }
}

stack_time <- function(xs, callback = FALSE) {
  first <- xs[[1L]]
  if (is.list(first)) {
    if (callback) check_callback_list(xs, first, "recordings")
    return(stats::setNames(lapply(seq_along(first), function(i) stack_time(lapply(xs, `[[`, i), callback)), names(first)))
  }
  shape <- dim(first); size <- length(first); d <- shape %||% size
  arr <- if (callback) {
    a <- vapply(xs, function(x) {
      if (!(is.numeric(x) || is.logical(x)) || length(x) != size || !identical(dim(x), shape)) {
        sm_abort("Custom `probability` must return numeric values of the same shape at every recording.")
      }
      as.vector(x)
    }, numeric(size))
    dim(a) <- c(size, length(xs)); a
  } else {
    array(unlist(lapply(xs, as.vector), use.names = FALSE), dim = c(size, length(xs)))
  }
  arr <- t(arr); dim(arr) <- c(length(xs), d); arr
}

bind_individuals <- function(xs, callback, threads) {
  first <- xs[[1L]]
  if (length(xs) == 1L) return(first)
  if (is.list(first)) {
    if (callback) check_callback_list(xs, first, "batches")
    return(stats::setNames(lapply(seq_along(first), function(i) bind_individuals(lapply(xs, `[[`, i), callback, threads)), names(first)))
  }
  if (callback) {
    shape <- dim(first)[-2L]
    if (!all(vapply(xs, function(x) identical(dim(x)[-2L], shape), TRUE))) {
      sm_abort("Custom `probability` must return the same shape across batches apart from their size.")
    }
  }
  .sm_concat_individuals(xs, threads)
}

check_finite_tree <- function(x, path, threads) {
  if (is.null(x)) return(invisible())
  if (is.list(x)) {
    for (i in seq_along(x)) check_finite_tree(x[[i]], paste0(path, "$", names(x)[[i]] %||% i), threads)
    return(invisible())
  }
  bad <- if (is.double(x)) !.sm_all_finite(x, threads) else is.numeric(x) && anyNA(x)
  if (bad) sm_abort("The solve produced non-finite values in `", path, "`; check intensities and payments for overflow or invalid values.")
  invisible()
}
