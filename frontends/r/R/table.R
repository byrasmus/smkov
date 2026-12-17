#' Fast grouped 1D and 2D interpolation table
#'
#' Build a packed C++ lookup and interpolation table from a data frame over
#' time (`t`), duration (`d`), or both, optionally grouped by arbitrary
#' portfolio columns (`by`). The returned object inherits from `sm_spec` and
#' can be used directly in [build_model()], [cashflows()], [sm_product()], and
#' [sm_sum()], and evaluated directly in R with [predict()] for verification.
#'
#' Tables are packed once into a contiguous numeric buffer evaluated directly
#' in C++ (CPU) and OpenCL (GPU) with zero R callbacks and no runtime C++
#' compilation:
#' * Regular knot grids are detected automatically for O(1) lookup with exact
#'   boundary checks.
#' * Irregular knot grids use monotone cursor tracking along sorted solver
#'   steps and durations (amortized O(1) per cell).
#' * Grouped tables without `t_offset` tabulate each unique `(by)` group once
#'   per batch and share the result across all individuals in that group.
#'
#' @param data A non-empty `data.frame` containing knot columns, values, and
#'   optional grouping columns.
#' @param value Name of the numeric value column in `data` (default `"value"`).
#' @param t Optional name of the numeric time-knot column in `data`.
#' @param d Optional name of the numeric duration-knot column in `data`.
#' @param by Optional character vector of grouping column names in `data`
#'   (character, factor, numeric, integer, or logical). Individuals in
#'   `solve_model(..., data = )` are matched on these columns.
#' @param t_offset Optional name of a numeric portfolio column added to `t`
#'   before lookup (for example `t_offset = "age"` for attained age `age + t`).
#'   Requires `t` to be supplied.
#' @param method Interpolation method: `"linear"` or `"constant"`. Either a
#'   single string (applied to both axes) or a named character vector with
#'   entries `"t"` and/or `"d"`, e.g. `c(t = "constant", d = "linear")`.
#' @param continuity Step continuity for `method = "constant"`. Use `"right"`
#'   (the default) to include the lower knot in each interval, as with
#'   `stats::approx(..., method = "constant", f = 0)`. Use `"left"` to
#'   include the upper knot, as with `f = 1`. Supply a single string or a
#'   named vector for `"t"` and/or `"d"`.
#' @param extrapolate Boundary handling outside the knot range:
#'   `"clamp"` (default; constant boundary value), `"zero"` (`0`), `"linear"`
#'   (linear continuation for `method = "linear"`, clamped for `"constant"`),
#'   or `"error"` (abort on out-of-range queries). Single string or named
#'   vector for `"t"` and/or `"d"`.
#' @param missing_group Handling when a portfolio individual has a `by`
#'   combination not present in `data`: `"error"` (default) or a single finite
#'   number used as fallback.
#' @return An object of class `c("sm_table", "sm_spec")`.
#' @seealso [predict.sm_table()], [sm_lookup()], [sm_interp()], [sm_product()]
#' @examples
#' rates <- data.frame(
#'   sex = rep(c("F", "M"), each = 3),
#'   t = rep(c(0, 2, 5), 2),
#'   rate = c(0.01, 0.02, 0.04, 0.015, 0.03, 0.06)
#' )
#' mu <- sm_table(rates, value = "rate", t = "t", by = "sex", method = "linear")
#' predict(mu, data.frame(sex = c("F", "M"), t = c(1, 3.5)))
#'
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = mu))
#' res <- solve_model(m, "alive", horizon = 4, steps_per_unit = 12,
#'                    data = data.frame(sex = c("F", "M")),
#'                    record_interval = 2, threads = 1)
#' res$probability[, , "alive"]
#' @export
sm_table <- function(
  data, value = "value", t = NULL, d = NULL, by = NULL, t_offset = NULL,
  method = "linear", continuity = "right", extrapolate = "clamp", missing_group = "error"
) {
  if (!is.data.frame(data) || nrow(data) < 1L) sm_abort("`data` must be a non-empty data.frame.")
  cols <- names(data)
  check_name(value, "`value`")
  if (!value %in% cols) sm_abort("`value` column '", value, "' is not in `data`.")
  vals <- table_num_col(data[[value]], paste0("`value` column '", value, "'"))

  has_t <- !is.null(t)
  has_d <- !is.null(d)
  t_col_vals <- if (has_t) {
    check_name(t, "`t`")
    if (!t %in% cols) sm_abort("`t` column '", t, "' is not in `data`.")
    if (identical(t, value)) sm_abort("`t` and `value` must be different columns.")
    table_num_col(data[[t]], paste0("`t` column '", t, "'"))
  }
  d_col_vals <- if (has_d) {
    check_name(d, "`d`")
    if (!d %in% cols) sm_abort("`d` column '", d, "' is not in `data`.")
    if (identical(d, value) || identical(d, t)) sm_abort("`d` must be distinct from `value` and `t`.")
    table_num_col(data[[d]], paste0("`d` column '", d, "'"))
  }
  has_t_offset <- !is.null(t_offset)
  if (has_t_offset) {
    check_name(t_offset, "`t_offset`")
    if (!has_t) sm_abort("`t_offset` requires `t` to be supplied.")
    if (t_offset %in% c("t", "d")) sm_abort("`t_offset` cannot be 't' or 'd'.")
  }
  has_by <- !is.null(by) && length(by) > 0L
  if (has_by) {
    if (!is.character(by) || anyNA(by) || any(!nzchar(by))) sm_abort("`by` must be a character vector of column names.")
    if (anyDuplicated(by) > 0L) sm_abort("`by` column names must be unique.")
    miss_by <- setdiff(by, cols)
    if (length(miss_by)) sm_abort("`by` column '", miss_by[1L], "' is not in `data`.")
    bad_by <- intersect(by, c(value, t, d, "t", "d"))
    if (length(bad_by)) sm_abort("`by` cannot contain '", bad_by[1L], "'.")
    if (has_t_offset && t_offset %in% by) sm_abort("`t_offset` column '", t_offset, "' cannot also be in `by`.")
  } else {
    by <- character(0)
  }

  meth <- table_axis_opt(method, "`method`", c("linear", "constant"), "linear")
  cont <- table_axis_opt(continuity, "`continuity`", c("right", "left"), "right")
  extr <- table_axis_opt(extrapolate, "`extrapolate`", c("clamp", "zero", "linear", "error"), "clamp")
  if (identical(missing_group, "error")) {
    has_missing_val <- FALSE; missing_val <- 0.0
  } else if (is.numeric(missing_group) && length(missing_group) == 1L && is.finite(missing_group)) {
    has_missing_val <- TRUE; missing_val <- as.numeric(missing_group)
  } else {
    sm_abort("`missing_group` must be \"error\" or a single finite number.")
  }

  grouped <- table_build_groups(data, by)
  packed <- .sm_table_pack_rows(
    grouped$row_order, grouped$group_starts, grouped$group_ends, grouped$pack_labels,
    t_col_vals, d_col_vals, vals, has_t, has_d, has_by, has_t_offset,
    meth[["t"]], meth[["d"]], cont[["t"]], cont[["d"]], extr[["t"]], extr[["d"]],
    has_missing_val, missing_val
  )
  meta <- list(
    value_col = value, t_col = t, d_col = d, by = by, t_offset = t_offset,
    has_t = has_t, has_d = has_d, has_by = has_by, has_t_offset = has_t_offset,
    method = meth, continuity = cont, extrapolate = extr,
    has_missing_val = has_missing_val, missing_val = missing_val,
    n_groups = grouped$n_groups, by_types = grouped$by_types, by_levels = grouped$by_levels,
    key_cols = grouped$key_cols, cardinalities = grouped$cardinalities, group_labels = grouped$group_labels
  )
  native <- list(
    table = TRUE, data = c(by, if (has_t_offset) t_offset),
    params = ".table", values = list(.table = packed),
    uses_t = has_t, uses_d = has_d, table_meta = meta
  )
  spec <- spec_of_leaf(new_leaf(native = native, label = "sm_table()"))
  class(spec) <- c("sm_table", "sm_spec")
  spec
}

#' Evaluate an `sm_table` directly in R
#'
#' Evaluates a packed [sm_table()] object directly via the same C++ engine used
#' by [solve_model()]. Useful for inspecting curves, plotting, and checking
#' interpolation values against reference calculations before solving.
#'
#' @param object An `sm_table` object created by [sm_table()].
#' @param newdata Optional `data.frame` supplying `by` columns, `t_offset` (if
#'   used), and optionally `t` and/or `d`.
#' @param t Optional numeric vector of time coordinates. Overrides any time
#'   column in `newdata`.
#' @param d Optional numeric vector of duration coordinates. Overrides any
#'   duration column in `newdata`.
#' @param data Alias for `newdata` when supplying `by` / `t_offset` rows
#'   alongside explicit `t` or `d` vectors.
#' @param threads Optional thread count (default `sm_threads_available()`).
#' @param ... Unused; included for S3 generic compatibility.
#' @return A numeric vector of interpolated values.
#' @examples
#' df <- data.frame(t = c(0, 1, 3), value = c(0.1, 0.2, 0.5))
#' tbl <- sm_table(df, t = "t", method = "linear")
#' predict(tbl, t = c(0, 0.5, 2, 3))
#' @export
predict.sm_table <- function(object, newdata = NULL, t = NULL, d = NULL, data = NULL, threads = NULL, ...) {
  nat <- object$terms[[1L]][[1L]]$native
  meta <- nat$table_meta
  packed <- nat$values[[".table"]]
  if (!is.null(newdata) && !is.null(data)) sm_abort("Supply either `newdata` or `data`, not both.")
  src <- newdata %||% data
  if (!is.null(src) && !is.data.frame(src)) sm_abort("`newdata` must be a data.frame.")

  t_vec <- table_predict_axis(t, src, meta$has_t, "t", meta$t_col, meta$t_offset)
  d_vec <- table_predict_axis(d, src, meta$has_d, "d", meta$d_col, NULL)
  n_src <- if (is.null(src)) 0L else nrow(src)
  lens <- c(if (n_src > 0L) n_src, if (!is.null(t_vec)) length(t_vec), if (!is.null(d_vec)) length(d_vec))
  n_pts <- if (!length(lens)) {
    if (meta$has_by || meta$has_t_offset) sm_abort("`newdata` is required when `sm_table()` uses `by` or `t_offset`.")
    1L
  } else {
    mx <- max(lens)
    if (any(lens != 1L & lens != mx)) sm_abort("Incompatible input lengths in predict.sm_table(): ", paste(lens, collapse = ", "), ".")
    as.integer(mx)
  }
  if (n_pts == 0L || (!is.null(src) && n_src == 0L && (meta$has_by || meta$has_t_offset))) {
    if (n_pts > 1L) sm_abort("`newdata` has no rows, but `t` or `d` has ", n_pts, " values.")
    return(numeric(0))
  }
  if (!is.null(t_vec) && length(t_vec) == 1L && n_pts > 1L) t_vec <- rep(t_vec, n_pts)
  if (!is.null(d_vec) && length(d_vec) == 1L && n_pts > 1L) d_vec <- rep(d_vec, n_pts)

  group_id <- NULL; t_off <- NULL
  if (meta$has_by || meta$has_t_offset) {
    if (is.null(src)) sm_abort("`newdata` must supply required columns: ", paste(nat$data, collapse = ", "), ".")
    if (meta$has_by) {
      group_id <- table_resolve_groups(meta, src, n_src, "predict.sm_table()")
      if (n_src == 1L && n_pts > 1L) group_id <- rep(group_id, n_pts)
    }
    if (meta$has_t_offset) {
      t_off <- table_resolve_offset(meta, src, n_src, "predict.sm_table()")
      if (n_src == 1L && n_pts > 1L) t_off <- rep(t_off, n_pts)
    }
  }

  out <- .sm_table_eval(packed, group_id, t_vec, d_vec, t_off, n_pts, resolve_threads(threads))
  for (axis in list(t_vec, d_vec)) if (anyNA(axis)) out[is.na(axis) & !is.nan(axis)] <- NA_real_

  if ((meta$has_t && meta$extrapolate[["t"]] == "error") || (meta$has_d && meta$extrapolate[["d"]] == "error")) {
    bad <- which(!is.finite(out))
    if (length(bad)) {
      fin_in <- rep(TRUE, length(bad))
      if (!is.null(t_vec)) fin_in <- fin_in & is.finite(t_vec[bad])
      if (!is.null(d_vec)) fin_in <- fin_in & is.finite(d_vec[bad])
      oor <- bad[fin_in]
      if (length(oor)) sm_abort("sm_table(): query point ", oor[1L], " is outside the table range with extrapolate = \"error\".")
    }
  }
  out
}

#' @export
print.sm_table <- function(x, ...) {
  meta <- x$terms[[1L]][[1L]]$native$table_meta
  axes <- c(
    if (meta$has_t) if (meta$has_t_offset) paste0("t (", meta$t_offset, " + t)") else "t",
    if (meta$has_d) "d"
  )
  axis_txt <- if (length(axes)) paste(axes, collapse = ", ") else "constant"
  grp_txt <- if (meta$has_by) sprintf("%d group(s) by (%s)", meta$n_groups, paste(meta$by, collapse = ", ")) else "1 group"
  cat("<sm_table> axes: ", axis_txt, " | ", grp_txt, "\n", sep = "")
  for (ax in c("t", "d")) {
    if (isTRUE(meta[[paste0("has_", ax)]])) {
      cat("  ", ax, ": method=", meta$method[[ax]], ", continuity=", meta$continuity[[ax]], ", extrapolate=", meta$extrapolate[[ax]], "\n", sep = "")
    }
  }
  if (!is.null(meta$accuracy)) {
    cat(sprintf("  accuracy (%d midpoints): max abs err = %.3g, max rel err = %.3g\n",
                meta$accuracy$n, meta$accuracy$max_abs_err, meta$accuracy$max_rel_err))
  }
  invisible(x)
}

# ---- internal helpers for sm_table() ----------------------------------------

table_num_col <- function(v, what) {
  if (!is.numeric(v)) sm_abort(what, " must be numeric.")
  out <- as.numeric(v)
  if (anyNA(out) || !all(is.finite(out))) sm_abort(what, " must contain only finite non-missing numbers.")
  out
}

table_axis_opt <- function(x, what, choices, default) {
  if (!is.character(x) || !length(x) || anyNA(x)) sm_abort(what, " must be a character vector.")
  nms <- names(x)
  if (length(x) == 1L && is.null(nms)) {
    if (!x %in% choices) sm_abort(what, " must be one of: ", paste(choices, collapse = ", "), ".")
    return(c(t = x, d = x))
  }
  if (is.null(nms) || any(!nms %in% c("t", "d")) || anyDuplicated(nms) > 0L) {
    sm_abort(what, " must be one string or a named vector with names 't' and/or 'd'.")
  }
  if (length(setdiff(unname(x), choices))) sm_abort(what, " must contain only: ", paste(choices, collapse = ", "), ".")
  out <- c(t = default, d = default)
  out[nms] <- unname(x)
  out
}

table_col_kind <- function(v, col_name) {
  if (is.character(v) || is.factor(v)) return("character")
  if (is.numeric(v)) return("numeric")
  if (is.logical(v)) return("logical")
  sm_abort("`by` column '", col_name, "' must be character, factor, numeric, integer, or logical.")
}

table_coerce_by <- function(v, kind, col_name, label) {
  if (kind == "character") {
    if (!is.character(v) && !is.factor(v)) sm_abort(label, ": column '", col_name, "' must be character or factor.")
    return(as.character(v))
  }
  if (kind == "numeric") {
    if (!is.numeric(v)) sm_abort(label, ": column '", col_name, "' must be numeric.")
    return(as.numeric(v))
  }
  if (!is.logical(v)) sm_abort(label, ": column '", col_name, "' must be logical.")
  as.logical(v)
}

table_build_groups <- function(data, by) {
  n_rows <- nrow(data)
  if (!length(by)) {
    return(list(
      row_order = seq.int(0L, n_rows - 1L), group_starts = 0L, group_ends = as.integer(n_rows),
      n_groups = 1L, by_types = character(0), by_levels = list(), key_cols = list(),
      cardinalities = integer(0), group_labels = "all", pack_labels = "table"
    ))
  }
  n_by <- length(by)
  by_types <- character(n_by); by_levels <- vector("list", n_by)
  row_codes <- vector("list", n_by); cards <- integer(n_by)
  for (j in seq_len(n_by)) {
    nm <- by[j]; raw <- data[[nm]]
    if (anyNA(raw)) sm_abort("`by` column '", nm, "' in `data` cannot contain NA.")
    kind <- table_col_kind(raw, nm)
    by_types[j] <- kind
    coerced <- table_coerce_by(raw, kind, nm, "sm_table()")
    if (kind == "numeric" && !all(is.finite(coerced))) sm_abort("`by` column '", nm, "' in `data` must contain only finite numbers.")
    lvls <- sort(unique(coerced))
    by_levels[[j]] <- lvls; cards[j] <- length(lvls); row_codes[[j]] <- match(coerced, lvls) - 1L
  }
  grouped <- .sm_table_group_rows(row_codes, cards, n_rows)
  key_cols <- grouped$key_cols
  n_groups <- length(grouped$group_starts)
  group_labels <- vapply(seq_len(n_groups), function(g) {
    paste(vapply(seq_len(n_by), function(j) paste0(by[j], "=", as.character(by_levels[[j]][key_cols[[j]][g] + 1L])), ""), collapse = ", ")
  }, "")
  list(
    row_order = grouped$row_order, group_starts = grouped$group_starts, group_ends = grouped$group_ends,
    n_groups = n_groups, by_types = by_types, by_levels = by_levels, key_cols = key_cols,
    cardinalities = cards, group_labels = group_labels, pack_labels = paste0("group (", group_labels, ")")
  )
}

table_predict_axis <- function(explicit, src, active, axis_name, col_name, offset_name = NULL) {
  if (!active) {
    if (!is.null(explicit)) sm_abort("sm_table() does not depend on `", axis_name, "`.")
    return(NULL)
  }
  if (!is.null(explicit)) {
    if (!is.numeric(explicit)) sm_abort("`", axis_name, "` must be numeric.")
    return(as.numeric(explicit))
  }
  if (is.null(src)) sm_abort("Supply `", axis_name, "` or include it in `newdata`.")
  nms <- names(src)
  pick <- if (axis_name %in% nms) axis_name else if (!is.null(col_name) && !identical(col_name, offset_name) && col_name %in% nms) col_name
  if (is.null(pick)) {
    if (!is.null(offset_name) && identical(col_name, offset_name)) {
      sm_abort("Supply `", axis_name, "` (solver time) because `t_offset` shares column name '", offset_name, "'.")
    }
    sm_abort("Supply `", axis_name, "` or include column '", col_name, "' in `newdata`.")
  }
  v <- src[[pick]]
  if (!is.numeric(v)) sm_abort("Column '", pick, "' in `newdata` must be numeric.")
  as.numeric(v)
}

table_resolve_groups <- function(meta, data, n_rows, label) {
  by <- meta$by; n_by <- length(by)
  miss <- setdiff(by, names(data))
  if (length(miss)) sm_abort(label, ": '", miss[1L], "' is not a data column.")
  if (n_by == 1L) {
    gid <- match(table_coerce_by(data[[by[1L]]], meta$by_types[1L], by[1L], label), meta$by_levels[[1L]]) - 1L
    gid[is.na(gid)] <- -1L
  } else {
    q_cols <- lapply(seq_len(n_by), function(j) {
      code <- match(table_coerce_by(data[[by[j]]], meta$by_types[j], by[j], label), meta$by_levels[[j]]) - 1L
      code[is.na(code)] <- -1L
      as.integer(code)
    })
    gid <- .sm_table_match_groups(q_cols, meta$key_cols, meta$cardinalities, n_rows, meta$n_groups)
  }
  if (!meta$has_missing_val) {
    bad <- which(gid < 0L)
    if (length(bad)) {
      i <- bad[1L]
      desc <- vapply(by, function(nm) paste0(nm, "=", as.character(data[[nm]][i])), "")
      sm_abort(label, ": individual ", i, " has unknown group (", paste(desc, collapse = ", "), ").")
    }
  }
  as.integer(gid)
}

table_resolve_offset <- function(meta, data, n_rows, label) {
  nm <- meta$t_offset
  if (!nm %in% names(data)) sm_abort(label, ": '", nm, "' is not a data column.")
  v <- data[[nm]]
  if (!is.numeric(v)) sm_abort(label, ": data column '", nm, "' must be numeric.")
  out <- as.numeric(v)
  if (length(out) != n_rows) sm_abort(label, ": data column '", nm, "' has unexpected length.")
  if (anyNA(out) || !all(is.finite(out))) sm_abort(label, ": data column '", nm, "' contains NA or non-finite values.")
  out
}

table_block <- function(nat, data, individuals, label, cache = NULL, uid = NULL) {
  meta <- nat$table_meta
  cols <- list()
  if (meta$has_by) cols[[length(cols) + 1L]] <- as.numeric(table_resolve_groups(meta, data, individuals, label))
  if (meta$has_t_offset) cols[[length(cols) + 1L]] <- table_resolve_offset(meta, data, individuals, label)
  table <- nat$values[[".table"]]
  share <- !is.null(cache) && !is.null(uid) && length(table) >= .shared_parameter_min
  key <- if (share) paste0("table_par:", uid)
  par <- if (share) cache[[key]]
  packed <- .sm_native_pack_block(
    cols, as.integer(individuals), FALSE,
    if (is.null(par)) list(table) else list(),
    engine_const()$par_layout[["raw"]], NULL
  )
  if (share && is.null(par)) cache[[key]] <- packed$par
  list(x = packed$x, par = par %||% packed$par, nx = length(cols))
}
