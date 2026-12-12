#' Tabulate any fitted model or predict function into an `sm_table`
#'
#' Evaluates an arbitrary fitted model (such as [stats::glm()], [stats::lm()],
#' `mgcv::gam()` or `ranger::ranger()`) or any custom
#' `function(newdata, ...)` once on a grid of
#' grouping values and `(t, d)` knots, and packs the result into a fast
#' [sm_table()] that runs natively in C++ on CPU and OpenCL GPU with zero
#' callbacks during [solve_model()].
#'
#' When `verify = TRUE` (or a positive integer), deterministic interior
#' midpoints between knots are also evaluated on the original `model` and
#' compared to the packed table, attaching the error summary (`max_abs_err`,
#' `max_rel_err`, `rmse`) so you can immediately see whether the knot grid is
#' fine enough.
#'
#' @param model Either a fitted model object with a `predict()` method, or a
#'   function taking a `data.frame` of grid points (`function(newdata, ...)`)
#'   and returning a numeric vector of predictions.
#' @param t Optional numeric vector of time (or attained-age) knots.
#' @param d Optional numeric vector of duration knots.
#' @param by Optional grouping specification: either a named list of unique
#'   values per grouping column (expanded as a Cartesian product, preserving
#'   factor levels), or a `data.frame` of grouping columns (deduplicated with
#'   `unique()`, evaluating only combinations present in the portfolio).
#' @param t_offset Optional portfolio column name added to solver `t` before
#'   lookup (for example `t_offset = "age"` for attained age `age + t`).
#'   Requires `t`.
#' @param t_col Column name used for the `t` axis in the `newdata` passed to
#'   `model`. Defaults to `t_offset` when `t_offset` is set, otherwise `"t"`.
#' @param d_col Column name used for the `d` axis in the `newdata` passed to
#'   `model`. Defaults to `"d"`.
#' @param constants Optional named list of scalar constants appended as fixed
#'   columns to `newdata` before calling `model` (for example
#'   `list(exposure = 1)` for a Poisson GLM with an exposure offset).
#' @param type Passed as `type` to `stats::predict()` when `model` is not a
#'   function (default `"response"`). Set to `NULL` to omit `type`.
#' @param ... Additional arguments passed to `stats::predict()` or `model()`.
#' @param method,continuity,missing_group Passed to [sm_table()].
#' @param extrapolate Boundary handling outside `[min(knot), max(knot)]`.
#'   Defaults to `"error"` (fail closed if a portfolio queries outside the
#'   tabulated grid); pass `"clamp"`, `"zero"`, or `"linear"` to opt in to
#'   extrapolation.
#' @param clamp_nonneg If `TRUE`, negative predictions are clamped at `0`
#'   (useful for transition intensities; default `FALSE` so negative cashflows
#'   are preserved; [solve_model()] treats a negative hazard as zero).
#' @param verify Logical or positive integer (default `TRUE`, checking up to
#'   200 deterministic interior midpoints and verifying model determinism on a
#'   repeat probe). When enabled, checks interpolation error against `model`
#'   and stores the summary on the returned `sm_table`.
#' @param tol Optional positive error threshold (default `NULL`). When set,
#'   requires `verify` to be enabled and aborts if any verified midpoint has
#'   both absolute error and relative error exceeding `tol`.
#' @return An object of class `c("sm_table", "sm_spec")`, usable directly in
#'   [build_model()], [cashflows()], [sm_product()], [sm_sum()], and
#'   [predict()].
#' @seealso [sm_table()], [sm_table_check()], [predict.sm_table()],
#'   [intensity_from_model()]
#' @examples
#' set.seed(1)
#' train <- data.frame(
#'   sex = factor(sample(c("F", "M"), 400, TRUE)),
#'   age = runif(400, 30, 70),
#'   exposure = 1
#' )
#' rate_true <- 0.002 * exp(0.06 * (train$age - 30)) * ifelse(train$sex == "M", 1.3, 1.0)
#' train$events <- stats::rpois(400, rate_true)
#' fit <- stats::glm(events ~ age + sex + offset(log(exposure)),
#'                   family = stats::poisson(), data = train)
#'
#' mu <- sm_table_from_model(
#'   fit,
#'   t = seq(30, 75, by = 2.5),
#'   by = list(sex = factor(c("F", "M"), levels = levels(train$sex))),
#'   t_offset = "age",
#'   constants = list(exposure = 1),
#'   clamp_nonneg = TRUE,
#'   tol = 1e-2
#' )
#' mu
#'
#' old <- options(smkov.kernel = "generic")
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = mu))
#' res <- solve_model(m, "alive", horizon = 5, steps_per_unit = 12,
#'                    data = data.frame(sex = c("F", "M"), age = c(40, 50)),
#'                    record_interval = 5, threads = 1)
#' res$probability[, , "alive"]
#' options(old)
#' @export
sm_table_from_model <- function(
  model,
  t = NULL,
  d = NULL,
  by = NULL,
  t_offset = NULL,
  t_col = NULL,
  d_col = NULL,
  constants = NULL,
  type = "response",
  ...,
  method = "linear",
  continuity = "right",
  extrapolate = "error",
  missing_group = "error",
  clamp_nonneg = FALSE,
  verify = TRUE,
  tol = NULL
) {
  check_flag(clamp_nonneg, "`clamp_nonneg`")
  verify_n <- parse_verify_count(verify)
  if (!is.null(tol)) {
    if (!is.numeric(tol) || length(tol) != 1L || !is.finite(tol) || tol <= 0) {
      sm_abort("`tol` must be NULL or a single positive finite number.")
    }
    if (verify_n < 1L) {
      sm_abort("`tol` requires `verify` to be TRUE or a positive integer.")
    }
  }
  dots <- list(...)

  has_t <- !is.null(t)
  has_d <- !is.null(d)
  t_knots <- if (has_t) {
    table_clean_knots(t, "`t`")
  }
  d_knots <- if (has_d) {
    table_clean_knots(d, "`d`")
  }
  if (!is.null(t_offset)) {
    check_name(t_offset, "`t_offset`")
    if (!has_t) {
      sm_abort("`t_offset` requires `t` knots to be supplied.")
    }
  }

  t_name <- if (has_t) {
    nm <- t_col %||% t_offset %||% "t"
    check_name(nm, "`t_col`")
    nm
  }
  d_name <- if (has_d) {
    nm <- d_col %||% "d"
    check_name(nm, "`d_col`")
    nm
  }
  if (has_t && has_d && identical(t_name, d_name)) {
    sm_abort("`t_col` and `d_col` must be different column names.")
  }

  by_df <- table_expand_by(by)
  by_names <- if (is.null(by_df)) {
    character(0)
  } else {
    names(by_df)
  }
  if (has_t && t_name %in% by_names) {
    sm_abort("`t_col` ('", t_name, "') cannot also be in `by`.")
  }
  if (has_d && d_name %in% by_names) {
    sm_abort("`d_col` ('", d_name, "') cannot also be in `by`.")
  }
  const_list <- table_check_constants(constants, c(by_names, t_name, d_name))

  grid_df <- table_build_grid(by_df, t_knots, d_knots, t_name, d_name)
  pred_df <- table_attach_constants(grid_df, const_list)
  vals <- table_call_model(model, pred_df, type, dots, clamp_nonneg, "sm_table_from_model()")

  val_col <- ".sm_value"
  while (val_col %in% names(grid_df)) {
    val_col <- paste0(val_col, "_")
  }
  grid_df[[val_col]] <- vals

  tbl <- sm_table(
    grid_df,
    value = val_col,
    t = t_name,
    d = d_name,
    by = if (length(by_names)) {
      by_names
    },
    t_offset = t_offset,
    method = method,
    continuity = continuity,
    extrapolate = extrapolate,
    missing_group = missing_group
  )

  # Keep model column schema for print() and sm_table_check().
  meta <- tbl$terms[[1L]][[1L]]$native$table_meta
  meta$model_schema <- list(
    t_knots = t_knots,
    d_knots = d_knots,
    by_df = by_df,
    t_name = t_name,
    d_name = d_name,
    constants = const_list,
    clamp_nonneg = clamp_nonneg
  )
  if (verify_n > 0L) {
    # Fail closed on non-deterministic or stateful predict functions.
    probe1 <- table_call_model(
      model,
      pred_df[1L, , drop = FALSE],
      type,
      dots,
      clamp_nonneg,
      "sm_table_from_model()"
    )
    if (abs(probe1[1L] - vals[1L]) > engine_const("probe_rel_tol") * max(1.0, abs(vals[1L]))) {
      sm_abort(
        "sm_table_from_model(): `model` is non-deterministic ",
        "(repeated evaluation on row 1 gave ",
        format(vals[1L]),
        " and ",
        format(probe1[1L]),
        ")."
      )
    }
    chk <- table_verify_midpoints(tbl, meta, model, type, dots, clamp_nonneg, verify_n)
    if (!is.null(chk)) {
      meta$accuracy <- chk
      if (!is.null(tol) && chk$max_combined_err > tol) {
        sm_abort(
          "sm_table_from_model(): midpoint interpolation error exceeds `tol` = ",
          format(tol),
          " (max abs err = ",
          format(chk$max_abs_err, digits = 3L),
          ", max rel err = ",
          format(chk$max_rel_err, digits = 3L),
          "). Supply denser knots or increase `tol`."
        )
      }
    }
  }
  tbl$terms[[1L]][[1L]]$native$table_meta <- meta
  tbl
}

#' Check interpolation accuracy of an `sm_table` against a reference model
#'
#' Evaluates both an [sm_table()] and a reference `model` (a fitted model with
#' `predict()` or a `function(newdata, ...)`) on `newdata` or on deterministic
#' interior midpoints between the table's knots, and returns elementwise error
#' diagnostics.
#'
#' @param table An `sm_table` object (typically from [sm_table_from_model()] or
#'   [sm_table()]).
#' @param model A fitted model with a `predict()` method or a
#'   `function(newdata, ...)`.
#' @param newdata Optional `data.frame` of test points. When `NULL`, uses
#'   deterministic interior midpoints between the table's knots (requires a
#'   table built by [sm_table_from_model()]).
#' @param n Maximum number of interior midpoints to evaluate when `newdata` is
#'   `NULL` (default `200L`).
#' @param constants Optional named list of scalar constants appended to
#'   `newdata` when calling `model` (defaults to any `constants` saved on
#'   `table`).
#' @param type Passed as `type` to `stats::predict()` when `model` is not a
#'   function (default `"response"`). Set to `NULL` to omit `type`.
#' @param ... Additional arguments passed to `stats::predict()` or `model()`.
#' @param clamp_nonneg Logical; if `NULL` (default), inherits the setting saved
#'   by [sm_table_from_model()] (otherwise `FALSE`).
#' @return An object of class `sm_table_check` with fields `n`, `max_abs_err`,
#'   `max_rel_err`, `max_combined_err`, `rmse`, and `worst` (one-row `data.frame`
#'   at the largest absolute error). Relative error uses a minimum denominator
#'   of `1e-12`. The combined error is the largest of the per-point minima of
#'   absolute and relative error.
#' @seealso [sm_table_from_model()], [sm_table()], [predict.sm_table()]
#' @examples
#' fn <- function(df) 0.01 * exp(0.05 * df$t)
#' tbl <- sm_table_from_model(fn, t = seq(0, 10, by = 1), verify = FALSE)
#' sm_table_check(tbl, fn)
#' @export
sm_table_check <- function(
  table,
  model,
  newdata = NULL,
  n = 200L,
  constants = NULL,
  type = "response",
  ...,
  clamp_nonneg = NULL
) {
  if (!inherits(table, "sm_table")) {
    sm_abort("`table` must be an sm_table object.")
  }
  meta <- table$terms[[1L]][[1L]]$native$table_meta
  schema <- meta$model_schema
  clamp <- if (is.null(clamp_nonneg)) {
    isTRUE(schema$clamp_nonneg)
  } else {
    check_flag(clamp_nonneg, "`clamp_nonneg`")
    clamp_nonneg
  }
  dots <- list(...)

  if (is.null(newdata)) {
    if (is.null(schema)) {
      sm_abort("Supply `newdata` when checking a table created directly with sm_table().")
    }
    n_mid <- parse_verify_count(n)
    if (n_mid < 1L) {
      sm_abort("`n` must be a positive integer.")
    }
    if (!is.null(constants)) {
      meta$model_schema$constants <- table_check_constants(
        constants,
        c(meta$by, schema$t_name, schema$d_name)
      )
    }
    res <- table_verify_midpoints(table, meta, model, type, dots, clamp, n_mid)
    if (is.null(res)) {
      sm_abort("Table has no interior knot intervals to check; supply `newdata` directly.")
    }
    return(res)
  }

  if (!is.data.frame(newdata) || nrow(newdata) < 1L) {
    sm_abort("`newdata` must be a non-empty data.frame.")
  }
  const_use <- if (!is.null(constants)) {
    table_check_constants(constants, names(newdata))
  } else if (!is.null(schema$constants)) {
    schema$constants[setdiff(names(schema$constants), names(newdata))]
  }

  model_nd <- table_attach_constants(newdata, const_use)
  t_name <- if (!is.null(schema$t_name)) {
    schema$t_name
  } else {
    meta$t_col %||% "t"
  }
  tbl_t <- NULL
  if (meta$has_t && meta$has_t_offset) {
    if ("t" %in% names(newdata)) {
      if (identical(t_name, meta$t_offset)) {
        model_nd[[t_name]] <- as.numeric(newdata[[t_name]]) + as.numeric(newdata[["t"]])
      }
    } else if (meta$t_offset %in% names(newdata)) {
      tbl_t <- rep(0.0, nrow(newdata))
    }
  }
  got <- if (is.null(tbl_t)) {
    stats::predict(table, newdata)
  } else {
    stats::predict(table, newdata, t = tbl_t)
  }
  want <- table_call_model(model, model_nd, type, dots, clamp, "sm_table_check()")
  table_error_summary(newdata, got, want)
}

#' @export
print.sm_table_check <- function(x, ...) {
  cat(
    sprintf(
      "<sm_table_check> n = %d | max abs err = %.3g | max rel err = %.3g | rmse = %.3g\n",
      x$n,
      x$max_abs_err,
      x$max_rel_err,
      x$rmse
    )
  )
  if (!is.null(x$worst)) {
    cat("  worst point:\n")
    print(x$worst, row.names = FALSE)
  }
  invisible(x)
}
