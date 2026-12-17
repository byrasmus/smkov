# Fast low-memory C++ prediction for sm_glm objects.
#
# When smkov is loaded, predict(fit, newdata, ...) dispatches here and streams
# predictions directly from raw columns without ever allocating an N x P
# model.matrix(). When smkov is not loaded, the object's class c("sm_glm",
# "glm", "lm") falls through cleanly to stats::predict.glm().

#' Fast low-memory predictions from an `sm_glm` object
#'
#' Computes predictions and optional standard errors from an [sm_glm()] fit, or
#' from a [stats::glm()] fit converted with [as_sm_glm()], on
#' `newdata` without materialising an \eqn{N \times P} design matrix, using
#' SIMD + OpenMP C++ streaming. Matches [stats::predict.glm()] across
#' `type = c("link", "response", "terms")`, `se.fit = TRUE`, `offset`, and
#' `na.action`.
#'
#' @param object An `sm_glm` object from [sm_glm()] or [as_sm_glm()].
#' @param newdata Optional `data.frame` in which to evaluate predictors. If
#'   omitted, returns training predictions when `keep_fitted = TRUE` was used.
#'   A zero-row data frame returns zero predictions. Infinite predictors and
#'   offsets raise an error.
#' @param type Scale of predictions: `"link"` (default, matching
#'   [stats::predict.glm()]), `"response"`, or `"terms"`.
#' @param se.fit Logical; if `TRUE`, also return pointwise standard errors.
#' @param dispersion Optional dispersion override for `se.fit = TRUE`.
#' @param terms Term names or positive whole-number positions when `type = "terms"`.
#' @param na.action Function determining how missing values in `newdata` are
#'   handled (default [stats::na.pass()]).
#' @param threads Number of CPU threads (default `NULL` uses `smkov.threads`
#'   option or all available cores).
#' @param ... Unused; included for S3 generic compatibility.
#' @return A numeric vector (or matrix for `type = "terms"`), or a list with
#'   `fit`, `se.fit`, and `residual.scale` when `se.fit = TRUE`.
#' @seealso [as_sm_glm()] for fits from [stats::glm()]
#' @export
predict.sm_glm <- function(
  object,
  newdata = NULL,
  type = c("link", "response", "terms"),
  se.fit = FALSE, # nolint: object_name_linter. Matches stats::predict.glm().
  dispersion = NULL,
  terms = NULL,
  na.action = stats::na.pass, # nolint: object_name_linter. Matches stats::predict.glm().
  threads = NULL,
  ...
) {
  type <- match.arg(type)
  check_flag(se.fit, "`se.fit`")
  spec <- object$sm_glm_spec
  if (is.null(newdata)) {
    return(glm_predict_training(object, type, se.fit, dispersion, terms, threads))
  }
  if (is.null(spec)) {
    return(stats::predict.glm(
      object, newdata = newdata, type = type, se.fit = se.fit,
      dispersion = dispersion, terms = terms, na.action = na.action, ...
    ))
  }
  call_offset <- if (!is.null(object$call$offset)) list(expr = object$call$offset, env = parent.frame())
  glm_predict_rows(object, spec, newdata, type, se.fit, dispersion, terms, na.action, threads, call_offset)
}

glm_drops_missing_rows <- function(na_fn, n_valid, n_raw) {
  if (is.null(na_fn) || identical(na_fn, stats::na.pass)) return(FALSE)
  if (identical(na_fn, stats::na.omit) || identical(na_fn, stats::na.exclude)) return(TRUE)
  kept <- na_fn(data.frame(x = rep(c(1, NA), c(n_valid, n_raw - n_valid))))
  if (!is.data.frame(kept) || !nrow(kept) %in% c(n_valid, n_raw)) {
    sm_abort("`na.action` must keep or drop all rows with missing values.")
  }
  nrow(kept) == n_valid
}

glm_scatter_pred <- function(x, built, rn, has_na, drop_na, col_names = NULL) {
  if (is.null(col_names)) {
    if (!has_na) { names(x) <- rn; return(x) }
    if (drop_na) { names(x) <- rn[built$valid_idx]; return(x) }
    full <- rep(NA_real_, built$n_raw)
    full[built$valid_idx] <- x
    names(full) <- rn
    return(full)
  }
  if (!has_na) { dimnames(x) <- list(rn, col_names); return(x) }
  if (drop_na) { dimnames(x) <- list(rn[built$valid_idx], col_names); return(x) }
  full <- matrix(NA_real_, nrow = built$n_raw, ncol = length(col_names), dimnames = list(rn, col_names))
  full[built$valid_idx, ] <- x
  full
}

glm_predict_rows <- function(object, spec, newdata, type, se_fit, dispersion, terms, na_action, threads, call_offset) {
  if (object$rank < length(object$coefficients)) {
    warning("prediction from rank-deficient fit; attr(*, \"non-estim\") has doubtful cases", call. = FALSE)
  }
  n_threads <- resolve_threads(threads)
  env <- environment(object$terms) %||% parent.frame()
  built <- glm_build_design_predict(spec, newdata, env, attr(object$terms, "dataClasses"), threads = n_threads, call_offset = call_offset)
  disp <- glm_dispersion(object, dispersion)
  rn <- rownames(newdata)

  na_fn <- if (is.character(na_action)) get(na_action, mode = "function") else na_action
  has_na <- built$n_valid < built$n_raw
  if (has_na && identical(na_fn, stats::na.fail)) {
    sm_abort("Missing values in `newdata` (`na.action = na.fail`).")
  }
  drop_na <- has_na && glm_drops_missing_rows(na_fn, built$n_valid, built$n_raw)

  r_mat <- if (se_fit) object$qr$qr else NULL
  piv <- if (se_fit) object$qr$pivot else NULL

  if (identical(type, "terms")) {
    all_labels <- spec$term_labels
    sel_idx <- glm_prediction_term_indices(terms, all_labels)
    sel_labels <- all_labels[sel_idx]
    if (!isTRUE(spec$has_intercept)) {
      spec$col_means <- numeric(spec$n_cols)
    } else if (is.null(spec$col_means)) {
      sm_abort(
        "`type = \"terms\"` needs the column means of the model matrix, and the fit given to ",
        "as_sm_glm() had no model frame. Fit with `model = TRUE`."
      )
    }
    const_val <- sum(ifelse(is.na(object$coefficients), 0.0, object$coefficients) * spec$col_means)
    if (built$n_valid == 0L || !length(sel_idx)) {
      rows <- if (drop_na) rn[built$valid_idx] else rn
      fit <- matrix(NA_real_, length(rows), length(sel_idx), dimnames = list(rows, sel_labels))
      attr(fit, "constant") <- const_val
      if (!se_fit) return(fit)
      se <- fit; attr(se, "constant") <- NULL
      return(list(fit = fit, se.fit = se, residual.scale = sqrt(disp)))
    }
    raw <- .sm_glm_predict_terms_cpp(
      blocks_r = built$blocks, n_rows_d = as.numeric(built$n_valid),
      n_cols = as.integer(spec$n_cols), n_terms = as.integer(spec$n_terms),
      has_intercept = spec$has_intercept, intercept_col = as.integer(spec$intercept_col),
      beta_r = as.numeric(object$coefficients), col_means_r = as.numeric(spec$col_means),
      term_indices_r = sel_idx, r_mat_sexp = r_mat, pivot_sexp = piv,
      rank = as.integer(object$rank), dispersion = as.numeric(disp), want_se = se_fit, threads = n_threads
    )
    fit_m <- glm_scatter_pred(if (se_fit) raw$fit else raw, built, rn, has_na, drop_na, sel_labels)
    attr(fit_m, "constant") <- const_val
    if (!se_fit) return(fit_m)
    return(list(fit = fit_m, se.fit = glm_scatter_pred(raw$se.fit, built, rn, has_na, drop_na, sel_labels), residual.scale = sqrt(disp)))
  }

  if (built$n_valid == 0L) {
    out_n <- if (drop_na) 0L else built$n_raw
    fit_v <- rep(NA_real_, out_n)
    if (out_n > 0L) names(fit_v) <- rn
    if (!se_fit) return(fit_v)
    return(list(fit = fit_v, se.fit = fit_v, residual.scale = sqrt(disp)))
  }
  raw <- .sm_glm_predict_cpp(
    blocks_r = built$blocks, n_rows_d = as.numeric(built$n_valid),
    n_cols = as.integer(spec$n_cols), n_terms = as.integer(spec$n_terms),
    has_intercept = spec$has_intercept, intercept_col = as.integer(spec$intercept_col),
    beta_r = as.numeric(object$coefficients), offset_sexp = built$offset,
    family_r = spec$family_spec, response_scale = identical(type, "response"),
    r_mat_sexp = r_mat, pivot_sexp = piv,
    rank = as.integer(object$rank), dispersion = as.numeric(disp), want_se = se_fit, threads = n_threads
  )
  if (!se_fit) return(glm_scatter_pred(raw, built, rn, has_na, drop_na))
  list(
    fit = glm_scatter_pred(raw$fit, built, rn, has_na, drop_na),
    se.fit = glm_scatter_pred(raw$se.fit, built, rn, has_na, drop_na),
    residual.scale = sqrt(disp)
  )
}

glm_predict_training <- function(object, type, se_fit, dispersion, terms, threads) {
  if (!length(object$linear.predictors)) {
    sm_abort(
      "predict.sm_glm() without `newdata` requires `keep_fitted = TRUE` during sm_glm(). ",
      "Pass `newdata` explicitly or refit with `keep_fitted = TRUE`."
    )
  }
  if (se_fit || identical(type, "terms")) {
    if (!is.null(object$model)) {
      spec <- object$sm_glm_spec
      spec$predvars <- as.call(c(quote(list), lapply(spec$var_names, as.name)))
      off <- if (!is.null(object$model[["(offset)"]])) list(expr = as.name("(offset)"), env = emptyenv())
      out <- glm_predict_rows(object, spec, object$model, type, se_fit, dispersion, terms, stats::na.pass, threads, off)
      dropped <- attr(object$model, "na.action")
      if (!se_fit) return(stats::napredict(dropped, out))
      out$fit <- stats::napredict(dropped, out$fit)
      out$se.fit <- stats::napredict(dropped, out$se.fit)
      return(out)
    }
    sm_abort("predict.sm_glm() with `se.fit = TRUE` or `type = 'terms'` requires `newdata` (or refit with `model = TRUE`).")
  }
  values <- if (identical(type, "response")) object$fitted.values else object$linear.predictors
  stats::napredict(object$na.action, values)
}

glm_prediction_term_indices <- function(terms_arg, all_labels) {
  if (is.null(terms_arg)) return(seq_along(all_labels))
  if (is.character(terms_arg)) {
    indices <- match(terms_arg, all_labels)
    if (anyNA(indices)) sm_abort("Unknown term '", terms_arg[which(is.na(indices))[1L]], "' in `terms`.")
    return(indices)
  }
  if (!is.numeric(terms_arg) || any(!is.finite(terms_arg)) || any(terms_arg < 1 | terms_arg > length(all_labels) | terms_arg != trunc(terms_arg))) {
    sm_abort("`terms` must contain term names or positive whole-number term positions.")
  }
  as.integer(terms_arg)
}
