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
    # Fallback to stats::predict.glm() if object lacks sm_glm_spec.
    return(stats::predict.glm(
      object,
      newdata = newdata,
      type = type,
      se.fit = se.fit,
      dispersion = dispersion,
      terms = terms,
      na.action = na.action,
      ...
    ))
  }

  call_offset <- if (!is.null(object$call$offset)) {
    list(expr = object$call$offset, env = parent.frame())
  }
  glm_predict_rows(
    object,
    spec,
    newdata,
    type,
    se.fit,
    dispersion,
    terms,
    na.action,
    threads,
    call_offset
  )
}

# Whether `na_fn` drops the rows with missing values. A function of the user is
# asked with a data frame that has as many complete and missing rows.
glm_drops_missing_rows <- function(na_fn, n_valid, n_raw) {
  if (is.null(na_fn) || identical(na_fn, stats::na.pass)) {
    return(FALSE)
  }
  if (identical(na_fn, stats::na.omit) || identical(na_fn, stats::na.exclude)) {
    return(TRUE)
  }
  kept <- na_fn(data.frame(x = rep(c(1, NA), c(n_valid, n_raw - n_valid))))
  if (!is.data.frame(kept) || !nrow(kept) %in% c(n_valid, n_raw)) {
    sm_abort("`na.action` must keep or drop all rows with missing values.")
  }
  nrow(kept) == n_valid
}

# Predictions on the rows of `newdata`, in which the expressions of
# `spec$predvars` and `call_offset` are evaluated.
glm_predict_rows <- function(
  object,
  spec,
  newdata,
  type,
  se_fit,
  dispersion,
  terms,
  na_action,
  threads,
  call_offset
) {
  if (object$rank < length(object$coefficients)) {
    warning(
      "prediction from rank-deficient fit; attr(*, \"non-estim\") has doubtful cases",
      call. = FALSE
    )
  }

  n_threads <- resolve_threads(threads)
  env <- environment(object$terms) %||% parent.frame()
  built <- glm_build_design_predict(
    spec,
    newdata,
    env,
    attr(object$terms, "dataClasses"),
    threads = n_threads,
    call_offset = call_offset
  )
  disp <- glm_dispersion(object, dispersion)
  rn <- rownames(newdata)

  na_fn <- na_action
  if (is.character(na_fn)) {
    na_fn <- get(na_fn, mode = "function")
  }
  has_na <- built$n_valid < built$n_raw
  if (has_na && identical(na_fn, stats::na.fail)) {
    sm_abort("Missing values in `newdata` (`na.action = na.fail`).")
  }
  drop_na <- has_na && glm_drops_missing_rows(na_fn, built$n_valid, built$n_raw)

  if (identical(type, "terms")) {
    return(glm_predict_terms_run(
      object = object,
      spec = spec,
      built = built,
      terms_arg = terms,
      se_fit = se_fit,
      disp = disp,
      n_threads = n_threads,
      rn = rn,
      has_na = has_na,
      drop_na = drop_na
    ))
  }

  glm_predict_values(object, spec, built, type, se_fit, disp, n_threads, rn, has_na, drop_na)
}

glm_predict_values <- function(
  object,
  spec,
  built,
  type,
  se_fit,
  disp,
  n_threads,
  rn,
  has_na,
  drop_na
) {
  if (built$n_valid == 0L) {
    out_n <- if (drop_na) {
      0L
    } else {
      built$n_raw
    }
    fit_v <- rep(NA_real_, out_n)
    if (out_n > 0L) {
      names(fit_v) <- rn
    }
    if (!se_fit) {
      return(fit_v)
    }
    return(list(fit = fit_v, se.fit = fit_v, residual.scale = sqrt(disp)))
  }

  raw <- .sm_glm_predict_cpp(
    blocks_r = built$blocks,
    n_rows_d = as.numeric(built$n_valid),
    n_cols = as.integer(spec$n_cols),
    n_terms = as.integer(spec$n_terms),
    has_intercept = spec$has_intercept,
    intercept_col = as.integer(spec$intercept_col),
    beta_r = as.numeric(object$coefficients),
    offset_sexp = built$offset,
    family_r = spec$family_spec,
    response_scale = identical(type, "response"),
    r_mat_sexp = if (se_fit) {
      object$qr$qr
    } else {
      NULL
    },
    pivot_sexp = if (se_fit) {
      object$qr$pivot
    } else {
      NULL
    },
    rank = as.integer(object$rank),
    dispersion = as.numeric(disp),
    want_se = se_fit,
    threads = n_threads
  )

  scatter_vec <- function(v) {
    if (!has_na) {
      names(v) <- rn
      return(v)
    }
    if (drop_na) {
      names(v) <- rn[built$valid_idx]
      return(v)
    }
    full <- rep(NA_real_, built$n_raw)
    full[built$valid_idx] <- v
    names(full) <- rn
    full
  }

  if (!se_fit) {
    return(scatter_vec(raw))
  }
  list(
    fit = scatter_vec(raw$fit),
    se.fit = scatter_vec(raw$se.fit),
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
      return(glm_predict_model_frame(object, type, se_fit, dispersion, terms, threads))
    }
    sm_abort(
      "predict.sm_glm() with `se.fit = TRUE` or `type = 'terms'` requires `newdata` ",
      "(or refit with `model = TRUE`)."
    )
  }
  values <- if (identical(type, "response")) {
    object$fitted.values
  } else {
    object$linear.predictors
  }
  stats::napredict(object$na.action, values)
}

# A model frame holds the evaluated variables under their names, for example
# the column `log(x)`, and the `offset` argument as `(offset)`. Its own
# `na.action` carries the names of the dropped rows.
glm_predict_model_frame <- function(object, type, se_fit, dispersion, terms, threads) {
  spec <- object$sm_glm_spec
  spec$predvars <- as.call(c(quote(list), lapply(spec$var_names, as.name)))
  out <- glm_predict_rows(
    object,
    spec,
    object$model,
    type,
    se_fit,
    dispersion,
    terms,
    stats::na.pass,
    threads,
    call_offset = if (!is.null(object$model[["(offset)"]])) {
      list(expr = as.name("(offset)"), env = emptyenv())
    }
  )
  dropped <- attr(object$model, "na.action")
  if (!se_fit) {
    return(stats::napredict(dropped, out))
  }
  out$fit <- stats::napredict(dropped, out$fit)
  out$se.fit <- stats::napredict(dropped, out$se.fit)
  out
}

glm_prediction_term_indices <- function(terms_arg, all_labels) {
  if (is.null(terms_arg)) {
    return(seq_along(all_labels))
  }
  if (is.character(terms_arg)) {
    indices <- match(terms_arg, all_labels)
    if (anyNA(indices)) {
      sm_abort("Unknown term '", terms_arg[which(is.na(indices))[1L]], "' in `terms`.")
    }
    return(indices)
  }
  if (
    !is.numeric(terms_arg) ||
      any(!is.finite(terms_arg)) ||
      any(terms_arg < 1 | terms_arg > length(all_labels) | terms_arg != trunc(terms_arg))
  ) {
    sm_abort("`terms` must contain term names or positive whole-number term positions.")
  }
  as.integer(terms_arg)
}

glm_predict_terms_run <- function(
  object,
  spec,
  built,
  terms_arg,
  se_fit,
  disp,
  n_threads,
  rn,
  has_na,
  drop_na
) {
  all_labels <- spec$term_labels
  sel_idx <- glm_prediction_term_indices(terms_arg, all_labels)
  sel_labels <- all_labels[sel_idx]

  # stats::predict.lm(..., type = "terms") centres the columns, and reports the
  # removed constant, only when the model has an intercept.
  if (!isTRUE(spec$has_intercept)) {
    spec$col_means <- numeric(spec$n_cols)
  } else if (is.null(spec$col_means)) {
    sm_abort(
      "`type = \"terms\"` needs the column means of the model matrix, and the fit given to ",
      "as_sm_glm() had no model frame. Fit with `model = TRUE`."
    )
  }
  beta_clean <- ifelse(is.na(object$coefficients), 0.0, object$coefficients)
  const_val <- sum(beta_clean * spec$col_means)
  if (built$n_valid == 0L || !length(sel_idx)) {
    rows <- if (drop_na) {
      rn[built$valid_idx]
    } else {
      rn
    }
    fit <- matrix(NA_real_, length(rows), length(sel_idx), dimnames = list(rows, sel_labels))
    attr(fit, "constant") <- const_val
    if (!se_fit) {
      return(fit)
    }
    se <- fit
    attr(se, "constant") <- NULL
    return(list(fit = fit, se.fit = se, residual.scale = sqrt(disp)))
  }
  raw <- glm_predict_terms_cpp(object, spec, built, sel_idx, se_fit, disp, n_threads)

  scatter_mat <- function(m) {
    if (!has_na) {
      dimnames(m) <- list(rn, sel_labels)
      return(m)
    }
    if (drop_na) {
      dimnames(m) <- list(rn[built$valid_idx], sel_labels)
      return(m)
    }
    full <- matrix(NA_real_, nrow = built$n_raw, ncol = length(sel_idx))
    full[built$valid_idx, ] <- m
    dimnames(full) <- list(rn, sel_labels)
    full
  }

  if (!se_fit) {
    fit_m <- scatter_mat(raw)
    attr(fit_m, "constant") <- const_val
    return(fit_m)
  }
  fit_m <- scatter_mat(raw$fit)
  attr(fit_m, "constant") <- const_val
  se_m <- scatter_mat(raw$se.fit)
  list(fit = fit_m, se.fit = se_m, residual.scale = sqrt(disp))
}

glm_predict_terms_cpp <- function(object, spec, built, term_indices, se_fit, disp, n_threads) {
  .sm_glm_predict_terms_cpp(
    blocks_r = built$blocks,
    n_rows_d = as.numeric(built$n_valid),
    n_cols = as.integer(spec$n_cols),
    n_terms = as.integer(spec$n_terms),
    has_intercept = spec$has_intercept,
    intercept_col = as.integer(spec$intercept_col),
    beta_r = as.numeric(object$coefficients),
    col_means_r = as.numeric(spec$col_means),
    term_indices_r = term_indices,
    r_mat_sexp = if (se_fit) {
      object$qr$qr
    } else {
      NULL
    },
    pivot_sexp = if (se_fit) {
      object$qr$pivot
    } else {
      NULL
    },
    rank = as.integer(object$rank),
    dispersion = as.numeric(disp),
    want_se = se_fit,
    threads = n_threads
  )
}
