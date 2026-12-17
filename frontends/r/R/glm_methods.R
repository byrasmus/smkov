# sm_glm object constructor and S3 methods (print, vcov, summary).

glm_construct_object <- function(
  raw,
  col_names,
  assign_vec,
  fam_obj,
  fam_spec,
  ctrl,
  call,
  formula,
  terms,
  xlevels,
  contrasts,
  na_action,
  spec,
  prior_weights,
  y_vec,
  has_offset,
  offset_vec,
  method,
  alpha,
  lambda
) {
  coefs <- raw$coefficients
  names(coefs) <- col_names
  qr_obj <- glm_build_qr(raw$R, raw$pivot, raw$rank, col_names, ctrl$rank_tol)

  spec$family_spec <- fam_spec
  spec$col_means <- raw$col_means
  spec$dispersion <- raw$dispersion
  spec$theta <- raw$theta
  spec$rank_tol <- ctrl$rank_tol

  # Detach enclosing environments from formula/terms so saveRDS() stays compact
  # and readRDS() never forces loading smkov when used with stats::predict.glm().
  environment(terms) <- globalenv()
  if (inherits(formula, "formula")) {
    environment(formula) <- globalenv()
  }

  obj <- list(
    coefficients = coefs,
    residuals = raw$working_residuals %||% numeric(0),
    fitted.values = raw$fitted_values %||% numeric(0),
    R = raw$R,
    rank = as.integer(raw$rank),
    qr = qr_obj,
    family = fam_obj,
    linear.predictors = raw$linear_predictors %||% numeric(0),
    deviance = raw$deviance,
    aic = raw$aic,
    null.deviance = raw$null_deviance,
    iter = as.integer(raw$iter),
    weights = raw$working_weights %||% numeric(0),
    prior.weights = prior_weights,
    df.residual = raw$df_residual,
    df.null = raw$df_null,
    y = y_vec,
    converged = raw$converged,
    boundary = raw$boundary,
    call = call,
    formula = formula,
    terms = terms,
    offset = offset_vec,
    control = ctrl[c("epsilon", "maxit", "trace")],
    method = method,
    contrasts = contrasts,
    xlevels = xlevels,
    na.action = na_action,
    assign = assign_vec,
    dispersion = raw$dispersion,
    nobs = as.integer(raw$n_obs_positive),
    n_effective_rows = as.integer(raw$n_effective_rows),
    was_compressed = raw$was_compressed,
    device = raw$device_name,
    used_gpu = isTRUE(raw$used_gpu),
    alpha = alpha,
    lambda = lambda,
    sm_glm_spec = spec
  )
  if (fam_spec$family_id == glm_fit_constants()$negative_binomial) {
    obj$theta <- raw$theta
  }
  class(obj) <- c("sm_glm", "glm", "lm")
  obj
}

#' @export
print.sm_glm <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat("\nCall:  ", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n\n", sep = "")
  if (length(x$coefficients)) {
    cat("Coefficients:\n")
    print.default(format(x$coefficients, digits = digits), print.gap = 2, quote = FALSE)
  } else {
    cat("No coefficients\n\n")
  }
  cat(
    "\nDegrees of Freedom:",
    x$df.null,
    "Total (i.e. Null); ",
    x$df.residual,
    "Residual\n"
  )
  cat(
    "Null Deviance:\t   ",
    format(signif(x$null.deviance, digits)),
    "\nResidual Deviance: ",
    format(signif(x$deviance, digits)),
    "\tAIC:",
    format(signif(x$aic, digits)),
    "\n"
  )
  if (isTRUE(x$was_compressed)) {
    cat(
      sprintf(
        "Engine: %d obs -> %d effective rows (exact compression)\n",
        x$nobs,
        x$n_effective_rows
      )
    )
  }
  invisible(x)
}

# A fit without residual degrees of freedom has no dispersion estimate (NaN).
glm_dispersion <- function(object, dispersion = NULL) {
  dispersion %||% object$dispersion %||% 1.0
}

glm_cov_unscaled <- function(object) {
  p <- object$rank
  if (p < 1L) return(matrix(numeric(0), 0L, 0L))
  piv <- object$qr$pivot[seq_len(p)]
  ord <- order(piv)
  cov <- chol2inv(object$qr$qr[seq_len(p), seq_len(p), drop = FALSE])[ord, ord, drop = FALSE]
  cn <- names(object$coefficients)[piv[ord]]
  dimnames(cov) <- list(cn, cn)
  cov
}

#' @export
vcov.sm_glm <- function(object, dispersion = NULL, ...) {
  cov <- glm_cov_unscaled(object)
  if (!nrow(cov)) return(cov)
  glm_dispersion(object, dispersion) * cov
}

#' @export
summary.sm_glm <- function(object, dispersion = NULL, correlation = FALSE, ...) {
  disp <- glm_dispersion(object, dispersion)
  fixed <- object$family$family %in% c("poisson", "binomial") ||
    startsWith(tolower(object$family$family), "negative binomial")
  est_disp <- (object$sm_glm_spec$estimated_dispersion %||% !fixed) && is.null(dispersion)

  p <- object$rank
  aliased <- is.na(object$coefficients)
  cov_unscaled <- glm_cov_unscaled(object)
  cov_scaled <- if (p > 0L) disp * cov_unscaled else cov_unscaled
  if (p > 0L) {
    cn <- rownames(cov_unscaled)
    coef_p <- object$coefficients[cn]
    se <- sqrt(diag(cov_scaled))
    tval <- coef_p / se
    pval <- if (est_disp) 2 * stats::pt(-abs(tval), df = object$df.residual) else 2 * stats::pnorm(-abs(tval))
    coef_table <- cbind(coef_p, se, tval, pval)
    colnames(coef_table) <- if (est_disp) {
      c("Estimate", "Std. Error", "t value", "Pr(>|t|)")
    } else {
      c("Estimate", "Std. Error", "z value", "Pr(>|z|)")
    }
    rownames(coef_table) <- cn
  } else {
    coef_table <- matrix(numeric(0), 0L, 4L)
  }

  structure(
    list(
      call = object$call,
      terms = object$terms,
      family = object$family,
      deviance = object$deviance,
      aic = object$aic,
      contrasts = object$contrasts,
      df.residual = object$df.residual,
      null.deviance = object$null.deviance,
      df.null = object$df.null,
      iter = object$iter,
      deviance.resid = object$residuals,
      coefficients = coef_table,
      aliased = aliased,
      dispersion = disp,
      df = c(p, object$df.residual, length(object$coefficients)),
      cov.unscaled = cov_unscaled,
      cov.scaled = cov_scaled
    ),
    class = "summary.glm"
  )
}

#' @export
nobs.sm_glm <- function(object, ...) {
  object$nobs
}

#' @export
logLik.sm_glm <- function(object, ...) {
  # nolint: object_name_linter. Matches stats::logLik().
  if (...length()) {
    warning("extra arguments discarded")
  }
  fam <- stats::family(object)$family
  dispersion <- stats::family(object)$dispersion
  p <- as.integer(object$rank)
  if (!is.null(dispersion)) {
    if (is.na(dispersion)) {
      p <- p + 1L
    }
  } else if (
    fam %in%
      c("gaussian", "Gamma", "inverse.gaussian") ||
      isTRUE(object$sm_glm_spec$estimated_theta)
  ) {
    p <- p + 1L
  }
  val <- p - object$aic / 2
  attr(val, "nobs") <- object$nobs
  attr(val, "df") <- p
  class(val) <- "logLik"
  val
}
