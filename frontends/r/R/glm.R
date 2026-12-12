# High-performance Generalized Linear Models powered by smkov::glm.
#
# Provides stats::glm()-compatible fitting (sm_glm() and sm_glm.fit()) with
# zero-copy structured design matrices, SIMD + OpenMP single-pass IRLS,
# exact sufficient-statistics compression, and L1/L2 Elastic Net
# regularisation. Returns an object of class
# c("sm_glm", "glm", "lm") compatible with stats::predict.glm() even when
# smkov is not loaded, while dispatching to fast low-memory C++ prediction
# via predict.sm_glm() when smkov is loaded.

#' Fast Generalized Linear Models
#'
#' Fits a generalized linear model using `smkov`'s header-only C++17 engine
#' with zero-copy structured design matrices (never materialising an
#' \eqn{N \times P} dense matrix), L1-blocked SIMD + OpenMP IRLS, complete-pivoted
#' Cholesky rank detection, backtracking step-halving, automatic exact
#' sufficient-statistics compression, and optional L1/L2 (Elastic Net)
#' regularisation.
#'
#' The returned object has class `c("sm_glm", "glm", "lm")` and carries a
#' compact \eqn{P \times P} QR factor so standard [stats::predict.glm()],
#' [stats::coef()], [stats::vcov()], and [summary()] work even if `smkov` is
#' not loaded (for example after [saveRDS()] / [readRDS()]). When `smkov` is
#' loaded, [predict.sm_glm()] automatically runs the fast low-memory C++
#' predictor. Use [glm_to_r()] to convert a fitted GLM into a standalone R
#' function of `(t, d, ...)` for [build_model()] and [solve_model()].
#'
#' @param formula An object of class `"formula"` (or one that can be coerced to
#'   that class), supporting main effects, interactions (`:`, `*`, `^`),
#'   `offset()`, `I()`, `poly()`, `splines::ns()`, `splines::bs()`, `cut()`,
#'   `scale()`, and general R expressions.
#' @param family A GLM family object or function: all `stats` families
#'   (`gaussian`, `binomial`, `poisson`, `Gamma`, `inverse.gaussian`, `quasi`,
#'   `quasibinomial`, `quasipoisson`) plus [sm_tweedie()] and [sm_negbin()].
#' @param data An optional `data.frame` (or list/environment) containing the
#'   variables in the model.
#' @param weights Optional vector of non-negative prior weights.
#' @param subset Optional vector specifying a subset of observations to use.
#' @param na.action Function indicating how to handle `NA`s (default from
#'   `getOption("na.action")`, usually [stats::na.omit()]). [stats::na.exclude()] and
#'   [stats::na.fail()] also work. Any other function is an error if values are missing.
#' @param start Optional finite starting value for each design column.
#' @param etastart Optional finite starting values for the linear
#'   predictor, evaluated in `data` with one value per observation before
#'   applying `subset` and `na.action`.
#' @param mustart Optional finite starting values for the mean,
#'   evaluated and selected in the same way as `etastart`.
#' @param offset Optional numeric vector specifying an a priori known component
#'   included in the linear predictor.
#' @param control List of control parameters as from [stats::glm.control()]
#'   (`epsilon`, `maxit`, `trace`, plus optional finite, non-negative `rank_tol`).
#'   With `trace = TRUE`, the fit prints the deviance after each accepted IRLS step.
#' @param model Logical; if `TRUE`, store the model frame (default `FALSE` for
#'   low memory).
#' @param method Fitting method. The supported value is `"sm_glm.fit"`.
#' @param x Logical; if `TRUE`, store the dense model matrix (default `FALSE`).
#' @param y Logical; if `TRUE`, store the response vector (default `FALSE`).
#' @param contrasts Optional named list of contrasts for factor terms.
#' @param ... Additional named fitting controls. Specify each control once,
#'   either in `control` or in `...`.
#' @param threads Number of CPU threads (default `NULL` uses `smkov.threads`
#'   option or all available cores).
#' @param device Execution device: `"auto"` (default, uses `smkov.device`
#'   option and picks OpenCL FP64 GPU automatically when beneficial), `"cpu"`,
#'   or `"gpu"` (requests OpenCL FP64 GPU). Set
#'   `options(smkov.gpu_fallback = FALSE)` to turn GPU failures into errors.
#'   Estimating negative-binomial theta requires the CPU. Supply a fixed
#'   theta to fit that family on a GPU.
#' @param compress Exact sufficient-statistics row compression: `"auto"`
#'   (default, probes uniqueness cheaply and compresses exact duplicate
#'   covariate rows including arbitrary offsets for log-link Poisson), `"on"`,
#'   or `"off"`.
#'   Per-observation starts use uncompressed rows when `start` is absent.
#' @param alpha Elastic-Net mixing parameter in \eqn{[0, 1]} (`0` = L2 Ridge,
#'   `1` = L1 Lasso; default `0`).
#' @param lambda Non-negative regularisation strength (default `0`, unpenalised
#'   MLE).
#' @param penalty_factor Optional vector of finite, non-negative weights scaling `lambda`
#'   per coefficient (default `0` for intercept, `1` for other terms).
#' @param scale_penalty_by_n Logical; if `TRUE` (default, matching `glum` /
#'   `glmnet`), scales `lambda` by total prior weight.
#' @param keep_fitted Logical or `"auto"` (default). When `TRUE` (or `"auto"`
#'   with `n <= 10000`), stores `fitted.values`, `linear.predictors`,
#'   `weights`, and `residuals`; when `FALSE`, omits those \eqn{O(N)} vectors
#'   to keep fitted objects compact.
#' @return An object of class `c("sm_glm", "glm", "lm")`.
#' @seealso [predict.sm_glm()], [as_sm_glm()], [glm_to_r()], [sm_glm.fit()],
#'   [sm_tweedie()], [sm_negbin()]
#' @examples
#' set.seed(1)
#' df <- data.frame(
#'   age = runif(200, 30, 70),
#'   sex = factor(sample(c("F", "M"), 200, replace = TRUE)),
#'   exposure = runif(200, 0.5, 2)
#' )
#' rate <- 0.002 * exp(0.06 * (df$age - 40) + 0.3 * (df$sex == "M"))
#' df$events <- rpois(200, rate * df$exposure)
#' fit <- sm_glm(
#'   events ~ age + sex + offset(log(exposure)),
#'   family = poisson(),
#'   data = df,
#'   threads = 1
#' )
#' coef(fit)
#' head(predict(fit, newdata = df, type = "response"))
#' @export
sm_glm <- function(
  formula,
  family = stats::gaussian(),
  data,
  weights = NULL,
  subset = NULL,
  na.action = NULL, # nolint: object_name_linter. Matches stats::glm().
  start = NULL,
  etastart = NULL,
  mustart = NULL,
  offset = NULL,
  control = list(),
  model = FALSE,
  method = "sm_glm.fit",
  x = FALSE,
  y = FALSE,
  contrasts = NULL,
  ...,
  threads = NULL,
  device = NULL,
  compress = c("auto", "on", "off"),
  alpha = 0,
  lambda = 0,
  penalty_factor = NULL,
  scale_penalty_by_n = TRUE,
  keep_fitted = "auto"
) {
  cl <- match.call()
  if (!identical(method, "sm_glm.fit")) {
    sm_abort("`method` must be 'sm_glm.fit' to use the shared GLM engine.")
  }
  if (missing(data)) {
    data <- environment(formula)
  }
  env <- environment(formula) %||% parent.frame()

  # Evaluate weights, subset, and offset in `data` (matching stats::glm NSE).
  w_expr <- substitute(weights)
  w_val <- if (!is.null(w_expr)) {
    eval(w_expr, envir = data, enclos = parent.frame())
  } else {
    NULL
  }
  sub_expr <- substitute(subset)
  sub_val <- if (!is.null(sub_expr)) {
    eval(sub_expr, envir = data, enclos = parent.frame())
  } else {
    NULL
  }
  off_expr <- substitute(offset)
  off_val <- if (!is.null(off_expr)) {
    eval(off_expr, envir = data, enclos = parent.frame())
  } else {
    NULL
  }
  eta_val <- if (!is.null(cl$etastart)) {
    eval(cl$etastart, envir = data, enclos = parent.frame())
  } else {
    NULL
  }
  mu_val <- if (!is.null(cl$mustart)) {
    eval(cl$mustart, envir = data, enclos = parent.frame())
  } else {
    NULL
  }

  fam_parsed <- glm_parse_family(family)
  ctrl <- glm_normalize_control(control, ...)
  comp_mode <- glm_parse_compress(compress)
  dev_mode <- glm_parse_device(device)
  n_threads <- resolve_threads(threads)
  check_flag(scale_penalty_by_n, "`scale_penalty_by_n`")

  row_inputs <- NULL
  if (!is.null(w_val) || !is.null(off_val) || !is.null(eta_val) || !is.null(mu_val)) {
    row_inputs <- list(weights = w_val, offset = off_val, etastart = eta_val, mustart = mu_val)
  }
  design <- glm_build_design_train(
    formula = formula,
    data = data,
    subset = sub_val,
    na_action = na.action,
    row_inputs = row_inputs,
    contrasts = contrasts,
    env = env,
    threads = n_threads
  )

  # Normalise response & binomial 2-column matrix / factor responses.
  resp <- glm_prepare_response(design$y_raw, design$weights, fam_parsed$spec$family_id)
  keep_fit <- glm_resolve_keep_fitted(keep_fitted, design$n_obs)

  options <- glm_pack_fit_options(
    ctrl = ctrl,
    threads = n_threads,
    device_mode = dev_mode,
    compress_mode = comp_mode,
    alpha = alpha,
    lambda = lambda,
    scale_penalty_by_n = scale_penalty_by_n,
    penalty_factor = penalty_factor,
    start = start,
    etastart = design$etastart,
    mustart = design$mustart,
    keep_fitted = keep_fit
  )
  raw <- glm_fit_design(design, resp, fam_parsed$spec, options)

  fam_obj <- fam_parsed$family_obj
  fam_spec <- fam_parsed$spec
  estimated_theta <- fam_spec$family_id == glm_fit_constants()$negative_binomial &&
    isTRUE(fam_spec$estimate_theta)
  if (estimated_theta) {
    fam_obj <- sm_negbin(theta = raw$theta, link = fam_obj$link)
    fam_spec$theta <- raw$theta
    fam_spec$estimate_theta <- FALSE
  }
  design$spec$estimated_theta <- estimated_theta

  obj <- glm_construct_object(
    raw = raw,
    col_names = design$col_names,
    assign_vec = design$assign,
    fam_obj = fam_obj,
    fam_spec = fam_spec,
    ctrl = ctrl,
    call = cl,
    formula = formula,
    terms = design$terms,
    xlevels = design$xlevels,
    contrasts = design$contrasts,
    na_action = design$na_action,
    spec = design$spec,
    prior_weights = if (keep_fit) {
      (resp$weights %||% rep(1.0, design$n_obs))
    } else {
      NULL
    },
    y_vec = if (isTRUE(y)) {
      resp$y
    } else {
      NULL
    },
    has_offset = !is.null(design$offset),
    offset_vec = if (keep_fit) {
      design$offset
    } else {
      NULL
    },
    method = method,
    alpha = alpha,
    lambda = lambda
  )

  if (isTRUE(model) || isTRUE(x)) {
    frame <- do.call(
      stats::model.frame,
      list(
        formula = design$terms,
        data = data,
        subset = sub_val,
        weights = w_val,
        offset = off_val,
        etastart = eta_val,
        mustart = mu_val,
        na.action = na.action %||% getOption("na.action", stats::na.omit)
      )
    )
    if (isTRUE(model)) {
      obj$model <- frame
    }
    if (isTRUE(x)) {
      obj$x <- stats::model.matrix(design$terms, frame, contrasts.arg = contrasts)
    }
  }

  if (isTRUE(raw$fell_back_to_cpu) && dev_mode == glm_fit_constants()$devices[["gpu"]]) {
    warning("sm_glm(device = 'gpu'): fell back to CPU (", raw$device_reason, ").", call. = FALSE)
  }
  glm_warn_not_converged(raw, ctrl, "sm_glm()")
  obj
}
