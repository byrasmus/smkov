# nolint start: object_name_linter. Public stats-style name.
#' Matrix-interface GLM fitting
#'
#' Direct dense-matrix fitting interface mirroring [stats::glm.fit()] and
#' `fastglm::fastglm()`, avoiding formula parsing when a numeric design matrix
#' `x` is already available.
#'
#' @param x Numeric design matrix of dimension `n x p`.
#' @param y Numeric response vector of length `n` (or `n`-row, 2-column matrix for binomial).
#' @param weights Optional non-negative prior weights of length `n`.
#' @param start Optional finite starting value for each column of `x`.
#' @param etastart,mustart Optional finite vectors of length `n` with starting values for the linear
#'   predictor and mean.
#' @param offset Optional numeric offset vector of length `n`.
#' @param family GLM family object (default [stats::gaussian()]).
#' @param control Control list as from [stats::glm.control()].
#' @param intercept Logical indicating whether `x` contains an intercept column: one
#'   named `(Intercept)`, or otherwise the first column of ones. Without such a column
#'   the null model has no intercept.
#' @param threads Number of CPU threads (default `NULL` uses all available cores).
#' @param device Execution device: `"auto"` (default), `"cpu"`, or `"gpu"`.
#' @param compress Compression mode: `"auto"`, `"on"`, or `"off"`.
#'   Per-observation starts use uncompressed rows when `start` is absent.
#' @param alpha Elastic-Net mixing in `[0, 1]` (default `0`).
#' @param lambda Non-negative penalty strength (default `0`).
#' @param penalty_factor Optional finite, non-negative penalty weight for each column of `x`.
#' @param scale_penalty_by_n Logical; scale `lambda` by total weight.
#' @param keep_fitted Logical or `"auto"` (default `FALSE`).
#' @return A list of fitted GLM components matching [stats::glm.fit()].
#' @export
sm_glm.fit <- function(
  # nolint end
  x,
  y,
  weights = NULL,
  start = NULL,
  etastart = NULL,
  mustart = NULL,
  offset = NULL,
  family = stats::gaussian(),
  control = list(),
  intercept = TRUE,
  threads = NULL,
  device = NULL,
  compress = c("auto", "on", "off"),
  alpha = 0,
  lambda = 0,
  penalty_factor = NULL,
  scale_penalty_by_n = TRUE,
  keep_fitted = FALSE
) {
  design <- glm_prepare_matrix_design(x, y, weights, offset, etastart, mustart, intercept)
  fam_parsed <- glm_parse_family(family)
  ctrl <- glm_normalize_control(control)
  comp_mode <- glm_parse_compress(compress)
  dev_mode <- glm_parse_device(device)
  n_threads <- resolve_threads(threads)
  response <- glm_prepare_response(y, weights, fam_parsed$spec$family_id)
  options <- glm_pack_fit_options(
    ctrl = ctrl,
    threads = n_threads,
    device_mode = dev_mode,
    compress_mode = comp_mode,
    alpha = alpha,
    lambda = lambda,
    penalty_factor = penalty_factor,
    scale_penalty_by_n = isTRUE(scale_penalty_by_n),
    start = start,
    etastart = etastart,
    mustart = mustart,
    keep_fitted = glm_resolve_keep_fitted(keep_fitted, design$n_obs)
  )
  raw <- glm_fit_design(design, response, fam_parsed$spec, options)
  glm_warn_not_converged(raw, ctrl, "sm_glm.fit()")
  glm_matrix_fit_result(raw, design$col_names, ctrl$rank_tol, fam_parsed$family_obj, response)
}

glm_prepare_matrix_design <- function(x, y, weights, offset, etastart, mustart, intercept) {
  if (!is.matrix(x) || !is.numeric(x)) {
    sm_abort("`x` must be a numeric matrix.")
  }
  n_obs <- nrow(x)
  n_cols <- ncol(x)
  if (n_obs < 1L || n_cols < 1L) {
    sm_abort("`x` must have at least 1 row and 1 column.")
  }
  response_rows <- if (is.matrix(y)) {
    nrow(y)
  } else {
    length(y)
  }
  if (response_rows != n_obs) {
    sm_abort("`y` must have one observation per row of `x` (", n_obs, " rows).")
  }
  # Check weights before the binomial response normalisation can recycle them.
  if (!is.null(weights) && length(weights) != n_obs) {
    sm_abort("`weights` must have one value per row of `x` (", n_obs, " rows).")
  }
  if (!is.null(offset) && length(offset) != n_obs) {
    sm_abort("`offset` must have one value per row of `x` (", n_obs, " rows).")
  }
  if (!is.null(etastart) && length(etastart) != n_obs) {
    sm_abort("`etastart` must have one value per row of `x` (", n_obs, " rows).")
  }
  if (!is.null(mustart) && length(mustart) != n_obs) {
    sm_abort("`mustart` must have one value per row of `x` (", n_obs, " rows).")
  }
  if (storage.mode(x) != "double") {
    storage.mode(x) <- "double"
  }

  col_names <- colnames(x) %||% paste0("V", seq_len(n_cols))
  intercept_col <- -1L
  if (isTRUE(intercept)) {
    hit <- match("(Intercept)", col_names, nomatch = 0L)
    if (hit > 0L) {
      intercept_col <- hit - 1L
    } else {
      for (column in which(x[1L, ] == 1)) {
        if (isTRUE(all(x[, column] == 1))) {
          intercept_col <- column - 1L
          break
        }
      }
    }
  }

  block <- list(
    kind = glm_block_kind("dense"),
    col_offset = 0L,
    n_cols = n_cols,
    term_index = 1L,
    num = x
  )
  list(
    blocks = list(block),
    n_obs = n_obs,
    n_cols = n_cols,
    n_terms = 1L,
    col_names = col_names,
    has_intercept = intercept_col >= 0L,
    intercept_col = intercept_col,
    offset = glm_numeric_or_null(offset)
  )
}

glm_numeric_or_null <- function(value) {
  if (is.null(value)) {
    return(NULL)
  }
  as.numeric(value)
}

# Pack only R types and session options here. The engine owns fitting policy.
glm_pack_fit_options <- function(
  ctrl,
  threads,
  device_mode,
  compress_mode,
  alpha,
  lambda,
  penalty_factor,
  scale_penalty_by_n,
  start,
  etastart,
  mustart,
  keep_fitted
) {
  list(
    maxit = ctrl$maxit,
    epsilon = ctrl$epsilon,
    rank_tol = ctrl$rank_tol,
    trace = ctrl$trace,
    threads = threads,
    compress = compress_mode,
    alpha = as.numeric(alpha),
    lambda = as.numeric(lambda),
    scale_penalty_by_n = scale_penalty_by_n,
    penalty_factor = glm_numeric_or_null(penalty_factor),
    start = glm_numeric_or_null(start),
    etastart = glm_numeric_or_null(etastart),
    mustart = glm_numeric_or_null(mustart),
    keep_fitted = keep_fitted,
    compute_aic = TRUE,
    device_mode = device_mode,
    gpu_device = as.integer(getOption("smkov.gpu_device", -1L)),
    gpu_fallback = isTRUE(getOption("smkov.gpu_fallback", TRUE))
  )
}

glm_fit_design <- function(design, response, family, options) {
  if (!identical(options$device_mode, glm_fit_constants()$devices[["cpu"]])) {
    gpu_binary_cache_configure()
  }
  .sm_glm_fit_cpp(
    blocks_r = design$blocks,
    n_rows_d = as.numeric(design$n_obs),
    n_cols = as.integer(design$n_cols),
    n_terms = as.integer(design$n_terms),
    has_intercept = design$has_intercept,
    intercept_col = as.integer(design$intercept_col),
    y_sexp = response$y,
    weights_sexp = response$weights,
    offset_sexp = design$offset,
    family_r = family,
    options_r = options
  )
}

glm_matrix_fit_result <- function(raw, col_names, rank_tol, family, response) {
  names(raw$coefficients) <- col_names
  qr_obj <- glm_build_qr(raw$R, raw$pivot, raw$rank, col_names, rank_tol)

  list(
    coefficients = raw$coefficients,
    residuals = raw$working_residuals,
    fitted.values = raw$fitted_values,
    R = raw$R,
    rank = raw$rank,
    qr = qr_obj,
    family = family,
    linear.predictors = raw$linear_predictors,
    deviance = raw$deviance,
    aic = raw$aic,
    null.deviance = raw$null_deviance,
    iter = raw$iter,
    weights = raw$working_weights,
    prior.weights = response$weights,
    df.residual = raw$df_residual,
    df.null = raw$df_null,
    y = response$y,
    converged = raw$converged,
    boundary = raw$boundary,
    dispersion = raw$dispersion,
    theta = raw$theta,
    device = raw$device_name,
    used_gpu = isTRUE(raw$used_gpu)
  )
}

# ---- internal helpers for sm_glm() ------------------------------------------

glm_warn_not_converged <- function(raw, ctrl, caller) {
  if (!raw$converged && ctrl$maxit > 1L) {
    warning(
      caller,
      ": algorithm did not converge in ",
      ctrl$maxit,
      " iterations.",
      call. = FALSE
    )
  }
}

glm_fit_constants <- function() {
  constants <- .sm_env$glm_fit_constants
  if (is.null(constants)) {
    constants <- .sm_glm_fit_defaults()
    .sm_env$glm_fit_constants <- constants
  }
  constants
}

glm_parse_device <- function(device) {
  d <- device %||% getOption("smkov.device", "auto")
  if (!is.character(d) || length(d) != 1L || is.na(d)) {
    sm_abort("`device` must be 'auto', 'cpu', or 'gpu'.")
  }
  d <- tolower(trimws(d))
  # The launch modes of the option `smkov.device` concern solves only.
  if (d %in% c("gpu:1d", "gpu:2d", "gpu:cohort")) {
    d <- "gpu"
  }
  devices <- glm_fit_constants()$devices
  if (d %in% names(devices)) {
    return(devices[[d]])
  }
  sm_abort("`device` must be 'auto', 'cpu', or 'gpu' (got '", d, "').")
}

glm_normalize_control <- function(control, ...) {
  if (!is.list(control)) {
    sm_abort("`control` must be a list (e.g. from stats::glm.control()).")
  }
  if (...length()) {
    control <- c(control, list(...))
  }
  engine <- glm_fit_constants()
  defaults <- list(
    epsilon = engine$epsilon,
    maxit = engine$maxit,
    trace = FALSE,
    rank_tol = engine$rank_tol
  )
  if (!length(control)) {
    return(defaults)
  }
  keys <- names(control)
  if (is.null(keys) || anyNA(keys) || any(!nzchar(keys))) {
    sm_abort("Name each GLM control, for example `maxit = 25L`.")
  }
  repeated <- anyDuplicated(keys)
  if (repeated > 0L) {
    sm_abort("Specify GLM control `", keys[repeated], "` once.")
  }
  unsupported <- setdiff(keys, names(defaults))
  if (length(unsupported)) {
    sm_abort("Unsupported GLM control `", unsupported[1L], "`. See `?sm_glm`.")
  }
  eps <- control$epsilon %||% defaults$epsilon
  maxit <- control$maxit %||% defaults$maxit
  trace <- control$trace %||% defaults$trace
  rank_tol <- control$rank_tol %||% defaults$rank_tol
  if (!is_scalar_number(eps) || eps <= 0) {
    sm_abort("`control$epsilon` must be a positive finite number.")
  }
  if (
    !is_scalar_number(maxit) || maxit < 1 || maxit != floor(maxit) || maxit >= .Machine$integer.max
  ) {
    sm_abort("`control$maxit` must be a positive integer below ", .Machine$integer.max, ".")
  }
  check_flag(trace, "`control$trace`")
  if (!is_scalar_number(rank_tol) || rank_tol < 0) {
    sm_abort("`control$rank_tol` must be finite and non-negative.")
  }
  list(
    epsilon = as.numeric(eps),
    maxit = as.integer(maxit),
    trace = trace,
    rank_tol = as.numeric(rank_tol)
  )
}

glm_parse_compress <- function(compress) {
  modes <- glm_fit_constants()$compression
  if (is.logical(compress) && length(compress) == 1L && !is.na(compress)) {
    return(modes[[if (compress) "on" else "off"]])
  }
  mode <- match.arg(as.character(compress)[1L], names(modes))
  modes[[mode]]
}

glm_resolve_keep_fitted <- function(keep_fitted, n_obs) {
  if (is.character(keep_fitted) && length(keep_fitted) == 1L && keep_fitted == "auto") {
    return(n_obs <= glm_fit_constants()$keep_fitted_auto_max_rows)
  }
  check_flag(keep_fitted, "`keep_fitted`")
  keep_fitted
}

glm_prepare_response <- function(y_raw, weights, family_id) {
  is_binom <- family_id %in% glm_fit_constants()$binomial_families
  if (is.matrix(y_raw)) {
    if (!is_binom || ncol(y_raw) != 2L) {
      sm_abort(
        "Matrix response is only supported as a 2-column cbind(success, failure) for binomial."
      )
    }
    succ <- as.numeric(y_raw[, 1L])
    fail <- as.numeric(y_raw[, 2L])
    if (any(succ < 0 | fail < 0)) {
      sm_abort("Binomial 2-column response counts must be non-negative.")
    }
    nt <- succ + fail
    y_prop <- ifelse(nt > 0, succ / nt, 0.0)
    w_out <- if (is.null(weights)) {
      nt
    } else {
      (as.numeric(weights) * nt)
    }
    return(list(y = y_prop, weights = w_out))
  }
  if (is.factor(y_raw)) {
    if (!is_binom) {
      sm_abort("Factor response is only supported for binomial families.")
    }
    y_num <- as.numeric(y_raw != levels(y_raw)[1L])
    return(list(
      y = y_num,
      weights = if (is.null(weights)) {
        NULL
      } else {
        as.numeric(weights)
      }
    ))
  }
  if (is.logical(y_raw)) {
    return(list(
      y = as.numeric(y_raw),
      weights = if (is.null(weights)) {
        NULL
      } else {
        as.numeric(weights)
      }
    ))
  }
  if (!is.numeric(y_raw)) {
    sm_abort("Response `y` must be numeric, logical, factor (binomial), or 2-column matrix.")
  }
  list(
    y = as.numeric(y_raw),
    weights = if (is.null(weights)) {
      NULL
    } else {
      as.numeric(weights)
    }
  )
}

# Build a compact P x P stats-compatible "qr" object so stats::predict.glm(),
# stats::vcov(), and stats::summary.glm() work without smkov loaded.
glm_build_qr <- function(r_mat, pivot, rank, col_names, rank_tol) {
  p <- length(col_names)
  colnames(r_mat) <- col_names[pivot]
  structure(
    list(
      qr = r_mat,
      rank = as.integer(rank),
      qraux = rep(1.0, p),
      pivot = as.integer(pivot),
      tol = rank_tol
    ),
    class = "qr"
  )
}
