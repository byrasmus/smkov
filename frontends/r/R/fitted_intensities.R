#' Use a fitted model as an intensity
#'
#' Wrap a fitted model (e.g. from [stats::glm()], `mgcv::gam()` or any model
#' with a `predict()` method) as an intensity or payment function.
#'
#' `features` is a function whose argument names declare the inputs (`t`,
#' `d`, data columns, parameters, derived fields), exactly like an ordinary
#' intensity, and which returns the `newdata` data frame for `predict()`. The
#' returned function has the same arguments as `features`, so the solver
#' still knows which axes the fitted intensity depends on. Predictions are
#' clamped at zero.
#'
#' `bind_intensity()` is the lower-level form: `apply_fn(params, features)`
#' is called with the result of `feature_fn`.
#' Use `output_count` for models that return one column per transition (to
#' be used with `exits` or [intensity_group()]).
#'
#' @param fit A fitted model object with a `predict()` method.
#' @param features A function returning `newdata` for `predict()`.
#' @param type Passed to `predict()`; `"response"` gives hazards on the
#'   natural scale for GLMs.
#' @param ... Further arguments passed to `predict()` (for
#'   `intensity_from_model()`) or to `apply_fn` (for `bind_intensity()`).
#' @param apply_fn A function `(params, features, ...)` returning hazards.
#' @param params Model parameters passed as the first argument of `apply_fn`.
#' @param feature_fn A function building the features, with argument names
#'   declaring its inputs.
#' @param output_count Optional number of output columns for grouped use.
#' @return A function usable as an intensity or payment.
#' @examples
#' set.seed(1)
#' fitdat <- data.frame(age = runif(500, 30, 70), exposure = 1)
#' fitdat$events <- rpois(500, 0.001 * exp(0.07 * (fitdat$age - 30)))
#' fit <- glm(events ~ age + offset(log(exposure)), family = poisson(), data = fitdat)
#' mort <- intensity_from_model(fit, function(t, age) data.frame(age = age + t, exposure = 1))
#' mort(t = 0, age = c(40, 60))
#' @export
intensity_from_model <- function(fit, features, type = "response", ...) {
  check_user_function(features, "`features`")
  dots <- list(...)
  fn <- function() {
    args <- mget(names(formals(features)), envir = environment())
    nd <- do.call(features, args)
    p <- do.call(stats::predict, c(list(fit, newdata = nd, type = type), dots))
    p <- as.numeric(p)
    pmax(p, 0)
  }
  formals(fn) <- formals(features)
  attr(fn, "sm_fitted_model") <- TRUE
  fn
}

#' @rdname intensity_from_model
#' @export
bind_intensity <- function(apply_fn, params, feature_fn, ..., output_count = NULL) {
  check_user_function(apply_fn, "`apply_fn`")
  check_user_function(feature_fn, "`feature_fn`")
  if (!is.null(output_count)) {
    output_count <- as_int_param(output_count, "`output_count`")
  }
  dots <- list(...)
  fn <- function() {
    args <- mget(names(formals(feature_fn)), envir = environment())
    x <- do.call(feature_fn, args)
    raw <- do.call(apply_fn, c(list(params, x), dots))
    if (is.null(output_count)) {
      return(pmax(as.numeric(raw), 0))
    }
    if (is.list(raw) && !is.data.frame(raw)) {
      raw <- do.call(cbind, raw)
    }
    raw <- as.matrix(raw)
    if (ncol(raw) != output_count) {
      sm_abort("bind_intensity(): expected ", output_count, " output columns, got ", ncol(raw), ".")
    }
    raw[] <- pmax(raw, 0)
    raw
  }
  formals(fn) <- formals(feature_fn)
  attr(fn, "sm_fitted_model") <- TRUE
  fn
}
