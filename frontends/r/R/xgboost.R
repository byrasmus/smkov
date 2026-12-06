#' Use a saved XGBoost model as a transition intensity
#'
#' Import a single-output XGBoost `gbtree` model with numeric splits from a
#' JSON model file saved by XGBoost in any language. In R, save the model with
#' `xgboost::xgb.save()` or [sm_export_rate()]. The solver
#' evaluates its trees in C++ on the grid required by their inputs, or within
#' the kernel when the inputs span individual, time and duration. Prediction
#' uses all saved trees, the model intercept and its objective's response
#' scale. Missing feature values follow the trees' saved default branches.
#' Import shares identical subtrees and removes splits with equal outcomes.
#' The solver resolves covariate-only paths once per individual in each batch
#' and reuses them across times and durations. It also reuses a score
#' while successive cells follow the same time and duration splits.
#' For duration grids with varying time or covariates, the fused solver can
#' compile a model-specific evaluator. The first solve can build and cache
#' this evaluator. Larger forests and systems without a C++ toolchain use
#' the bundled evaluator with the same prediction rules.
#'
#' Supported objectives are `count:poisson`, `reg:squarederror` and
#' `survival:cox`. For Poisson or squared-error regression, train the model
#' so its response is a rate per unit of the solver's time. For Cox, supply a
#' baseline hazard estimated on the scale of the model's hazard ratios.
#'
#' @param file Path to a saved XGBoost model ending in `.json`.
#' @param features Character vector of solver input names, in the model's
#'   feature order. The default uses the names saved in the model. Supply
#'   this vector for an unnamed model or to rename its inputs. Each name
#'   refers to a numeric data column, `t` (time) or `d` (duration).
#' @param baseline Optional baseline intensity to multiply by the model's
#'   prediction, as a number, function or intensity spec. Required for a
#'   `survival:cox` model.
#' @return An `sm_spec` usable in `transitions` in [build_model()].
#' @seealso [sm_product()], [sm_native()]
#' @examples
#' local({
#'   old <- options(smkov.kernel = "generic")  # no compiling (see ?solve_model)
#'   file <- system.file("examples", "xgboost-cox.json", package = "smkov")
#'   hazard <- sm_xgboost(file, baseline = 0.02)
#'   ss <- state_space(c("healthy", "dead"), "healthy -> dead")
#'   model <- build_model(ss, transitions = list("healthy -> dead" = hazard))
#'   result <- solve_model(model, "healthy", horizon = 2, steps_per_unit = 12,
#'                         data = data.frame(age = c(45, 65)), record_interval = 1)
#'   result$probability[, , "healthy"]
#'   options(old)
#' })
#' @export
sm_xgboost <- function(file, features = NULL, baseline = NULL) {
  check_name(file, "`file`")
  stream <- file(file, "rb")
  on.exit(close(stream))
  label <- paste0("XGBoost model '", file, "'")
  xgb_rate_spec(read_xgb_bytes(stream), features, baseline, label)
}

read_xgb_bytes <- function(stream) {
  seek(stream, 0, origin = "end")
  size <- seek(stream, 0, origin = "start")
  readBin(stream, "raw", n = min(size + 1, .sm_xgboost_json_limit() + 1L))
}

xgb_rate_spec <- function(bytes, features, baseline, label) {
  if (is.null(features)) {
    features <- character()
  } else if (!is.character(features) || !length(features) || anyNA(features)) {
    sm_abort("Give the fitted feature names in model column order.")
  }
  packed <- .sm_xgboost_read(bytes, enc2utf8(features), label)
  if (packed$needs_baseline && is.null(baseline)) {
    sm_abort(
      label,
      ": survival:cox predicts a hazard ratio. Supply its baseline hazard in `baseline`."
    )
  }
  native <- list(
    xgboost = TRUE,
    data = packed$data,
    params = ".forest",
    values = list(.forest = packed$params),
    n_jumps = packed$n_jumps,
    uses_t = isTRUE(packed$uses_t),
    uses_d = isTRUE(packed$uses_d),
    xgb_code = packed$code
  )
  spec <- spec_of_leaf(new_leaf(native = native, label = label))
  if (is.null(baseline)) {
    spec
  } else {
    sm_product(baseline, spec)
  }
}

xgb_specialized_pointers <- function(native) {
  compiled <- list(
    code = native$xgb_code,
    xgb_specialized = TRUE,
    module = TRUE,
    flags = cpp_compile_flags()
  )
  tryCatch(native_module(compiled, simd = FALSE), error = function(e) {
    sm_hint(
      "xgb_compile",
      "Specializing an XGBoost model failed. Using the native tree evaluator. ",
      conditionMessage(e)
    )
    NULL
  })
}
