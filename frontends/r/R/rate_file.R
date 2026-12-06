#' Exchange a fitted transition rate with Python
#'
#' `sm_export_rate()` freezes a fitted GLM or neural network in a versioned file.
#' `sm_read_rate()` returns a vectorised function of the named inputs that can
#' be used as a transition intensity in [build_model()]. The file can also be
#' read by Python's `smkov.read_rate()` for JACT or smkov projections. R can
#' read files exported by Python's `smkov.export_torch_rate()` without PyTorch.
#' XGBoost boosters use their standard JSON model file. [sm_xgboost()] and
#' `sm_read_rate()` accept JSON saved by XGBoost in any language.
#'
#' The file contains a single scalar expression with numeric inputs and fitted
#' constants. Formula transformations that lower to supported elementary
#' operations are included. Factor levels and fitted `cut()` domains currently
#' cannot be exported. For a count fit with an exposure offset, set the exposure
#' to one when exporting an intensity per unit exposure.
#'
#' A fitted `nnet` may have skip-layer connections and may use a linear or
#' logistic output. Supply the numeric features as they were given to the
#' fitted network, including any scaling. For formula fits with transformed
#' predictors, supply `inputs` and provide the fitted design columns at prediction.
#'
#' @param object A converged fitted [sm_glm()], [stats::glm()], [stats::lm()], or
#'   [nnet::nnet()] with one output, or a supported `xgb.Booster`.
#' @param file A path for the rate file.
#' @param ... Options forwarded to [glm_to_r()], such as `map`, `constants`, or
#'   `offset`.
#' @param inputs For a network, feature names in its fitted design column
#'   order. Defaults to the predictor names for a formula with plain numeric
#'   main effects. Supply names explicitly for a matrix fit.
#' @param log_rate For a network that predicts a log-rate, apply `exp()` to
#'   its output in every frontend.
#' @param features,baseline Feature names and baseline hazard for an imported
#'   XGBoost model, as in [sm_xgboost()].
#' @return `sm_export_rate()` returns the file path invisibly. `sm_read_rate()`
#'   returns a function for a scalar rate file or an intensity specification
#'   for an XGBoost model.
#' @examples
#' train <- data.frame(age = 40:45, events = c(1, 2, 1, 3, 5, 6), exposure = 100)
#' fit <- sm_glm(events ~ age + offset(log(exposure)), poisson(), train, threads = 1)
#' file <- tempfile()
#' sm_export_rate(fit, file, constants = list(exposure = 1))
#' predict_rate <- sm_read_rate(file)
#' predict_rate(age = c(40, 45))
#' unlink(file)
#' @export
sm_export_rate <- function(object, file, ..., inputs = NULL, log_rate = FALSE) {
  check_name(file, "`file`")
  check_flag(log_rate, "`log_rate`")
  if (inherits(object, "xgb.Booster")) {
    if (...length() || !is.null(inputs) || log_rate) {
      sm_abort("Use the XGBoost objective and fitted feature names when exporting a booster.")
    }
    return(write_rate_file(xgboost::xgb.save.raw(object, raw_format = "json"), file))
  }
  if (inherits(object, "nnet")) {
    if (...length()) {
      sm_abort("For an nnet fit, pass fitted feature names via `inputs`.")
    }
    return(write_rate_file(encode_nnet_rate(object, inputs, log_rate), file))
  }
  if (!is.null(inputs) || log_rate) {
    sm_abort("Use `inputs` and `log_rate` with a fitted neural network.")
  }
  write_rate_file(encode_glm_rate(object, ...), file)
}

encode_glm_rate <- function(object, ...) {
  if (inherits(object, "glm") && identical(object$converged, FALSE)) {
    sm_abort("Cannot export a GLM that did not converge. Refit the model before exporting.")
  }
  rate <- glm_to_r(object, ..., source = FALSE)
  if (length(attr(rate, "sm_glm_domains"))) {
    sm_abort("Rate files require numeric predictors without fitted factor or cut() domains.")
  }
  inputs <- names(formals(rate))
  args <- stats::setNames(rep(as.list("col"), length(inputs)), inputs)
  traced <- trace_function(rate, args)
  if (!isTRUE(traced$ok) || length(traced$out) != 1L) {
    reason <- traced$reason %||% "the prediction must return a single number per row"
    sm_abort("Cannot export this fitted rate: ", reason, ".")
  }
  graph <- ir_graph_data(traced$g)
  captured <- rep(NA_real_, length(graph$op))
  for (node in which(graph$op == "ext")) {
    name <- graph$name[node]
    captured[node] <- get(ir_leaf_base(name), envir = environment(rate))[ir_leaf_index(name)]
  }
  .sm_encode_rate(graph, traced$out, captured)
}

write_rate_file <- function(bytes, file) {
  temporary <- tempfile(".smkov-rate-", tmpdir = dirname(file))
  on.exit(unlink(temporary))
  writeBin(bytes, temporary)
  if (!file.rename(temporary, file)) {
    sm_abort("Cannot replace rate file '", file, "'. Check that the destination is writable.")
  }
  invisible(file)
}

#' @rdname sm_export_rate
#' @export
sm_read_rate <- function(file, features = NULL, baseline = NULL) {
  check_name(file, "`file`")
  stream <- file(file, "rb")
  on.exit(close(stream))
  prefix <- readBin(stream, "raw", n = 64L)
  seek(stream, 0)
  nonspace <- prefix[!(prefix %in% charToRaw(" \t\r\n"))]
  if (identical(nonspace[1L], charToRaw("{"))) {
    label <- paste0("XGBoost model '", file, "'")
    return(xgb_rate_spec(read_xgb_bytes(stream), features, baseline, label))
  }
  if (!is.null(features) || !is.null(baseline)) {
    sm_abort("Use `features` and `baseline` when reading an XGBoost model.")
  }
  graph <- .sm_decode_rate(readBin(stream, "raw", n = .sm_rate_file_limit() + 1L))
  rate_function_from_graph(graph)
}

# Bind the validated operations as ordinary R calls. The same calls are traced
# by the solver, so direct evaluation and compilation need no model-specific path.
rate_function_from_graph <- function(graph) {
  inputs <- unique(graph$name[graph$op == "leaf"])
  slots <- lapply(sprintf(".rate_%d", seq_along(graph$op)), as.name)
  statements <- vector("list", length(slots))
  for (node in seq_along(slots)) {
    op <- graph$op[node]
    args <- slots[graph$args[[node]]]
    value <- switch(
      op,
      leaf = as.name(graph$name[node]),
      const = graph$val[node],
      neg = as.call(c(list(quote(`-`)), args)),
      not = as.call(c(list(quote(`!`)), args)),
      sm_lookup = call("sm_lookup", graph$val[graph$args[[node]][-1L]], args[[1L]]),
      as.call(c(list(as.name(op)), args))
    )
    statements[[node]] <- call("<-", slots[[node]], value)
  }
  arguments <- stats::setNames(rep(alist(x = ), length(inputs)), inputs)
  body <- as.call(c(list(quote(`{`)), statements, slots[graph$out]))
  as.function(c(arguments, list(body)), envir = environment(sm_read_rate))
}
