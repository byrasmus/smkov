encode_nnet_rate <- function(object, inputs, log_rate) {
  if (!identical(as.integer(object$convergence), 0L)) {
    sm_abort("Refit the nnet model to convergence before exporting.")
  }
  dims <- object$n
  if (
    !is.numeric(dims) ||
      length(dims) != 3L ||
      anyNA(dims) ||
      any(dims < 0 | dims != trunc(dims)) ||
      dims[1L] < 1L ||
      dims[3L] != 1L ||
      !identical(object$softmax, FALSE) ||
      !identical(object$censored, FALSE)
  ) {
    sm_abort("Export an nnet fit with numeric inputs and one linear or logistic output.")
  }
  input_count <- dims[1L]
  if (is.null(inputs)) {
    inputs <- infer_nnet_rate_inputs(object)
  }
  if (!is.character(inputs) || length(inputs) != input_count || anyNA(inputs)) {
    sm_abort("Give one name in `inputs` for each fitted nnet design column, in column order.")
  }
  unit_count <- 1 + sum(dims)
  if (
    length(object$nconn) != unit_count + 1L ||
      !nnet_rate_indices(object$nconn) ||
      !nnet_rate_indices(object$conn) ||
      length(object$nsunits) != 1L ||
      !nnet_rate_indices(object$nsunits) ||
      object$nsunits < unit_count - 1L ||
      object$nsunits > unit_count
  ) {
    sm_abort("Invalid fitted nnet layout. Refit the model before exporting.")
  }
  # nnet numbers the bias unit zero and stores edge offsets by destination unit.
  units <- seq.int(input_count + 1L, unit_count - 1L)
  offsets <- object$nconn[seq.int(input_count + 2L, unit_count + 1L)]
  .sm_encode_rate_network(
    inputs,
    offsets,
    object$conn,
    object$wts,
    ifelse(units < object$nsunits, "nnet_sigmoid", "identity"),
    unit_count - 1L,
    log_rate
  )
}

nnet_rate_indices <- function(x) {
  is.numeric(x) && all(is.finite(x) & x >= 0 & x <= .Machine$integer.max & x == trunc(x))
}

infer_nnet_rate_inputs <- function(object) {
  labels <- attr(object$terms, "term.labels")
  classes <- attr(object$terms, "dataClasses")[labels]
  if (
    !inherits(object, "nnet.formula") ||
      !identical(labels, object$coefnames) ||
      !length(labels) ||
      !all(classes %in% c("numeric", "integer"))
  ) {
    sm_abort("Set `inputs` to the names for the fitted nnet design columns in column order.")
  }
  labels
}
