#' Memory-bounded exact batch predictor for fitted models and custom functions
#'
#' Wrap any fitted model with a `predict()` method (such as [stats::glm()],
#' [stats::lm()], `mgcv::gam()`, `ranger::ranger()`) or any custom
#' `function(newdata, ...)` so [solve_model()] evaluates it **exactly** on the
#' active portfolio points in large vectorised blocks under a strict memory cap,
#' then runs the whole-horizon fused CPU or OpenCL GPU solver.
#'
#' Unlike [intensity_from_model()], which falls back to step-by-step evaluation
#' whenever a model depends on time (`t`), duration (`d`), and individual
#' covariates together, `sm_predict()` evaluates only the active triangular
#' `(t, d)` cells (deduplicating repeated durations under [duration_limits()]),
#' automatically sizes portfolio batches so the temporary 3-axis buffers stay
#' within `max_memory` megabytes, and validates output length, finiteness, and
#' determinism before solving.
#'
#' Use [sm_table_from_model()] when the model depends on few continuous axes
#' (fastest on large portfolios); use `sm_predict()` when the model uses many
#' continuous per-individual covariates and exact predictions without
#' interpolation are required.
#'
#' @param model Either a fitted model object with a `predict()` method, or a
#'   function taking a `data.frame` (`function(newdata, ...)`) and returning a
#'   numeric vector of predictions.
#' @param features Either:
#'   * A function whose argument names declare the required inputs (`t`, `d`,
#'     data columns, parameters, derived fields) and which returns the
#'     `newdata` `data.frame` for `model`; or
#'   * A character vector of portfolio column names (or `NULL`) when columns
#'     pass straight through to `newdata` (combine with `t`, `d`, `constants`).
#' @param t Optional column name for solver time `t` in `newdata` when
#'   `features` is a character vector or `NULL`.
#' @param d Optional column name for solver duration `d` in `newdata` when
#'   `features` is a character vector or `NULL`.
#' @param constants Optional named list of scalar constants added as fixed
#'   columns when `features` is a character vector or `NULL` (for example
#'   `list(exposure = 1)`).
#' @param type Passed as `type` to `stats::predict()` when `model` is not a
#'   function (default `"response"`). Set to `NULL` to omit `type`.
#' @param ... Additional arguments passed to `stats::predict()` or `model()`.
#' @param max_memory Strict RAM cap in megabytes (default `64`) for the
#'   temporary 3-axis factor buffer(s) held per portfolio batch. Portfolio
#'   batches are sized automatically to stay within this limit; if even a
#'   single individual exceeds `max_memory`, [solve_model()] aborts.
#' @param block_size Target number of rows per vectorised `predict()` call
#'   (default `65536L`).
#' @param clamp_nonneg If `TRUE`, negative predictions are clamped at `0`.
#'   Defaults to `FALSE` so negative cashflows are preserved; [solve_model()]
#'   treats a negative hazard as zero.
#' @param check_deterministic If `TRUE` (default), probes the first evaluated
#'   row twice per solve and aborts if `model` is non-deterministic or stateful.
#' @return An object of class `c("sm_predict", "sm_spec")`, usable directly in
#'   [build_model()], [cashflows()], [sm_product()], [sm_sum()], and
#'   [predict()].
#' @seealso [sm_table_from_model()], [sm_table()], [intensity_from_model()]
#' @examples
#' set.seed(1)
#' train <- data.frame(
#'   age = runif(300, 30, 70),
#'   d = runif(300, 0, 5),
#'   bmi = rnorm(300, 25, 3),
#'   exposure = 1
#' )
#' rate_true <- 0.15 * exp(-0.3 * train$d + 0.02 * (train$age - 45) + 0.03 * (train$bmi - 25))
#' train$events <- stats::rpois(300, rate_true)
#' fit <- stats::glm(events ~ age + d + bmi + offset(log(exposure)),
#'                   family = stats::poisson(), data = train)
#'
#' rec <- sm_predict(
#'   fit,
#'   features = function(t, d, age, bmi) {
#'     data.frame(age = age + t, d = d, bmi = bmi, exposure = 1)
#'   }
#' )
#' predict(rec, data.frame(t = c(0, 1), d = c(0.5, 1.5), age = c(40, 50), bmi = c(24, 28)))
#'
#' old <- options(smkov.kernel = "generic")
#' ss <- state_space(c("healthy", "disabled"), c("healthy -> disabled", "disabled -> healthy"))
#' m <- build_model(ss, transitions = list(
#'   "healthy -> disabled" = 0.02,
#'   "disabled -> healthy" = rec
#' ))
#' res <- solve_model(m, "healthy", horizon = 2, steps_per_unit = 6,
#'                    data = data.frame(age = c(40, 55), bmi = c(24, 28)),
#'                    record_interval = 1, threads = 1)
#' res$probability[, , "disabled"]
#' options(old)
#' @export
sm_predict <- function(
  model,
  features = NULL,
  t = NULL,
  d = NULL,
  constants = NULL,
  type = "response",
  ...,
  max_memory = 64,
  block_size = 65536L,
  clamp_nonneg = FALSE,
  check_deterministic = TRUE
) {
  if (
    !is.numeric(max_memory) || length(max_memory) != 1L || !is.finite(max_memory) || max_memory <= 0
  ) {
    sm_abort("`max_memory` must be a single positive finite number (in megabytes).")
  }
  if (
    !is.numeric(block_size) || length(block_size) != 1L || !is.finite(block_size) || block_size < 1
  ) {
    sm_abort("`block_size` must be a positive integer.")
  }
  block_size <- as.integer(min(block_size, .Machine$integer.max))
  check_flag(clamp_nonneg, "`clamp_nonneg`")
  check_flag(check_deterministic, "`check_deterministic`")

  feat_fn <- build_predict_features(features, t, d, constants)
  arg_names <- names(formals(feat_fn))
  if ("..." %in% arg_names) {
    sm_abort("`features` in sm_predict() must declare explicit argument names (cannot use `...`).")
  }
  dots <- list(...)
  bp <- list(
    model = model,
    features = feat_fn,
    arg_names = arg_names,
    type = type,
    dots = dots,
    max_memory_mb = as.numeric(max_memory),
    max_memory_bytes = as.numeric(max_memory) * 1024 * 1024,
    block_size = block_size,
    clamp_nonneg = clamp_nonneg,
    check_deterministic = check_deterministic
  )

  # Stub closure declaring exact formals so axis inference, derived fields, and
  # aggregate = TRUE detect every dependency identically to plain R functions.
  stub <- function() {
    sm_abort("internal: sm_predict() stub cannot be invoked directly; use predict().")
  }
  formals(stub) <- formals(feat_fn)
  attr(stub, "sm_fitted_model") <- TRUE

  spec <- spec_of_leaf(new_leaf(fn = stub, label = "sm_predict()", batch_predict = bp))
  class(spec) <- c("sm_predict", "sm_spec")
  spec
}

#' Evaluate an `sm_predict` object directly in R
#'
#' Evaluates an [sm_predict()] object on a `data.frame` using the exact same
#' validated feature construction and prediction checks as [solve_model()].
#'
#' @param object An `sm_predict` object created by [sm_predict()].
#' @param newdata A non-empty `data.frame` supplying all arguments declared by
#'   `features`.
#' @param ... Unused; included for S3 generic compatibility.
#' @return A numeric vector of predictions with one value per row of `newdata`.
#' @export
predict.sm_predict <- function(object, newdata, ...) {
  if (!is.data.frame(newdata) || nrow(newdata) < 1L) {
    sm_abort("`newdata` must be a non-empty data.frame.")
  }
  bp <- object$terms[[1L]][[1L]]$batch_predict
  miss <- setdiff(bp$arg_names, names(newdata))
  if (length(miss)) {
    sm_abort("predict.sm_predict(): `newdata` is missing column '", miss[1L], "'.")
  }
  args <- lapply(bp$arg_names, function(nm) newdata[[nm]])
  names(args) <- bp$arg_names
  batch_predict_call(
    bp,
    args,
    nrow(newdata),
    "predict.sm_predict()",
    check_det = bp$check_deterministic
  )
}

#' @export
print.sm_predict <- function(x, ...) {
  bp <- x$terms[[1L]][[1L]]$batch_predict
  arg_txt <- if (length(bp$arg_names)) {
    paste(bp$arg_names, collapse = ", ")
  } else {
    "none"
  }
  cat(
    sprintf(
      "<sm_predict> inputs: (%s) | max_memory: %.1f MB | block_size: %d\n",
      arg_txt,
      bp$max_memory_mb,
      bp$block_size
    )
  )
  invisible(x)
}

# ---- internal helpers for sm_predict() --------------------------------------

build_predict_features <- function(features, t, d, constants) {
  if (is.function(features)) {
    check_user_function(features, "`features`")
    if (!is.null(t) || !is.null(d) || !is.null(constants)) {
      sm_abort("When `features` is a function, do not also pass `t`, `d`, or `constants`.")
    }
    return(features)
  }
  if (!is.null(features)) {
    if (!is.character(features) || anyNA(features) || any(!nzchar(features))) {
      sm_abort("`features` must be a function, a character vector of column names, or NULL.")
    }
    if (anyDuplicated(features) > 0L) {
      sm_abort("`features` column names must be unique.")
    }
    bad <- intersect(features, c("t", "d"))
    if (length(bad)) {
      sm_abort("Specify '", bad[1L], "' via the `", bad[1L], "` argument, not in `features`.")
    }
  } else {
    features <- character(0)
  }
  t_col <- if (!is.null(t)) {
    check_name(t, "`t`")
    t
  }
  d_col <- if (!is.null(d)) {
    check_name(d, "`d`")
    d
  }
  if (!is.null(t_col) && !is.null(d_col) && identical(t_col, d_col)) {
    sm_abort("`t` and `d` column names must be distinct.")
  }
  if (!is.null(t_col) && t_col %in% features) {
    sm_abort("`t` column name '", t_col, "' collides with `features`.")
  }
  if (!is.null(d_col) && d_col %in% features) {
    sm_abort("`d` column name '", d_col, "' collides with `features`.")
  }
  const_list <- table_check_constants(constants, c(features, t_col, d_col))

  formal_names <- c(
    if (!is.null(t_col)) {
      "t"
    },
    if (!is.null(d_col)) {
      "d"
    },
    features
  )
  out_cols <- c(
    if (!is.null(t_col)) {
      t_col
    },
    if (!is.null(d_col)) {
      d_col
    },
    features
  )
  if (!length(formal_names) && !length(const_list)) {
    sm_abort("Supply `features`, `t`, `d`, or `constants` to sm_predict().")
  }

  fn <- function() {
    env <- environment()
    cols <- list()
    n_len <- 1L
    for (i in seq_along(formal_names)) {
      v <- get(formal_names[i], envir = env, inherits = FALSE)
      if (length(v) > n_len) {
        n_len <- length(v)
      }
      cols[[out_cols[i]]] <- v
    }
    for (nm in names(const_list)) {
      cols[[nm]] <- rep(const_list[[nm]], n_len)
    }
    as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
  }
  f_list <- rep(list(bquote()), length(formal_names))
  names(f_list) <- formal_names
  formals(fn) <- as.pairlist(f_list)
  fn
}

# Compute memory-safe portfolio batch size for any 3-axis sm_predict() leaves.
batch_predict_limit <- function(plan, batch_size) {
  nodes <- plan$ir$nodes
  if (!length(nodes)) {
    return(batch_size)
  }
  data_names <- names(plan$data)
  fields <- plan$ir$fields
  uses_data <- function(args) {
    if (any(args %in% data_names)) {
      return(TRUE)
    }
    seen <- character(0)
    queue <- intersect(args, names(fields))
    while (length(queue)) {
      nm <- queue[[1L]]
      queue <- queue[-1L]
      if (nm %in% seen) {
        next
      }
      seen <- c(seen, nm)
      fa <- names(formals(fields[[nm]]))
      if ("..." %in% fa || any(fa %in% data_names)) {
        return(TRUE)
      }
      queue <- c(queue, setdiff(intersect(fa, names(fields)), seen))
    }
    FALSE
  }

  seen_uid <- numeric(0)
  min_budget <- Inf
  n_3d <- 0L
  for (nd in nodes) {
    if (!identical(nd$op, "factor")) {
      next
    }
    leaf <- nd$leaf
    bp <- leaf$batch_predict
    if (is.null(bp) || leaf$uid %in% seen_uid) {
      next
    }
    seen_uid <- c(seen_uid, leaf$uid)
    args <- bp$arg_names
    if ("t" %in% args && "d" %in% args && uses_data(args)) {
      n_3d <- n_3d + 1L
      min_budget <- min(min_budget, bp$max_memory_bytes)
    }
  }
  if (n_3d == 0L) {
    return(batch_size)
  }
  grid <- plan$grid
  bytes_per_ind <- as.double(n_3d) * as.double(grid$N) * as.double(grid$Wt) * 8.0
  if (bytes_per_ind > min_budget) {
    sm_abort(
      "sm_predict() needs ",
      sprintf("%.1f", bytes_per_ind / (1024 * 1024)),
      " MB for 1 individual (N = ",
      grid$N,
      ", Wt = ",
      grid$Wt,
      ", ",
      n_3d,
      " 3-axis predictor(s)), exceeding max_memory = ",
      sprintf("%.1f", min_budget / (1024 * 1024)),
      " MB. Increase `max_memory`, add `duration_limits`, or use `sm_table_from_model()`."
    )
  }
  max_b <- max(1L, as.integer(floor(min_budget / bytes_per_ind)))
  min(batch_size, max_b)
}

batch_predict_call <- function(bp, args, expected_n, label, check_det = FALSE) {
  nd <- do.call(bp$features, args)
  if (!is.data.frame(nd)) {
    sm_abort(label, ": `features` must return a data.frame.")
  }
  if (nrow(nd) != expected_n) {
    sm_abort(
      label,
      ": `features` returned ",
      nrow(nd),
      " row(s) for ",
      expected_n,
      " evaluation point(s)."
    )
  }
  vals <- table_call_model(bp$model, nd, bp$type, bp$dots, bp$clamp_nonneg, label)
  if (check_det && expected_n >= 1L) {
    probe <- table_call_model(
      bp$model,
      nd[1L, , drop = FALSE],
      bp$type,
      bp$dots,
      bp$clamp_nonneg,
      label
    )
    if (abs(probe[1L] - vals[1L]) > engine_const("probe_rel_tol") * max(1.0, abs(vals[1L]))) {
      sm_abort(
        label,
        ": model is non-deterministic (repeated evaluation on row 1 gave ",
        format(vals[1L]),
        " and ",
        format(probe[1L]),
        ")."
      )
    }
  }
  vals
}
