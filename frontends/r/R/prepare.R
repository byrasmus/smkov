#' Prepare a model for fast repeated solves
#'
#' Runs model planning, expression binding, and native solver compilation once
#' and returns an `sm_prepared` handle that holds only the model's structure —
#' never numeric values from `data`, `params`, or prior solves. Passing the
#' returned object as the first argument to [solve_model()] skips repeated
#' R-side planning and dispatches eligible models in a single C++ call on fresh
#' `data`, `params`, and `initial` values.
#'
#' On reuse, changed numeric values with matching dimensions take effect
#' immediately, 1D runtime table parameters ([sm_lookup()], [sm_interp()],
#' `tbl[idx]`, [findInterval()], [approx()]) adapt dynamically to new lengths,
#' and incompatible matrix dimensions, fixed-shape parameter lengths, or
#' specialized static parameters are rejected with an error.
#'
#' This is designed for calibration, optimization, sensitivity analysis, and
#' stress testing where the same model structure is solved many times on small
#' or medium portfolios.
#'
#' @inheritParams solve_model
#' @param horizon One positive integer number of time units. For per-individual
#'   horizons, call [solve_model()] directly.
#' @return An object of class `sm_prepared` to pass to [solve_model()] in the same R
#'   session. It holds native state that [saveRDS()] does not keep; save the model
#'   and call `sm_prepare()` again after loading it.
#' @examples
#' old <- options(smkov.auto_r = FALSE)
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list(
#'   "alive -> dead" = function(t, age, scale) scale * 0.001 * exp(0.08 * (age + t - 30))
#' ))
#' cf <- cashflows(ss, benefit = cf_state_rate(alive = 100))
#' df <- data.frame(age = c(35, 45, 55))
#' prep <- sm_prepare(m, "alive", horizon = 5, steps_per_unit = 12,
#'                    data = df, params = list(scale = 1.0),
#'                    cashflows = cf, views = list(pv = view_pv(0.02)),
#'                    record_interval = 1, threads = 1)
#' r1 <- solve_model(prep, data = df, params = list(scale = 1.0))
#' r2 <- solve_model(prep, data = df, params = list(scale = 1.5))
#' r1$cashflows$pv
#' r2$cashflows$pv
#' options(old)
#' @seealso [solve_model()]
#' @export
sm_prepare <- function(
  model,
  initial,
  horizon,
  steps_per_unit,
  data = NULL,
  params = list(),
  initial_duration = 0,
  probability = prob_state(),
  cashflows = NULL,
  views = NULL,
  record_interval = NULL,
  derived = NULL,
  duration_limits = NULL,
  batch_size = 2000L,
  threads = NULL,
  device = NULL,
  outputs = NULL
) {
  selection <- select_outputs(outputs, cashflows, !missing(probability) || !missing(views))
  if (!is.null(selection)) {
    probability <- selection$probability
    views <- selection$views
  }
  batch_size <- as_int_param(batch_size, "`batch_size`")
  device <- check_device(device)
  threads <- resolve_threads(threads)
  if (is.numeric(horizon) && length(horizon) > 1L) {
    sm_abort(
      "sm_prepare() takes one `horizon`; for per-individual horizons ",
      "call solve_model() directly."
    )
  }

  # Build reusable C++ ProjectionPlan (topology + output routing; zero numeric data kept).
  prep_cpp <- bridge_prepare_projection(
    model,
    initial,
    horizon,
    steps_per_unit,
    data,
    params,
    initial_duration,
    probability,
    cashflows,
    views,
    record_interval,
    derived,
    duration_limits,
    threads
  )

  active_states <- prep_cpp$active$states
  init <- prep_cpp$init
  init_states <- init$states
  cpp_ptr <- prep_cpp$cpp_ptr
  ext_schema <- prepared_ext_schema(prep_cpp$leaves)
  fast_cpp <- isTRUE(prep_cpp$fast_cpp) && !length(ext_schema)
  param_schema <- prepared_param_schema(prep_cpp$leaves, params)

  # Keep only scalar default initial distribution (never retain per-individual
  # numeric vectors from the template call).
  scalar_init <- if (is.null(init$indices)) {
    all(lengths(init$masses) == 1L) && all(lengths(init$durations) == 1L)
  } else {
    length(init$indices) == 1L
  }
  default_init <- if (scalar_init) {
    masses <- if (is.null(init$indices)) {
      lapply(init$masses, as.numeric)
    } else {
      lapply(seq_along(init_states), function(j) .sm_indexed_initial_mass(init$indices, j - 1L))
    }
    durations <- if (is.null(init$indices)) {
      lapply(init$durations, as.numeric)
    } else {
      rep(list(as.numeric(init$duration)), length(init_states))
    }
    list(states = init_states, masses = masses, durations = durations, n = NA_integer_)
  }

  structure(
    list(
      plan = list(grid = prep_cpp$grid, states = active_states),
      model = model,
      cashflows = cashflows,
      views = views,
      probability = probability,
      horizon = horizon,
      steps_per_unit = steps_per_unit,
      record_interval = record_interval,
      derived = derived,
      duration_limits = duration_limits,
      model_states = model$state_space$states,
      init_states = init_states,
      default_init = default_init,
      data_names = prep_cpp$data_names,
      param_names = prep_cpp$param_names,
      S = length(active_states),
      batch_size = batch_size,
      threads = threads,
      device = device,
      output_selection = if (!is.null(selection)) {
        selection[c("keys", "probability_name", "frame", "frames", "view_filters")]
      },
      cpp_ptr = cpp_ptr,
      session_ptr = if (is.null(cpp_ptr)) .sm_test_pointer(0L, .sm_plugin_abi(), 0L, 0L, TRUE),
      param_schema = param_schema,
      ext_schema = ext_schema,
      fast_cpp = fast_cpp
    ),
    class = "sm_prepared"
  )
}

# Record parameter shape/static invariants baked into a prepared plan.
prepared_param_schema <- function(leaves, params) {
  pnames <- names(params) %||% character()
  if (!length(pnames)) {
    return(list())
  }
  out <- vector("list", length(pnames))
  names(out) <- pnames
  for (nm in pnames) {
    v <- params[[nm]]
    d <- dim(v)
    has_table <- FALSE
    has_fixed <- !is.null(d)
    has_static <- FALSE
    static_val <- NULL
    for (leaf in leaves) {
      meta_rc <- leaf$rc %||% if (!is.null(leaf$native) && !is.null(leaf$native$used)) leaf$native
      if (!is.null(meta_rc)) {
        if (nm %in% names(meta_rc$static_params)) {
          has_static <- TRUE
          static_val <- as.double(meta_rc$static_params[[nm]])
        }
        u <- meta_rc$used[[nm]]
        if (!is.null(u)) {
          if (isTRUE(u$table) && !isTRUE(u$plain) && (u$index %||% 0L) == 0L) {
            has_table <- TRUE
          } else if (isTRUE(u$plain) || (u$index %||% 0L) > 0L || isTRUE(u$cond)) {
            has_fixed <- TRUE
          }
        }
      } else if (!is.null(leaf$native)) {
        if (nm %in% (leaf$native$params %||% character())) has_fixed <- TRUE
      } else if (is.function(leaf$fn) && nm %in% (names(formals(leaf$fn)) %||% character())) {
        has_fixed <- TRUE
      }
    }
    out[[nm]] <- list(
      dim = if (is.null(d)) NULL else as.integer(d),
      length = as.integer(length(v)),
      dynamic_len = is.null(d) && !has_static && has_table && !has_fixed,
      static = has_static,
      static_val = static_val
    )
  }
  out
}

# Record shape/static invariants for environment captures (never numeric arrays).
prepared_ext_schema <- function(leaves) {
  checks <- list()
  for (leaf in leaves) {
    if (!is.function(leaf$fn)) {
      next
    }
    env <- environment(leaf$fn)
    meta_rc <- leaf$rc %||% if (!is.null(leaf$native) && !is.null(leaf$native$used)) leaf$native
    if (!is.null(meta_rc) && (length(meta_rc$consts) || length(meta_rc$static_ext))) {
      checks[[length(checks) + 1L]] <- list(
        env = env,
        consts = meta_rc$consts,
        static_ext = meta_rc$static_ext
      )
    }
    if (!is.null(leaf$axis_ir) && length(leaf$axis_ir$consts)) {
      checks[[length(checks) + 1L]] <- list(
        env = env,
        consts = leaf$axis_ir$consts,
        static_ext = NULL
      )
    }
  }
  checks
}

#' @export
print.sm_prepared <- function(x, ...) {
  cat(
    "<sm_prepared> ",
    x$S,
    " states, ",
    x$plan$grid$N,
    " steps\n",
    sep = ""
  )
  if (length(x$data_names)) {
    cat("  data: ", paste(x$data_names, collapse = ", "), "\n", sep = "")
  }
  if (length(x$param_names)) {
    cat("  params: ", paste(x$param_names, collapse = ", "), "\n", sep = "")
  }
  cat("  fast C++ path: ", if (isTRUE(x$fast_cpp)) "yes" else "no", "\n", sep = "")
  invisible(x)
}

match_prepared_list <- function(x, expected, what) {
  if (!length(expected)) {
    if (length(x)) {
      sm_abort(what, " has unexpected entries for this prepared model.")
    }
    return(list())
  }
  nms <- names(x)
  if (length(x) != length(expected)) {
    sm_abort(what, " must contain exactly: ", paste(expected, collapse = ", "), ".")
  }
  if (identical(nms, expected)) {
    return(x)
  }
  ord <- match(expected, nms)
  if (anyNA(ord)) {
    sm_abort(what, " is missing: ", paste(expected[is.na(ord)], collapse = ", "), ".")
  }
  x[ord]
}

check_prepared_params <- function(params_list, schema) {
  if (!length(schema)) {
    return(invisible())
  }
  fmt_shape <- function(d, len) {
    if (is.null(d)) paste0("vector of length ", len) else paste0("array [", paste(d, collapse = "x"), "]")
  }
  for (nm in names(schema)) {
    sc <- schema[[nm]]
    v <- params_list[[nm]]
    d <- dim(v)
    d_int <- if (is.null(d)) NULL else as.integer(d)
    if (!identical(d_int, sc$dim)) {
      sm_abort(
        "Parameter '", nm, "' changed dimensions from ",
        fmt_shape(sc$dim, sc$length), " to ", fmt_shape(d_int, length(v)),
        "; call sm_prepare() again."
      )
    }
    if (isTRUE(sc$static)) {
      if (!(is.numeric(v) || is.logical(v)) || !identical(as.double(v), sc$static_val, num.eq = FALSE)) {
        sm_abort(
          "Parameter '", nm,
          "' was specialized at prepare time and cannot change value in a prepared solve; ",
          "call sm_prepare() again."
        )
      }
    }
    if (isTRUE(sc$dynamic_len)) {
      if (!(is.numeric(v) || is.logical(v)) || !length(v)) {
        sm_abort("Parameter '", nm, "' must be a non-empty numeric vector.")
      }
    } else if (length(v) != sc$length) {
      sm_abort(
        "Parameter '", nm, "' changed length from ", sc$length, " to ", length(v),
        "; call sm_prepare() again."
      )
    }
  }
  invisible()
}

check_prepared_ext <- function(ext_schema) {
  if (!length(ext_schema)) {
    return(invisible())
  }
  for (chk in ext_schema) {
    if (length(chk$consts) && !r_consts_fit(chk$consts, chk$env)) {
      sm_abort(
        "An environment variable captured by a model function changed length or shape ",
        "after sm_prepare(); call sm_prepare() again."
      )
    }
    if (length(chk$static_ext) && !r_static_fits(chk, chk$env)) {
      sm_abort(
        "An environment variable specialized at prepare time changed value; ",
        "call sm_prepare() again."
      )
    }
  }
  invisible()
}

solve_prepared <- function(
  prep,
  initial,
  has_initial,
  initial_duration,
  has_init_dur,
  data,
  params,
  threads,
  id,
  device,
  aggregate,
  weights
) {
  clock <- new_clock()
  live_ptr <- prep$cpp_ptr %||% prep$session_ptr
  if (is.null(live_ptr) || !.sm_ptr_valid(live_ptr)) {
    sm_abort(
      "This `sm_prepared` object was saved and loaded again, so its native state is gone. ",
      "Call sm_prepare() again in this session; save the model instead of the prepared object."
    )
  }
  check_aggregate_args(aggregate, weights, id, prep$probability)
  inputs <- normalize_solve_data(data)
  data_list <- match_prepared_list(inputs$data, prep$data_names, "`data`")
  params <- params %||% list()
  check_solve_params(params)
  params_list <- match_prepared_list(params, prep$param_names, "`params`")
  check_prepared_params(params_list, prep$param_schema)
  check_prepared_ext(prep$ext_schema)

  init <- if (!has_initial) {
    if (is.null(prep$default_init)) {
      sm_abort(
        "`initial` must be supplied because the prepared model was built ",
        "with a per-individual initial distribution."
      )
    }
    if (has_init_dur) {
      check_nonneg(initial_duration, "`initial_duration`")
      d <- as.numeric(initial_duration)
      init_tmp <- prep$default_init
      init_tmp$durations <- rep(list(d), length(init_tmp$states))
      if (length(d) > 1L) init_tmp$n <- length(d)
      init_tmp
    } else {
      prep$default_init
    }
  } else {
    ci <- canonical_initial(
      as_initial(initial, if (has_init_dur) initial_duration else 0),
      prep$model_states
    )
    if (!identical(ci$states, prep$init_states)) {
      sm_abort(
        "`initial` must declare the same initial states as the prepared model: ",
        paste(prep$init_states, collapse = ", "), "."
      )
    }
    ci
  }

  n <- unique(c(inputs$n, init$n))
  n <- n[!is.na(n)]
  if (length(n) > 1L) {
    sm_abort("Initial distribution and `data` have different numbers of individuals.")
  }
  n <- if (length(n)) as.integer(n) else 1L
  check_initial_lengths(init, n)
  threads <- if (is.null(threads)) prep$threads else as_int_param(threads, "`threads`")
  dev <- if (is.null(device)) prep$device else check_device(device)

  init_obj <- if (!is.null(init$indices)) {
    initial_per_individual(init$indices + 1L, init$duration, init$states)
  } else if (length(init$states) == 1L && all(init$masses[[1L]] == 1)) {
    initial_at(init$states[[1L]], init$durations[[1L]])
  } else {
    comps <- Map(function(m, d) list(mass = m, duration = d), init$masses, init$durations)
    names(comps) <- init$states
    initial_distribution(comps, normalise = FALSE)
  }
  bridge_solve(
    model = prep$model,
    initial = init_obj,
    horizon = prep$horizon,
    steps_per_unit = prep$steps_per_unit,
    data = if (length(prep$data_names)) data_list[prep$data_names] else list(),
    params = params_list,
    initial_duration = 0,
    probability = prep$probability,
    cashflows = prep$cashflows,
    views = prep$views,
    record_interval = prep$record_interval,
    derived = prep$derived,
    duration_limits = prep$duration_limits,
    batch_size = prep$batch_size,
    threads = threads,
    id = id,
    device = dev,
    aggregate = aggregate,
    weights = weights,
    selection = prep$output_selection,
    clock = clock,
    prepared_ptr = prep$cpp_ptr
  )
}
