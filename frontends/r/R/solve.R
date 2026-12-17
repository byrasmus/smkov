#' Solve a semi-Markov model for a portfolio
#'
#' Computes state probabilities and expected cashflows with midpoint
#' quadrature on a grid of `steps_per_unit` steps per time unit, over the
#' states reachable from the initial distribution.
#'
#' The selected views determine which cashflows are needed. When
#' `probability = NULL`, the solver can also skip intensities that cannot
#' affect those cashflows.
#'
#' @param model An `sm_model` from [build_model()], or an `sm_prepared` handle
#'   from [sm_prepare()] for fast repeated solves on fresh `data`, `params`,
#'   and `initial` values.
#' @param initial Initial condition: a state name, a per-individual vector of
#'   state names (a character vector or factor, or one-based indices into all
#'   model states), or an
#'   `sm_initial` from [initial_at()], [initial_distribution()] or
#'   [initial_per_individual()].
#' @param horizon A positive time that is a whole number of steps of
#'   `1 / steps_per_unit`, such as `30` or `2.5` years at
#'   `steps_per_unit = 12`, or a numeric vector with one such horizon per
#'   individual. A vector
#'   can supply the portfolio size when `data` and `initial` give no individual
#'   count. When horizons or starting states differ, the solver's portfolio
#'   planner automatically partitions them into optimal structural and horizon
#'   buckets, records `NA` in `probability` after each individual's horizon,
#'   sets streamed `cashflows` to `0` in intervals completely past the horizon
#'   (including any partial final interval up to `horizon[i]`), and sums
#'   cumulated views strictly over `[0, horizon[i]]`.
#' @param steps_per_unit Positive integer number of solver steps per unit.
#' @param data A data frame (or list of equal-length vectors) with one row per
#'   individual. Each column has a unique, non-empty name used by functions
#'   and contains one value per individual.
#' @param params A list of constants with unique, non-empty names, passed
#'   unchanged to functions that name them (coefficients, fitted model objects,
#'   interest rates, ...).
#' @param initial_duration Starting duration(s) for the state-name forms of
#'   `initial`; scalar or one per individual. User functions (intensities,
#'   payments, weights, events, and `derived` fields) may also declare
#'   `initial_duration` as an argument when the starting duration per individual
#'   is unambiguous.
#' @param probability A probability output (see [probability_outputs]), a
#'   custom function of the solver state (with a scalar `horizon`), or `NULL`
#'   to skip probabilities.
#' @param cashflows An `sm_cashflows` declaration, or `NULL`.
#' @param views Named list of cashflow views (see [cashflow_views]); a formula
#'   such as `~ annuity + death` is the sum of those components. Defaults to
#'   `list(raw = view_raw())` when `cashflows` is given.
#' @param outputs Optional named list of exactly the outputs to compute. Use
#'   any number of [cashflow views][cashflow_views] (or formulas) and at most one
#'   [probability output][probability_outputs] or custom probability function.
#'   For example, `list(pv = view_pv(0.03))` computes only present value, and
#'   `list(occupancy = prob_state(), pv = view_pv(0.03))` also records state
#'   probabilities. Leave `probability` and `views` at their defaults when
#'   supplying `outputs`.
#' @param record_interval Time between recordings, in the model's time unit:
#'   probabilities are recorded and cashflows streamed every
#'   `record_interval`, e.g. `1` for once per year when the unit is a year.
#'   It must be a whole number of steps (`1 / steps_per_unit`) and, for a
#'   scalar `horizon`, divide `horizon`. For a vector `horizon`, any partial
#'   final interval up to `horizon[i]` is included in both streamed and
#'   cumulated cashflows. By default every step.
#' @param derived Named list of additional derived fields for this solve.
#' @param duration_limits `NULL`, or cutoffs in duration from
#'   [duration_limits()] that approximate the solve to make it cheaper.
#' @param batch_size Number of individuals solved together. Smaller batches
#'   use less memory.
#' @param threads Number of OpenMP threads used by the C++ solver. By default
#'   all processors are used (override with `options(smkov.threads = )`).
#'   All parallelism is in C++; R code is never run in parallel. When
#'   individuals share everything that drives the states and a compiled kernel
#'   solves them as groups, every thread solves the states once, and fewer
#'   threads can be faster: the first solves of such a model try a few thread
#'   counts up to `threads`, and later solves use the fastest. The choice is
#'   kept in the compile cache (thread counts and times only) and used by
#'   later sessions on the same machine. Results do not depend on the thread
#'   count.
#' @param id Optional unique, non-missing identifiers of the individuals, used as
#'   dimnames and by `as.data.frame()`.
#' @param device Execution device: `"auto"` (default, picks the fastest
#'   available device for the model and hardware), `"cpu"`, or `"gpu"`
#'   (optionally `"gpu:1d"`, `"gpu:2d"`, or `"gpu:cohort"` to force a GPU
#'   layout). `NULL` reads `options(smkov.device = "auto")`. Use [sm_devices()]
#'   to list the host CPU and any detected IEEE-754 float64 OpenCL GPUs.
#' @param aggregate If `TRUE`, collapse individuals with identical active
#'   covariates and starting durations into weighted super-individuals before
#'   solving (exploiting exact linearity of the semi-Markov equations in the
#'   initial distribution) and return exact portfolio totals (a single
#'   aggregated portfolio entry). Incompatible with `id` and custom
#'   `probability` functions.
#' @param weights Optional finite non-negative individual weights (length 1 or
#'   one per individual) used only when `aggregate = TRUE`. Defaults to `1` per
#'   individual. For per-individual solves, pass `weights` to
#'   [summary.sm_result()] or [as.data.frame.sm_result()].
#' @return An object of class `sm_result` with elements
#'   * `states`: reachable states in solver order,
#'   * `times`: recording times (including `0`),
#'   * `probability`: the probability output with time first (or `NULL`),
#'   * `cashflows`: named list of view results (or `NULL`); streamed views
#'     are `[interval, individual]` matrices, terminal views are vectors.
#'   * `outputs`: when requested through `outputs`, a list with the requested
#'     names and order. The same values are also available through
#'     `probability` and `cashflows`.
#' @section Hints:
#' When a solve has to take a slow path, `solve_model()` says so once per R
#' session. The most important case is an R function whose value varies over
#' individuals, time and duration together, such as
#' `function(t, d, age) f(t, age) * g(d)`: it is evaluated in R at every time
#' step, which can be an order of magnitude slower than
#' `sm_product(function(t, age) f(t, age), function(d) g(d))`. The hint names
#' the function. `options(smkov.hints = FALSE)` switches hints off.
#' @section R functions:
#' An intensity, payment or weight written as a plain R function is split by
#' the inputs its parts read and compiled in process through the shared IR,
#' including runtime table lookups ([sm_lookup()], [sm_interp()], `tbl[idx]`,
#' `mat[i, j]`, `mat[cbind(i, j)]`), [findInterval()], [approx()], and
#' [stats::approxfun()]. By default (`options(smkov.allow_fallback = FALSE)`),
#' unintended slow multi-axis or per-step R fallbacks stop with an error naming
#' the expression, diagnostic code, rewrite advice, and opt-out. Set
#' `options(smkov.allow_fallback = TRUE)` to allow slow R fallback, or
#' `options(smkov.auto_r = FALSE)` to disable automatic compilation. Explicit
#' [intensity_from_model()], [sm_predict()], and custom `probability` callbacks
#' remain allowed. See [sm_r()].
#' @section Compiled kernels:
#' Every solve runs on the compiled solver kernel, built in-process for the
#' model structure (states, transitions, cashflows, views and factor shapes —
#' never data values, horizon, or portfolio size) and cached across calls.
#' Call [sm_report()] to inspect execution details.
#' @section Devices:
#' By default `device = "auto"` picks between the multi-core CPU solver and any
#' detected strict IEEE-754 float64 OpenCL GPU, learning from measured timings
#' across sessions (timings and mode names only, never numerical results). If no
#' float64 GPU is available or GPU execution fails, the solver falls back to the
#' CPU and warns once per session for that reason. Set `device = "cpu"` or
#' `options(smkov.device = "cpu")` to stay on the CPU. See [sm_devices()].
#' @examples
#' old <- options(smkov.auto_r = FALSE)
#' ss <- state_space(c("healthy", "disabled", "dead"),
#'                   c("healthy -> disabled", "healthy -> dead",
#'                     "disabled -> healthy", "disabled -> dead"))
#' model <- build_model(ss, transitions = list(
#'   "healthy -> disabled" = function(t, age) 0.0004 * exp(0.06 * (age + t - 20)),
#'   "healthy -> dead"     = function(t, age) 0.00005 * exp(0.09 * (age + t - 20)),
#'   "disabled -> healthy" = function(d) 0.8 * exp(-0.7 * d) + 0.05,
#'   "disabled -> dead"    = sm_product(function(t, age) 0.0002 * exp(0.08 * (age + t - 20)),
#'                                      function(d) 1 + 0.5 * exp(-d))
#' ))
#' cf <- cashflows(ss,
#'   premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
#'   annuity = cf_state_rate(disabled = function(d, salary) 0.6 * salary * (d >= 0.25)),
#'   death   = cf_transition_lump("healthy -> dead" = function(salary) 2 * salary)
#' )
#' portfolio <- data.frame(age = c(30, 45, 60), salary = c(4e5, 5e5, 6e5))
#' res <- solve_model(model, "healthy", horizon = 10, steps_per_unit = 12,
#'   data = portfolio, record_interval = 1, cashflows = cf,
#'   views = list(pv = view_pv(0.02)), threads = 1)
#' res$probability[11, , ]
#' res$cashflows$pv
#' options(old)
#' @seealso [sm_prepare()] to prepare a model once for fast repeated solves,
#'   [sm_check()] to check a solve's inputs and output size without
#'   solving, [sm_devices()] for available CPU and GPU devices, and
#'   [plot.sm_result()], [summary.sm_result()] and
#'   [as.data.frame.sm_result()] for the result.
#' @export
solve_model <- function(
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
  id = NULL,
  device = NULL,
  aggregate = FALSE,
  weights = NULL,
  outputs = NULL
) {
  check_id(id)
  if (inherits(model, "sm_prepared")) {
    fixed <- c(
      if (!missing(horizon)) {
        "`horizon`"
      },
      if (!missing(steps_per_unit)) {
        "`steps_per_unit`"
      },
      if (!missing(probability)) {
        "`probability`"
      },
      if (!missing(cashflows)) {
        "`cashflows`"
      },
      if (!missing(views)) {
        "`views`"
      },
      if (!missing(outputs)) {
        "`outputs`"
      },
      if (!missing(record_interval)) {
        "`record_interval`"
      },
      if (!missing(derived)) {
        "`derived`"
      },
      if (!missing(duration_limits)) {
        "`duration_limits`"
      },
      if (!missing(batch_size)) {
        "`batch_size`"
      }
    )
    if (length(fixed)) {
      sm_abort(
        "Cannot override ",
        paste(fixed, collapse = ", "),
        " on an `sm_prepared` model; pass them to sm_prepare()."
      )
    }
    return(solve_prepared(
      model,
      initial = if (!missing(initial)) {
        initial
      },
      has_initial = !missing(initial) && !is.null(initial),
      initial_duration = if (!missing(initial_duration)) {
        initial_duration
      },
      has_init_dur = !missing(initial_duration),
      data = data,
      params = params,
      threads = threads,
      id = id,
      device = device,
      aggregate = aggregate,
      weights = weights
    ))
  }
  selection <- if (!is.null(outputs)) {
    select_outputs(outputs, cashflows, !missing(probability) || !missing(views))
  }
  if (!is.null(selection)) {
    probability <- selection$probability
    views <- selection$views
  }
  bridge_solve(
    model = model,
    initial = initial,
    horizon = horizon,
    steps_per_unit = steps_per_unit,
    data = data,
    params = params,
    initial_duration = initial_duration,
    probability = probability,
    cashflows = cashflows,
    views = views,
    record_interval = record_interval,
    derived = derived,
    duration_limits = duration_limits,
    batch_size = batch_size,
    threads = threads,
    id = id,
    device = device,
    aggregate = aggregate,
    weights = weights,
    selection = selection,
    clock = new_clock()
  )
}

# `aggregate` sums the individuals before the solve, so nothing that names one
# of them can be used with it.
check_aggregate_args <- function(aggregate, weights, id, probability) {
  check_flag(aggregate, "`aggregate`")
  if (!aggregate && !is.null(weights)) {
    sm_abort(
      "`weights` is only used when `aggregate = TRUE`; ",
      "for per-individual results pass `weights` to summary() or as.data.frame()."
    )
  }
  if (aggregate) {
    if (!is.null(id)) {
      sm_abort("`id` cannot be used with `aggregate = TRUE`.")
    }
    if (is.function(probability)) {
      sm_abort("`aggregate = TRUE` is not supported with a custom `probability` function.")
    }
  }
}

select_outputs <- function(outputs, cashflows, explicit_legacy) {
  if (is.null(outputs)) {
    return(NULL)
  }
  if (explicit_legacy) {
    sm_abort("Use `outputs` on its own. Omit `probability` and `views`.")
  }
  keys <- names(outputs)
  if (
    !is.list(outputs) ||
      !length(outputs) ||
      is.null(keys) ||
      anyNA(keys) ||
      any(!nzchar(keys)) ||
      anyDuplicated(keys)
  ) {
    sm_abort("`outputs` must be a non-empty list with unique, non-empty names.")
  }
  is_view <- vapply(outputs, inherits, TRUE, what = c("sm_view", "formula"))
  is_prob <- vapply(outputs, function(x) inherits(x, "sm_prob") || is.function(x), TRUE)
  bad <- which(!(is_view | is_prob))
  if (length(bad)) {
    sm_abort(
      "Output '",
      keys[bad[1L]],
      "' must be a view_*() or prob_*() output, a formula such as ~ a + b, ",
      "or a probability function."
    )
  }
  if (sum(is_prob) > 1L) {
    sm_abort(
      "`outputs` can request one probability output. ",
      "Use prob_components() or prob_full() for multiple probability components."
    )
  }
  probability <- if (any(is_prob)) {
    outputs[[which(is_prob)]]
  }
  frame <- if (inherits(probability, "sm_prob")) {
    probability
  }
  raw_views <- if (any(is_view) || !is.null(cashflows)) {
    outputs[is_view]
  }
  view_filters <- list()
  if (length(raw_views)) {
    for (vn in names(raw_views)) {
      v <- raw_views[[vn]]
      if (has_view_filter(v)) {
        view_filters[[vn]] <- list(from = v$from, to = v$to, id = v$id)
      }
    }
  }
  list(
    keys = keys,
    probability_name = keys[is_prob],
    # what is recorded, and how `outputs` returns it
    probability = if (is.null(frame)) probability else new_prob(frame$type),
    frame = frame,
    views = if (length(raw_views)) strip_view_filters(raw_views) else raw_views,
    view_filters = view_filters,
    # the outputs returned as data frames
    frames = keys[vapply(outputs, wants_frame, TRUE)]
  )
}

# `frame` (prob_frame_context()) and `view_filters` (view_frame_context()) hold
# the pre-validated row selections for data-frame outputs.
attach_outputs <- function(result, selection, frame, view_filters = NULL) {
  if (is.null(selection)) {
    return(result)
  }
  values <- result$cashflows[intersect(names(result$cashflows), selection$keys)]
  for (key in intersect(selection$frames, names(values))) {
    values[[key]] <- view_frame(result, key, view_filters[[key]])
  }
  if (length(selection$probability_name)) {
    values[selection$probability_name] <- list(
      if (is.null(frame)) {
        result$probability
      } else {
        prob_frame(result, frame)
      }
    )
  }
  result$outputs <- values[selection$keys]
  result
}

# Phase timings of a solve, switched on with options(smkov.timing = TRUE):
# the result then carries attr(result, "timing"), the seconds spent on
# planning, tabulating R functions ("tabulate"), the C++ solver ("solve"),
# collecting its output ("collect") and assembling the result.
new_clock <- function() {
  on <- isTRUE(getOption("smkov.timing", FALSE))
  acc <- numeric()
  last <- if (on) {
    proc.time()[["elapsed"]]
  } else {
    0
  }
  clock_frame <- environment() # nolint: object_usage_linter. Updated by lap().
  list(
    on = on,
    lap = function(what) {
      if (!on) {
        return(invisible())
      }
      now <- proc.time()[["elapsed"]]
      clock_frame$acc[what] <- (if (is.na(acc[what])) {
        0
      } else {
        acc[what]
      }) +
        (now - last)
      assign("last", now, envir = clock_frame)
      invisible()
    },
    report = function() acc
  )
}
