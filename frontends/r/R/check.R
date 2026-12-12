#' Check a solve without running it
#'
#' `sm_check()` takes the arguments of [solve_model()] and does everything a
#' solve does before the solver starts: it validates the model, cashflows,
#' views, data and settings, reduces the model to the states reachable from
#' the initial distribution and plans the outputs. It then reports the grid
#' and the size of each output instead of solving, so a mistake or an output
#' too large for memory shows up before a solve. It allocates the returned
#' recording times without building the solver's per-step grid arrays.
#'
#' Nothing is added to [solve_model()]: a solve checks the same things
#' itself, in the same code. Planning can compile R functions (see
#' [sm_r()]); the compiled code is cached and reused by the solve that
#' follows.
#'
#' @inheritParams solve_model
#' @return An object of class `sm_check`, a list with
#'   * `individuals`, `states` (reachable states in solver order),
#'     `steps` (time steps), `times` (recording times) and `batches`,
#'   * `duration_limits` as resolved,
#'   * `outputs`: a data frame with one row per output (`output`, `shape`
#'     and `bytes`, the estimated numeric storage as a double). `bytes` is
#'     `NA` when a custom probability callback determines the size.
#' @examples
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list(
#'   "alive -> dead" = function(age) 0.001 * exp(0.1 * (age - 40))
#' ))
#' cf <- cashflows(ss, pension = cf_state_rate(alive = 1000))
#' sm_check(m, "alive", horizon = 40, steps_per_unit = 12, record_interval = 1,
#'          data = data.frame(age = c(40, 50, 60)), cashflows = cf,
#'          views = list(yearly = view_raw(), pv = view_pv(0.03)))
#' @export
sm_check <- function(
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
  outputs = NULL
) {
  selection <- select_outputs(outputs, cashflows, !missing(probability) || !missing(views))
  if (!is.null(selection)) {
    probability <- selection$probability
    views <- selection$views
  }
  batch_size <- as_int_param(batch_size, "`batch_size`")
  resolve_threads(threads) # checked like solve_model() does; not needed to plan
  device <- check_device(device)
  check_id(id)
  if (is.factor(initial)) {
    initial <- as.character(initial)
  }
  delayedAssign(
    "portfolio_inputs",
    portfolio_normalize_inputs(model, initial, initial_duration, data, horizon)
  )
  if (should_use_portfolio_planner(initial, horizon, probability, portfolio_inputs)) {
    return(check_portfolio(
      model = model,
      initial = initial,
      horizon = horizon,
      steps_per_unit = steps_per_unit,
      norm = portfolio_inputs,
      params = params,
      initial_duration = initial_duration,
      probability = probability,
      cashflows = cashflows,
      views = views,
      record_interval = record_interval,
      derived = derived,
      duration_limits = duration_limits,
      batch_size = batch_size,
      id = id,
      device = device,
      selection = selection
    ))
  }
  st <- solve_settings(horizon, steps_per_unit, record_interval, duration_limits)
  plan <- prepare_plan(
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
    st,
    derived,
    batch_size,
    materialize_grid = FALSE
  )
  check_plan_functions(plan)
  if (!is.null(id) && length(id) != plan$n) {
    sm_abort("`id` must have one value per individual.")
  }
  grid <- plan$grid
  intervals <- grid$N %/% grid$record_every
  structure(
    list(
      individuals = plan$n,
      states = plan$states,
      steps = grid$N,
      times = (0:intervals) * grid$record_every * grid$h,
      batches = ceiling(plan$n / batch_size),
      duration_limits = structure(st$limits, class = "sm_duration_limits"),
      outputs = checked_outputs(plan, selection, intervals)
    ),
    class = "sm_check"
  )
}

checked_outputs <- function(
  plan,
  selection,
  intervals,
  state_count = plan$S,
  point_count = sum(plan$has_point)
) {
  individuals <- plan$n
  rows <- lapply(unname(plan$ir$cf$views), function(view) {
    sources <- length(view$leaves)
    name <- if (is.null(selection)) {
      paste0("view ", view$name)
    } else {
      view$name
    }
    bytes <- 8 * sources * individuals
    if (isTRUE(view$terminal)) {
      shape <- sprintf("cumulated: %d x %d individuals", sources, individuals)
      list(name, shape, bytes)
    } else {
      shape <- sprintf(
        "streamed: %d x %d intervals x %d individuals",
        sources,
        intervals,
        individuals
      )
      list(name, shape, bytes * intervals)
    }
  })
  probability <- plan$probability
  if (!is.null(probability)) {
    type <- if (is.function(probability)) {
      "custom"
    } else {
      probability$type
    }
    name <- if (is.null(selection)) {
      paste0("probability (", type, ")")
    } else {
      selection$probability_name
    }
    row <- checked_probability_row(
      type,
      name,
      plan$grid,
      intervals,
      individuals,
      state_count,
      point_count
    )
    rows <- c(list(row), rows)
  }
  outputs <- data.frame(
    output = vapply(rows, `[[`, "", 1L),
    shape = vapply(rows, `[[`, "", 2L),
    bytes = vapply(rows, `[[`, 0, 3L),
    stringsAsFactors = FALSE
  )
  if (!is.null(selection)) {
    outputs <- outputs[match(selection$keys, outputs$output), , drop = FALSE]
    rownames(outputs) <- NULL
  }
  outputs
}

checked_probability_row <- function(type, name, grid, intervals, individuals, states, points) {
  if (identical(type, "custom")) {
    return(list(name, "list", NA_real_))
  }
  times <- as.double(intervals) + 1
  # The records the solver keeps for this output, counted by the engine.
  mask <- probability_record(type, !is.null(grid$P))$mask
  cells <- .sm_record_values(
    mask,
    times,
    as.double(individuals),
    as.integer(states),
    as.integer(points),
    as.integer(grid$Kr)
  )
  shape <- "list"
  if (type %in% c("state", "density_marginal", "density")) {
    shape <- sprintf("%.0f times x %d individuals x %d states", times, individuals, states)
    if (identical(type, "density")) {
      shape <- paste0(shape, " x ", grid$Kr, " duration cells")
    }
  }
  list(name, shape, 8 * cells)
}

#' @export
print.sm_check <- function(x, ...) {
  cat(
    "<sm_check> ",
    x$individuals,
    " individuals in ",
    x$batches,
    " batch",
    if (x$batches != 1L) {
      "es"
    },
    "\n",
    sep = ""
  )
  cat("  reachable states: ", paste(x$states, collapse = ", "), "\n", sep = "")
  cat(
    "  grid: ",
    x$steps,
    " steps, ",
    length(x$times),
    " recording times from 0 to ",
    format(x$times[length(x$times)]),
    "\n",
    sep = ""
  )
  lim <- x$duration_limits
  if (!all(vapply(lim, is.null, TRUE))) {
    cat("  ")
    print(lim)
  }
  if (nrow(x$outputs)) {
    cat("  outputs:\n")
    for (i in seq_len(nrow(x$outputs))) {
      b <- x$outputs$bytes[i]
      cat(
        "    ",
        x$outputs$output[i],
        ": ",
        x$outputs$shape[i],
        if (!is.na(b)) {
          paste0(" (", format_bytes(b), ")")
        },
        "\n",
        sep = ""
      )
    }
    total <- sum(x$outputs$bytes, na.rm = TRUE)
    cat(
      "  total output: ",
      format_bytes(total),
      if (anyNA(x$outputs$bytes)) {
        " plus outputs of unknown size"
      },
      "\n",
      sep = ""
    )
  }
  invisible(x)
}

check_plan_functions <- function(plan) {
  known <- c("t", "d", names(plan$data), names(plan$params), names(plan$ir$fields))
  check_fn <- function(fn, label) {
    if (!is.function(fn)) {
      return(invisible())
    }
    a <- fn_args(fn)
    for (nm in a$unused) {
      if (!(nm %in% known)) {
        unknown_function_argument(label, nm)
      }
    }
    for (nm in a$names) {
      if (!(nm %in% known) && arg_required(a, nm)) {
        unknown_function_argument(label, nm)
      }
    }
  }
  for (node in plan$ir$nodes) {
    if (identical(node$op, "input")) {
      check_fn(node$input, "Event input")
    } else if (identical(node$op, "factor") && !is.null(node$leaf$fn)) {
      check_fn(node$leaf$fn, node$leaf$label %||% "Model function")
    }
  }
  for (nm in names(plan$ir$fields)) {
    check_fn(plan$ir$fields[[nm]], paste0("Derived field '", nm, "'"))
  }
}

format_bytes <- function(b) {
  units <- c("B", "KB", "MB", "GB", "TB")
  i <- if (b > 0) {
    min(length(units), floor(log(b, 1024)) + 1L)
  } else {
    1L
  }
  paste0(format(signif(b / 1024^(i - 1L), 3L)), " ", units[i])
}
