# ---- plan -----------------------------------------------------------------

as_int_param <- function(x, what) {
  if (!is_scalar_number(x) || x != round(x) || x <= 0) {
    sm_abort(what, " must be a positive integer.")
  }
  if (x > .Machine$integer.max) {
    sm_abort(what, " must be at most ", .Machine$integer.max, ".")
  }
  as.integer(x)
}

check_limit <- function(x, what) {
  if (is.null(x)) {
    return(NULL)
  }
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || !is.finite(x) || x < 0) {
    sm_abort(what, " must be NULL or a finite non-negative number.")
  }
  as.numeric(x)
}

resolve_grid_settings <- function(steps_per_unit, record_interval, duration_limits) {
  if (is.null(record_interval)) {
    every <- 1L
  } else {
    if (!is_scalar_number(record_interval) || record_interval <= 0) {
      sm_abort("`record_interval` must be a single positive number of time units.")
    }
    every <- .sm_resolve_record_every(as.integer(steps_per_unit), as.numeric(record_interval))
  }
  if (is.null(duration_limits)) {
    duration_limits <- duration_limits()
  }
  if (!inherits(duration_limits, "sm_duration_limits")) {
    sm_abort("`duration_limits` must be NULL or come from duration_limits().")
  }
  list(record_every = every, limits = unclass(duration_limits))
}

# The steps of a scalar horizon: a positive time that is a whole number of
# steps, such as 2.5 at 12 steps per unit.
horizon_steps <- function(horizon, steps_per_unit) {
  if (!is_scalar_number(horizon) || !is.finite(horizon) || horizon <= 0) {
    sm_abort("`horizon` must be a positive number, or one per individual.")
  }
  if (as.double(horizon) * steps_per_unit > .Machine$integer.max) {
    sm_abort("`horizon` spans too many steps. Reduce `horizon` or `steps_per_unit`.")
  }
  .sm_resolve_horizons(as.numeric(horizon), steps_per_unit, 1L)
}

# A scalar solve requires complete recording intervals. Portfolio policies can end mid-interval.
solve_settings <- function(horizon, steps_per_unit, record_interval, duration_limits) {
  steps_per_unit <- as_int_param(steps_per_unit, "`steps_per_unit`")
  n_steps <- horizon_steps(horizon, steps_per_unit)
  settings <- resolve_grid_settings(steps_per_unit, record_interval, duration_limits)
  if (n_steps %% settings$record_every) {
    sm_abort(
      "`record_interval` (",
      format(record_interval),
      ") must divide `horizon` (",
      horizon,
      ")."
    )
  }
  settings
}

# Recording intervals covering `n_steps` steps (smkov::plan::recording_intervals()).
recording_intervals <- function(n_steps, record_every) {
  .sm_recording_intervals(n_steps, record_every)
}

#' Duration limits of a solve
#'
#' Cutoffs in duration (time since entering the current state) that make
#' [solve_model()] cheaper at the price of an approximation. Each is `NULL`
#' (no limit) or a finite non-negative number in the model's time unit.
#'
#' * `intensity`, `payment`: intensities (payments) are evaluated at
#'   `min(d, L)`, i.e. held constant in duration above `L`. Fewer distinct
#'   durations are evaluated.
#' * `probability`: continuous probability older than `P` is merged into one
#'   tail cell at duration `P`, reducing work from quadratic to linear in
#'   the horizon. Initial point masses keep their exact durations.
#'
#' See `vignette("long-horizons")` for when the approximation is exact
#' and how to check its error.
#'
#' @param intensity,payment,probability The limits `L` and `P`.
#' @return An `sm_duration_limits` for the `duration_limits` argument of
#'   [solve_model()].
#' @examples
#' duration_limits(intensity = 5, probability = 10)
#' @export
duration_limits <- function(intensity = NULL, payment = NULL, probability = NULL) {
  structure(
    list(
      intensity = check_limit(intensity, "`intensity`"),
      payment = check_limit(payment, "`payment`"),
      probability = check_limit(probability, "`probability`")
    ),
    class = "sm_duration_limits"
  )
}

#' @export
print.sm_duration_limits <- function(x, ...) {
  show <- function(v) {
    if (is.null(v)) {
      "none"
    } else {
      format(v)
    }
  }
  cat(
    "<sm_duration_limits> intensity: ",
    show(x$intensity),
    ", payment: ",
    show(x$payment),
    ", probability: ",
    show(x$probability),
    "\n",
    sep = ""
  )
  invisible(x)
}

same_state_space <- function(a, b) identical(a$states, b$states) && identical(a$keys, b$keys)

check_solve_input_names <- function(input, what) {
  if (!length(input)) {
    return(invisible())
  }
  input_names <- names(input)
  if (is.null(input_names) || anyNA(input_names) || any(!nzchar(input_names))) {
    sm_abort(what, " must have non-empty names. Name every entry.")
  }
  duplicate <- anyDuplicated(input_names)
  if (duplicate > 0L) {
    sm_abort("Duplicate name '", input_names[[duplicate]], "' in ", what, ". Use unique names.")
  }
}

normalize_solve_data <- function(data) {
  # A data frame without columns still has one row per individual.
  rows <- NA_integer_
  if (is.null(data)) {
    data <- list()
  } else if (is.data.frame(data)) {
    # A plain named list, without as.list()'s method dispatch: the prepared
    # solve passes through here on every call. Only `names` is kept, also
    # for subclasses such as data.table that carry attributes of their own.
    rows <- .row_names_info(data, 2L)
    data <- unclass(data)
    attributes(data) <- list(names = names(data))
  }
  if (!is.list(data)) {
    sm_abort("`data` must be a data frame or a named list of vectors.")
  }
  if (identical(rows, 0L)) {
    sm_abort("`data` has no rows. Pass at least one individual.")
  }
  if (!length(data)) {
    return(list(data = data, n = rows))
  }
  check_solve_input_names(data, "`data`")
  column_lengths <- lengths(data, use.names = FALSE)
  individuals <- column_lengths[[1L]]
  if (length(column_lengths) > 1L && any(column_lengths != individuals)) {
    sm_abort("All `data` columns must have the same length.")
  }
  if (!individuals) {
    sm_abort("`data` has no rows. Pass at least one individual.")
  }
  if (individuals > .Machine$integer.max) {
    sm_abort("`data` has too many individuals. Split it into smaller sets.")
  }
  # Validate dimensions before row subsetting can flatten a matrix column.
  for (i in seq_along(data)) {
    if (length(dim(data[[i]])) > 1L) {
      sm_abort("`data` column '", names(data)[[i]], "' must be a vector. Use one value per policy.")
    }
  }
  list(data = data, n = individuals)
}

# Results are named by view, so a missing or repeated name would drop a view.
# An empty list asks for no cashflow output.
check_views <- function(views) {
  if (is.list(views) && !inherits(views, "sm_view") && !length(views)) {
    return(invisible(views))
  }
  keys <- names(views)
  if (
    !is.list(views) ||
      inherits(views, "sm_view") ||
      is.null(keys) ||
      anyNA(keys) ||
      any(!nzchar(keys)) ||
      anyDuplicated(keys) > 0L
  ) {
    sm_abort(
      "`views` must be a list of view_*() outputs with unique, non-empty names, ",
      "for example list(pv = view_pv(0.02))."
    )
  }
  invisible(views)
}

check_solve_params <- function(params) {
  if (!is.list(params)) {
    sm_abort("`params` must be a named list.")
  }
  check_solve_input_names(params, "`params`")
}

check_initial_lengths <- function(init, n) {
  for (what in c("masses", "durations")) {
    if (!all(lengths(init[[what]]) %in% c(1L, n))) {
      sm_abort("Initial ", what, " must have length 1 or ", n, ".")
    }
  }
}

prepare_plan <- function(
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
  settings,
  derived,
  batch_size,
  explicit_steps = 0L,
  allow_partial_record = FALSE,
  n_individuals = NULL,
  materialize_grid = TRUE
) {
  check_model(model)
  ss <- model$state_space
  steps_per_unit <- as_int_param(steps_per_unit, "`steps_per_unit`")
  if (explicit_steps == 0L) {
    explicit_steps <- horizon_steps(horizon, steps_per_unit)
  }
  horizon <- as.integer(explicit_steps)
  record_every <- settings$record_every
  limits <- settings$limits
  grid <- .sm_grid(
    horizon,
    steps_per_unit,
    record_every,
    limits$probability,
    limits$intensity,
    limits$payment,
    steps = as.integer(explicit_steps),
    allow_partial_record = isTRUE(allow_partial_record),
    materialize = materialize_grid
  )

  if (!is.null(views) && is.null(cashflows)) {
    sm_abort("`views` requires `cashflows`.")
  }
  if (!is.null(cashflows)) {
    if (!inherits(cashflows, "sm_cashflows")) {
      sm_abort("`cashflows` must come from cashflows().")
    }
    if (!same_state_space(cashflows$state_space, ss)) {
      sm_abort("`cashflows` must be declared on the model's state space.")
    }
    if (is.null(views)) {
      views <- list(raw = view_raw())
    }
    check_views(views)
    views <- plan_views(views)
    views <- resolve_view_formulas(views, names(cashflows$components))
  }
  if (!is.null(probability) && !inherits(probability, "sm_prob") && !is.function(probability)) {
    sm_abort("`probability` must be a prob_*() output, a function or NULL.")
  }
  probability <- plan_probability(probability)

  inputs <- normalize_solve_data(data)
  data <- inputs$data
  check_solve_params(params)
  bad <- intersect(c(names(data), names(params)), .reserved_names)
  if (length(bad)) {
    sm_abort("Reserved input name '", bad[1L], "'.")
  }
  both <- intersect(names(data), names(params))
  if (length(both)) {
    sm_abort("'", both[1L], "' appears in both `data` and `params`.")
  }

  # initial distribution and reduction
  init <- canonical_initial(as_initial(initial, initial_duration), ss$states)
  n <- c(inputs$n, init$n, n_individuals)
  n <- unique(n[!is.na(n)])
  if (length(n) > 1L) {
    sm_abort("Initial distribution and `data` have different numbers of individuals.")
  }
  n <- if (length(n)) {
    n
  } else {
    1L
  }
  check_initial_lengths(init, n)

  solve_derived <- check_derived(derived, "solve")
  binds_initial_duration <- model_uses_initial_duration(model, cashflows, views, solve_derived)
  if (binds_initial_duration) {
    data <- bind_initial_duration_data(data, init, n)
  }

  fields <- build_field_graph(
    list(
      model = model$derived,
      cashflows = if (!is.null(cashflows)) {
        cashflows$derived
      },
      solve = solve_derived
    ),
    names(data),
    names(params)
  )

  key <- if (reuse_enabled()) {
    plan_key(
      model,
      cashflows,
      views,
      probability,
      derived,
      init$states,
      list(
        grid$N,
        steps_per_unit,
        record_every,
        limits$probability,
        limits$intensity,
        limits$payment
      ),
      data,
      params,
      batch_size
    )
  }
  hit <- if (!is.null(key)) {
    plan_lookup(key)
  }
  if (!is.null(hit)) {
    e <- hit$entry
    if (length(e$glm_domains)) {
      check_glm_domains(e$glm_domains, data, params)
    }
    return(list(
      model = model,
      states = e$states,
      S = e$S,
      ir = plan_rebind(e, hit$functions),
      has_point = e$has_point,
      init = init,
      n = n,
      data = data,
      params = params,
      binds_initial_duration = binds_initial_duration,
      grid = grid,
      probability = probability,
      glm_domains = e$glm_domains,
      global_cache = new.env(parent = emptyenv())
    ))
  }

  # The plan by name (smkov::model::plan_model()): the reduced states, the
  # exits the outputs need in solver order, the cashflow tasks and
  # attachments, and the views. R names the payments and views; the engine
  # plans; R attaches its functions to the result.
  comp_names <- names(cashflows$components)
  core_names <- names(cashflows$cores)
  kind_codes <- engine_const()$cashflow_kind
  named_components <- Map(
    function(comp, name) {
      keys <- names(comp$payments)
      scaled <- vapply(comp$payments, inherits, TRUE, "sm_scaled")
      edge <- if (comp$kind == "transition_lump") {
        ss$transitions[match(keys, ss$keys), , drop = FALSE]
      }
      list(
        name = name,
        kind = kind_codes[[comp$kind]],
        where = if (is.null(edge)) {
          as.character(keys)
        } else {
          edge[, 1L]
        },
        target = if (is.null(edge)) {
          character()
        } else {
          edge[, 2L]
        },
        core = vapply(
          seq_along(keys),
          function(i) {
            if (scaled[i]) {
              match(comp$payments[[i]]$core, core_names) - 1L
            } else {
              -1L
            }
          },
          0L
        ),
        weighted = vapply(
          seq_along(keys),
          function(i) scaled[i] && !identical(comp$payments[[i]]$weight, 1),
          TRUE
        ),
        event_key = switch(
          comp$kind,
          scheduled_event = rep(as.character(comp$when_id), length(keys)),
          duration_event = vapply(keys, function(k) comp$at_ids[[k]], "", USE.NAMES = FALSE),
          rep("", length(keys))
        )
      )
    },
    cashflows$components,
    comp_names
  )
  view_codes <- if (length(views)) {
    engine_const("view_type")
  }
  named_views <- lapply(names(views), function(vn) {
    v <- views[[vn]]
    if (!inherits(v, "sm_view")) {
      sm_abort("View '", vn, "' must be created with a view_*() function.")
    }
    raw <- v$type == "raw"
    raw_one <- raw && !is.null(v$name)
    type_name <- if (!raw) {
      v$type
    } else if (raw_one) {
      "raw_one"
    } else {
      "raw_all"
    }
    list(
      name = vn,
      type = view_codes[[type_name]],
      members = as.character(
        if (raw_one) {
          v$name
        } else {
          v$members
        }
      ),
      coeffs = v$coeffs,
      weighted = !is.null(v$weight),
      terminal = isTRUE(v$cumulate),
      columns = v$columns,
      frame = wants_frame(v)
    )
  })
  planned <- .sm_plan_model(
    ss$states,
    match(ss$transitions[, 1L], ss$states) - 1L,
    match(ss$transitions[, 2L], ss$states) - 1L,
    init$states,
    unname(named_components),
    named_views,
    !is.null(probability)
  )

  states <- ss$states[planned$states + 1L]
  state_count <- length(states)
  pe <- planned$exits
  exits <- lapply(seq_len(state_count), function(s) {
    lapply(which(pe$source == s - 1L), function(i) {
      key <- ss$keys[pe$transition[i] + 1L]
      list(key = key, target = pe$target[i] + 1L, spec = model$intensity[[key]])
    })
  })
  cf_plan <- if (!is.null(cashflows)) {
    pt <- planned$tasks
    tasks <- lapply(seq_along(pt$kind), function(i) {
      ci <- pt$component[i] + 1L
      comp <- cashflows$components[[ci]]
      pi <- pt$payment[i] + 1L
      key <- names(comp$payments)[pi]
      list(
        kind = comp$kind,
        state = pt$state[i] + 1L,
        spec = if (pt$core[i] >= 0L) {
          cashflows$cores[[pt$core[i] + 1L]]
        } else {
          comp$payments[[pi]]
        },
        exit = pt$exit[i],
        when = comp$when,
        at = if (comp$kind == "duration_event") {
          comp$at[[key]]
        },
        when_key = if (comp$kind == "scheduled_event") {
          comp$when_id
        },
        at_key = if (comp$kind == "duration_event") {
          comp$at_ids[[key]]
        },
        label = paste0("Payment '", comp_names[ci], "' [", key, "]")
      )
    })
    vplan <- Map(
      function(vn, pv) {
        v <- views[[vn]]
        list(
          name = vn,
          leaves = pv$leaves,
          sources = pv$sources,
          coeffs = pv$coeffs,
          output = if (pv$single) {
            "single"
          } else {
            "mapping"
          },
          terminal = isTRUE(v$cumulate),
          weight = if (!is.null(v$weight)) {
            as_spec(v$weight, paste0("Weight of view '", vn, "'"), table_only = TRUE)
          }
        )
      },
      names(views),
      planned$views
    )
    pa <- planned$atts
    atts <- lapply(seq_along(pa$task), function(i) {
      ci <- pa$component[i] + 1L
      comp <- cashflows$components[[ci]]
      list(
        task = pa$task[i],
        component = ci,
        state = pa$state[i] + 1L,
        kind = comp$kind,
        event = pa$event[i],
        weight = if (pa$weighted[i]) {
          as_spec(
            comp$payments[[pa$payment[i] + 1L]]$weight,
            paste0("Weight for '", comp_names[ci], "'"),
            table_only = TRUE
          )
        }
      )
    })
    list(tasks = tasks, atts = atts, views = vplan)
  }
  ir <- list(exits = exits, cf = cf_plan, fields = fields, incoming = planned$incoming)
  has_point <- planned$has_point
  glm_domains <- glm_collect_domains(ir)
  if (length(glm_domains)) {
    check_glm_domains(glm_domains, data, params)
  }

  global_cache <- new.env(parent = emptyenv())
  compile_r <- r_compiler(data, params, fields, grid, n, batch_size, global_cache)
  check_cpp <- cpp_split_checker(data, params, grid, n)
  ir <- ir_bind_model(ir, compile = compile_r, check = check_cpp)

  plan <- list(
    model = model,
    states = states,
    S = state_count,
    ir = ir,
    has_point = has_point,
    init = init,
    n = n,
    data = data,
    params = params,
    binds_initial_duration = binds_initial_duration,
    grid = grid,
    probability = probability,
    glm_domains = glm_domains,
    global_cache = global_cache
  )
  if (!is.null(key) && isTRUE(ir$structural)) {
    plan_store(key, plan)
  }
  plan
}
