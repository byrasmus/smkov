# Heterogeneous portfolio solving: per-individual horizons and initial states
# planned by smkov::portfolio::plan_portfolio() (smkov/model/portfolio.h).
#
# Output contract for vector horizons:
#   * probability arrays cover 0 .. R_max * record_interval; entries at times
#     strictly past horizon[i] are NA_real_.
#   * streamed cashflows cover intervals 1 .. R_max; a partial final interval
#     (when horizon[i] is not a multiple of record_interval) accumulates steps
#     up to horizon[i], and intervals completely after horizon[i] are 0.
#   * cumulated / terminal cashflows sum strictly over [0, horizon[i]].

is_portfolio_horizon <- function(horizon) {
  is.numeric(horizon) && length(horizon) > 1L
}

# Validate per-individual horizons (or scalar horizon) into integer step counts.
resolve_portfolio_horizons <- function(horizon, steps_per_unit, n) {
  steps_per_unit <- as_int_param(steps_per_unit, "`steps_per_unit`")
  if (!is.numeric(horizon) || !length(horizon)) {
    sm_abort("`horizon` must be a positive finite number or numeric vector without NA.")
  }
  h_num <- as.numeric(horizon)
  n_steps <- .sm_resolve_horizons(h_num, steps_per_unit, as.integer(n))
  h_vec <- if (length(h_num) == 1L) {
    rep(h_num, n)
  } else {
    h_num
  }
  list(horizons = h_vec, n_steps = n_steps, steps_per_unit = steps_per_unit)
}

# Normalize `data` and validate individual count across data, initial, and horizon.
portfolio_normalize_inputs <- function(model, initial, initial_duration, data, horizon) {
  check_model(model)
  ss <- model$state_space
  inputs <- normalize_solve_data(data)
  init <- canonical_initial(as_initial(initial, initial_duration), ss$states)
  n_h <- if (length(horizon) > 1L) {
    length(horizon)
  } else {
    NA_integer_
  }
  n_vals <- unique(c(inputs$n, init$n, n_h))
  n_vals <- n_vals[!is.na(n_vals)]
  if (length(n_vals) > 1L) {
    sm_abort("`horizon`, initial distribution, and `data` have different numbers of individuals.")
  }
  n <- if (length(n_vals)) {
    as.integer(n_vals[1L])
  } else {
    1L
  }
  check_initial_lengths(init, n)
  list(ss = ss, data = inputs$data, init = init, n = n)
}

# The engine classifies numeric state indices. The R plan retains state labels.
classify_initial_groups <- function(init, ss, n) {
  start <- match(init$states, ss$states) - 1L
  transitions <- ss$transitions
  groups <- .sm_classify_initial_groups(
    length(ss$states),
    match(transitions[, 1L], ss$states) - 1L,
    match(transitions[, 2L], ss$states) - 1L,
    start,
    init$masses %||% list(),
    n,
    init$indices
  )
  groups$group_states <- if (length(start) == 1L) {
    list(init$states)
  } else {
    lapply(groups$group_states, function(states) {
      init$states[match(states, start)]
    })
  }
  groups$all_states <- ss$states[groups$all_states + 1L]
  groups
}

# True when a solve should route through the portfolio planner (either vector
# horizon or multi-state per-individual initial distribution that prunes states).
should_use_portfolio_planner <- function(
  model,
  initial,
  initial_duration,
  horizon,
  data,
  probability
) {
  if (is_portfolio_horizon(horizon)) {
    if (is.function(probability)) {
      sm_abort(
        "A vector `horizon` requires a prob_*() output or `probability = NULL`. ",
        "Use a scalar `horizon` for a custom probability function."
      )
    }
    return(TRUE)
  }
  if (is.function(probability) || isTRUE(getOption("smkov.kernel_counters", FALSE))) {
    return(FALSE)
  }
  # Check if multi-state per-individual initial benefits from reachability pruning.
  per_ind_init <- (is.character(initial) || is.numeric(initial)) && length(initial) > 1L
  if (
    !per_ind_init && inherits(initial, "sm_initial") && identical(initial$kind, "per_individual")
  ) {
    per_ind_init <- length(initial$values) > 1L
  }
  if (!per_ind_init) {
    return(FALSE)
  }
  norm <- tryCatch(
    portfolio_normalize_inputs(model, initial, initial_duration, data, horizon),
    error = function(e) NULL
  )
  if (is.null(norm) || norm$n <= 1L) {
    return(FALSE)
  }
  cls <- classify_initial_groups(norm$init, norm$ss, norm$n)
  isTRUE(cls$can_prune)
}

# Build a subsetted sm_initial for one bucket.
subset_bucket_initial <- function(init, group_id, group_states, group_pure, rows) {
  slice <- function(v) {
    if (length(v) == 1L) {
      v
    } else {
      v[rows]
    }
  }
  if (!is.null(init$indices)) {
    states <- group_states[[group_id]]
    duration <- slice(init$duration)
    if (isTRUE(group_pure[group_id])) {
      return(initial_at(states, duration))
    }
    positions <- init$indices[rows]
    codes <- if (identical(states, init$states)) {
      positions + 1L
    } else {
      match(positions, match(states, init$states) - 1L)
    }
    return(initial_per_individual(codes, duration, states))
  }
  if (isTRUE(group_pure[group_id])) {
    st <- group_states[[group_id]]
    j <- match(st, init$states)
    m <- slice(init$masses[[j]])
    d <- slice(init$durations[[j]])
    if (all(m == 1)) {
      return(initial_at(st, d))
    }
    comp <- stats::setNames(list(list(mass = m, duration = d)), st)
    return(initial_distribution(comp, normalise = FALSE))
  }
  sts <- group_states[[group_id]]
  idx <- match(sts, init$states)
  comps <- lapply(idx, function(j) {
    list(mass = slice(init$masses[[j]]), duration = slice(init$durations[[j]]))
  })
  names(comps) <- sts
  initial_distribution(comps, normalise = FALSE)
}

# Find data columns actually read by the model/cashflows/views/derived IR so
# unused columns (e.g. policy IDs) do not block aggregate = TRUE grouping.
portfolio_used_data <- function(
  model,
  init_states,
  n_steps_max,
  steps_per_unit,
  data,
  params,
  probability,
  cashflows,
  views,
  settings,
  derived
) {
  if (!length(data)) {
    return(character(0))
  }
  probe_init <- if (length(init_states) == 1L) {
    initial_at(init_states, 0)
  } else {
    comps <- lapply(init_states, function(s) list(mass = 1 / length(init_states), duration = 0))
    names(comps) <- init_states
    initial_distribution(comps, normalise = FALSE)
  }
  probe_data <- lapply(data, function(v) v[1L])
  probe_plan <- prepare_plan(
    model = model,
    initial = probe_init,
    horizon = n_steps_max,
    steps_per_unit = steps_per_unit,
    data = probe_data,
    params = params,
    initial_duration = 0,
    probability = probability,
    cashflows = cashflows,
    views = views,
    settings = settings,
    derived = derived,
    batch_size = 1L,
    explicit_steps = n_steps_max,
    allow_partial_record = TRUE,
    materialize_grid = FALSE
  )
  ir_used_data(probe_plan$ir, names(data))
}

# Summarize portfolio buckets into a compact data.frame attribute.
portfolio_plan_summary <- function(pplan, group_states, spu) {
  nb <- length(pplan$buckets)
  data.frame(
    bucket = seq_len(nb),
    individuals = vapply(pplan$buckets, function(b) length(b$indices), integer(1)),
    initial = vapply(
      pplan$buckets,
      function(b) paste(group_states[[b$initial_group]], collapse = "+"),
      character(1)
    ),
    min_horizon = vapply(pplan$buckets, function(b) b$n_steps_min / spu, numeric(1)),
    max_horizon = vapply(pplan$buckets, function(b) b$n_steps_max / spu, numeric(1)),
    steps = vapply(pplan$buckets, function(b) b$n_steps_max, integer(1)),
    uniform = vapply(pplan$buckets, function(b) isTRUE(b$uniform_horizon), logical(1)),
    stringsAsFactors = FALSE
  )
}

# Build the portfolio plan from normalized inputs (shared by solve_model and sm_check).
build_portfolio_plan <- function(
  norm,
  h_info,
  st,
  batch_size,
  device
) {
  cls <- classify_initial_groups(norm$init, norm$ss, norm$n)
  probability_limit <- st$limits$probability
  max_steps <- max(h_info$n_steps)
  max_kr <- .sm_portfolio_max_kr(max_steps, h_info$steps_per_unit, probability_limit)
  has_dur <- !is.null(norm$ss$transitions) && nrow(norm$ss$transitions) > 0L
  prefer_gpu <- device %in% c("gpu", "gpu:1d", "gpu:2d", "gpu:cohort")
  pplan <- .sm_portfolio_plan(
    n_steps = h_info$n_steps,
    initial_group = cls$group,
    reachable_count = cls$reachable_count,
    record_every = st$record_every,
    max_kr = max_kr,
    has_duration_states = has_dur,
    max_batch = batch_size,
    prefer_gpu = prefer_gpu,
    exact_horizons_only = FALSE
  )
  list(cls = cls, pplan = pplan)
}
