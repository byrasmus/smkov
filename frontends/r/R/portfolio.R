# Solve one planned portfolio bucket via the standard prepare_plan/run_batch pipeline,
# reusing the compiled IR and answer graph across buckets of the same initial_group.
solve_bucket_core <- function(
  model,
  initial,
  n_individuals,
  n_steps_max,
  stop_step,
  steps_per_unit,
  data,
  params,
  probability,
  cashflows,
  views,
  settings,
  derived,
  batch_size,
  threads,
  device,
  clock,
  template = NULL
) {
  if (is.null(template)) {
    plan <- prepare_plan(
      model = model,
      initial = initial,
      horizon = n_steps_max,
      steps_per_unit = steps_per_unit,
      data = data,
      params = params,
      initial_duration = 0,
      probability = probability,
      cashflows = cashflows,
      views = views,
      settings = settings,
      derived = derived,
      batch_size = batch_size,
      explicit_steps = n_steps_max,
      allow_partial_record = TRUE,
      n_individuals = n_individuals
    )
  } else {
    grid <- .sm_grid(
      horizon = 0L,
      steps_per_unit = steps_per_unit,
      record_every = settings$record_every,
      probability_limit = settings$limits$probability,
      intensity_limit = settings$limits$intensity,
      payment_limit = settings$limits$payment,
      steps = n_steps_max,
      allow_partial_record = TRUE
    )
    init <- canonical_initial(as_initial(initial, 0), model$state_space$states)
    plan <- template
    plan$grid <- grid
    plan$init <- init
    plan$data <- if (isTRUE(template$binds_initial_duration)) {
      bind_initial_duration_data(data %||% list(), init, n_individuals)
    } else {
      data
    }
    plan$n <- n_individuals
    if (length(plan$glm_domains)) {
      check_glm_domains(plan$glm_domains, plan$data, plan$params)
    }
  }
  plan$stop_step <- stop_step
  post_horizon_na <- !is.null(stop_step) || n_steps_max %% settings$record_every != 0L
  list(
    result = execute_plan(
      plan,
      clock,
      device,
      threads,
      batch_size,
      post_horizon_na = post_horizon_na
    ),
    template = plan
  )
}

# Main heterogeneous portfolio solve entry point (called from solve_model()).
solve_portfolio <- function(
  model,
  norm,
  horizon,
  steps_per_unit,
  params,
  probability,
  cashflows,
  views,
  record_interval,
  derived,
  duration_limits,
  batch_size,
  threads,
  id,
  device,
  aggregate,
  weights,
  selection,
  clock
) {
  if (!is.null(id) && length(id) != norm$n) {
    sm_abort("`id` must have one value per individual.")
  }
  h_info <- resolve_portfolio_horizons(horizon, steps_per_unit, norm$n)
  st <- resolve_grid_settings(h_info$steps_per_unit, record_interval, duration_limits)
  init <- norm$init # before any aggregation, for a probability data frame
  n_in <- norm$n
  agg_info <- NULL
  data_origin <- NULL
  if (aggregate) {
    used_cols <- portfolio_used_data(
      model = model,
      init_states = norm$init$states,
      n_steps_max = max(h_info$n_steps),
      steps_per_unit = h_info$steps_per_unit,
      data = norm$data,
      params = params,
      probability = probability,
      cashflows = cashflows,
      views = views,
      settings = st,
      derived = derived
    )
    groups <- aggregate_individuals(
      norm$data,
      used_cols,
      norm$init,
      norm$n,
      weights,
      steps = h_info$n_steps
    )
    # row of `data` each group's representative comes from, for messages
    data_origin <- groups$rows
    norm$data <- lapply(norm$data, function(column) column[data_origin])
    norm$init <- groups$init
    norm$n <- groups$n
    h_info$n_steps <- h_info$n_steps[data_origin]
    h_info$horizons <- h_info$horizons[data_origin]
    agg_info <- groups$info
  }
  bp <- build_portfolio_plan(norm, h_info, st, batch_size, device)
  cls <- bp$cls
  pplan <- bp$pplan
  buckets <- pplan$buckets
  n_max <- pplan$max_steps
  rec_every <- st$record_every
  r_max <- recording_intervals(n_max, rec_every)
  h <- 1 / h_info$steps_per_unit
  times <- (0:r_max) * as.double(rec_every) * h
  tnames <- as.character(times)
  grid_max <- .sm_grid(
    horizon = 0L,
    steps_per_unit = h_info$steps_per_unit,
    record_every = rec_every,
    probability_limit = st$limits$probability,
    intensity_limit = st$limits$intensity,
    payment_limit = st$limits$payment,
    steps = n_max,
    allow_partial_record = TRUE,
    materialize = FALSE
  )
  frame <- prob_frame_context(
    selection,
    init,
    grid_max,
    aggregate,
    model$state_space$states,
    n_in,
    id
  )
  view_filters <- if (!is.null(selection)) {
    view_frame_context(selection, grid_max, aggregate, n_in, id)
  }
  clock$lap("plan")

  # Stream-accumulate aggregate = TRUE buckets directly to avoid holding all
  # bucket results and an unaggregated [T, N, S] array in RAM simultaneously.
  stream_agg <- !is.null(agg_info) &&
    length(buckets) > 1L &&
    (is.null(probability) || (!is.function(probability) && identical(probability$type, "state"))) &&
    !isTRUE(getOption("smkov.report", FALSE))
  all_states <- cls$all_states
  t_max <- r_max + 1L
  s_all <- length(all_states)
  row_names_cf <- as.character(times[-1L])

  stream_prob <- if (stream_agg && !is.null(probability)) {
    array(0, dim = c(t_max, 1L, s_all), dimnames = list(tnames, NULL, all_states))
  }
  stream_cf <- if (stream_agg) {
    list()
  }
  has_stream_cf <- FALSE
  kernels <- character()
  devices <- character()
  dev_names <- character()

  add_cf_leaf <- function(acc, val, is_mat) {
    s <- .sm_sum_individuals(val)
    if (is.null(acc)) {
      if (is_mat) {
        out <- matrix(0, nrow = r_max, ncol = 1L, dimnames = list(row_names_cf, NULL))
        r_bk <- nrow(s)
        if (r_bk > 0L) {
          out[seq_len(r_bk), 1L] <- s[, 1L]
        }
        return(out)
      }
      return(s)
    }
    if (is_mat) {
      r_bk <- nrow(s)
      if (r_bk > 0L) {
        acc[seq_len(r_bk), 1L] <- acc[seq_len(r_bk), 1L] + s[, 1L]
      }
      return(acc)
    }
    acc + s
  }

  # Solve buckets in descending max-horizon order so each structural group's first
  # bucket compiles/warms IR & VRAM buffers at peak size and subsequent buckets in
  # the same initial_group reuse the compiled plan + answer graph.
  bucket_res <- if (!stream_agg) {
    vector("list", length(buckets))
  }
  group_templates <- vector("list", length(cls$group_states))
  solve_order <- pplan$solve_order
  for (bi in solve_order) {
    bk <- buckets[[bi]]
    rows <- bk$indices
    bk_data <- if (length(norm$data)) {
      with_data_rows(lapply(norm$data, function(v) v[rows]), data_origin, rows)
    } else {
      NULL
    }
    bk_init <- subset_bucket_initial(
      norm$init,
      bk$initial_group,
      cls$group_states,
      cls$group_pure,
      rows
    )
    bk_stop <- if (isTRUE(bk$uniform_horizon)) {
      NULL
    } else {
      h_info$n_steps[rows]
    }
    gid <- bk$initial_group
    res_pair <- solve_bucket_core(
      model = model,
      initial = bk_init,
      n_individuals = length(rows),
      n_steps_max = bk$n_steps_max,
      stop_step = bk_stop,
      steps_per_unit = h_info$steps_per_unit,
      data = bk_data,
      params = params,
      probability = probability,
      cashflows = cashflows,
      views = views,
      settings = st,
      derived = derived,
      batch_size = batch_size,
      threads = threads,
      device = device,
      clock = clock,
      template = group_templates[[gid]]
    )
    if (is.null(group_templates[[gid]])) {
      group_templates[[gid]] <- res_pair$template
    }
    if (stream_agg) {
      br <- res_pair$result
      kernels <- union(kernels, attr(br, "kernel") %||% "unknown")
      devices <- union(devices, attr(br, "device") %||% "cpu")
      dev_names <- union(dev_names, attr(br, "device_name") %||% "CPU")
      if (!is.null(stream_prob) && !is.null(br$probability)) {
        bk_p <- .sm_sum_individuals(br$probability, NULL, TRUE)
        t_bk <- dim(bk_p)[1L]
        s_map <- match(br$states, all_states)
        stream_prob[seq_len(t_bk), 1L, s_map] <-
          stream_prob[seq_len(t_bk), 1L, s_map, drop = FALSE] +
          bk_p[seq_len(t_bk), 1L, , drop = FALSE]
      }
      if (!is.null(br$cashflows)) {
        has_stream_cf <- TRUE
        for (vn in names(br$cashflows)) {
          bv <- br$cashflows[[vn]]
          if (is.list(bv)) {
            if (is.null(stream_cf[[vn]])) {
              stream_cf[[vn]] <- list()
            }
            for (cn in names(bv)) {
              stream_cf[[vn]][[cn]] <- add_cf_leaf(
                stream_cf[[vn]][[cn]],
                bv[[cn]],
                is.matrix(bv[[cn]])
              )
            }
          } else {
            stream_cf[[vn]] <- add_cf_leaf(stream_cf[[vn]], bv, is.matrix(bv))
          }
        }
      }
    } else {
      bucket_res[[bi]] <- res_pair$result
    }
  }

  if (stream_agg) {
    prob <- stream_prob
    cf_out <- if (has_stream_cf) {
      stream_cf
    } else {
      NULL
    }
  } else {
    prob <- if (!is.null(probability)) {
      assemble_portfolio_probability(
        probability$type,
        bucket_res,
        buckets,
        list(
          states = all_states,
          point_states = all_states[all_states %in% norm$init$states],
          times = t_max,
          cells = grid_max$Kr,
          n_steps = h_info$n_steps,
          record_every = rec_every,
          limit = grid_max$P,
          tnames = tnames,
          id = id
        )
      )
    }
    cf_out <- assemble_portfolio_cashflows(bucket_res, buckets, r_max, norm$n, times, id)
    kernels <- unique(vapply(bucket_res, function(x) attr(x, "kernel") %||% "unknown", ""))
    devices <- unique(vapply(bucket_res, function(x) attr(x, "device") %||% "cpu", ""))
    dev_names <- unique(vapply(bucket_res, function(x) attr(x, "device_name") %||% "CPU", ""))
  }
  plan_df <- portfolio_plan_summary(pplan, cls$group_states, h_info$steps_per_unit)

  out <- structure(
    list(
      states = all_states,
      times = times,
      probability = prob,
      cashflows = cf_out,
      horizons = h_info$horizons
    ),
    class = "sm_result",
    kernel = if (length(kernels) == 1L) {
      kernels
    } else {
      "mixed"
    },
    device = if (length(devices) == 1L) {
      devices
    } else {
      "mixed"
    },
    device_name = if (length(dev_names) == 1L) {
      dev_names
    } else {
      "mixed"
    },
    individuals = if (stream_agg) {
      1L
    } else {
      norm$n
    },
    portfolio_plan = plan_df
  )
  if (stream_agg) {
    attr(out, "aggregated") <- agg_info
  } else if (!is.null(agg_info)) {
    out <- aggregate_result(out, agg_info, na_rm = TRUE)
  }
  clock$lap("assemble")
  if (clock$on) {
    attr(out, "timing") <- clock$report()
  }
  if (!stream_agg) {
    attr(out, "report") <- attr(bucket_res[[1L]], "report")
  }
  attach_outputs(out, selection, frame, view_filters)
}

# Check a heterogeneous portfolio without solving (called from sm_check()).
check_portfolio <- function(
  model,
  initial,
  horizon,
  steps_per_unit,
  norm,
  params,
  initial_duration,
  probability,
  cashflows,
  views,
  record_interval,
  derived,
  duration_limits,
  batch_size,
  id,
  device,
  selection
) {
  if (!is.null(id) && length(id) != norm$n) {
    sm_abort("`id` must have one value per individual.")
  }
  h_info <- resolve_portfolio_horizons(horizon, steps_per_unit, norm$n)
  st <- resolve_grid_settings(h_info$steps_per_unit, record_interval, duration_limits)
  bp <- build_portfolio_plan(norm, h_info, st, batch_size, device)
  cls <- bp$cls
  pplan <- bp$pplan
  n_max <- pplan$max_steps
  rec_every <- st$record_every
  intervals <- recording_intervals(n_max, rec_every)
  plan <- prepare_plan(
    model,
    initial,
    horizon = n_max,
    steps_per_unit = h_info$steps_per_unit,
    data = norm$data,
    params = params,
    initial_duration = initial_duration,
    probability = probability,
    cashflows = cashflows,
    views = views,
    settings = st,
    derived = derived,
    batch_size = batch_size,
    explicit_steps = n_max,
    allow_partial_record = TRUE,
    n_individuals = norm$n,
    materialize_grid = FALSE
  )
  check_plan_functions(plan)
  grid <- plan$grid
  structure(
    list(
      individuals = norm$n,
      states = cls$all_states,
      steps = grid$N,
      times = (0:intervals) * as.double(grid$record_every) * grid$h,
      batches = length(pplan$buckets),
      duration_limits = structure(st$limits, class = "sm_duration_limits"),
      outputs = checked_outputs(
        plan,
        selection,
        intervals,
        state_count = length(cls$all_states),
        point_count = sum(cls$all_states %in% norm$init$states)
      ),
      portfolio_plan = portfolio_plan_summary(pplan, cls$group_states, h_info$steps_per_unit)
    ),
    class = "sm_check"
  )
}
