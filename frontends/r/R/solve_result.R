# ---- recording ----------------------------------------------------------------

# Read each selected probability buffer once through lazy arguments. A
# whole-horizon read transfers ownership of the recorded array.
build_probability_tree <- function(type, duration_limit, state, marginal, density, point, tail) {
  switch(
    type,
    state = state,
    density_marginal = marginal,
    density = density,
    point_mass = point,
    components = list(density = marginal, point_mass = point),
    tail = tail,
    full = {
      out <- list(density = density, point_mass = point)
      if (!is.null(duration_limit)) {
        out$tail <- tail
      }
      out
    }
  )
}

# Probability output of a whole-horizon solve, with time as the leading
# dimension (same shapes as stacking record_probability() over time).
recorded_probability <- function(ptr, plan) {
  p <- plan$probability
  duration_limit <- plan$grid$P
  interval_count <- recording_intervals(plan$grid$N, plan$grid$record_every)
  tnames <- as.character((0:interval_count) * as.double(plan$grid$record_every) * plan$grid$h)
  states <- plan$states
  records <- engine_const("record_type")
  build_probability_tree(
    p$type,
    duration_limit,
    .sm_records(ptr, records[["state"]], tnames, states),
    .sm_records(ptr, records[["density_marginal"]], tnames, states),
    .sm_records(ptr, records[["density"]], tnames, states),
    point = {
      v <- .sm_records(ptr, records[["point"]])
      out <- lapply(which(plan$has_point), function(s) {
        array(v[,, s], dim(v)[1:2])
      })
      names(out) <- states[plan$has_point]
      out
    },
    tail = {
      mass <- .sm_records(ptr, records[["tail"]], tnames, states)
      list(mass = mass, duration = array(duration_limit %||% 0, dim(mass)))
    }
  )
}

record_probability <- function(ptr, plan, d0, individuals) {
  p <- plan$probability
  if (is.function(p)) {
    t0 <- if (!is.null(plan$report)) {
      report_clock()
    }
    out <- p(custom_state(ptr, plan, d0, individuals))
    if (is.null(out)) {
      sm_abort("Custom `probability` returned NULL. Return a numeric vector, array or list.")
    }
    if (!is.null(plan$report)) {
      report_record_probability(plan$report, report_clock() - t0, p)
    }
    return(out)
  }
  duration_limit <- plan$grid$P
  records <- engine_const("record_type")
  build_probability_tree(
    p$type,
    duration_limit,
    .sm_probability(ptr, records[["state"]]),
    .sm_probability(ptr, records[["density_marginal"]]),
    .sm_probability(ptr, records[["density"]]),
    point = {
      v <- .sm_probability(ptr, records[["point"]])
      out <- lapply(which(plan$has_point), function(s) v[, s])
      names(out) <- plan$states[plan$has_point]
      out
    },
    tail = list(
      mass = .sm_probability(ptr, records[["tail"]]),
      duration = matrix(duration_limit %||% 0, individuals, plan$S)
    )
  )
}

custom_state <- function(ptr, plan, d0, individuals) {
  records <- engine_const("record_type")
  dens <- .sm_probability(ptr, records[["density"]])
  pv <- .sm_probability(ptr, records[["point"]])
  tm <- .sm_probability(ptr, records[["tail"]])
  out <- lapply(seq_len(plan$S), function(s) {
    list(
      density = matrix(dens[, s, ], nrow = individuals),
      point_mass = if (plan$has_point[s]) {
        list(value = pv[, s], d0 = d0[[s]])
      },
      tail = if (!is.null(plan$grid$P)) {
        list(mass = tm[, s], duration = rep(plan$grid$P, individuals))
      }
    )
  })
  names(out) <- plan$states
  out
}

# Stack a list (over time) of identically shaped trees; leaves gain a leading
# time dimension.
stack_time <- function(xs, callback = FALSE) {
  first <- xs[[1L]]
  if (is.list(first)) {
    if (callback) {
      check_callback_list(xs, first, "recordings")
    }
    out <- lapply(seq_along(first), function(i) stack_time(lapply(xs, `[[`, i), callback))
    names(out) <- names(first)
    return(out)
  }
  shape <- dim(first)
  size <- length(first)
  d <- shape %||% size
  if (callback) {
    arr <- vapply(
      xs,
      function(x) {
        if (!(is.numeric(x) || is.logical(x)) || length(x) != size || !identical(dim(x), shape)) {
          sm_abort(
            "Custom `probability` must return numeric values of the same shape at every recording."
          )
        }
        as.vector(x)
      },
      numeric(size)
    )
    dim(arr) <- c(size, length(xs))
  } else {
    arr <- array(unlist(lapply(xs, as.vector), use.names = FALSE), dim = c(size, length(xs)))
  }
  arr <- t(arr)
  dim(arr) <- c(length(xs), d)
  arr
}

check_callback_list <- function(xs, first, context) {
  keys <- names(first)
  n <- length(first)
  same <- vapply(xs, function(x) is.list(x) && length(x) == n && identical(names(x), keys), TRUE)
  if (!all(same)) {
    sm_abort(
      "Custom `probability` must return the same list names and length across ",
      context,
      "."
    )
  }
}

# Bind per-batch trees along the individual dimension (dimension 2 of leaves).
bind_individuals <- function(xs, callback, threads) {
  first <- xs[[1L]]
  if (length(xs) == 1L) {
    return(first)
  }
  if (is.list(first)) {
    if (callback) {
      check_callback_list(xs, first, "batches")
    }
    out <- lapply(seq_along(first), function(i) {
      bind_individuals(lapply(xs, `[[`, i), callback, threads)
    })
    names(out) <- names(first)
    return(out)
  }
  if (callback) {
    shape <- dim(first)[-2L]
    if (!all(vapply(xs, function(x) identical(dim(x)[-2L], shape), TRUE))) {
      sm_abort(
        "Custom `probability` must return the same shape across batches apart from their size."
      )
    }
  }
  .sm_concat_individuals(xs, threads)
}

assemble_result <- function(plan, parts, id, allow_post_horizon_na = FALSE) {
  # every batch of a solve runs with the same thread count
  threads <- as.integer(parts[[1L]]$threads)
  grid <- plan$grid
  interval_count <- recording_intervals(grid$N, grid$record_every)
  times <- (0:interval_count) * as.double(grid$record_every) * grid$h
  if (!is.null(id) && length(id) != plan$n) {
    sm_abort("`id` must have one value per individual.")
  }
  prob <- NULL
  if (!is.null(plan$probability)) {
    prob <- bind_individuals(
      lapply(parts, `[[`, "probability"),
      is.function(plan$probability),
      threads
    )
    prob <- label_probability(prob, plan, times, id)
  }
  cf_out <- NULL
  if (!is.null(plan$ir$cf)) {
    n_stream <- 0L
    n_term <- 0L
    cf_out <- list()
    for (v in plan$ir$cf$views) {
      leaves <- list()
      for (j in seq_along(v$leaves)) {
        if (v$terminal) {
          n_term <- n_term + 1L
          val <- unlist(lapply(parts, function(p) p$terminal[, n_term]), use.names = FALSE)
          if (!is.null(id)) {
            names(val) <- id
          }
        } else {
          n_stream <- n_stream + 1L
          # per batch: R x B (interval x individual), then bind individuals
          mats <- lapply(parts, function(p) {
            if (!is.null(p$stream_mats)) {
              return(p$stream_mats[[n_stream]])
            }
            t(matrix(
              vapply(p$streams, function(m) m[, n_stream], numeric(length(p$rows))),
              ncol = interval_count
            ))
          })
          # (one batch: its matrix as it is; several: one parallel copy)
          val <- .sm_concat_individuals(mats, threads)
          # (a whole-horizon batch arrives named by interval; naming it again would copy it)
          if (length(mats) > 1L || !is.null(id) || is.null(dimnames(val))) {
            dimnames(val) <- list(
              as.character(times[-1L]),
              if (!is.null(id)) {
                as.character(id)
              }
            )
          }
        }
        leaves[[v$leaves[j]]] <- val
      }
      cf_out[[v$name]] <- if (v$output == "single") {
        leaves[[1L]]
      } else {
        leaves
      }
    }
  }
  if (!isTRUE(allow_post_horizon_na)) {
    check_finite_tree(prob, "probability", threads)
  }
  check_finite_tree(cf_out, "cashflows", threads)
  kernel <- if (length(parts) == 1L) {
    parts[[1L]]$kernel
  } else {
    unique(vapply(parts, `[[`, "", "kernel"))
  }
  device <- if (length(parts) == 1L) {
    parts[[1L]]$device
  } else {
    unique(vapply(parts, `[[`, "", "device"))
  }
  device_name <- if (length(parts) == 1L) {
    parts[[1L]]$device_name
  } else {
    unique(vapply(parts, `[[`, "", "device_name"))
  }
  row_groups <- if (length(parts) == 1L) {
    as.integer(parts[[1L]]$row_groups %||% 0L)
  } else {
    max(vapply(parts, function(p) as.integer(p$row_groups %||% 0L), 0L))
  }
  structure(
    list(states = plan$states, times = times, probability = prob, cashflows = cf_out),
    class = "sm_result",
    kernel = if (length(kernel) == 1L) {
      kernel
    } else {
      "mixed"
    },
    device = if (length(device) == 1L) {
      device
    } else {
      "mixed"
    },
    device_name = if (length(device_name) == 1L) {
      device_name
    } else {
      "mixed"
    },
    row_groups = row_groups,
    individuals = plan$n
  )
}

check_finite_tree <- function(x, path, threads) {
  if (is.null(x)) {
    return(invisible())
  }
  if (is.list(x)) {
    # Callback results can give several leaves the same name.
    for (i in seq_along(x)) {
      check_finite_tree(x[[i]], paste0(path, "$", names(x)[[i]] %||% i), threads)
    }
    return(invisible())
  }
  # Doubles: one parallel native scan, without a logical vector the size of
  # the output. Integers (custom probability functions) can only be NA.
  bad <- if (is.double(x)) {
    !.sm_all_finite(x, threads)
  } else {
    is.numeric(x) && anyNA(x)
  }
  if (bad) {
    sm_abort(
      "The solve produced non-finite values in `",
      path,
      "`; check intensities and ",
      "payments for overflow or invalid values."
    )
  }
  invisible()
}

label_probability <- function(prob, plan, times, id) {
  tnames <- as.character(times)
  lab <- function(x, third = NULL) {
    if (!is.array(x)) {
      return(x)
    }
    # Single-batch whole-horizon arrays arrive pre-labeled in C (zero copy).
    if (is.null(id) && !is.null(dimnames(x))) {
      return(x)
    }
    d <- dim(x)
    dn <- vector("list", length(d))
    dn[[1L]] <- tnames
    if (!is.null(id)) {
      dn[[2L]] <- as.character(id)
    }
    if (length(d) >= 3L && !is.null(third) && d[3L] == length(third)) {
      dn[[3L]] <- third
    }
    dimnames(x) <- dn
    x
  }
  rec <- function(x) {
    if (is.list(x)) {
      return(lapply(x, rec))
    }
    lab(x, plan$states)
  }
  if (is.function(plan$probability)) {
    return(prob)
  }
  rec(prob)
}
