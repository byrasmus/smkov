# Call a compiled function at a few points before the solve and reject it if
# it returns NA/NaN or infinite values. Runs once per function and batch.
probe_native <- function(leaf, ptr, ctx, ev, x, par, nx, specialized = FALSE) {
  key <- paste0(
    "probe:",
    leaf$uid,
    if (specialized) {
      ":specialized"
    }
  )
  if (isTRUE(ev$cache[[key]])) {
    return(invisible())
  }
  individuals <- ev$B
  rng <- function(co) {
    if (is.null(co)) {
      0
    } else {
      range(co$v)
    }
  }
  first <- function(co) {
    if (is.null(co)) {
      0
    } else {
      co$v[1L]
    }
  }
  tr <- rng(ctx$t)
  dr <- rng(ctx$d)
  check_endpoints <- FALSE
  if (isTRUE(leaf$native$table)) {
    meta <- leaf$native$table_meta
    check_endpoints <- (meta$has_t && meta$extrapolate[["t"]] == "error") ||
      (meta$has_d && meta$extrapolate[["d"]] == "error")
  }
  bad <- .sm_native_probe_schedule(
    ptr,
    as.integer(individuals),
    as.numeric(first(ctx$t)),
    as.numeric(tr[1L]),
    as.numeric(tr[2L]),
    as.numeric(first(ctx$d)),
    as.numeric(dr[1L]),
    as.numeric(dr[2L]),
    check_endpoints,
    x,
    as.integer(nx),
    par
  )
  if (!is.null(bad)) {
    hint <- if (isTRUE(leaf$native$table)) {
      " (query point is outside the table range with extrapolate = \"error\")"
    } else if (length(leaf$native$params)) {
      paste0(
        " (if the code reads a vector parameter, check that it does not read past ",
        "its end: ",
        paste0(
          leaf$native$params,
          " has ",
          lengths(ev$params[leaf$native$params]),
          collapse = ", "
        ),
        " value(s))"
      )
    } else {
      ""
    }
    sm_abort(
      leaf$label,
      " returned ",
      format(bad$value),
      " at t = ",
      format(bad$t),
      ", d = ",
      format(bad$d),
      " for individual ",
      if (is.null(ev$rows)) {
        bad$row
      } else {
        ev$rows[bad$row]
      },
      "; ",
      "the solve was not run",
      hint,
      "."
    )
  }
  ev$cache[[key]] <- TRUE
  invisible()
}

coord_strides <- function(co, sizes) {
  if (is.null(co)) {
    return(list(v = 0, sb = 0, sn = 0, sk = 0))
  }
  f <- factor_from_values(co$v, co$dims, sizes)
  list(v = f$v, sb = f$sb, sn = f$sn, sk = f$sk)
}

# Pointer, covariate block and parameter vector for a native leaf in `ev`.
native_inputs <- function(leaf, ctx, ev, specialize = FALSE, validate = TRUE) {
  nat <- leaf$native
  if (nat$uses_t && is.null(ctx$t)) {
    sm_abort(leaf$label, " cannot depend on `t` here.")
  }
  if (nat$uses_d && is.null(ctx$d)) {
    sm_abort(leaf$label, " cannot depend on `d` here.")
  }
  key <- paste0("ni:", leaf$uid)
  inp <- ev$cache[[key]]
  if (is.null(inp)) {
    blk <- if (isTRUE(nat$table)) {
      table_block(nat, ev$data, ev$B, leaf$label, ev$global, leaf$uid)
    } else {
      native_block(nat, ev$data, ev$params, ev$B, leaf$label, rows = ev$rows, cache = ev$global)
    }
    fns <- blk$binding %||% native_pointer(nat)
    if (!is.null(fns$ir_counter)) {
      fns$ir_counter$nodes <- nat$ir_nodes
    }
    nx <- if (isTRUE(nat$table)) {
      blk$nx
    } else {
      length((blk$binding %||% nat)$data)
    }
    if (isTRUE(nat$xgboost) && nat$n_jumps > 0L) {
      blk$x <- .sm_xgboost_paths(blk$x, blk$par, ev$B, nx, default_threads())
      nx <- nat$n_jumps
    }
    inp <- list(
      ptr = fns$ptr,
      points = fns$points,
      x = blk$x,
      par = blk$par,
      binding = blk$binding,
      nx = nx,
      ir_counter = fns$ir_counter
    )
    ev$cache[[key]] <- inp
  }
  if (
    specialize &&
      !is.null(nat$xgb_code) &&
      !isTRUE(inp$specialized) &&
      identical(kernel_choice(), "auto")
  ) {
    code_key <- paste0("xgb:", leaf$uid)
    module <- ev$global[[code_key]]
    if (is.null(module)) {
      module <- xgb_specialized_pointers(nat) %||% FALSE
      ev$global[[code_key]] <- module
    }
    if (is.list(module)) {
      inp$ptr <- module$ptr
      inp$points <- module$points
      inp$specialized <- TRUE
      ev$cache[[key]] <- inp
    }
  }
  if (validate) {
    probe_native(leaf, inp$ptr, ctx, ev, inp$x, inp$par, inp$nx, isTRUE(inp$specialized))
  }
  inp
}

# Below 32 KiB a separate binding usually costs more than a copy.
.shared_parameter_min <- 4096L

# The covariate block (one row of `nat$data` per individual) and the
# parameter block of a compiled function for `B` individuals of `data`.
# Values in `nat$values` (constants an R function captured, R/rcompile.R) take
# the place of `params` entries of the same name.
native_block <- function(
  nat,
  data,
  params,
  individuals,
  label,
  extra = list(),
  rows = NULL,
  cache = NULL
) {
  cols <- list()
  if (length(nat$data)) {
    miss <- setdiff(nat$data, names(data))
    if (length(miss)) {
      sm_abort(label, ": '", miss[1L], "' is not a data column.")
    }
    cols <- lapply(nat$data, function(nm) {
      v <- data[[nm]]
      if (!is.numeric(v) && !is.logical(v)) {
        sm_abort(label, ": data column '", nm, "' must be numeric.")
      }
      if (is.double(v)) {
        v
      } else {
        as.numeric(v)
      }
    })
  }
  binding <- nat$shared_binding
  shared_par <- NULL
  if (
    !is.null(binding) &&
      !is.null(cache) &&
      !length(extra) &&
      identical(binding$params, names(params)) &&
      .sm_ptr_valid(binding$ptr)
  ) {
    shared_par <- cache$packed_user
    if (is.null(shared_par)) {
      # An unused parameter must never introduce a new validation error.
      eligible <- all(vapply(
        params,
        function(v) {
          is.double(v) && !is.object(v) && length(v) > 0L && !anyNA(v)
        },
        logical(1)
      ))
      shared_par <- if (eligible) {
        .sm_native_pack_block(list(), 1L, FALSE, params, native_par_layout(binding), NULL)$par
      } else {
        FALSE
      }
      cache$packed_user <- shared_par
    }
    if (isFALSE(shared_par)) {
      shared_par <- NULL
    }
  }
  vals <- list()
  if (!is.null(shared_par)) {
    cols <- c(cols, lapply(nat$values, function(v) rep.int(as.double(v), individuals)))
  } else if (length(nat$params)) {
    miss <- setdiff(nat$params, c(names(params), names(nat$values)))
    if (length(miss)) {
      sm_abort(label, ": '", miss[1L], "' is not in `params`.")
    }
    vals <- lapply(seq_along(nat$params), function(i) {
      nm <- nat$params[i]
      captured <- nat$values[[nm]]
      v <- captured %||% params[[nm]]
      if (!(is.numeric(v) || is.logical(v)) || !length(v)) {
        sm_abort(label, ": parameter '", nm, "' must be numeric.")
      }
      want <- nat$param_lengths[i]
      if (!is.null(want) && !is.na(want) && length(v) != want) {
        sm_abort(
          label,
          ": parameter '",
          nm,
          "' has ",
          length(v),
          " value(s) but the ",
          "function was declared with ",
          want,
          "."
        )
      }
      # A plan binds the same user parameters in every batch. Captures can
      # differ between leaves with the same name, and must be checked anew.
      shared <- !is.null(cache) &&
        is.null(captured) &&
        !is.object(params) &&
        !is.object(v) &&
        length(v) >= .shared_parameter_min
      if (shared) {
        key <- paste0("parameter:", match(nm, names(params)))
        checked <- cache[[key]]
        if (!is.null(checked)) {
          return(checked)
        }
      }
      if (!is.double(v)) {
        v <- as.numeric(v)
      }
      if (anyNA(v)) {
        sm_abort(label, ": parameters contain NA.")
      }
      if (shared) {
        cache[[key]] <- v
      }
      v
    })
  }
  n_par <- sum(lengths(vals))
  if (!is.null(nat$n_params) && nat$n_params != n_par) {
    sm_abort(
      label,
      " reads ",
      nat$n_params,
      " parameter value(s) but `params` supplies ",
      n_par,
      "."
    )
  }
  # These arrays are built by the IR planner. Unlike user parameters, their
  # intermediate results may be non-finite before the final expression.
  if (length(extra)) {
    vals <- c(vals, extra)
  }
  constants <- engine_const()
  layout_code <- native_par_layout(nat, constants$par_layout)
  packed <- .sm_native_pack_block(
    cols,
    as.integer(individuals),
    isTRUE(nat$xgboost),
    vals,
    layout_code,
    if (isTRUE(nat$ir_interp)) nat$ir_bytecode else NULL
  )
  covariate_error <- constants$covariate_error
  if (packed$cov_error == covariate_error[["na"]]) {
    native_block_bad_value(label, nat$data, cols, rows, is.na, "NA")
  }
  if (packed$cov_error == covariate_error[["non_finite"]]) {
    native_block_bad_value(label, nat$data, cols, rows, is.infinite, "an infinite value")
  }
  if (packed$cov_error == covariate_error[["xgb_range"]]) {
    sm_abort(label, ": data columns must be missing or finite in single precision.")
  }
  list(
    x = packed$x,
    par = shared_par %||% packed$par,
    binding = if (!is.null(shared_par)) binding
  )
}

native_par_layout <- function(nat, layouts = engine_const()$par_layout) {
  if (isTRUE(nat$ir_interp)) {
    layouts[["ir_interp"]]
  } else if (isTRUE(nat$module)) {
    layouts[["module"]]
  } else {
    layouts[["raw"]]
  }
}

# Names the first data column and row that the covariate packer rejected; runs
# only after the packer has failed, so the solve path pays nothing for it.
# `rows` maps a batch's rows back to the rows of the user's `data`.
native_block_bad_value <- function(label, names, cols, rows, bad, what) {
  for (j in seq_along(cols)) {
    row <- which(bad(cols[[j]]))
    if (length(row)) {
      row <- row[1L]
      if (!is.null(rows)) {
        row <- rows[row]
      }
      sm_abort(
        label,
        ": data column '",
        names[j],
        "' has ",
        what,
        " in row ",
        row,
        ". Remove or fill that row before solving."
      )
    }
  }
  sm_abort("internal: the covariate packer rejected a value no data column holds.")
}

# Axes a native leaf varies over in `ctx`.
native_dims <- function(leaf, ctx) {
  nat <- leaf$native
  dims <- c(
    if (length(nat$data)) {
      "b"
    },
    if (nat$uses_t) {
      ctx$t$dims
    },
    if (nat$uses_d) {
      ctx$d$dims
    }
  )
  .dims_all[.dims_all %in% dims]
}

# A native leaf that does not vary over all three axes is tabulated once
# (in parallel C++, one SIMD row of durations at a time) on its own grid
# instead of being called at every step. Returns a kernel factor.
native_table <- function(leaf, ctx, ev, need, validate = TRUE) {
  inp <- native_inputs(
    leaf,
    ctx,
    ev,
    specialize = "k" %in% need && length(need) > 1L,
    validate = validate
  )
  nat <- leaf$native
  sizes <- ctx$sizes
  # The same function on the same grid gives the same table wherever it is
  # used in this solve (several payments, several contexts): compute it once.
  vk <- if (reuse_enabled()) {
    value_key(sprintf("nt:%d", leaf$uid), c(t = nat$uses_t, d = nat$uses_d), need, ctx)
  }
  store <- if (is.null(vk)) {
    NULL
  } else if (vk$global) {
    ev$global
  } else {
    ev$cache
  }
  v <- if (!is.null(store)) {
    store[[vk$key]]
  }
  if (is.null(v)) {
    # Durations clipped at a limit repeat: compute the function once for each
    # distinct duration and spread the table over the cells (its values are
    # the same, since a compiled function computes each point on its own).
    tctx <- ctx
    compact <- if ("k" %in% need && nat$uses_d && identical(ctx$d$dims, "k")) {
      duration_table_indices(ctx$d$v, signed_zero = TRUE)
    }
    if (!is.null(compact) && length(compact$values) < 2L) {
      compact <- NULL
    }
    if (!is.null(compact)) {
      tctx$d <- coord("k", compact$values)
      tctx$sizes[["k"]] <- length(compact$values)
    }
    size_of <- function(dm) {
      if (dm %in% need) {
        as.integer(tctx$sizes[[dm]])
      } else {
        1L
      }
    }
    t0 <- if (!is.null(ev$report)) {
      report_clock()
    }
    if (!is.null(inp$ir_counter)) {
      counter <- inp$ir_counter
      counter$required <- ir_table_required(counter$nodes, ctx, names(ev$data))
      read_counts <- ir_count_begin(list(counter))
      on.exit(read_counts(), add = TRUE)
    }
    tco <- coord_strides(
      if (nat$uses_t) {
        tctx$t
      },
      tctx$sizes
    )
    dco <- coord_strides(
      if (nat$uses_d) {
        tctx$d
      },
      tctx$sizes
    )
    k_map <- if (!is.null(compact)) {
      compact$map - 1L
    }
    use_grouped_table <- isTRUE(nat$table) &&
      isTRUE(nat$table_meta$has_by) &&
      !isTRUE(nat$table_meta$has_t_offset) &&
      "b" %in% need &&
      inp$nx == 1L
    v <- if (use_grouped_table) {
      .sm_table_tabulate_grouped(
        tco,
        dco,
        inp$x,
        inp$par,
        size_of("b"),
        size_of("n"),
        size_of("k"),
        default_threads(),
        k_map
      )
    } else {
      .sm_native_table(
        inp$ptr,
        inp$points,
        tco,
        dco,
        inp$x,
        inp$nx,
        inp$par,
        size_of("b"),
        size_of("n"),
        size_of("k"),
        default_threads(),
        k_map
      )
    }
    if (!is.null(leaf$scale) && !identical(leaf$scale, 1)) {
      v <- v * leaf$scale
    }
    if (isTRUE(nat$table) && any(!is.finite(v))) {
      sm_abort(
        leaf$label,
        " produced a non-finite value (check table bounds when extrapolate = \"error\")."
      )
    }
    if (!is.null(inp$ir_counter)) {
      ev$ir_tables[[length(ev$ir_tables) + 1L]] <- list(
        label = leaf$label,
        axes = need,
        nodes = read_counts()[[1L]],
        compiled = TRUE,
        recompute = engine_const("recompute_table")
      )
    }
    if (!is.null(ev$report)) {
      report_leaf(ev, leaf, need, tctx$sizes, report_clock() - t0)
    }
    # a compiled function computes all of itself at each point of its table
    report_recompute(ev, leaf, engine_const("recompute_table"))
    if (!is.null(store)) {
      store[[vk$key]] <- v
    }
  }
  # the table is laid out duration-fastest, then time, then individual
  st <- c(b = 0, n = 0, k = 0)
  stride <- 1
  for (dm in rev(need)) {
    st[[dm]] <- stride
    stride <- stride * sizes[[dm]]
  }
  list(v = v, dyn = -1L, sb = st[["b"]], sn = st[["n"]], sk = st[["k"]])
}
