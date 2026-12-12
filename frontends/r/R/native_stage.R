# Bind the staged row to the actual grid. The callback receives a time
# index and, when it reads duration tables, an index into distinct durations.
ir_stage_inputs <- function(leaf, ctx, ev, whole) {
  stage <- leaf$native$stage
  whole$recompute <- recompute_by_caller(leaf$native$recompute %||% 0L)
  if (
    !identical(ctx$t$dims, "n") ||
      !identical(ctx$d$dims, "k") ||
      ctx$sizes[["k"]] < engine_const("stage_min_cells")
  ) {
    return(whole)
  }
  # Supplying different row indices would hide identical covariate rows
  # from the kernel's shared-state optimization.
  if (ev$B > 1L && .sm_native_rows_identical(whole$x, as.integer(whole$nx), as.integer(ev$B))) {
    return(whole)
  }
  key <- paste0("si:", leaf$uid, "|", ctx$id)
  hit <- ev$cache[[key]]
  if (!is.null(hit)) {
    return(hit)
  }
  tried_extension <- FALSE
  stage_frame <- environment()
  build <- function(use_extended, stage) {
    time <- ctx$t$v
    interval <- seq_along(time) - 1
    duration <- ctx$d$v
    duration_index <- duration
    duration_values <- NULL
    table_ctx <- ctx
    if (any(stage$row$stage_duration)) {
      zeros <- duration[duration == 0]
      if (length(unique(1 / zeros)) > 1L) {
        return(NULL)
      }
      duration_values <- unique(duration)
      duration_index <- match(duration, duration_values) - 1
      if (length(duration_values) < length(duration)) {
        table_ctx$d <- coord(
          "k",
          duration_values,
          if (!is.null(ctx$d$key)) {
            paste0("stage-compact:", ctx$d$key)
          },
          inv = ctx$d$inv
        )
        table_ctx$sizes[["k"]] <- length(duration_values)
      }
    }
    axes <- lapply(stage$tables, native_dims, ctx = table_ctx)
    counts <- vapply(axes, function(a) prod(table_ctx$sizes[a]), numeric(1))
    extended <- if (!is.null(duration_values) && use_extended) {
      stage$extended
    }
    extended_axes <- if (!is.null(extended)) {
      lapply(extended$tables, native_dims, ctx = table_ctx)
    }
    extended_counts <- if (!is.null(extended_axes)) {
      vapply(extended_axes, function(a) prod(table_ctx$sizes[a]), numeric(1))
    } else {
      numeric(0)
    }
    decision <- .sm_staged_budget(
      as.integer(ev$B),
      as.integer(length(time)),
      as.numeric(duration_index),
      !is.null(duration_values),
      as.numeric(counts),
      !is.null(extended),
      as.numeric(extended_counts)
    )
    if (decision == 0L) {
      return(NULL)
    }
    if (decision == 2L) {
      stage <- extended
      axes <- extended_axes
      assign("tried_extension", TRUE, envir = stage_frame)
    }
    tables <- Map(
      function(part, need) {
        tbl <- native_table(part, table_ctx, ev, need, validate = FALSE)
        list(tbl$v, tbl$sn, tbl$sb)
      },
      stage$tables,
      axes
    )
    nat <- stage$row
    binding <- nat$shared_binding
    data <- ev$data
    packed <- NULL
    if (!is.null(binding) && .sm_ptr_valid(binding$ptr) && reuse_enabled()) {
      extra_cols <- utils::tail(binding$data, length(nat$values))
      data[extra_cols] <- lapply(nat$values, function(v) rep.int(as.double(v), ev$B))
      nat$data <- binding$data
      nat$param_lengths <- nat$param_lengths[match(binding$params, nat$params)]
      nat$params <- binding$params
      nat$values <- NULL
      nat$ptr <- binding$ptr
      nat$shared_binding <- NULL
      # Only the input layout matters here. Keep the actual grid and tables
      # for comparison, so different limits or strides never alias.
      ids <- vapply(stage$tables, function(x) x$uid, 0)
      key_par <- paste0("stage-par:", paste(ids, collapse = ","))
      inputs <- list(nat$params, time, duration_values, tables)
      previous <- ev$cache[[key_par]]
      if (identical(inputs, previous$inputs, num.eq = FALSE, single.NA = FALSE)) {
        packed <- previous$par
      }
    } else {
      binding <- NULL
    }
    extra <- if (is.null(packed)) {
      c(
        list(c(length(time), time)),
        lapply(tables, function(tbl) c(length(tbl[[1L]]), tbl[[2L]], tbl[[3L]], tbl[[1L]])),
        if (!is.null(duration_values)) list(c(length(duration_values), duration_values))
      )
    } else {
      nat$params <- character()
      list()
    }
    blk <- native_block(
      nat,
      data,
      ev$params,
      ev$B,
      leaf$label,
      extra = extra,
      rows = ev$rows,
      cache = ev$global
    )
    if (!is.null(packed)) {
      nat$params <- binding$params
      blk$par <- packed
    } else if (!is.null(binding)) {
      ev$cache[[key_par]] <- list(inputs = inputs, par = blk$par)
    }
    if (length(blk$par) > .Machine$integer.max) {
      return(NULL)
    }
    nx <- length(nat$data)
    x <- .sm_native_append_row_index(blk$x, as.integer(nx), as.integer(ev$B))
    ptrs <- native_pointer(nat)
    ptr <- ptrs$ptr
    if (!is.null(ptrs$ir_counter)) {
      ptrs$ir_counter$nodes <- nat$ir_nodes
    }
    if (
      !.sm_staged_parity(
        whole$ptr,
        whole$x,
        as.integer(whole$nx),
        whole$par,
        ptr,
        x,
        as.integer(nx + 1L),
        blk$par,
        as.numeric(time),
        as.numeric(duration),
        as.numeric(duration_index),
        as.integer(ev$B)
      )
    ) {
      note_fast_path("staged rows", "the staged function gave other values than the whole one")
      return(NULL)
    }
    layout_code <- native_par_layout(nat)
    par_meta <- if (length(nat$ir_cuts)) {
      .sm_native_par_gpu_meta(blk$par, layout_code, 0L)
    }
    list(
      ptr = ptr,
      ir_counter = ptrs$ir_counter,
      x = x,
      nx = nx + 1L,
      par = blk$par,
      binding = binding,
      recompute = stage$recompute,
      t = coord_strides(coord("n", interval), ctx$sizes),
      d = if (!is.null(duration_values)) {
        coord_strides(coord("k", duration_index), ctx$sizes)
      },
      stage_ir = if (length(nat$ir_cuts)) {
        list(
          stage_par_start = as.integer(length(nat$params)),
          b_data_col = as.integer(nx),
          par_head_base = as.integer(par_meta$head_base),
          cuts = as.integer(nat$ir_cuts),
          cut_varies_d = as.logical(nat$stage_duration),
          row_native = nat
        )
      }
    )
  }
  out <- try_fast_path("staged rows", build(TRUE, stage))
  if (is.null(out) && tried_extension) {
    out <- try_fast_path("staged rows", build(FALSE, stage))
  }
  out <- out %||% whole
  ev$cache[[key]] <- out
  out
}

native_factor <- function(leaf, ctx, ev) {
  inp <- native_inputs(leaf, ctx, ev, specialize = TRUE)
  if (isTRUE(leaf$native$xgboost) && isTRUE(inp$specialized) && .sm_gpu_enabled()) {
    .sm_gpu_register_xgboost(inp$ptr)
  }
  if (!is.null(leaf$native$stage)) {
    inp <- ir_stage_inputs(leaf, ctx, ev, inp)
  }
  has_ir <- !is.null(leaf$native$gpu_ir) &&
    ((is.null(inp$t) && is.null(inp$d)) || !is.null(inp$stage_ir))
  row_ir <- NULL
  if (has_ir) {
    nat <- inp$binding %||% leaf$native
    reg_nat <- if (!is.null(inp$stage_ir)) {
      inp$stage_ir$row_native
    } else {
      nat
    }
    params <- native_ir_params(reg_nat, nat, inp$par)
    if (.sm_gpu_enabled()) {
      par_key <- if (isTRUE(reg_nat$ir_interp)) {
        inp$par
      } else {
        NULL
      }
      .sm_gpu_register_ir(
        inp$ptr,
        nat$gpu_ir$graph,
        nat$gpu_ir$out,
        reg_nat$data %||% character(),
        params$names,
        params$offsets,
        params$par_len,
        par_key,
        inp$stage_ir,
        params$lengths
      )
    }
    # The solver evaluates rows that several functions share together, from their graphs.
    # A counted row counts its own operations, so it stays apart.
    if (is.null(inp$ir_counter)) {
      row_ir <- list(
        stage = inp$stage_ir,
        graph = nat$gpu_ir$graph,
        out = nat$gpu_ir$out,
        data = reg_nat$data %||% character(),
        par_names = params$names,
        par_offsets = params$offsets,
        par_lengths = params$lengths
      )
    }
  }
  recompute <- inp$recompute %||% leaf$native$recompute
  if (!is.null(inp$ir_counter)) {
    ir_register_row(inp$ir_counter, leaf, ctx, ev, recompute %||% 0L)
  }
  report_recompute(ev, leaf, recompute)
  # Rows on the same (t, d) grid are identical wherever the function is used,
  # so the kernel evaluates them once per individual and step: `cache` is the
  # row's slot, shared by all rows with equal values. `slot` is the same row's
  # slot as part of a compiled kernel's structure, decided by `share` (coord()
  # in R/evaluate.R), which never depends on values; the host maps each `slot`
  # to its `cache` at run time (ev$native_map), so rows on grids that are equal
  # only by value (two equal limits) are still evaluated once.
  cache <- -1L
  slot <- -1L
  if (
    reuse_enabled() &&
      !is.null(ctx$d) &&
      identical(ctx$d$dims, "k") &&
      !is.null(ctx$d$key) &&
      (is.null(ctx$t) || !is.null(ctx$t$key))
  ) {
    id_of <- function(env, key) {
      id <- env[[key]]
      if (is.null(id)) {
        id <- length(ls(env))
        env[[key]] <- id
      }
      id
    }
    cache <- id_of(ev$native_cache, sprintf("%d|%s|%s", leaf$uid, ctx$t$key %||% "", ctx$d$key))
    slot <- id_of(
      ev$native_slots,
      sprintf("%d|%s|%s", leaf$uid, ctx$t$key %||% "", ctx$d$share %||% ctx$d$key)
    )
    ev$native_map[slot + 1L] <- cache
  }
  list(
    v = NULL,
    dyn = -1L,
    sb = 0,
    sn = 0,
    sk = 0,
    cache = as.integer(cache),
    slot = as.integer(slot),
    native = list(
      ptr = inp$ptr,
      t = inp$t %||% coord_strides(ctx$t, ctx$sizes),
      d = inp$d %||% coord_strides(ctx$d, ctx$sizes),
      x = inp$x,
      nx = inp$nx,
      par = inp$par,
      ir = row_ir
    )
  )
}

# The names of a compiled row's parameters as its IR graph calls them, their offsets in `par`
# and the length of `par`'s parameters.
native_ir_params <- function(reg_nat, nat, par) {
  n_p <- length(reg_nat$params)
  meta <- .sm_native_par_gpu_meta(par, native_par_layout(reg_nat), as.integer(n_p))
  cmap <- reg_nat$gpu_const_map %||% nat$gpu_const_map
  graph_names <- vapply(
    reg_nat$params,
    function(name) {
      if (!is.null(cmap) && name %in% names(cmap)) {
        unname(cmap[[name]])
      } else {
        name
      }
    },
    character(1),
    USE.NAMES = FALSE
  )
  list(
    names = graph_names,
    offsets = as.integer(meta$offsets[seq_len(n_p)]),
    lengths = as.integer(meta$lengths[seq_len(n_p)]),
    par_len = as.integer(meta$par_len)
  )
}
