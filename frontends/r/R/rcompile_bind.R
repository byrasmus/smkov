# ---- compilation (in solve_model()) -------------------------------------------

param_shape_sig <- function(v) {
  d <- dim(v)
  if (!is.null(d)) {
    paste(d, collapse = "x")
  } else {
    as.character(length(v))
  }
}

# Parameter-shape signature for non-(t, d) formals of a traced function.
# Always returns a character vector (never NULL) so zero-arg functions keep a
# non-NULL `warm_lens` sentinel on warmed leaves.
r_arg_lens <- function(args, params) {
  keep <- setdiff(args, c("t", "d"))
  if (!length(keep)) {
    return(character())
  }
  vapply(
    keep,
    function(nm) {
      if (nm %in% names(params)) {
        param_shape_sig(params[[nm]])
      } else {
        "col"
      }
    },
    character(1)
  )
}

# Build the lightweight native binding descriptor needed to compute the exact
# ir_jit_module() cache key without binding live numeric data/param buffers.
r_warm_native <- function(rc, data_names, param_names) {
  nat_data <- character()
  nat_params <- character()
  for (nm in rc$args) {
    if (nm %in% c("t", "d")) {
      next
    }
    is_col <- if (!is.null(data_names)) {
      nm %in% data_names
    } else {
      !nm %in% param_names
    }
    if (is_col) {
      nat_data <- c(nat_data, nm)
    } else if (nm %in% param_names) {
      nat_params <- c(nat_params, nm)
    }
  }
  for (nm in names(rc$consts)) {
    nat_params <- c(nat_params, paste0(".", rc$consts[[nm]]$cpp))
  }
  list(data = nat_data, params = nat_params, uses_t = isTRUE(rc$uses_t), uses_d = isTRUE(rc$uses_d))
}

# What each argument of a traced function stands for: `t` or `d`, the length of
# a parameter, or a data column.
trace_arg_kinds <- function(args, params = NULL) {
  lapply(stats::setNames(nm = args), function(nm) {
    if (nm %in% c("t", "d")) {
      nm
    } else if (nm %in% names(params)) {
      length(params[[nm]])
    } else {
      "col"
    }
  })
}

# Where a staged row finds its tables (smkov::jit): after its own parameters
# and data columns. `uses_d` says which of the `cuts` are tables over duration.
ir_stage_config <- function(row, cuts, uses_d) {
  list(
    stage_par_start = length(row$params),
    b_data_col = length(row$data),
    cuts = as.integer(cuts),
    cut_varies_d = as.logical(uses_d)
  )
}

# The names that a compiled function's numbers from its environment have there,
# by the names of their parameters. NULL when it takes none.
rc_const_map <- function(rc) {
  if (length(rc$consts)) {
    ids <- vapply(rc$consts, function(x) paste0(".", x$cpp), "")
    stats::setNames(names(ids), ids)
  }
}

# Pre-emit in-process JIT machine code (or portable SIMD bytecode) for a
# lowered IR bundle into .sm_env$ir_jit, leaving no external pointers on `rc`.
r_warm_jit <- function(rc, data_names, param_names, is_multi = FALSE) {
  if (is.null(rc)) {
    return(invisible(NULL))
  }
  warm_stage <- function(st) {
    for (t_rc in st$tables) {
      if (!is.numeric(t_rc)) {
        tnat <- r_warm_native(t_rc, data_names, param_names)
        ir_jit_module(t_rc$ir_graph, t_rc$ir_out, tnat, t_rc)
      }
    }
    if (length(st$row$ir_cuts)) {
      rnat <- r_warm_native(st$row, data_names, param_names)
      uses_d <- vapply(st$tables, function(t_rc) isTRUE(t_rc$uses_d), logical(1))
      st_cfg <- ir_stage_config(rnat, st$row$ir_cuts, uses_d)
      ir_jit_module(st$row$ir_graph, st$row$ir_out, rnat, st$row, stage = st_cfg)
    }
    if (!is.null(st$extended)) {
      warm_stage(st$extended)
    }
  }
  nat <- r_warm_native(rc, data_names, param_names)
  if (
    is_multi || nat$uses_t + nat$uses_d + (length(nat$data) > 0L) >= 2L || length(nat$params) > 0L
  ) {
    ir_jit_module(rc$ir_graph, rc$ir_out, nat, rc)
  }
  if (!is.null(rc$tables)) {
    for (term in rc$tables) {
      for (t_rc in term) {
        if (!is.numeric(t_rc)) {
          tnat <- r_warm_native(t_rc, data_names, param_names)
          ir_jit_module(t_rc$ir_graph, t_rc$ir_out, tnat, t_rc)
        }
      }
    }
  }
  if (!is.null(rc$stage)) {
    warm_stage(rc$stage)
  }
  invisible(NULL)
}

# Pre-trace, freeze IR + staging plans onto leaves, and pre-emit in-process JIT
# code for every eligible leaf of an `sm_spec`.
r_warm_spec <- function(spec, data_names, params, fields) {
  if (!inherits(spec, "sm_spec") || !auto_r_enabled()) {
    return(spec)
  }
  param_names <- names(params) %||% character()
  warm_leaf <- function(leaf) {
    if (
      !is.function(leaf$fn) ||
        !is.null(leaf$native) ||
        !identical(leaf$transform, "identity") ||
        isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))
    ) {
      return(leaf)
    }
    fargs <- names(formals(leaf$fn)) %||% character()
    if (!is.null(leaf$axis_ir) && is.null(leaf$rc) && !any(fargs %in% param_names)) {
      return(leaf)
    }
    lens <- r_arg_lens(fargs, params)
    needs_trace <- is.null(leaf$rc) ||
      is.null(leaf$warm_lens) ||
      !identical(leaf$warm_lens, lens) ||
      !r_consts_fit(leaf$rc$consts, environment(leaf$fn)) ||
      !r_static_fits(leaf$rc, environment(leaf$fn), params)
    if (needs_trace) {
      probe <- leaf
      probe$warm_lens <- NULL
      traced <- r_trace_at_solve(probe, params, fields)
      if (!is.null(traced$rc)) {
        traced$auto <- if (is.null(leaf$rc)) {
          TRUE
        } else {
          isTRUE(leaf$auto)
        }
        traced$unused <- NULL
        traced$warm_lens <- lens
        leaf <- traced
      }
    }
    if (!is.null(leaf$rc)) {
      r_warm_jit(leaf$rc, data_names, param_names, is_multi = !is.null(leaf$output))
    }
    leaf
  }
  spec$terms <- lapply(spec$terms, function(term) lapply(term, warm_leaf))
  spec
}

# Bind a translation to this solve: which arguments are data columns and
# which are parameters, and the current values of the numbers the function
# takes from its environment. Returns the compiled function's description, as
# sm_cpp() makes it.
r_bind <- function(rc, env, data, params, fields) {
  label <- "sm_r() function"
  nat_data <- cpp_data <- nat_params <- cpp_params <- character()
  values <- list()
  for (i in seq_along(rc$args)) {
    nm <- rc$args[i]
    if (nm %in% c("t", "d")) {
      next
    }
    u <- rc$used[[nm]] %||% list(plain = FALSE, index = 0L, cond = FALSE)
    cpp <- paste0("r_a", i)
    if (nm %in% names(data)) {
      if (isTRUE(u$table)) {
        sm_abort(
          label,
          ": '",
          nm,
          "' is a data column, one value per individual, and cannot be used as a lookup table; ",
          "pass the table in `params` instead."
        )
      }
      if (u$index > 0L) {
        sm_abort(
          label,
          ": '",
          nm,
          "' is a data column, one value per individual, and cannot ",
          "be indexed."
        )
      }
      if (isTRUE(u$cond)) {
        sm_abort(
          label,
          ": if () tests the data column '",
          nm,
          "'; use ifelse(), which ",
          "works per individual."
        )
      }
      nat_data <- c(nat_data, nm)
      cpp_data <- c(cpp_data, cpp)
    } else if (nm %in% names(params)) {
      v <- params[[nm]]
      if (!(is.numeric(v) || is.logical(v)) || !length(v)) {
        sm_abort(label, ": parameter '", nm, "' must be numeric.")
      }
      if (u$plain && length(v) != 1L) {
        sm_abort(
          label,
          ": parameter '",
          nm,
          "' has ",
          length(v),
          " values; use one element, ",
          "such as ",
          nm,
          "[1], or a data column for values per individual."
        )
      }
      if (u$index > length(v)) {
        sm_abort(
          label,
          ": '",
          nm,
          "[",
          u$index,
          "]' reads past the end of parameter '",
          nm,
          "' (",
          length(v),
          " values)."
        )
      }
      nat_params <- c(nat_params, nm)
      cpp_params <- c(cpp_params, cpp)
    } else if (nm %in% names(fields)) {
      msg <- paste0(
        label,
        ": '",
        nm,
        "' is a derived field, which an sm_r() function cannot take; ",
        "write its expression in the function."
      )
      stop(errorCondition(msg, class = "sm_r_derived_field", arg = nm))
    } else {
      sm_abort(
        label,
        ": unknown argument '",
        nm,
        "'. Arguments must be `t`, `d`, a data column ",
        "or a `params` entry."
      )
    }
  }
  for (nm in rc$unused) {
    if (nm %in% c("t", "d", names(data), names(params))) {
      next
    }
    if (nm %in% names(fields)) {
      msg <- paste0(
        label,
        ": '",
        nm,
        "' is a derived field, which an sm_r() function cannot take; ",
        "write its expression in the function."
      )
      stop(errorCondition(msg, class = "sm_r_derived_field", arg = nm))
    }
    sm_abort(
      label,
      ": unknown argument '",
      nm,
      "'. Arguments must be `t`, `d`, a data column ",
      "or a `params` entry."
    )
  }
  # numbers from the environment are read now, as the R function would read
  # them, and passed as values, so the compiled code does not depend on them
  for (nm in names(rc$consts)) {
    cst <- rc$consts[[nm]]
    is_inline <- !is.null(rc$inline_tables) && nm %in% names(rc$inline_tables)
    v <- if (is_inline) {
      rc$inline_tables[[nm]]
    } else {
      r_const_value(nm, env, allow_array = isTRUE(cst$table))
    }
    if (!is_inline && !is.null(cst$length) && length(v) != cst$length) {
      sm_abort(label, ": '", nm, "' from the function's environment changed length after tracing.")
    }
    if (cst$plain && length(v) != 1L) {
      sm_abort(
        label,
        ": '",
        nm,
        "' from the function's environment now has ",
        length(v),
        " values; it had one when sm_r() was called."
      )
    }
    if (cst$index > length(v)) {
      sm_abort(
        label,
        ": '",
        nm,
        "[",
        cst$index,
        "]' reads past the end of '",
        nm,
        "' (",
        length(v),
        " values)."
      )
    }
    key <- paste0(".", cst$cpp)
    values[[key]] <- v
    nat_params <- c(nat_params, key)
    cpp_params <- c(cpp_params, cst$cpp)
  }
  code <- rc$code
  ir_nodes <- rc$ir_nodes
  if (
    isTRUE(getOption("smkov.kernel_counters", FALSE)) &&
      !length(ir_nodes$node) &&
      !is.null(rc$ir_lazy_cpp)
  ) {
    lc <- rc$ir_lazy_cpp
    cpp_res <- .sm_ir_cpp(
      lc$graph,
      lc$out,
      lc$ext_lengths,
      lc$formals,
      lc$part,
      lc$cuts,
      lc$duration_cuts
    )
    code <- cpp_res$code
    ir_nodes <- cpp_res$ir_nodes
  }
  out <- list(
    code = code,
    data = nat_data,
    cpp_data = cpp_data,
    params = nat_params,
    cpp_params = cpp_params,
    param_lengths = rep(NA_integer_, length(nat_params)),
    values = values,
    includes = .r_preamble,
    uses_t = rc$uses_t,
    uses_d = rc$uses_d,
    used = rc$used,
    consts = rc$consts,
    static_params = rc$static_params,
    static_ext = rc$static_ext,
    flags = NULL,
    module = TRUE
  )
  if (!is.null(rc$ir_lazy_cpp)) {
    out$ir_lazy_cpp <- rc$ir_lazy_cpp
  }
  if (!is.null(rc$ir_key)) {
    out$ir_key <- rc$ir_key
  }
  if (length(ir_nodes$node) && isTRUE(getOption("smkov.kernel_counters", FALSE))) {
    out$ir_nodes <- ir_nodes
  }
  out
}

# Bind large user tables in the solve's parameter order. Scalar captures vary
# between functions, so bind them alongside the data columns. Keep the ordinary
# module for saved plans and for runs where the shared layout is unavailable.
r_bound_module <- function(nat, mod, rc, params) {
  nat <- cpp_loaded(nat, mod)
  if (!isTRUE(mod$jit) || !length(nat$data) || !length(nat$params) || is.object(params)) {
    return(nat)
  }
  user <- setdiff(nat$params, names(nat$values))
  sizes <- lengths(params)
  used <- sum(sizes[user])
  # Avoid packing unrelated large tables for a function reading a small slice
  # of the parameter list. Offsets in the backend bindings must fit in an int.
  if (
    !length(user) ||
      is.na(used) ||
      used < .shared_parameter_min ||
      sum(sizes) > 4 * used ||
      sum(sizes) + length(params) + 1 > .Machine$integer.max ||
      anyDuplicated(names(params)) ||
      any(startsWith(names(params), "ext:")) ||
      any(grepl("[,|]", c(names(params), nat$data)))
  ) {
    return(nat)
  }
  r_shared_module(nat, rc, names(params))
}

# A staged row packs only the parameters it still reads after the cuts.
r_shared_module <- function(nat, rc, parameters, staged = FALSE) {
  captures <- nat$values
  if (
    length(captures) &&
      !all(vapply(
        captures,
        function(v) {
          is.numeric(v) && length(v) == 1L && is.finite(v)
        },
        logical(1)
      ))
  ) {
    return(nat)
  }
  graph <- rc$ir_graph
  columns <- nat$data
  if (length(captures)) {
    extra <- paste0(".smkov_capture_", seq_along(captures))
    if (any(extra %in% c(columns, parameters))) {
      return(nat)
    }
    ids <- .sm_ir_reachable(graph, rc$ir_out)
    if (any(graph$op[ids] == "ext_table")) {
      return(nat)
    }
    ext <- ids[graph$op[ids] == "ext"]
    keys <- rc_const_map(rc)[names(captures)]
    index <- match(sub("\\[1\\]$", "", graph$name[ext]), keys)
    if (anyNA(index)) {
      return(nat)
    }
    graph$op[ext] <- "leaf"
    graph$name[ext] <- extra[index]
    columns <- c(columns, extra)
  }
  # Let the native cache key include the rebound graph and its full input order.
  inputs <- list(data = columns, params = parameters)
  stage <- if (staged) {
    ir_stage_config(inputs, nat$ir_cuts, nat$stage_duration)
  }
  shared <- ir_jit_module(
    graph,
    rc$ir_out,
    inputs,
    list(ir_key = paste0("shared:", .sm_ir_key_text(graph, rc$ir_out))),
    stage = stage
  )
  if (isTRUE(shared$jit)) {
    nat$shared_binding <- list(
      ptr = shared$ptr,
      points = shared$points,
      module = TRUE,
      params = parameters,
      data = columns,
      gpu_ir = list(graph = graph, out = as.integer(rc$ir_out))
    )
  }
  nat
}

# Compare the compiled function and R before accepting it for the solve.
# Probe the first, middle and last individual of every batch. Functions
# independent of individual data have the same inputs in all batches.
r_check <- function(
  fn,
  native,
  data,
  params,
  grid,
  n,
  batch_size,
  parts = NULL,
  output = NULL,
  outputs = NULL,
  cache = NULL
) {
  horizon <- grid$N * grid$h
  pts <- c(0, 0.5 * grid$h, 0.5 * horizon, horizon)
  reference <- with_fast_math(fn)
  if (!length(native$data)) {
    batch_size <- n
  }
  for (first in seq.int(1L, n, by = batch_size)) {
    last <- min(n, first + batch_size - 1)
    rows <- unique(c(first, first + (last - first) %/% 2L, last))
    bad <- r_check_batch(
      reference,
      native,
      data,
      params,
      pts,
      rows,
      parts,
      cache = cache,
      output = output,
      outputs = outputs
    )
    if (!is.null(bad)) {
      return(bad)
    }
  }
  NULL
}

# A multi-output function with another number of outputs than transitions
# (`outputs`) is a shape mismatch: the R path then reports it.
r_check_batch <- function(
  fn,
  native,
  data,
  params,
  pts,
  rows,
  parts,
  output = NULL,
  outputs = NULL,
  cache = NULL
) {
  g <- expand.grid(
    k = seq_along(rows),
    t = if (native$uses_t) {
      pts
    } else {
      0
    },
    d = if (native$uses_d) {
      pts
    } else {
      0
    }
  )
  probe <- function(nat) {
    if (is.numeric(nat)) {
      return(nat)
    }
    sub <- lapply(data[nat$data], function(v) v[rows])
    blk <- native_block(
      nat,
      sub,
      params,
      length(rows),
      "sm_r() function",
      cache = cache,
      rows = data_origin_rows(data, rows)
    )
    bound <- blk$binding %||% nat
    .sm_native_probe(bound$ptr, g$t, g$d, blk$x, length(bound$data), g$k - 1L, blk$par)
  }
  compiled <- if (is.null(parts)) {
    probe(native)
  } else {
    Reduce(`+`, lapply(parts, function(term) Reduce(`*`, lapply(term, probe))))
  }
  args <- list()
  for (nm in names(formals(fn))) {
    args[[nm]] <- if (nm == "t") {
      g$t
    } else if (nm == "d") {
      g$d
    } else if (nm %in% names(data)) {
      data[[nm]][rows][g$k]
    } else {
      params[[nm]]
    }
  }
  r <- tryCatch(do.call(fn, args), error = function(e) e)
  if (inherits(r, "error")) {
    return(paste0("the R function failed: ", conditionMessage(r)))
  }
  if (!is.null(output)) {
    col <- as.integer(output)
    if (is.matrix(r)) {
      wrong_count <- !is.null(outputs) && ncol(r) != outputs
      if (col < 1L || col > ncol(r) || nrow(r) != nrow(g) || wrong_count) {
        return(structure(
          "the R function returned an unexpected matrix shape",
          class = "sm_vector_shape"
        ))
      }
      r <- r[, col]
    } else if (is.list(r) && !is.data.frame(r)) {
      if (col < 1L || col > length(r) || (!is.null(outputs) && length(r) != outputs)) {
        return(structure("the R function returned too few outputs", class = "sm_vector_shape"))
      }
      r <- r[[col]]
    } else {
      return(structure(
        "the multi-output R function must return a matrix or list",
        class = "sm_vector_shape"
      ))
    }
  }
  if (!(is.numeric(r) || is.logical(r)) || !is.null(dim(r)) || !length(r) %in% c(1L, nrow(g))) {
    return(structure(
      "the R function does not return one number per point",
      class = "sm_vector_shape"
    ))
  }
  r <- rep_len(as.numeric(r), nrow(g))
  i <- which(!r_check_matches(r, compiled))
  if (!length(i)) {
    return(NULL)
  }
  i <- i[1L]
  sprintf(
    "at t = %s, d = %s for individual %d: %s in R, %s compiled",
    format(g$t[i]),
    format(g$d[i]),
    rows[g$k[i]],
    format(r[i], digits = 17L),
    format(compiled[i], digits = 17L)
  )
}

r_check_matches <- function(r, compiled) {
  fin <- is.finite(r) & is.finite(compiled)
  ifelse(
    fin,
    abs(r - compiled) <= engine_const("probe_rel_tol") * pmax(abs(r), abs(compiled)),
    (is.na(r) & is.na(compiled)) | (!is.na(r) & !is.na(compiled) & r == compiled)
  )
}
