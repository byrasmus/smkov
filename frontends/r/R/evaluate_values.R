# Evaluate a derived field with the C++ IR table interpreter when it can be
# traced as a pointwise double expression; NULL falls back to call_fn().
ir_field_eval <- function(nm, fn, ctx, ev, dims) {
  if (isTRUE(ev$count_kernel) || !ir_axis_enabled() || !auto_r_enabled()) {
    return(NULL)
  }
  if (!length(dims) || length(dims) > 2L || prod(ctx$sizes[dims]) < 256) {
    return(NULL)
  }
  pkey <- paste0("fir:", nm)
  plan <- ev$global[[pkey]]
  if (is.null(plan)) {
    plan <- ir_axis_plan(fn)
    ev$global[[pkey]] <- if (is.null(plan)) {
      FALSE
    } else {
      plan
    }
  }
  if (!is.list(plan) || !is.null(plan$identity) || length(plan$indexed)) {
    return(NULL)
  }
  if (
    (plan$math && !use_fast_math()) || !ir_axis_fits(plan$bindings, environment(fn), plan$consts)
  ) {
    return(NULL)
  }
  sources <- args <- vector("list", length(plan$args))
  fenv <- environment(fn)
  for (i in seq_along(plan$args)) {
    argument <- plan$args[[i]]
    if (startsWith(argument, "ext:")) {
      raw <- sub("^ext:", "", argument)
      v <- as.double(get(ir_leaf_base(raw), envir = fenv, inherits = TRUE)[ir_leaf_index(raw)])
      src <- list(v = v, const = TRUE, dims = character(0))
    } else {
      src <- arg_source(argument, ctx, ev)
      if (is.null(src) || (isTRUE(src$const) && length(src$v) != 1L)) {
        return(NULL)
      }
    }
    sources[[i]] <- src
    args[[i]] <- src$v
  }
  ref <- fn
  if (plan$math) {
    rkey <- paste0("fref:", nm)
    ref <- ev$global[[rkey]]
    if (is.null(ref)) {
      ref <- with_fast_math(fn)
      ev$global[[rkey]] <- ref
    }
  }
  val <- tryCatch(
    {
      if (length(dims) == 2L) {
        ir_axis_grid(plan, sources, ctx$sizes, dims, ref, FALSE, ev$threads %||% 1L)
      } else {
        .sm_ir_table(plan$code, plan$literals, args, as.integer(prod(ctx$sizes[dims])), ref, FALSE)
      }
    },
    error = function(e) NULL
  )
  if (is.double(val)) {
    val
  } else {
    NULL
  }
}

field_value <- function(nm, ctx, ev) {
  dims <- field_dims(nm, ctx, ev)
  vk <- value_key(paste0("fv:", nm), field_uses(nm, ev), dims, ctx)
  if (!reuse_enabled()) {
    fn <- ev$fields[[nm]]
    res <- ir_field_eval(nm, fn, ctx, ev, dims)
    if (is.null(res)) {
      res <- call_fn(fn, ctx, ev, dims, paste0("Derived field '", nm, "'"))
    }
    return(list(v = res, dims = dims))
  }
  store <- if (vk$global) {
    ev$global
  } else {
    ev$cache
  }
  hit <- store[[vk$key]]
  if (!is.null(hit)) {
    return(hit)
  }
  fn <- ev$fields[[nm]]
  res <- ir_field_eval(nm, fn, ctx, ev, dims)
  if (is.null(res)) {
    res <- call_fn(fn, ctx, ev, dims, paste0("Derived field '", nm, "'"))
  }
  out <- list(v = res, dims = dims)
  store[[vk$key]] <- out
  out
}

# The accepted value counts: one value per grid point, or a single value.
expected_count_text <- function(value_count) {
  if (value_count == 1L) {
    "1."
  } else {
    paste0(value_count, " (or 1).")
  }
}

# A derived field must give one value per grid point (or a single value).
check_field_value <- function(v, nm, value_count) {
  if (is.data.frame(v) || is.list(v) || (!is.null(dim(v)) && length(dim(v)) > 1L)) {
    sm_abort("Derived field '", nm, "' must return a plain vector.")
  }
  if (length(v) != value_count && length(v) != 1L) {
    sm_abort(
      "Derived field '",
      nm,
      "' returned ",
      length(v),
      " values; expected ",
      expected_count_text(value_count)
    )
  }
  v
}

# Does a derived field depend (directly or indirectly) on `t` or `d`?
field_uses_td <- function(nm, ev) {
  key <- paste0("td:", nm)
  hit <- ev$cache[[key]]
  if (!is.null(hit)) {
    return(hit)
  }
  args <- names(formals(ev$fields[[nm]]))
  out <- any(c("t", "d") %in% args) ||
    any(vapply(intersect(args, names(ev$fields)), field_uses_td, logical(1), ev = ev))
  ev$cache[[key]] <- out
  out
}

# Where an argument of a user function comes from: list(v, dims), with v laid
# out over dims (duration fastest), or list(v, const = TRUE) for `params`
# entries, which are passed unchanged. A table program (`table = TRUE`) reads
# a data column as table_data() gives it.
arg_source <- function(nm, ctx, ev, table = FALSE) {
  if (nm == "t") {
    return(
      if (!is.null(ctx$t)) {
        list(v = ctx$t$v, dims = ctx$t$dims)
      }
    )
  }
  if (nm == "d") {
    return(
      if (!is.null(ctx$d)) {
        list(v = ctx$d$v, dims = ctx$d$dims)
      }
    )
  }
  if (nm %in% names(ev$data)) {
    data <- if (table) table_data(ev) else ev$data
    return(list(v = data[[nm]], dims = "b"))
  }
  if (nm %in% names(ev$params)) {
    return(list(v = ev$params[[nm]], const = TRUE))
  }
  if (nm %in% names(ev$fields)) {
    fv <- field_value(nm, ctx, ev)
    value_count <- prod(ctx$sizes[fv$dims])
    return(list(v = check_field_value(fv$v, nm, value_count), dims = fv$dims))
  }
  NULL
}

# The batch's data columns as the table programs read them, made once per
# batch: an integer column as doubles, every other column as it is. Table
# programs read doubles only, so an integer column such as `age = 40L` would
# otherwise send every table of it to R. R functions still get the column as
# given.
table_data <- function(ev) {
  data <- ev$table_data
  if (is.null(data)) {
    data <- lapply(ev$data, function(v) {
      if (is.integer(v) && !is.object(v) && is.null(dim(v))) as.double(v) else v
    })
    ev$table_data <- data
  }
  data
}

# Values of one argument on rows i0..i1 of the slow axis (all of the fast axis).
expand_arg <- function(src, fast, slow, n_fast, n_slow, i0, i1) {
  v <- src$v
  if (isTRUE(src$const)) {
    return(v)
  }
  # `t` of a single step and the column of a single person are aligned with the other
  # arguments too. With one value, ifelse(t < 1, x, 0) would give everybody the first x.
  if (!length(src$dims) || length(v) == 1L) {
    return(rep(v, length.out = length(v) * n_fast * (i1 - i0 + 1L)))
  }
  whole <- i0 == 1L && i1 == n_slow
  if (length(src$dims) == 2L) {
    if (whole) {
      return(v)
    }
    return(v[((i0 - 1L) * n_fast + 1L):(i1 * n_fast)])
  }
  plain <- is.double(v) && is.null(attributes(v))
  if (identical(src$dims, fast)) {
    if (is.null(slow)) {
      return(v)
    }
    if (plain) {
      return(.sm_rep_times(v, i1 - i0 + 1L))
    }
    return(rep(v, times = i1 - i0 + 1L))
  }
  # varies over the slow axis only
  if (plain) {
    return(.sm_rep_each(v, i0, i1, n_fast))
  }
  if (!whole) {
    v <- v[i0:i1]
  }
  rep(v, each = n_fast)
}

# Build the arguments for `fn` on the grid `need` and call it. `need` has at
# most two axes; the result is laid out with the last axis of `need` fastest.
# Grids larger than eval_block() are evaluated block by block along the slow
# axis.
call_fn <- function(fn, ctx, ev, need, label, a = fn_args(fn)) {
  if (length(need) > 2L) {
    sm_abort("internal: functions are evaluated on at most two axes")
  }
  sizes <- ctx$sizes
  fast <- if (length(need)) {
    need[length(need)]
  } else {
    NULL
  }
  slow <- if (length(need) == 2L) {
    need[1L]
  } else {
    NULL
  }
  n_fast <- if (is.null(fast)) {
    1L
  } else {
    as.integer(sizes[[fast]])
  }
  n_slow <- if (is.null(slow)) {
    1L
  } else {
    as.integer(sizes[[slow]])
  }
  nms <- a$names
  if (a$dots) {
    nms <- union(
      nms,
      c(
        if (!is.null(ctx$t)) {
          "t"
        },
        if (!is.null(ctx$d)) {
          "d"
        },
        names(ev$data),
        names(ev$params),
        names(ev$fields)
      )
    )
  }
  sources <- list()
  for (nm in nms) {
    src <- arg_source(nm, ctx, ev)
    if (!is.null(src)) {
      sources[[nm]] <- src
    }
  }
  f <- with_fast_math(fn)
  rows <- max(1L, eval_block() %/% n_fast)
  run <- function(i0, i1) {
    args <- lapply(
      sources,
      expand_arg,
      fast = fast,
      slow = slow,
      n_fast = n_fast,
      n_slow = n_slow,
      i0 = i0,
      i1 = i1
    )
    withCallingHandlers(do.call(f, args), error = function(e) {
      sm_abort(label, " failed: ", conditionMessage(e))
    })
  }
  if (is.null(slow) || n_slow <= rows) {
    return(run(1L, n_slow))
  }

  # Arguments that only vary along the fast axis look the same in every full
  # block, so they are expanded once.
  is_fast <- vapply(
    sources,
    function(src) {
      !isTRUE(src$const) && length(src$v) != 1L && identical(src$dims, fast)
    },
    logical(1)
  )
  fast_args <- NULL
  call_frame <- environment()
  run_block <- function(i0, i1) {
    full <- i1 - i0 + 1L == rows
    if (full && is.null(fast_args) && any(is_fast)) {
      expanded <- lapply(
        sources[is_fast],
        expand_arg,
        fast = fast,
        slow = slow,
        n_fast = n_fast,
        n_slow = n_slow,
        i0 = i0,
        i1 = i1
      )
      assign("fast_args", expanded, envir = call_frame)
    }
    args <- sources
    for (nm in names(sources)) {
      args[[nm]] <- if (full && is_fast[[nm]]) {
        fast_args[[nm]]
      } else {
        expand_arg(sources[[nm]], fast, slow, n_fast, n_slow, i0, i1)
      }
    }
    withCallingHandlers(do.call(f, args), error = function(e) {
      sm_abort(label, " failed: ", conditionMessage(e))
    })
  }
  value_count <- as.numeric(n_slow) * n_fast
  out <- NULL
  for (i0 in seq.int(1L, n_slow, by = rows)) {
    i1 <- min(n_slow, i0 + rows - 1L)
    block_count <- (i1 - i0 + 1L) * n_fast
    blk <- as_block(run_block(i0, i1), block_count)
    # Anything but one value per grid point is left to a single call on the
    # whole grid, so the usual checks and messages apply.
    if (
      is.null(blk) ||
        (!is.null(out) && is.matrix(out) != is.matrix(blk)) ||
        (is.matrix(blk) && !is.null(out) && ncol(out) != ncol(blk))
    ) {
      return(run(1L, n_slow))
    }
    if (is.matrix(blk)) {
      if (is.null(out)) {
        out <- matrix(0, value_count, ncol(blk), dimnames = list(NULL, colnames(blk)))
      }
      out[((i0 - 1L) * n_fast + 1L):(i1 * n_fast), ] <- blk
    } else {
      # `out` is created here and filled in place, block by block
      if (is.null(out)) {
        out <- .sm_numeric_uninit(value_count)
      }
      .sm_block_store(out, blk, (i0 - 1) * n_fast)
    }
  }
  out
}

# Normalise the result of one block to a numeric vector of length Lc or a
# numeric matrix with Lc rows; NULL if it is neither.
as_block <- function(raw, block_count) {
  if (is.data.frame(raw)) {
    raw <- as.matrix(raw)
  }
  if (is.list(raw)) {
    if (!length(raw)) {
      return(NULL)
    }
    ok <- vapply(
      raw,
      function(x) {
        (is.numeric(x) || is.logical(x)) &&
          is.null(dim(x)) &&
          (length(x) == block_count || length(x) == 1L)
      },
      logical(1)
    )
    if (!all(ok)) {
      return(NULL)
    }
    raw <- do.call(
      cbind,
      lapply(raw, function(x) {
        if (length(x) == 1L) {
          rep(x, block_count)
        } else {
          x
        }
      })
    )
  }
  if (!is.numeric(raw) && !is.logical(raw)) {
    return(NULL)
  }
  if (is.matrix(raw)) {
    if (nrow(raw) != block_count) {
      return(NULL)
    }
    storage.mode(raw) <- "double"
    return(raw)
  }
  if (!is.null(dim(raw)) && length(dim(raw)) > 1L) {
    return(NULL)
  }
  if (length(raw) == 1L) {
    return(rep(as.numeric(raw), block_count))
  }
  if (length(raw) != block_count) {
    return(NULL)
  }
  as.numeric(raw)
}

# Evaluate a leaf in `ctx`. Returns list(v, dims) with v numeric over dims.
eval_leaf_values <- function(leaf, ctx, ev, need = NULL, meta = NULL) {
  if (!is.null(leaf$value)) {
    return(list(v = leaf$value, dims = character(0)))
  }
  if (!is.null(leaf$native)) {
    sm_abort("sm_cpp() functions can be used as intensities and payments, not here.")
  }
  label <- leaf$label %||% "Function"
  if (is.null(meta)) {
    meta <- leaf_meta(leaf, ev)
  }
  if (is.null(need)) {
    need <- fn_dims(leaf$fn, ctx, ev, label, meta$args)
  }
  if (!reuse_enabled()) {
    raw <- eval_raw_dedup(leaf, ctx, ev, need, label, meta$args)
  } else {
    vk <- value_key(sprintf("lv:%d", leaf$uid), meta$uses, need, ctx)
    store <- if (vk$global) {
      ev$global
    } else {
      ev$cache
    }
    raw <- store[[vk$key]]
    if (is.null(raw)) {
      raw <- eval_raw_dedup(leaf, ctx, ev, need, label, meta$args)
      store[[vk$key]] <- raw
    }
  }
  value_count <- prod(ctx$sizes[need])
  v <- select_output(raw, leaf$output, value_count, label, leaf$outputs)
  if (identical(leaf$transform, "exp")) {
    v <- exp(v)
  }
  list(v = v, dims = need)
}

# Evaluate on unique durations when several cells share a duration value
# (duration limits), then gather back.
eval_raw_dedup <- function(leaf, ctx, ev, need, label, a) {
  if ("k" %in% need && !is.null(ctx$d) && identical(ctx$d$dims, "k")) {
    d <- ctx$d$v
    index <- duration_table_indices(d)
    if (!is.null(index)) {
      u <- index$values
      sub <- ctx
      sub$id <- paste0(ctx$id, "|u")
      sub$sizes[["k"]] <- length(u)
      sub$d <- coord("k", u)
      raw <- call_fn(leaf$fn, sub, ev, need, label, a)
      # duration is the fastest axis: one block of unique durations per outer index
      outer <- as.integer(prod(ctx$sizes[setdiff(need, "k")]))
      lin <- rep(index$map, times = outer) +
        rep((seq_len(outer) - 1L) * length(u), each = length(d))
      return(gather_rows(raw, lin))
    }
  }
  call_fn(leaf$fn, ctx, ev, need, label, a)
}

duration_table_indices <- function(d, signed_zero = FALSE) {
  values <- unique(d)
  if (length(values) == length(d)) {
    return(NULL)
  }
  map <- match(d, values)
  zero <- match(0, values, nomatch = 0L)
  if (zero) {
    # unique() merges signs of zero. Pointwise IR can use both values in
    # the compact table. The R fallback keeps its original vector shape.
    at <- which(map == zero)
    other <- at[1 / d[at] != 1 / values[zero]]
    if (length(other)) {
      if (!signed_zero || length(values) + 1L == length(d)) {
        return(NULL)
      }
      values <- c(values, d[other[1L]])
      map[other] <- length(values)
    }
  }
  list(values = values, map = map)
}

gather_rows <- function(raw, lin) {
  if (is.list(raw) && !is.data.frame(raw)) {
    return(lapply(raw, function(x) {
      if (length(x) == 1L) {
        x
      } else {
        x[lin]
      }
    }))
  }
  if (is.matrix(raw) || is.data.frame(raw)) {
    raw <- as.matrix(raw)
    if (nrow(raw) == 1L) {
      return(raw)
    }
    return(raw[lin, , drop = FALSE])
  }
  if (length(raw) == 1L) {
    return(raw)
  }
  raw[lin]
}

# A multi-output function must give one output per transition it serves
# (`outputs`); an extra column would otherwise be dropped without a message.
check_output_count <- function(found, output, outputs, label) {
  if (found < output || (!is.null(outputs) && found != outputs)) {
    sm_abort(
      label,
      " returned ",
      found,
      " outputs; need ",
      outputs %||% output,
      " (one column or list element per transition)."
    )
  }
}

select_output <- function(raw, output, value_count, label, outputs = NULL) {
  if (is.null(output)) {
    if (is.data.frame(raw)) {
      raw <- as.matrix(raw)
    }
    if (is.matrix(raw)) {
      if (ncol(raw) != 1L) {
        sm_abort(label, " returned a matrix; expected a vector.")
      }
      raw <- raw[, 1L]
    }
    v <- raw
  } else {
    if (is.data.frame(raw)) {
      raw <- as.matrix(raw)
    }
    if (is.list(raw)) {
      check_output_count(length(raw), output, outputs, label)
      v <- raw[[output]]
    } else if (is.matrix(raw)) {
      check_output_count(ncol(raw), output, outputs, label)
      v <- raw[, output]
    } else if (value_count == 1L || length(raw) != value_count) {
      check_output_count(length(raw), output, outputs, label)
      v <- raw[[output]]
    } else {
      sm_abort(label, " must return a matrix or list with one column per transition.")
    }
  }
  if (is.logical(v) || is.integer(v)) {
    v <- as.numeric(v)
  }
  if (!is.numeric(v)) {
    sm_abort(label, " must return numeric values.")
  }
  if (length(v) != value_count && length(v) != 1L) {
    sm_abort(label, " returned ", length(v), " values; expected ", expected_count_text(value_count))
  }
  if (anyNA(v)) {
    sm_abort(label, " returned NA or NaN; the solve was not run.")
  }
  as.numeric(v)
}
