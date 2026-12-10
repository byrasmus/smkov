# ---- factors for the C++ kernel -------------------------------------------

# A kernel factor from values laid out over `dims` (duration fastest).
factor_from_values <- function(v, dims, sizes) .sm_factor(as.numeric(v), dims, sizes)

dynamic_factor <- function(slot) list(v = NULL, dyn = as.integer(slot), sb = 0, sn = 0, sk = 0)

allow_fallback_enabled <- function() {
  v <- getOption("smkov.allow_fallback", FALSE)
  if (!is.logical(v) || length(v) != 1L || is.na(v)) {
    sm_abort("options(smkov.allow_fallback = ) must be TRUE or FALSE.")
  }
  v
}

mark_r_fallback <- function(leaf, owner, ev, per_step = FALSE, dims = character()) {
  is_explicit_model <- isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))
  strict_mode <- isTRUE(getOption("smkov.strict", FALSE))
  reject_fallback <- auto_r_enabled() &&
    !allow_fallback_enabled() &&
    !strict_mode &&
    !is_explicit_model &&
    (per_step || (length(dims) >= 2L && !is.null(leaf$trace_failure)))
  if (
    is.null(leaf$trace_failure) &&
      (ev$hints || !is.null(ev$report) || reject_fallback) &&
      auto_r_enabled() &&
      ir_axis_enabled()
  ) {
    leaf$trace_failure <- report_unlowered_reason(leaf$fn, per_step)
  }
  if (reject_fallback) {
    who <- owner %||% leaf$owner %||% leaf$label %||% "A model function"
    reason <- leaf$trace_failure
    if (is.null(reason) && is.function(leaf$fn)) {
      reason <- report_classify(leaf$fn, grouped = !is.null(leaf$output))
    }
    code_txt <- if (nzchar(reason$code %||% "")) {
      paste0(" (", reason$code, ")")
    } else {
      ""
    }
    advice_txt <- if (nzchar(reason$advice %||% "")) {
      paste0(" ", reason$advice)
    } else if (per_step) {
      paste0(
        " It varies over individuals, time `t`, and duration `d` and fell back to ",
        "per-step R evaluation. Use sm_lookup()/sm_interp()/findInterval()/approx() ",
        "for tables and interpolation, ifelse() for conditions, or split separable ",
        "factors with sm_product()/sm_sum()."
      )
    } else {
      ""
    }
    sm_abort(
      who,
      " fell back to slow R evaluation",
      code_txt,
      ".",
      advice_txt,
      "\nTo opt out and allow slow R fallback, set options(smkov.allow_fallback = TRUE) ",
      "(or options(smkov.auto_r = FALSE) to disable automatic compilation)."
    )
  }
  if (!is.null(leaf$trace_failure)) {
    leaf$owner <- owner
    if (ev$hints) {
      hint_reason(leaf$owner %||% leaf$label, leaf$trace_failure)
    }
  }
  leaf
}

# ---- the engine's answers (smkov/answer.h) -----------------------------------
# The engine walks every request of a batch through the bound model itself
# (.sm_answer()): an expression's terms, the axes a tabulated leaf varies over
# in the context, and the tables it already has for the batch or, when they
# are valid for every batch, for the solve. R gives the graph once per solve
# (answer_graph()) and answers two questions: a leaf's table in a context
# (answer_table()) and any other factor (answer_factor()).

# The bound model as the engine reads it: per node, whether it is a number, a
# leaf the engine tabulates (an R function whose trace gives an axis table
# and whose arguments are t, d, data columns and params) or another factor;
# and each expression root as the factor nodes of its products.
answer_graph <- function(ev) {
  # kept with the bound model, so a kept plan's later solves reuse it
  # (answer_table() checks per batch what can change between solves)
  kept <- ev$ir$cache
  if (!is.null(kept$graph)) {
    return(kept$graph)
  }
  nodes <- ev$ir$nodes
  n <- length(nodes)
  kinds <- engine_const("answer_leaf")
  kind <- rep(NA_integer_, n)
  value <- uid <- numeric(n)
  t <- d <- b <- ex <- logical(n)
  roots <- programs <- vector("list", n)
  for (id in seq_len(n)) {
    node <- nodes[[id]]
    if (identical(node$op, "sum")) {
      roots[[id]] <- lapply(node$args, function(p) as.integer(nodes[[p]]$args))
      next
    }
    if (!identical(node$op, "factor")) {
      next
    }
    leaf <- node$leaf
    kind[id] <- kinds[["other"]]
    if (!is.null(leaf$value)) {
      if (length(leaf$value) == 1L) {
        kind[id] <- kinds[["number"]]
        value[id] <- as.numeric(leaf$value)
      }
      next
    }
    if (!is.null(leaf$native) || !is.function(leaf$fn)) {
      next
    }
    lp <- leaf_shape(leaf, leaf_meta(leaf, ev), ev)
    if (lp$axis && lp$plain && lp$need_t == lp$t && lp$need_d == lp$d) {
      kind[id] <- kinds[["table"]]
      uid[id] <- leaf$uid
      t[id] <- lp$t
      d[id] <- lp$d
      b[id] <- lp$b
      ex[id] <- identical(leaf$transform, "exp")
      programs[id] <- list(answer_program(leaf$axis_ir, ev))
    }
  }
  graph <- .sm_answer_graph(kind, value, uid, t, d, b, ex, roots, programs)
  if (is.environment(kept)) {
    kept$graph <- graph
  }
  graph
}

# The expression root (an IR node, 0 for none) of every place a request can
# name, as the engine looks them up (sm_answer() in src/kernel.cpp): each
# state's exits, each task, each attachment's weight and each view's weight.
# Made once per bound model and kept with it.
answer_roots <- function(ir) {
  kept <- ir$cache
  if (!is.null(kept$roots)) {
    return(kept$roots)
  }
  id <- function(ref) {
    if (is.null(ref)) {
      0L
    } else {
      as.integer(ref$id)
    }
  }
  cf <- ir$cf
  roots <- list(
    exits = lapply(ir$exits, function(xs) vapply(xs, function(e) id(e$spec), 0L)),
    tasks = vapply(cf$tasks, function(tk) id(tk$spec), 0L),
    atts = vapply(cf$atts, function(a) id(a$weight), 0L),
    views = vapply(cf$views, function(v) id(v$weight), 0L)
  )
  if (is.environment(kept)) {
    kept$roots <- roots
  }
  roots
}

# A traced leaf's table program as the engine runs it (smkov::answer::Program),
# or NULL when R makes its table (answer_table()). Each argument is t, d, a
# data column or a parameter, by zero-based position in `data` and `params`.
answer_program <- function(plan, ev) {
  if (length(plan$consts) || length(plan$indexed)) {
    return(NULL)
  }
  if (!is.null(plan$identity)) {
    # one node that reads the argument
    args <- plan$identity
    code <- matrix(c(match("leaf", engine_const("ir_table_ops")) - 1L, 0L, 0L), nrow = 1L)
    literals <- 0
    duration <- -1L
  } else if (!is.null(plan$code)) {
    args <- plan$args
    code <- plan$code
    literals <- as.numeric(plan$literals)
    duration <- as.integer(max(plan$duration, 0L) - 1L)
  } else {
    return(NULL)
  }
  kinds <- engine_const("answer_arg")
  column <- match(args, names(ev$data))
  param <- match(args, names(ev$params))
  kind <- rep(NA_integer_, length(args))
  kind[!is.na(param)] <- kinds[["param"]]
  kind[!is.na(column)] <- kinds[["data"]]
  kind[args == "d"] <- kinds[["duration"]]
  kind[args == "t"] <- kinds[["time"]]
  if (anyNA(kind)) {
    return(NULL)
  }
  index <- integer(length(args))
  from_param <- kind == kinds[["param"]]
  from_data <- kind == kinds[["data"]]
  index[from_param] <- param[from_param] - 1L
  index[from_data] <- column[from_data] - 1L
  list(code = code, literals = literals, arg_kind = kind, arg_index = index, duration = duration)
}

# The R function a traced leaf's table is checked against in this batch, or
# NULL when the table may not be used (its bindings, or unused arguments that
# no longer fit): once per leaf and batch.
answer_ready <- function(id, ev) {
  key <- as.character(id)
  ready <- ev$ready_of[[key]]
  if (is.null(ready)) {
    leaf <- ev$ir$nodes[[id]]$leaf
    ok <- is.null(leaf$unused) || !is.null(leaf_meta(leaf, ev)$args$unused)
    ready <- ev$ready_of[[key]] <- list(
      if (ok) {
        ir_axis_ready(leaf, ev)
      }
    )
  }
  ready[[1L]]
}

# The engine found leaf `id`'s table to disagree with its R function in
# `ctx`: answer_factor() evaluates it in R with that reason.
answer_reject <- function(id, ctx, ev) {
  ev$axis_rejected[[paste0(id, "|", ctx$id)]] <-
    list(reason = report_trace_mismatch(expr = body(ev$ir$nodes[[id]]$leaf$fn)))
  invisible()
}

# The values of leaf `id`'s axis table in `ctx` over `axes`, or NULL when it
# cannot be used in this batch (its bindings, or its check against the R
# function): the engine then asks answer_factor().
answer_table <- function(id, ctx, axes, ev) {
  leaf <- ev$ir$nodes[[id]]$leaf
  # A rejected table must not evaluate an uncached derived field twice.
  if (!ev$reuse && any(leaf$axis_ir$args %in% names(ev$fields))) {
    return(NULL)
  }
  # what can change between solves of a kept plan: the bindings the trace
  # calls (once per leaf and batch), and whether unused arguments still fit
  ready <- answer_ready(id, ev)
  if (is.null(ready)) {
    return(NULL)
  }
  t0 <- if (!is.null(ev$report)) {
    report_clock()
  }
  tab <- ir_axis_eval(leaf, ctx, ev, axes, ready)
  value <- tab$value
  if (is.null(value)) {
    # answer_factor() evaluates the leaf in R with this reason, without a
    # second try (and a second check against the R function)
    ev$axis_rejected[[paste0(id, "|", ctx$id)]] <- list(reason = tab$reason)
    return(NULL)
  }
  if (!is.null(ev$report)) {
    leaf$trace_failure <- NULL
    report_leaf(ev, leaf, axes, ctx$sizes, report_clock() - t0, tier = "A")
  }
  as.numeric(value)
}

# Factor `id` of the expression labelled `label` in `ctx`: a number, a
# compiled function, a leaf evaluated at every step (registered with `dyn` as
# `dyn_kind`), an axis table or values computed in R.
answer_factor <- function(id, ctx, label, ev, dyn = NULL, dyn_kind = NULL) {
  leaf <- ev$ir$nodes[[id]]$leaf
  if (!is.null(leaf$value)) {
    return(factor_from_values(leaf$value, character(0), ctx$sizes))
  }
  if (!is.null(leaf$native)) {
    need <- ir_factor_axes(leaf, ctx, ev)
    if (length(leaf$label) && leaf$label %in% c("sm_cpp() function", "sm_native() function")) {
      leaf$owner <- label
      if (ev$hints) {
        hint_reason(
          leaf$owner %||% leaf$label,
          report_native_reason(report_tier(leaf), need, leaf$native)
        )
      }
    }
    if (length(need) < 3L) {
      return(native_table(leaf, ctx, ev, need))
    }
    t0 <- if (!is.null(ev$report)) {
      report_clock()
    }
    out <- native_factor(leaf, ctx, ev)
    if (!is.null(ev$report)) {
      report_leaf(ev, leaf, need, ctx$sizes, report_clock() - t0)
    }
    return(out)
  }
  lp <- leaf_plan(id, leaf, ev)
  leaf <- lp$leaf
  need <- leaf_need(lp, ctx, ev)
  if (!is.null(leaf$batch_predict)) {
    return(batch_predict_factor(leaf, ctx, ev, need, label))
  }
  if (length(need) == 3L) {
    leaf <- mark_r_fallback(leaf, label, ev, per_step = TRUE, dims = need)
    if (is.null(dyn)) {
      sm_abort("internal: full table requested outside a grid context")
    }
    return(dynamic_factor(register_dynamic(dyn, leaf, dyn_kind)))
  }
  t0 <- if (!is.null(ev$report)) {
    report_clock()
  }
  axis <- ev$axis_rejected[[paste0(id, "|", ctx$id)]]
  if (is.null(axis) && lp$axis) {
    axis <- axis_factor(lp, ctx, ev, need, ev$reuse)
  }
  out <- axis$factor
  if (is.null(out)) {
    leaf$trace_failure <- axis$reason %||% leaf$trace_failure
    leaf <- mark_r_fallback(leaf, label, ev, dims = need)
    value <- eval_leaf_values(leaf, ctx, ev, need, lp$meta)$v
    if (!is.null(ev$report)) {
      report_leaf(ev, leaf, need, ctx$sizes, report_clock() - t0, tier = "C")
    }
    out <- factor_from_values(value, need, ctx$sizes)
  } else if (!is.null(ev$report)) {
    leaf$trace_failure <- NULL
    report_leaf(ev, leaf, need, ctx$sizes, report_clock() - t0, tier = "A")
  }
  out
}

# The axis table of an R function leaf as a kernel factor: list(factor), or
# list(reason) when the leaf is evaluated in R instead.
axis_factor <- function(lp, ctx, ev, need, reuse) {
  axis <- ir_axis_cached(lp$leaf, ctx, ev, need, lp$meta$uses, reuse, lp$ready)
  value <- axis$value
  if (is.null(value)) {
    return(list(reason = axis$reason))
  }
  if (identical(lp$leaf$transform, "exp")) {
    value <- exp(value)
  }
  list(factor = factor_from_values(value, need, ctx$sizes))
}

# What a leaf's answers need to know about an R function leaf that does not
# depend on the context: its arguments and their use of t and d, the reason
# shown when it stays in R, whether its axis table may be used (ir_axis_ready())
# and, when every argument is t, d, a data column or a params entry, which of
# them give it axes. A leaf is visited once per context it is used in; this is
# worked out on the first visit of each batch, so that the environment checks
# still run for every batch.
leaf_plan <- function(id, leaf, ev) {
  plans <- ev$leaf_plans
  key <- as.character(id)
  hit <- plans[[key]]
  if (!is.null(hit)) {
    return(hit)
  }
  meta <- leaf_meta(leaf, ev)
  base_calls <- leaf$trace_failure$base_calls
  if (
    length(base_calls) &&
      !r_auto_fits(list(calls = base_calls, consts = list()), environment(leaf$fn))
  ) {
    leaf$trace_failure <- NULL
  }
  if (
    is.null(leaf$trace_failure) &&
      (ev$hints || !is.null(ev$report)) &&
      (meta$args$dots || isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE)))
  ) {
    leaf$trace_failure <- report_signature_reason(leaf$fn)
  }
  out <- c(list(leaf = leaf, meta = meta), leaf_shape(leaf, meta, ev))
  out$ready <- if (out$axis) {
    ir_axis_ready(leaf, ev)
  }
  plans[[key]] <- out
  out
}

# Whether a leaf's axis table may be used at all (`axis`), whether every
# argument is t, d, a data column or a params entry (`plain`), and which of
# them give it axes (`t`, `d`, `b`; `need_t`, `need_d` with the arguments the
# function has but does not use).
leaf_shape <- function(leaf, meta, ev) {
  a <- meta$args
  # (as arg_dims() resolves a name: t, d, a data column, a params entry)
  known <- c(a$names, a$unused)
  plain <- is.null(leaf$native) &&
    !a$dots &&
    all(known %in% c("t", "d") | known %in% names(ev$data) | known %in% names(ev$params))
  data_args <- setdiff(a$names, c("t", "d"))
  list(
    axis = !is.null(leaf$axis_ir) &&
      is.null(leaf$output) &&
      (is.null(leaf$unused) || !is.null(a$unused)),
    plain = plain,
    t = "t" %in% a$names,
    d = "d" %in% a$names,
    b = any(data_args %in% names(ev$data)),
    need_t = "t" %in% known,
    need_d = "d" %in% known
  )
}

# The axes a leaf is tabulated over in `ctx` (ir_factor_axes()), from its plan.
leaf_need <- function(lp, ctx, ev) {
  if (!lp$plain || (lp$need_t && is.null(ctx$t)) || (lp$need_d && is.null(ctx$d))) {
    return(ir_factor_axes(lp$leaf, ctx, ev, lp$meta))
  }
  dims <- c(
    if (lp$b) {
      "b"
    },
    if (lp$t) {
      ctx$t$dims
    },
    if (lp$d) {
      ctx$d$dims
    }
  )
  .dims_all[.dims_all %in% dims]
}

register_dynamic <- function(dyn, leaf, kind) {
  key <- sprintf("%s:%d:%d:%s", kind, leaf$uid, leaf$output %||% 0L, leaf$transform)
  hit <- dyn$index[[key]]
  if (!is.null(hit)) {
    return(hit)
  }
  slot <- length(dyn$leaves)
  dyn$leaves[[slot + 1L]] <- list(leaf = leaf, kind = kind)
  dyn$index[[key]] <- slot
  slot
}

new_dynamic_registry <- function() {
  dyn <- new.env(parent = emptyenv())
  dyn$leaves <- list()
  dyn$index <- new.env(parent = emptyenv())
  dyn
}

# Evaluate every dynamic leaf for step n (0-based) on the active cells.
eval_dynamic <- function(dyn, ev, n, grid) {
  if (!length(dyn$leaves)) {
    return(list())
  }
  active_cells <- min(n + 1L, grid$Kr)
  cells <- c(
    seq_len(active_cells),
    if (grid$has_tail) {
      grid$Wt
    }
  )
  sizes <- c(b = ev$B, n = 1L, k = length(cells))
  t_mid <- coord(character(0), grid$t_mid[n + 1L], sprintf("ts%d", n))
  ctxs <- list(
    haz = new_context(
      sprintf("hs%d", n),
      sizes,
      t = t_mid,
      d = coord("k", grid$d_mid_haz[cells], sprintf("dh%d", n))
    ),
    pay = new_context(
      sprintf("ps%d", n),
      sizes,
      t = t_mid,
      d = coord("k", grid$d_mid_pay[cells], sprintf("dp%d", n))
    )
  )
  value_count <- ev$B * length(cells)
  out <- lapply(dyn$leaves, function(item) {
    t0 <- if (!is.null(ev$report)) {
      report_clock()
    }
    lv <- eval_leaf_values(item$leaf, ctxs[[item$kind]], ev, c("b", "k"))
    if (!is.null(ev$report)) {
      report_leaf(
        ev,
        item$leaf,
        c("b", "n", "k"),
        c(b = ev$B, n = 1, k = length(cells)),
        report_clock() - t0,
        dynamic = TRUE
      )
    }
    v <- lv$v
    if (length(v) == 1L) {
      v <- rep(v, value_count)
    }
    v
  })
  pat <- sprintf("(ts|dh|dp|hs|ps)%d($|\\||:)", n)
  rm(list = ls(ev$cache, pattern = pat), envir = ev$cache)
  out
}
