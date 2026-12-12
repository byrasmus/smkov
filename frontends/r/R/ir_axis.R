.ir_axis_stats_calls <- c(
  "plogis",
  "qlogis",
  "dlogis",
  "dnorm",
  "dexp",
  "pexp",
  "dweibull",
  "pweibull",
  "dlnorm"
)
.ir_axis_extra_calls <- c(
  "!",
  "(",
  "{",
  "<-",
  "=",
  "return",
  "log2",
  "log10",
  "tan",
  "sinh",
  "cosh",
  "sign",
  "pmin.int",
  "pmax.int",
  "sm_exp",
  "as.numeric",
  "as.double",
  "as.integer",
  "as.logical",
  "[",
  "[["
)

ir_axis_calls <- function() {
  calls <- .sm_env$ir_axis_calls
  if (is.null(calls)) {
    # Leaf, literal and unary IR nodes use other syntax in an R function body.
    ops <- engine_const("ir_table_ops")
    calls <- c(
      ops[!ops %in% c("leaf", "const", "neg", "not")],
      .ir_axis_extra_calls,
      .ir_axis_stats_calls
    )
    .sm_env$ir_axis_calls <- calls
  }
  calls
}

# The function a call must reach for its translation to compute the same: the
# package's own, one of stats' distributions or base R's (NULL for any other).
expected_function <- function(nm) {
  if (nm %in% c("sm_exp", "sm_lookup", "sm_interp")) {
    get(nm, envir = asNamespace("smkov"))
  } else if (nm %in% .ir_axis_stats_calls) {
    get(nm, envir = asNamespace("stats"))
  } else {
    get0(nm, envir = baseenv(), mode = "function")
  }
}

calls_expected_function <- function(nm, env) {
  identical(get0(nm, envir = env, mode = "function"), expected_function(nm))
}

ir_axis_enabled <- function() isTRUE(getOption("smkov.ir_axis_tables", TRUE))

ir_axis_fits <- function(bindings, env, consts = NULL) {
  if (length(bindings)) {
    if (
      !identical(
        mget(names(bindings), env, mode = "function", ifnotfound = list(NULL), inherits = TRUE),
        bindings
      )
    ) {
      return(FALSE)
    }
  }
  if (length(consts) && !r_consts_fit(consts, env)) {
    return(FALSE)
  }
  TRUE
}

ir_axis_plan <- function(fn) {
  args <- names(formals(fn)) %||% character()
  if (any(grepl("^\\.\\.([.]|[0-9]+)$", args))) {
    return(NULL)
  }
  expr <- tryCatch(
    {
      r_check_formals(fn)
      r_inline(fn)
    },
    error = function(e) NULL
  )
  if (is.null(expr)) {
    return(NULL)
  }
  dead <- attr(expr, "dead_exprs", exact = TRUE)
  if (!is.null(dead)) {
    return(NULL)
  }
  if (length(args) == 1L && identical(expr, as.name(args))) {
    return(list(identity = args, key = paste0("input ", args)))
  }
  calls <- r_calls(expr)
  if (length(calls) && !all(calls %in% ir_axis_calls())) {
    return(NULL)
  }
  bindings <- if (length(calls)) {
    stats::setNames(lapply(calls, expected_function), calls)
  } else {
    list()
  }
  if (any(vapply(bindings, is.null, TRUE)) || !ir_axis_fits(bindings, environment(fn))) {
    return(NULL)
  }
  # Check literals: reject NA, non-finite numbers, strings, and large integers
  # that could overflow 32-bit R integer arithmetic.
  valid_literals <- function(e) {
    if (is.call(e)) {
      return(all(vapply(as.list(e)[-1L], valid_literals, TRUE)))
    }
    if (is.symbol(e)) {
      return(TRUE)
    }
    if (is.logical(e) && length(e) == 1L && !is.na(e)) {
      return(TRUE)
    }
    if (is.double(e) && length(e) == 1L && is.finite(e)) {
      return(TRUE)
    }
    if (is.integer(e) && length(e) == 1L && !is.na(e) && abs(e) <= 1e9L) {
      return(TRUE)
    }
    FALSE
  }
  if (!valid_literals(expr)) {
    return(NULL)
  }
  # Check for environment constants or indexed parameter arguments.
  has_ext <- !all(all.vars(expr) %in% args)
  has_index <- any(calls %in% c("[", "[["))
  consts <- NULL
  indexed <- NULL
  kinds <- stats::setNames(as.list(rep("col", length(args))), args)
  plain_args <- args
  if (has_ext || has_index) {
    rc <- tryCatch(r_translate(fn), error = function(e) NULL)
    if (is.null(rc)) {
      return(NULL)
    }
    consts <- if (length(rc$consts)) {
      rc$consts
    }
    for (nm in names(rc$used)) {
      u <- rc$used[[nm]]
      if (u$index > 0L) {
        if (u$plain) {
          return(NULL)
        }
        kinds[[nm]] <- as.integer(u$index)
        indexed[[nm]] <- as.integer(u$index)
      }
    }
    if (length(indexed)) {
      plain_args <- setdiff(args, names(indexed))
    }
  }
  tr <- tryCatch(trace_function(fn, kinds), error = trace_error)
  if (!isTRUE(tr$ok) || length(tr$out) != 1L) {
    return(NULL)
  }
  # Collect reachable ext and indexed-parameter inputs in deterministic order.
  extra_inputs <- character()
  if (length(consts) || length(indexed)) {
    reach <- ir_reachable(tr)
    for (i in reach) {
      op <- tr$g$op[i]
      if (op == "ext") {
        key <- paste0("ext:", tr$g$name[i])
        if (!key %in% extra_inputs) {
          extra_inputs <- c(extra_inputs, key)
        }
      } else if (op == "leaf" && grepl("[", tr$g$name[i], fixed = TRUE)) {
        key <- tr$g$name[i]
        if (!key %in% extra_inputs) {
          extra_inputs <- c(extra_inputs, key)
        }
      }
    }
  }
  program_inputs <- c(plain_args, extra_inputs)
  # The pointwise program for the engine's table interpreter
  # (smkov::ir::table_program()).
  p <- .sm_ir_table_program(ir_graph_data(tr$g), tr$out, program_inputs)
  if (is.null(p)) {
    return(NULL)
  }
  list(
    key = ir_program_key(tr),
    code = p$code,
    literals = p$literals,
    args = program_inputs,
    plain_args = plain_args,
    bindings = bindings,
    consts = consts,
    indexed = indexed,
    duration = match("d", program_inputs, nomatch = 0L),
    math = p$math,
    operations = p$operations,
    nodes = list(node = p$node, op = p$op, inputs = p$inputs)
  )
}

# One call over the whole slow x fast grid. Each input stays on its own axes
# (smkov::table::IrAxes), and each node is computed on the axes its inputs
# vary over. The reference is probed in blocks of the R evaluation's size.
ir_axis_grid <- function(plan, sources, sizes, need, reference, count, threads = 1L) {
  if (
    any(vapply(
      sources,
      function(x) !(is.double(x$v) || is.logical(x$v)) || is.object(x$v) || !is.null(dim(x$v)),
      TRUE
    ))
  ) {
    return(NULL)
  }
  slow <- need[[1L]]
  fast <- need[[2L]]
  n_fast <- as.integer(sizes[[fast]])
  n_slow <- as.integer(sizes[[slow]])
  codes <- engine_const("ir_axes")
  uniform <- codes[["uniform"]]
  rows <- codes[["rows"]]
  cols <- codes[["cols"]]
  grid <- codes[["grid"]]
  axes <- vapply(
    sources,
    function(x) {
      if (isTRUE(x$const) || !length(x$dims) || length(x$v) == 1L) {
        uniform
      } else if (length(x$dims) == 2L) {
        grid
      } else if (identical(x$dims, fast)) {
        cols
      } else {
        rows
      }
    },
    0L
  )
  .sm_ir_grid(
    plan$code,
    plan$literals,
    lapply(sources, `[[`, "v"),
    axes,
    n_slow,
    n_fast,
    max(1L, eval_block() %/% n_fast),
    reference,
    count,
    as.integer(threads)
  )
}

# What decides whether a leaf's axis table can be used at all, and the R
# function its values are checked against: the options, and the bindings of
# the names the trace calls in the function's environment. None of it depends
# on the context, so it is worked out once per leaf and batch (leaf_plan()).
# NULL when the table is not used.
ir_axis_ready <- function(leaf, ev) {
  plan <- leaf$axis_ir
  fn <- leaf$fn
  if (!ir_axis_enabled() || !auto_r_enabled()) {
    return(NULL)
  }
  if (!is.null(plan$identity)) {
    return(list(identity = plan$identity))
  }
  if (
    (plan$math && !use_fast_math()) ||
      !ir_axis_fits(plan$bindings, environment(fn), plan$consts)
  ) {
    return(NULL)
  }
  if (length(plan$indexed)) {
    for (nm in names(plan$indexed)) {
      if (nm %in% names(ev$data) || nm %in% names(ev$fields) || !nm %in% names(ev$params)) {
        return(NULL)
      }
      v <- ev$params[[nm]]
      if (
        !(is.numeric(v) || is.logical(v)) ||
          is.object(v) ||
          !is.null(dim(v)) ||
          length(v) < plan$indexed[[nm]] ||
          anyNA(v)
      ) {
        return(NULL)
      }
    }
  }
  reference <- fn
  keep_args <- plan$plain_args %||% plan$args
  if (!is.null(leaf$unused) || length(plan$indexed)) {
    formals(reference) <- formals(fn)[keep_args]
  }
  if (length(plan$indexed)) {
    renv <- new.env(parent = environment(reference))
    for (nm in names(plan$indexed)) {
      assign(nm, ev$params[[nm]], envir = renv)
    }
    environment(reference) <- renv
  }
  if (plan$math) {
    # The function wrapper contains no batch values. The bindings above must
    # still match before it is used on the current batch's inputs.
    if (length(plan$indexed)) {
      reference <- with_fast_math(reference)
    } else {
      key <- sprintf("ip:%d", leaf$uid)
      cached_reference <- ev$global[[key]]
      if (is.null(cached_reference)) {
        reference <- with_fast_math(reference)
        ev$global[[key]] <- reference
      } else {
        reference <- cached_reference
      }
    }
  }
  list(reference = reference)
}

ir_axis_eval <- function(leaf, ctx, ev, need, ready = ir_axis_ready(leaf, ev)) {
  if (is.null(ready)) {
    return(NULL)
  }
  plan <- leaf$axis_ir
  fn <- leaf$fn
  if (!is.null(ready$identity)) {
    src <- arg_source(ready$identity, ctx, ev, table = TRUE)
    if (is.null(src)) {
      return(NULL)
    }
    return(list(value = select_output(src$v, NULL, prod(ctx$sizes[need]), leaf$label)))
  }
  # (one loop: this runs for every table of every batch)
  sources <- args <- vector("list", length(plan$args))
  env <- environment(fn)
  for (i in seq_along(plan$args)) {
    nm <- plan$args[[i]]
    if (startsWith(nm, "ext:")) {
      raw <- sub("^ext:", "", nm)
      v <- as.double(get(ir_leaf_base(raw), envir = env, inherits = TRUE)[ir_leaf_index(raw)])
      src <- list(v = v, const = TRUE, dims = character(0))
    } else if (grepl("[", nm, fixed = TRUE)) {
      v <- as.double(ev$params[[ir_leaf_base(nm)]][ir_leaf_index(nm)])
      src <- list(v = v, const = TRUE, dims = character(0))
    } else {
      src <- arg_source(nm, ctx, ev, table = TRUE)
      if (is.null(src) || (isTRUE(src$const) && length(src$v) != 1L)) {
        return(NULL)
      }
    }
    sources[[i]] <- src
    args[[i]] <- src$v
  }
  reference <- ready$reference
  count <- isTRUE(ev$count_kernel)
  duration_axis <- if (
    plan$duration && length(plan$plain_args %||% plan$args) == 1L && length(need) == 1L
  ) {
    need
  }
  index <- if (length(duration_axis)) {
    duration_table_indices(ctx$d$v, signed_zero = TRUE)
  }
  val <- tryCatch(
    {
      if (length(need) == 2L) {
        ir_axis_grid(plan, sources, ctx$sizes, need, reference, count, ev$threads %||% 1L)
      } else {
        size <- as.integer(prod(ctx$sizes[need]))
        if (!is.null(index)) {
          args[[plan$duration]] <- index$values
          size <- length(index$values)
        }
        .sm_ir_table(plan$code, plan$literals, args, size, reference, count)
      }
    },
    error = identity
  )
  if (inherits(val, "error")) {
    detail <- paste("the table could not be computed:", conditionMessage(val))
    return(list(reason = report_trace_mismatch(detail, expr = body(fn))))
  }
  if (isFALSE(val)) {
    return(list(reason = report_trace_mismatch(expr = body(fn))))
  }
  if (is.null(val)) {
    return(NULL)
  }
  if (count) {
    nodes <- plan$nodes
    fields <- plan$args %in% names(ev$fields)
    axes <- lapply(sources[fields], function(x) {
      if (length(x$v) > 1L) {
        x$dims
      }
    })
    names(axes) <- plan$args[fields]
    required <- ir_table_required(nodes, ctx, names(ev$data), duration_axis %||% "k", axes)
    counts <- data.frame(
      node = nodes$node,
      op = nodes$op,
      required = required,
      visits = val$visits[plan$operations],
      padding = val$padding[plan$operations]
    )
    ev$ir_tables[[length(ev$ir_tables) + 1L]] <- list(
      label = leaf$label,
      axes = need,
      nodes = counts
    )
    val <- val$value
  }
  if (!is.null(index) && length(val) > 1L) {
    val <- val[index$map]
  }
  list(value = val)
}

# `key` is the value key (value_key()) when the caller has it already.
ir_axis_cached <- function(
  leaf,
  ctx,
  ev,
  need,
  uses,
  reuse,
  ready = ir_axis_ready(leaf, ev),
  key = value_key(sprintf("ir:%d", leaf$uid), uses, need, ctx)
) {
  if (!reuse) {
    # A rejected table must not evaluate an uncached derived field twice.
    if (any(leaf$axis_ir$args %in% names(ev$fields))) {
      return(NULL)
    }
    return(ir_axis_eval(leaf, ctx, ev, need, ready))
  }
  if (is.null(ready)) {
    return(NULL)
  }
  store <- if (key$global) {
    ev$global
  } else {
    ev$cache
  }
  hit <- store[[key$key]]
  if (!is.null(hit)) {
    return(hit)
  }
  hit <- ir_axis_eval(leaf, ctx, ev, need, ready)
  if (!is.null(hit)) {
    store[[key$key]] <- hit
  }
  hit
}

# Limits, recompute bits and tolerances of the shared C++ engine
# (`.sm_engine_constants()`), read once per session.
engine_const <- function(name = NULL) {
  constants <- .sm_env$engine_constants
  if (is.null(constants)) {
    constants <- .sm_engine_constants()
    .sm_env$engine_constants <- constants
  }
  if (is.null(name)) constants else constants[[name]]
}
