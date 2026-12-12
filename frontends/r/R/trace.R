# ---- tracing ------------------------------------------------------------------

unsafe_trace_calls <- c(
  "<<-",
  "->>",
  "assign",
  "delayedAssign",
  "makeActiveBinding",
  "rm",
  "remove",
  "set.seed",
  "RNGkind",
  "RNGversion",
  "sample",
  "sample.int",
  "rnorm",
  "runif",
  "rbinom",
  "rpois",
  "rexp",
  "rlnorm",
  "rlogis",
  "rgamma",
  "rbeta",
  "rchisq",
  "rhyper",
  "rt",
  "rf",
  "rgeom",
  "rnbinom",
  "rmultinom",
  "rweibull",
  "rcauchy",
  "rsignrank",
  "rwilcox"
)

trace_named_calls <- function(expr, names) {
  if (!is.call(expr) || identical(expr[[1L]], quote(`function`))) {
    return(list())
  }
  head <- expr[[1L]]
  if (
    is.call(head) &&
      length(head) == 3L &&
      (identical(head[[1L]], quote(`::`)) || identical(head[[1L]], quote(`:::`)))
  ) {
    head <- head[[3L]]
  }
  nested <- unlist(lapply(as.list(expr)[-1L], trace_named_calls, names = names), recursive = FALSE)
  if (is.symbol(head) && as.character(head) %in% names) {
    c(list(expr), nested)
  } else {
    nested
  }
}

check_trace_effects <- function(fn) {
  calls <- trace_named_calls(body(fn), unsafe_trace_calls)
  if (length(calls)) {
    stop(simpleError(
      "tracing cannot run code that modifies state or uses random numbers",
      calls[[1L]]
    ))
  }
}

# Numbers the function reads from its environment: `ext` leaves, read again at
# every evaluation, so they stay run-time data. Variables named in `skip` keep
# their concrete values (static specialization for control flow / loop bounds).
trace_ext <- function(f, skip = character()) {
  env <- environment(f)
  out <- list()
  # (a local variable of the same name shadows the leaf where the function sets it)
  for (v in setdiff(unique(all.vars(body(f))), c(names(formals(f)), skip))) {
    if (!exists(v, envir = env)) {
      next
    }
    val <- get(v, envir = env)
    if (is.numeric(val) && !is.object(val) && length(val) > 0L) {
      if (length(val) == 1L && is.null(dim(val))) {
        id <- ir_node(.sm_env$trace_graph, "ext", name = sprintf("%s[1]", v))
        out[[v]] <- sym(id)
      } else {
        out[[v]] <- sym_table("ext_table", v, length(val), dim(val), graph = .sm_env$trace_graph)
      }
    }
  }
  out
}

trace_unqualify_pkgs <- c("base", "stats", "utils", "smkov")
trace_unqualify_fns <- function() {
  c(
    names(trace_masks),
    ir_math,
    "asinh",
    "acosh",
    "atanh",
    "round",
    "tan",
    "sinh",
    "cosh",
    "sign",
    "log2",
    "log10",
    "sum",
    "prod",
    "min",
    "max",
    "cumsum",
    "cumprod",
    "cummax",
    "cummin"
  )
}

# Rewrite base:: / stats:: / utils:: calls to known traced functions so
# namespace-qualified calls dispatch through the tracing masks and S3 methods.
trace_unqualify_calls <- function(expr, allowed = trace_unqualify_fns()) {
  if (!is.call(expr) || identical(expr[[1L]], quote(`function`))) {
    return(expr)
  }
  head <- expr[[1L]]
  if (
    is.call(head) &&
      length(head) == 3L &&
      identical(head[[1L]], quote(`::`)) &&
      is.symbol(head[[2L]]) &&
      is.symbol(head[[3L]]) &&
      as.character(head[[2L]]) %in% trace_unqualify_pkgs &&
      as.character(head[[3L]]) %in% allowed
  ) {
    expr[[1L]] <- head[[3L]]
  }
  if (length(expr) > 1L) {
    for (i in 2L:length(expr)) {
      if (is.call(expr[[i]])) {
        expr[[i]] <- trace_unqualify_calls(expr[[i]], allowed)
      }
    }
  }
  expr
}

# The user's own functions that `f` calls (helpers in its environment, not
# functions of a package) are traced through as well: each is copied into
# `env` with the masks in its own environment, and so are the helpers it
# calls, to a depth of 8. A number in a helper's environment is recorded as a
# constant; if it changes, the check against the function sees it.
trace_helpers <- function(f, env, depth = 8L) {
  if (depth <= 0L) {
    return(invisible())
  }
  for (v in setdiff(unique(all.names(body(f))), names(formals(f)))) {
    h <- get0(v, envir = environment(f), mode = "function")
    if (is.null(h) || is.primitive(h) || exists(v, envir = env, inherits = FALSE)) {
      next
    }
    if (is_approxfun_closure(h)) {
      assign(v, make_traced_approxfun(h), envir = env)
      next
    }
    he <- environment(h)
    if (is.null(he) || isNamespace(he) || identical(he, baseenv())) {
      next
    } # base R and packages
    check_trace_effects(h)
    henv <- new.env(parent = environment(h))
    for (m in names(trace_masks)) {
      assign(m, trace_masks[[m]], envir = henv)
    }
    trace_helpers(h, henv, depth - 1L)
    body(h) <- trace_unqualify_calls(body(h))
    environment(h) <- henv
    assign(v, h, envir = env)
  }
  invisible()
}

# Scalar numeric/logical environment captures eligible for static specialization
# when symbolic tracing hits a control-flow or loop-bound error.
trace_scalar_ext <- function(f) {
  env <- environment(f)
  out <- list()
  for (v in setdiff(unique(all.vars(body(f))), names(formals(f)))) {
    if (!exists(v, envir = env)) {
      next
    }
    val <- get(v, envir = env)
    if (
      (is.numeric(val) || is.logical(val)) &&
        !is.object(val) &&
        is.null(dim(val)) &&
        length(val) == 1L &&
        !is.na(val)
    ) {
      out[[v]] <- val
    }
  }
  out
}

# Errors that indicate a symbolic scalar was used in R control flow, loop
# bounds, or integer indexing (candidates for static specialization).
trace_is_static_error <- function(reason) {
  is.character(reason) &&
    length(reason) == 1L &&
    grepl(
      paste0(
        "symbolic loop bound|symbolic range|not interpretable as logical|",
        "condition has length > 1|coercible to non-negative integer|NA/NaN argument|",
        "invalid 'times'|non-numeric argument|missing value where TRUE/FALSE needed|",
        "from.*must be of length 1|subscript"
      ),
      reason,
      ignore.case = TRUE
    )
}

trace_once <- function(
  f,
  args,
  static_ext = list(),
  static_params = list(),
  param_values = NULL
) {
  env <- new.env(parent = environment(f))
  for (m in names(trace_masks)) {
    assign(m, trace_masks[[m]], envir = env)
  }
  blocked <- tryCatch(
    {
      check_trace_effects(f)
      trace_helpers(f, env)
    },
    error = trace_error
  )
  if (!is.null(blocked)) {
    return(blocked)
  }
  g <- ir_graph()
  old <- .sm_env$trace_graph
  .sm_env$trace_graph <- g
  # A nested trace must leave its caller's graph in scope.
  on.exit(.sm_env$trace_graph <- old)
  values <- list()
  for (nm in names(args)) {
    if (nm %in% names(static_params)) {
      values[[nm]] <- static_params[[nm]]
    } else {
      kind <- args[[nm]]
      values[[nm]] <- if (is.numeric(kind)) {
        dim_v <- if (!is.null(param_values) && nm %in% names(param_values)) {
          dim(param_values[[nm]])
        }
        if (kind >= 1L) {
          sym_table("table", nm, kind, dim_v, graph = g)
        } else {
          sym(integer(), dim_v)
        }
      } else {
        sym(ir_node(g, "leaf", name = nm))
      }
    }
  }
  ext <- tryCatch(trace_ext(f, skip = names(static_ext)), error = function(e) list())
  for (v in names(ext)) {
    assign(v, ext[[v]], envir = env)
  }
  f2 <- f
  body(f2) <- trace_unqualify_calls(body(f2))
  environment(f2) <- env
  res <- tryCatch(
    do.call(f2, values[intersect(names(values), names(formals(f)))]),
    error = function(e) e
  )
  if (inherits(res, "error")) {
    return(trace_error(res))
  }
  out <- tryCatch(sym_ids(res), error = function(e) e)
  if (inherits(out, "error")) {
    return(trace_error(out))
  }
  inline_tables <- g$inline_tables %||% list()
  ext_lengths <- c(
    vapply(ext, length, integer(1)),
    vapply(inline_tables, length, integer(1))
  )
  list(
    ok = TRUE,
    out = out,
    g = g,
    args = args,
    ext = names(ext),
    ext_lengths = ext_lengths,
    inline_tables = inline_tables,
    f = f,
    static_ext = static_ext,
    static_params = static_params
  )
}

# Trace `f`. `args` names its arguments: "t", "d", "col" (a data column or a
# derived field), or a whole number, the length of a `params` entry. When
# `param_values` is supplied and symbolic tracing fails on control flow or loop
# bounds, retries with scalar environment captures and scalar parameters kept
# static (guarded on reuse, like jax.jit static values).
trace_function <- function(f, args, param_values = NULL) {
  res <- trace_once(f, args, param_values = param_values)
  if (isTRUE(res$ok) || !trace_is_static_error(res$reason)) {
    return(res)
  }
  sext <- trace_scalar_ext(f)
  if (length(sext)) {
    res2 <- trace_once(f, args, static_ext = sext, param_values = param_values)
    if (isTRUE(res2$ok)) {
      return(res2)
    }
  }
  if (!is.null(param_values) && length(param_values)) {
    spar_int <- list()
    spar_all <- list()
    for (nm in intersect(names(args), names(param_values))) {
      if (!is.numeric(args[[nm]])) {
        next
      }
      val <- param_values[[nm]]
      if (
        (is.numeric(val) || is.logical(val)) &&
          !is.object(val) &&
          is.null(dim(val)) &&
          length(val) == 1L &&
          !is.na(val)
      ) {
        spar_all[[nm]] <- val
        if (is.logical(val) || is.integer(val) || (is.finite(val) && val == trunc(val))) {
          spar_int[[nm]] <- val
        }
      }
    }
    if (length(spar_int)) {
      res3 <- trace_once(
        f,
        args,
        static_ext = sext,
        static_params = spar_int,
        param_values = param_values
      )
      if (isTRUE(res3$ok)) {
        return(res3)
      }
    }
    if (length(spar_all) > length(spar_int)) {
      res4 <- trace_once(
        f,
        args,
        static_ext = sext,
        static_params = spar_all,
        param_values = param_values
      )
      if (isTRUE(res4$ok)) {
        return(res4)
      }
    }
  }
  res
}

trace_error <- function(e) {
  call <- conditionCall(e)
  # do.call() may put a closure and the symbolic arguments in the call.
  # Keep the source expression when the condition names one.
  if (!is.call(call) || is.function(call[[1L]])) {
    call <- NULL
  }
  list(ok = FALSE, reason = conditionMessage(e), call = call)
}

# Primitive group dispatch supplies the values to the method. The calling
# frame identifies the closure containing the source, including a helper.
# If several expressions there call the same primitive, use the helper call
# when available rather than attributing the error to a particular one.
trace_unsupported <- function(op, env) {
  call <- NULL
  frames <- sys.frames()
  caller <- which(vapply(frames, identical, logical(1), env))
  if (length(caller)) {
    i <- caller[length(caller)]
    sites <- unique(trace_named_calls(body(sys.function(i)), op))
    call <- if (length(sites) == 1L) {
      sites[[1L]]
    } else {
      sys.call(i)
    }
  }
  stop(simpleError(paste0(op, "() is not in the IR"), call))
}

# ---- evaluation and the check against the function -----------------------------

ir_leaf_index <- function(name) as.integer(sub("^.*\\[(\\d+)\\]$", "\\1", name))
ir_leaf_base <- function(name) sub("\\[.*$", "", name)

ir_dot_args <- function(args) {
  n <- length(args) %/% 2L
  list(args[seq_len(n)], args[n + seq_len(n)])
}


# The trace at P points: values$t, values$d and the columns (length P),
# values$params (a named list); `ext` leaves are read from the function's
# environment now.
trace_eval <- function(tr, values, point_count) {
  g <- tr$g
  val <- vector("list", length(g$op))
  env <- environment(tr$f)
  logical_ops <- c("==", "!=", "<", "<=", ">", ">=", "&", "|")
  for (i in ir_reachable(tr)) {
    op <- g$op[i]
    a <- lapply(g$args[[i]], function(j) val[[j]])
    nm <- g$name[i]
    val[[i]] <- switch(
      op,
      const = rep(g$val[i], point_count),
      leaf = if (grepl("\\[", nm)) {
        rep(values$params[[ir_leaf_base(nm)]][ir_leaf_index(nm)], point_count)
      } else {
        rep_len(values[[nm]], point_count)
      },
      ext = rep(get(ir_leaf_base(nm), envir = env)[ir_leaf_index(nm)], point_count),
      table = as.numeric(values$params[[nm]]),
      ext_table = if (!is.null(tr$inline_tables) && nm %in% names(tr$inline_tables)) {
        as.numeric(tr$inline_tables[[nm]])
      } else {
        as.numeric(get(nm, envir = env))
      },
      sm_table_len = rep(as.numeric(length(a[[1L]])), point_count),
      sm_find_interval = {
        flags <- if (is.na(g$val[i])) 0L else as.integer(g$val[i])
        tbl <- if (length(a) == 2L && g$op[g$args[[i]][2L]] %in% c("table", "ext_table")) {
          as.numeric(a[[2L]])
        } else {
          vapply(a[-1L], `[`, numeric(1), 1L)
        }
        as.numeric(base::findInterval(
          a[[1L]],
          tbl,
          rightmost.closed = bitwAnd(flags, 1L) != 0L,
          all.inside = bitwAnd(flags, 2L) != 0L,
          left.open = bitwAnd(flags, 4L) != 0L
        ))
      },
      neg = -a[[1L]],
      not = as.numeric(!a[[1L]]),
      ifelse = base::ifelse(a[[1L]] != 0, a[[2L]], a[[3L]]),
      pmin = do.call(base::pmin, a),
      pmax = do.call(base::pmax, a),
      max = do.call(base::pmax, a),
      min = do.call(base::pmin, a),
      sum = Reduce(`+`, a),
      prod = Reduce(`*`, a),
      dot = {
        sides <- ir_dot_args(a)
        Reduce(`+`, Map(`*`, sides[[1L]], sides[[2L]]))
      },
      sm_lookup = ,
      sm_interp = if (length(a) == 2L && g$op[g$args[[i]][2L]] %in% c("table", "ext_table")) {
        sm_table_eval(op, as.numeric(a[[2L]]), a[[1L]])
      } else {
        vapply(
          seq_len(point_count),
          function(j) {
            table <- vapply(a[-1L], `[`, numeric(1), j)
            sm_table_eval(op, table, a[[1L]][j])
          },
          numeric(1)
        )
      },
      if (op %in% logical_ops) {
        as.numeric(get(op, baseenv())(a[[1L]], a[[2L]]))
      } else if (length(a) == 2L) {
        get(op, baseenv())(a[[1L]], a[[2L]])
      } else {
        get(op, baseenv())(a[[1L]])
      }
    )
  }
  out <- lapply(tr$out, function(i) val[[i]])
  if (length(out) == 1L) {
    out[[1L]]
  } else {
    do.call(cbind, out)
  }
}

# The trace against `f` called as the package calls it, once on vectors of
# P points. A function whose value at one point depends on other points
# (sum() or max() over them, length(), x[1]) traces to its meaning at one point
# and fails here.
trace_check <- function(tr, values, point_count, tol = engine_const("probe_rel_tol")) {
  got <- tryCatch(trace_eval(tr, values, point_count), error = function(e) e)
  if (inherits(got, "error")) {
    return(FALSE)
  }
  f <- tr$f
  argn <- intersect(names(formals(f)), names(tr$args))
  a <- lapply(argn, function(nm) {
    if (is.numeric(tr$args[[nm]])) {
      values$params[[nm]]
    } else {
      values[[nm]]
    }
  })
  names(a) <- argn
  want <- tryCatch(do.call(f, a), error = function(e) e)
  if (inherits(want, "error")) {
    return(FALSE)
  }
  if (length(want) == 1L && point_count > 1L) {
    want <- rep(want, point_count)
  }
  if (length(want) != length(got)) {
    return(FALSE)
  }
  trace_check_values(got, want, tol)
}

# Whether two vectors agree within `tol`, with the same missing and infinite values.
trace_check_values <- function(got, want, tol) {
  w <- as.vector(want)
  v <- as.vector(got)
  if (!identical(is.na(w), is.na(v)) || !identical(is.finite(w), is.finite(v))) {
    return(FALSE)
  }
  infinite <- is.infinite(w)
  if (any(w[infinite] != v[infinite])) {
    return(FALSE)
  }
  fin <- is.finite(w)
  !any(fin) || max(abs(w[fin] - v[fin]) / pmax(abs(w[fin]), 1e-300)) <= tol
}

# ---- the graph in the engine ---------------------------------------------------

# The fields of a trace's graph as the engine's IR passes take them
# (smkov/ir.h, through src/ir.cpp).
ir_graph_data <- function(g) {
  idx <- seq_len(g$n)
  list(op = g$op[idx], args = g$args[idx], val = g$val[idx], name = g$name[idx])
}

ir_reachable <- function(tr) .sm_ir_reachable(ir_graph_data(tr$g), tr$out)

# ---- text form and key ---------------------------------------------------------

# One node per line in operand traversal order, only the nodes the result
# needs, renumbered from 1 (smkov::ir::text()). Independent local
# assignments have no ordering effect on the key.
ir_text <- function(tr) .sm_ir_text(ir_graph_data(tr$g), tr$out)

# The text of a key: the IR version (smkov::ir::kIrVersion) and the text form.
ir_key <- function(tr, hash = TRUE) {
  key <- .sm_ir_key_text(ir_graph_data(tr$g), tr$out)
  if (hash) {
    source_hash(key)
  } else {
    key
  }
}

# An environment binding name in R can hold at most 10000 bytes.
ir_program_key <- function(tr) {
  key <- ir_key(tr, hash = FALSE)
  if (nchar(key, type = "bytes") > 9000L) {
    paste0("hash:", source_hash(key))
  } else {
    key
  }
}
