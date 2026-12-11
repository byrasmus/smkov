# Lazy O(1) runtime table references and approxfun() closure tracing for IR.

sym_table <- function(op, name, len, dim = NULL, graph = .sm_env$trace_graph) {
  structure(
    list(
      ids = NULL,
      dim = dim,
      table_ref = list(op = op, name = name, len = as.integer(len), graph = graph)
    ),
    class = "sm_sym"
  )
}

is_table_sym <- function(x) is_sym(x) && !is.null(x$table_ref)

sym_table_node <- function(x) {
  if (!is_table_sym(x)) {
    return(NULL)
  }
  tr <- x$table_ref
  ir_node(tr$graph %||% .sm_env$trace_graph, tr$op, name = tr$name)
}

trace_inline_table_node <- function(vec) {
  g <- .sm_env$trace_graph
  vals <- as.double(vec)
  if (!length(vals)) {
    stop("lookup table cannot be empty", call. = FALSE)
  }
  if (is.null(g$inline_tables)) {
    g$inline_tables <- list()
  }
  for (nm in names(g$inline_tables)) {
    if (identical(g$inline_tables[[nm]], vals, num.eq = FALSE)) {
      return(ir_node(g, "ext_table", name = nm))
    }
  }
  nm <- paste0("__sm_tbl_", length(g$inline_tables) + 1L)
  g$inline_tables[[nm]] <- vals
  ir_node(g, "ext_table", name = nm)
}

# A table is shared by all points. A bare column, t or d is a value at the
# current point, so it cannot represent the whole table during a trace.
trace_table <- function(op, table, index) {
  g <- .sm_env$trace_graph
  if (!is.null(sym_dim(table))) {
    stop(
      "the lookup table must be a vector from params or the function's environment",
      call. = FALSE
    )
  }
  if (is_table_sym(table)) {
    if (table$table_ref$len <= 0L) {
      stop("the lookup table must be non-empty", call. = FALSE)
    }
    tnode <- sym_table_node(table)
    return(sym(vapply(sym_ids(index), function(i) ir_node(g, op, c(i, tnode)), integer(1))))
  }
  if (!is_sym(table)) {
    if (!(is.numeric(table) || is.logical(table)) || !length(table)) {
      stop(
        "the lookup table must be a vector from params or the function's environment",
        call. = FALSE
      )
    }
    if (length(table) > 8L) {
      tnode <- trace_inline_table_node(table)
      return(sym(vapply(sym_ids(index), function(i) ir_node(g, op, c(i, tnode)), integer(1))))
    }
  }
  entries <- sym_ids(table)
  if (
    !length(entries) ||
      any(!g$op[entries] %in% c("const", "ext", "leaf")) ||
      any(g$op[entries] == "leaf" & !grepl("[", g$name[entries], fixed = TRUE))
  ) {
    stop(
      "the lookup table must be a vector from params or the function's environment",
      call. = FALSE
    )
  }
  sym(vapply(sym_ids(index), function(i) ir_node(g, op, c(i, entries)), integer(1)))
}

# O(1) symbolic or constant indexing into a lazy table symbol (1D or 2D).
trace_table_subset <- function(x, dots, g = .sm_env$trace_graph) {
  if (!is_table_sym(x) || is.null(dots) || x$table_ref$len <= 0L) {
    return(NULL)
  }
  d <- sym_dim(x)
  if (any(vapply(dots, is_sym, logical(1)))) {
    tnode <- sym_table_node(x)
    if (length(dots) == 1L && (is.null(d) || is.null(sym_dim(dots[[1L]])))) {
      idx <- trunc(dots[[1L]])
      val <- sym(vapply(
        sym_ids(idx - 1),
        function(ii) ir_node(g, "sm_lookup", c(ii, tnode)),
        integer(1)
      ))
      len_s <- sym(ir_node(g, "sm_table_len", tnode))
      return(trace_masks$ifelse((idx >= 1) & (idx <= len_s), val, NA_real_))
    }
    if (length(dots) == 1L && length(d) == 2L) {
      idx_m <- dots[[1L]]
      md <- sym_dim(idx_m)
      if (length(md) == 2L && md[2L] == 2L) {
        nr <- d[1L]
        nc <- d[2L]
        arr_idx <- sym_array(idx_m)
        ki <- trunc(sym(arr_idx[, 1L]))
        kj <- trunc(sym(arr_idx[, 2L]))
        lin <- (ki - 1) + nr * (kj - 1)
        val <- sym(vapply(
          sym_ids(lin),
          function(ii) ir_node(g, "sm_lookup", c(ii, tnode)),
          integer(1)
        ))
        ok <- (ki >= 1) & (ki <= nr) & (kj >= 1) & (kj <= nc)
        return(trace_masks$ifelse(ok, val, NA_real_))
      }
    }
    if (length(dots) == 2L && length(d) == 2L) {
      nr <- d[1L]
      nc <- d[2L]
      ki <- trunc(dots[[1L]])
      kj <- trunc(dots[[2L]])
      lin <- (ki - 1) + nr * (kj - 1)
      val <- sym(vapply(
        sym_ids(lin),
        function(ii) ir_node(g, "sm_lookup", c(ii, tnode)),
        integer(1)
      ))
      ok <- (ki >= 1) & (ki <= nr) & (kj >= 1) & (kj <= nc)
      return(trace_masks$ifelse(ok, val, NA_real_))
    }
    return(NULL)
  }
  tr <- x$table_ref
  leaf_op <- if (identical(tr$op, "table")) "leaf" else "ext"
  if (
    length(dots) == 1L &&
      is.numeric(dots[[1L]]) &&
      length(dots[[1L]]) > 0L &&
      all(is.finite(dots[[1L]]))
  ) {
    idx <- as.integer(dots[[1L]])
    if (all(idx >= 1L & idx <= tr$len)) {
      ids <- vapply(
        idx,
        function(k) ir_node(g, leaf_op, name = sprintf("%s[%d]", tr$name, k)),
        integer(1)
      )
      return(sym(ids))
    }
  }
  if (
    length(dots) == 2L &&
      length(d) == 2L &&
      is.numeric(dots[[1L]]) &&
      is.numeric(dots[[2L]]) &&
      length(dots[[1L]]) == 1L &&
      length(dots[[2L]]) == 1L &&
      is.finite(dots[[1L]]) &&
      is.finite(dots[[2L]])
  ) {
    ki <- as.integer(dots[[1L]])
    kj <- as.integer(dots[[2L]])
    if (ki >= 1L && ki <= d[1L] && kj >= 1L && kj <= d[2L]) {
      pos <- (ki - 1L) + d[1L] * (kj - 1L) + 1L
      return(sym(ir_node(g, leaf_op, name = sprintf("%s[%d]", tr$name, pos))))
    }
  }
  NULL
}

# Detect a closure created by stats::approxfun() and lower it directly into IR.
is_approxfun_closure <- function(h) {
  if (!is.function(h) || is.primitive(h)) {
    return(FALSE)
  }
  he <- environment(h)
  if (is.null(he) || isNamespace(he) || identical(he, baseenv())) {
    return(FALSE)
  }
  b <- body(h)
  if (!is.call(b)) {
    return(FALSE)
  }
  head <- b[[1L]]
  ok_head <- identical(head, quote(.approxfun)) ||
    (is.call(head) && length(head) == 3L && identical(head[[3L]], quote(.approxfun))) ||
    identical(head, quote(.Call))
  if (!ok_head) {
    return(FALSE)
  }
  req <- c("x", "y", "method", "yleft", "yright", "f")
  all(vapply(req, exists, logical(1), envir = he, inherits = FALSE)) &&
    is.numeric(get("x", envir = he, inherits = FALSE)) &&
    is.numeric(get("y", envir = he, inherits = FALSE))
}

make_traced_approxfun <- function(h) {
  he <- environment(h)
  x <- as.numeric(get("x", envir = he, inherits = FALSE))
  y <- as.numeric(get("y", envir = he, inherits = FALSE))
  m_code <- as.integer(get("method", envir = he, inherits = FALSE))
  method <- if (identical(m_code, 2L)) "constant" else "linear"
  yleft <- as.numeric(get("yleft", envir = he, inherits = FALSE))
  yright <- as.numeric(get("yright", envir = he, inherits = FALSE))
  f_val <- as.numeric(get("f", envir = he, inherits = FALSE))
  function(v) {
    if (!is_sym(v)) {
      return(h(v))
    }
    trace_masks$approx(
      x = x,
      y = y,
      xout = v,
      method = method,
      yleft = yleft,
      yright = yright,
      f = f_val
    )$y
  }
}
