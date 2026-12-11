# Cumulative operations, array structure, and matrix products.
# Keep Base R argument names so calls with named arguments trace correctly.

.trace_mask_arrays <- list(
  cumsum = function(x) {
    if (!is_sym(x)) {
      return(base::cumsum(x))
    }
    ids <- sym_ids(x)
    n <- length(ids)
    if (n <= 1L) {
      return(sym(ids))
    }
    out <- integer(n)
    out[1L] <- ids[1L]
    for (i in 2L:n) {
      out[i] <- ir_node(.sm_env$trace_graph, "+", c(out[i - 1L], ids[i]))
    }
    sym(out)
  },
  cumprod = function(x) {
    if (!is_sym(x)) {
      return(base::cumprod(x))
    }
    ids <- sym_ids(x)
    n <- length(ids)
    if (n <= 1L) {
      return(sym(ids))
    }
    out <- integer(n)
    out[1L] <- ids[1L]
    for (i in 2L:n) {
      out[i] <- ir_node(.sm_env$trace_graph, "*", c(out[i - 1L], ids[i]))
    }
    sym(out)
  },
  diff = function(x, lag = 1L, differences = 1L, ...) {
    if (!is_sym(x)) {
      return(base::diff(x, lag = lag, differences = differences, ...))
    }
    if (!is.null(sym_dim(x))) {
      stop("diff() on symbolic matrices cannot be compiled", call. = FALSE)
    }
    lag <- as.integer(lag)
    differences <- as.integer(differences)
    if (
      length(lag) != 1L ||
        is.na(lag) ||
        lag < 1L ||
        length(differences) != 1L ||
        is.na(differences) ||
        differences < 1L
    ) {
      stop("diff() requires positive integer lag and differences", call. = FALSE)
    }
    ids <- sym_ids(x)
    for (k in seq_len(differences)) {
      n <- length(ids)
      if (n <= lag) {
        return(sym(integer()))
      }
      ids <- vapply(
        seq_len(n - lag),
        function(i) ir_node(.sm_env$trace_graph, "-", c(ids[i + lag], ids[i])),
        integer(1)
      )
    }
    sym(ids)
  },
  findInterval = function(
    x,
    vec,
    rightmost.closed = FALSE, # nolint: object_name_linter.
    all.inside = FALSE,
    left.open = FALSE # nolint: object_name_linter.
  ) {
    if (!is_sym(x) && !is_sym(vec)) {
      return(base::findInterval(
        x,
        vec,
        rightmost.closed = rightmost.closed,
        all.inside = all.inside,
        left.open = left.open
      ))
    }
    if (
      !is.logical(rightmost.closed) ||
        length(rightmost.closed) != 1L ||
        is.na(rightmost.closed) ||
        !is.logical(all.inside) ||
        length(all.inside) != 1L ||
        is.na(all.inside) ||
        !is.logical(left.open) ||
        length(left.open) != 1L ||
        is.na(left.open)
    ) {
      stop("findInterval() flags must be scalar logical", call. = FALSE)
    }
    if (!is_sym(vec) && is.unsorted(vec)) {
      stop("'vec' must be sorted non-decreasingly", call. = FALSE)
    }
    g <- .sm_env$trace_graph
    xids <- sym_ids(x)
    flags <- as.double(
      as.integer(rightmost.closed) + 2L * as.integer(all.inside) + 4L * as.integer(left.open)
    )
    if (is_table_sym(vec)) {
      if (vec$table_ref$len == 0L) {
        return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
      }
      tnode <- sym_table_node(vec)
      out <- vapply(
        xids,
        function(xi) ir_node(g, "sm_find_interval", c(xi, tnode), val = flags),
        integer(1)
      )
      return(sym(out, sym_dim(x)))
    }
    if (!is_sym(vec)) {
      if (!length(vec)) {
        return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
      }
      tnode <- trace_inline_table_node(vec)
      out <- vapply(
        xids,
        function(xi) ir_node(g, "sm_find_interval", c(xi, tnode), val = flags),
        integer(1)
      )
      return(sym(out, sym_dim(x)))
    }
    vids <- sym_ids(vec)
    nv <- length(vids)
    if (nv == 0L) {
      return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
    }
    if (
      all(g$op[vids] %in% c("const", "ext", "leaf")) &&
        !any(g$op[vids] == "leaf" & !grepl("[", g$name[vids], fixed = TRUE))
    ) {
      out <- vapply(
        xids,
        function(xi) ir_node(g, "sm_find_interval", c(xi, vids), val = flags),
        integer(1)
      )
      return(sym(out, sym_dim(x)))
    }
    cmp <- if (left.open) {
      ">"
    } else {
      ">="
    }
    out <- vapply(
      xids,
      function(xi) {
        cids <- vapply(vids, function(vi) ir_node(g, cmp, c(xi, vi)), integer(1))
        idx <- sym(ir_node(g, "sum", cids))
        if (rightmost.closed) {
          if (!left.open) {
            eq_last <- sym(ir_node(g, "==", c(xi, vids[nv])))
            idx <- trace_masks$ifelse(eq_last, nv - 1, idx)
          } else {
            eq_first <- sym(ir_node(g, "==", c(xi, vids[1L])))
            idx <- trace_masks$ifelse(eq_first, 1, idx)
          }
        }
        if (all.inside && nv >= 2L) {
          idx <- trace_masks$pmin(trace_masks$pmax(idx, 1), nv - 1)
        }
        sym_ids(idx)[1L]
      },
      integer(1)
    )
    sym(out, sym_dim(x))
  },
  sweep = function(
    x,
    MARGIN, # nolint: object_name_linter.
    STATS, # nolint: object_name_linter.
    FUN = "-", # nolint: object_name_linter.
    check.margin = TRUE, # nolint: object_name_linter.
    ...
  ) {
    if (!is_sym(x) && !is_sym(STATS)) {
      return(base::sweep(x, MARGIN, STATS, FUN = FUN, check.margin = check.margin, ...))
    }
    d <- sym_dim(x)
    if (length(d) != 2L || length(MARGIN) != 1L || !MARGIN %in% c(1L, 2L)) {
      stop("sweep() supports 2D matrices with MARGIN 1 or 2", call. = FALSE)
    }
    s <- sym_ids(STATS)
    n_want <- d[as.integer(MARGIN)]
    if (length(s) != n_want && length(s) != 1L) {
      stop("STATS length does not match MARGIN", call. = FALSE)
    }
    s <- rep_len(s, n_want)
    st <- if (as.integer(MARGIN) == 1L) {
      sym(rep(s, times = d[2L]), d)
    } else {
      sym(rep(s, each = d[1L]), d)
    }
    fn <- if (is.character(FUN) && length(FUN) == 1L && !is.null(trace_masks[[FUN]])) {
      trace_masks[[FUN]]
    } else {
      match.fun(FUN)
    }
    fn(x, st, ...)
  },
  apply = function(
    X, # nolint: object_name_linter.
    MARGIN, # nolint: object_name_linter.
    FUN, # nolint: object_name_linter.
    ...,
    simplify = TRUE
  ) {
    if (!is_sym(X)) {
      return(base::apply(X, MARGIN, FUN, ..., simplify = simplify))
    }
    d <- sym_dim(X)
    if (length(d) != 2L || length(MARGIN) != 1L || !MARGIN %in% c(1L, 2L) || !isTRUE(simplify)) {
      stop("apply() supports 2D matrices with MARGIN 1 or 2", call. = FALSE)
    }
    m <- sym_array(X)
    fn <- if (is.character(FUN) && length(FUN) == 1L && !is.null(trace_masks[[FUN]])) {
      trace_masks[[FUN]]
    } else {
      match.fun(FUN)
    }
    slices <- if (as.integer(MARGIN) == 1L) {
      lapply(seq_len(d[1L]), function(i) fn(sym(m[i, ]), ...))
    } else {
      lapply(seq_len(d[2L]), function(j) fn(sym(m[, j]), ...))
    }
    lens <- vapply(slices, function(z) length(sym_ids(z)), integer(1))
    if (length(unique(lens)) != 1L) {
      stop("apply() results must have equal length", call. = FALSE)
    }
    ids <- unlist(lapply(slices, sym_ids), use.names = FALSE)
    if (lens[1L] == 1L) {
      sym(ids)
    } else {
      sym(ids, c(lens[1L], length(slices)))
    }
  },
  matrix = function(data = NA, nrow = 1, ncol = 1, byrow = FALSE, dimnames = NULL) {
    symbolic <- is_sym(data)
    args <- list(
      data = if (symbolic) {
        sym_ids(data)
      } else {
        data
      },
      byrow = byrow,
      dimnames = dimnames
    )
    if (!missing(nrow)) {
      args$nrow <- nrow
    }
    if (!missing(ncol)) {
      args$ncol <- ncol
    }
    m <- do.call(base::matrix, args)
    if (symbolic) {
      sym(as.vector(m), dim(m))
    } else {
      m
    }
  },
  cbind = function(...) {
    if (!any(vapply(list(...), is_sym, logical(1)))) {
      return(base::cbind(...))
    }
    m <- do.call(base::cbind, lapply(list(...), sym_array))
    sym(as.vector(m), dim(m))
  },
  rbind = function(...) {
    if (!any(vapply(list(...), is_sym, logical(1)))) {
      return(base::rbind(...))
    }
    m <- do.call(base::rbind, lapply(list(...), sym_array))
    sym(as.vector(m), dim(m))
  },
  outer = function(
    X, # nolint: object_name_linter.
    Y, # nolint: object_name_linter.
    FUN = "*", # nolint: object_name_linter.
    ...
  ) {
    if (!is_sym(X) && !is_sym(Y)) {
      return(base::outer(X, Y, FUN, ...))
    }
    a <- sym_ids(X)
    b <- sym_ids(Y)
    d <- c(sym_dim(X) %||% length(a), sym_dim(Y) %||% length(b))
    fn <- if (is.character(FUN) && length(FUN) == 1L && !is.null(trace_masks[[FUN]])) {
      trace_masks[[FUN]]
    } else {
      match.fun(FUN)
    }
    res <- fn(sym(rep(a, times = length(b))), sym(rep(b, each = length(a))), ...)
    ids <- sym_ids(res)
    if (length(ids) != length(a) * length(b)) {
      stop("outer() FUN did not return one value per pair", call. = FALSE)
    }
    sym(
      ids,
      if (length(d) == 2L) {
        d
      } else {
        c(length(a), length(b))
      }
    )
  },
  `%o%` = function(X, Y) trace_masks$outer(X, Y), # nolint: object_name_linter.
  `%*%` = function(x, y) {
    if (!is_sym(x) && !is_sym(y)) {
      return(base::`%*%`(x, y))
    }
    ax <- sym_ids(x)
    ay <- sym_ids(y)
    dx <- sym_dim(x)
    dy <- sym_dim(y)
    if (is.null(dx) && is.null(dy)) {
      dx <- c(1L, length(ax))
      dy <- if (length(ax) == length(ay)) {
        c(length(ay), 1L)
      } else {
        c(1L, length(ay))
      }
    } else if (is.null(dx)) {
      dx <- if (length(ax) == dy[1L]) {
        c(1L, length(ax))
      } else if (dy[1L] == 1L) {
        c(length(ax), 1L)
      } else {
        c(1L, length(ax))
      }
    } else if (is.null(dy)) {
      dy <- if (dx[2L] == length(ay)) {
        c(length(ay), 1L)
      } else if (dx[2L] == 1L) {
        c(1L, length(ay))
      } else {
        c(length(ay), 1L)
      }
    }
    if (length(dx) != 2L || length(dy) != 2L || dx[2L] != dy[1L]) {
      stop("non-conformable arguments", call. = FALSE)
    }
    left_nodes <- base::matrix(ax, dx[1L], dx[2L])
    right_nodes <- base::matrix(ay, dy[1L], dy[2L])
    out <- base::matrix(0L, dx[1L], dy[2L])
    for (i in seq_len(dx[1L])) {
      for (j in seq_len(dy[2L])) {
        out[i, j] <- if (dx[2L]) {
          ir_node(.sm_env$trace_graph, "dot", c(left_nodes[i, ], right_nodes[, j]))
        } else {
          ir_node(.sm_env$trace_graph, "const", val = 0)
        }
      }
    }
    sym(as.vector(out), dim(out))
  },
  crossprod = function(x, y = NULL) {
    if (!is_sym(x) && (is.null(y) || !is_sym(y))) {
      return(base::crossprod(x, y))
    }
    if (is.null(y)) {
      y <- x
    }
    dx <- sym_dim(x) %||% c(length(sym_ids(x)), 1L)
    dy <- sym_dim(y) %||%
      if (dx[1L] == length(sym_ids(y))) {
        c(length(sym_ids(y)), 1L)
      } else {
        c(1L, length(sym_ids(y)))
      }
    trace_masks[["%*%"]](t.sm_sym(sym(sym_ids(x), dx)), sym(sym_ids(y), dy))
  },
  tcrossprod = function(x, y = NULL) {
    if (!is_sym(x) && (is.null(y) || !is_sym(y))) {
      return(base::tcrossprod(x, y))
    }
    if (is.null(y)) {
      y <- x
    }
    dx <- sym_dim(x) %||% c(1L, length(sym_ids(x)))
    dy <- sym_dim(y) %||%
      if (dx[2L] == length(sym_ids(y))) {
        c(1L, length(sym_ids(y)))
      } else {
        c(length(sym_ids(y)), 1L)
      }
    trace_masks[["%*%"]](sym(sym_ids(x), dx), t.sm_sym(sym(sym_ids(y), dy)))
  },
  array = function(data = NA, dim = length(data), dimnames = NULL) {
    if (!is_sym(data)) {
      return(base::array(data = data, dim = dim, dimnames = dimnames))
    }
    if (is_sym(dim)) {
      stop("symbolic `dim` in array() cannot be compiled", call. = FALSE)
    }
    a <- base::array(data = sym_ids(data), dim = as.integer(dim), dimnames = dimnames)
    sym(as.vector(a), dim(a))
  },
  aperm = function(a, perm = NULL, resize = TRUE, ...) {
    if (!is_sym(a)) {
      return(base::aperm(a, perm = perm, resize = resize, ...))
    }
    r <- base::aperm(sym_array(a), perm = perm, resize = resize, ...)
    sym(as.vector(r), dim(r))
  },
  head = function(x, n = 6L, ...) {
    if (!is_sym(x)) {
      return(utils::head(x, n = n, ...))
    }
    r <- utils::head(sym_array(x), n = n, ...)
    sym(as.vector(r), dim(r))
  },
  tail = function(x, n = 6L, ...) {
    if (!is_sym(x)) {
      return(utils::tail(x, n = n, ...))
    }
    r <- utils::tail(sym_array(x), n = n, ...)
    sym(as.vector(r), dim(r))
  },
  seq_len = function(length.out) {
    if (is_sym(length.out)) {
      stop("symbolic loop bound in seq_len()", call. = FALSE)
    }
    base::seq_len(length.out)
  },
  `:` = function(e1, e2) {
    if (is_sym(e1) || is_sym(e2)) {
      stop("symbolic range in ':'", call. = FALSE)
    }
    base::":"(e1, e2)
  },
  seq.int = function(...) {
    if (any(vapply(list(...), is_sym, logical(1)))) {
      stop("symbolic range in seq.int()", call. = FALSE)
    }
    base::seq.int(...)
  },
  tcrossprod = function(x, y = NULL) {
    if (!is_sym(x) && (is.null(y) || !is_sym(y))) {
      return(base::tcrossprod(x, y))
    }
    if (is.null(y)) {
      y <- x
    }
    dx <- sym_dim(x) %||% c(length(sym_ids(x)), 1L)
    dy <- sym_dim(y) %||%
      if (dx[2L] == 1L) {
        c(length(sym_ids(y)), 1L)
      } else {
        c(1L, length(sym_ids(y)))
      }
    trace_masks[["%*%"]](sym(sym_ids(x), dx), t.sm_sym(sym(sym_ids(y), dy)))
  }
)
