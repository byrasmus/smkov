# Base coercions, reductions, arrays, polynomials, 1D interpolation, and binning
# lowered into the expression IR. Keep Base/stats argument names verbatim so
# calls with named arguments trace accurately.

trace_match_fun <- function(fun) {
  if (is.character(fun) && length(fun) == 1L && !is.null(trace_masks[[fun]])) {
    trace_masks[[fun]]
  } else {
    match.fun(fun)
  }
}

trace_cum_op <- function(x, op, base_fn) {
  if (!is_sym(x)) return(base_fn(x))
  ids <- sym_ids(x)
  n <- length(ids)
  if (n <= 1L) return(sym(ids))
  out <- integer(n)
  out[1L] <- ids[1L]
  for (i in 2L:n) out[i] <- ir_node(.sm_env$trace_graph, op, c(out[i - 1L], ids[i]))
  sym(out)
}

trace_axis_sums <- function(x, axis, na.rm, dims, base_fn) { # nolint: object_name_linter.
  if (!is_sym(x)) return(base_fn(x, na.rm = na.rm, dims = dims))
  if (!identical(na.rm, FALSE) || !identical(as.integer(dims), 1L)) {
    stop("na.rm cannot be compiled", call. = FALSE)
  }
  m <- sym_array(x)
  if (length(dim(m)) != 2L) stop("'x' must be an array of at least two dimensions", call. = FALSE)
  n_out <- if (axis == 1L) nrow(m) else ncol(m)
  n_in <- if (axis == 1L) ncol(m) else nrow(m)
  if (n_in == 0L) return(sym(rep(ir_node(.sm_env$trace_graph, "const", val = 0), n_out)))
  if (n_in == 1L) return(sym(as.vector(m)))
  sym(vapply(
    seq_len(n_out),
    function(i) ir_node(.sm_env$trace_graph, "sum", if (axis == 1L) m[i, ] else m[, i]),
    integer(1)
  ))
}

trace_pminmax <- function(op, base_fn, ..., na.rm = FALSE) { # nolint: object_name_linter.
  if (!trace_any_sym(...)) return(base_fn(..., na.rm = na.rm))
  if (!identical(na.rm, FALSE)) stop("na.rm cannot be compiled", call. = FALSE)
  sym(sym_map(op, ...))
}

trace_strip_dim <- function(x) {
  if (is_table_sym(x)) {
    tr <- x$table_ref
    return(sym_table(tr$op, tr$name, tr$len, NULL, tr$graph))
  }
  sym(sym_ids(x))
}

trace_approx_xy <- function(x, y, ties) {
  xy <- grDevices::xy.coords(x, y)
  ok <- is.finite(xy$x) & is.finite(xy$y)
  xs <- as.numeric(xy$x[ok])
  ys <- as.numeric(xy$y[ok])
  if (length(xs) < 2L) stop("approx() requires at least two finite knot points", call. = FALSE)
  if (anyDuplicated(xs) > 0L) {
    if (identical(ties, "ordered")) {
      stop("approx() ties = 'ordered' with duplicate x cannot be compiled", call. = FALSE)
    }
    tie_fn <- match.fun(ties)
    ux <- sort(unique(xs))
    uy <- vapply(ux, function(v) as.numeric(tie_fn(ys[xs == v]))[1L], numeric(1))
    return(list(x = ux, y = uy))
  }
  ord <- order(xs)
  list(x = xs[ord], y = ys[ord])
}

.trace_mask_core <- list(
  c = function(...) {
    if (!trace_any_sym(...)) return(base::c(...))
    sym(unlist(lapply(list(...), sym_ids)))
  },
  log = function(x, base = exp(1)) {
    if (!is_sym(x) && (missing(base) || !is_sym(base))) return(base::log(x, base))
    lx <- sym(sym_map("log", x), sym_dim(x))
    if (missing(base)) return(lx)
    lb <- sym(sym_map("log", base), sym_dim(base))
    sym(sym_map("/", lx, lb), sym_dim(x) %||% sym_dim(base))
  },
  as.vector = function(x, mode = "any") {
    if (!is_sym(x)) return(base::as.vector(x, mode = mode))
    if (!mode %in% c("any", "numeric", "double")) {
      stop("as.vector() with mode '", mode, "' cannot be compiled", call. = FALSE)
    }
    trace_strip_dim(x)
  },
  as.numeric = function(x, ...) {
    if (!is_sym(x)) return(base::as.numeric(x, ...))
    trace_strip_dim(x)
  },
  as.matrix = function(x, ...) {
    if (!is_sym(x)) return(base::as.matrix(x, ...))
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, sym_dim(x) %||% c(tr$len, 1L), tr$graph))
    }
    ids <- sym_ids(x)
    sym(ids, sym_dim(x) %||% c(length(ids), 1L))
  },
  drop = function(x) {
    if (!is_sym(x)) return(base::drop(x))
    d <- sym_dim(x)
    if (is.null(d)) return(x)
    d <- d[d != 1L]
    new_d <- if (length(d) > 1L) d else NULL
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, new_d, tr$graph))
    }
    sym(sym_ids(x), new_d)
  },
  rep.int = function(x, times) if (!is_sym(x)) base::rep.int(x, times) else sym(base::rep.int(sym_ids(x), times)),
  rep_len = function(x, length.out) if (!is_sym(x)) base::rep_len(x, length.out) else sym(base::rep_len(sym_ids(x), length.out)),
  mean = function(x, ..., na.rm = FALSE) { # nolint: object_name_linter.
    if (!is_sym(x)) return(base::mean(x, ..., na.rm = na.rm))
    if (!identical(na.rm, FALSE) || length(list(...))) stop("na.rm cannot be compiled", call. = FALSE)
    ids <- sym_ids(x)
    if (!length(ids)) stop("empty mean()", call. = FALSE)
    if (length(ids) == 1L) return(sym(ids))
    sym(ir_node(.sm_env$trace_graph, "sum", ids)) / length(ids)
  },
  rowSums = function(x, na.rm = FALSE, dims = 1L) trace_axis_sums(x, 1L, na.rm, dims, base::rowSums), # nolint: object_name_linter.
  colSums = function(x, na.rm = FALSE, dims = 1L) trace_axis_sums(x, 2L, na.rm, dims, base::colSums), # nolint: object_name_linter.
  rowMeans = function(x, na.rm = FALSE, dims = 1L) { # nolint: object_name_linter.
    if (!is_sym(x)) return(base::rowMeans(x, na.rm = na.rm, dims = dims))
    m <- sym_array(x)
    if (length(dim(m)) != 2L || ncol(m) < 1L) stop("'x' must be an array of at least two dimensions", call. = FALSE)
    trace_masks$rowSums(x, na.rm = na.rm, dims = dims) / ncol(m)
  },
  colMeans = function(x, na.rm = FALSE, dims = 1L) { # nolint: object_name_linter.
    if (!is_sym(x)) return(base::colMeans(x, na.rm = na.rm, dims = dims))
    m <- sym_array(x)
    if (length(dim(m)) != 2L || nrow(m) < 1L) stop("'x' must be an array of at least two dimensions", call. = FALSE)
    trace_masks$colSums(x, na.rm = na.rm, dims = dims) / nrow(m)
  },
  diag = function(x = 1, nrow, ncol, names = TRUE) {
    if (!is_sym(x)) return(base::diag(x = x, nrow = nrow, ncol = ncol, names = names))
    d <- sym_dim(x)
    if (!is.null(d)) {
      if (length(d) != 2L) stop("'x' must be a matrix or vector", call. = FALSE)
      m <- sym_array(x)
      return(sym(vapply(seq_len(min(d[1L], d[2L])), function(i) m[i, i], integer(1))))
    }
    ids <- sym_ids(x)
    nr <- if (missing(nrow)) length(ids) else as.integer(nrow)
    nc <- if (missing(ncol)) nr else as.integer(ncol)
    m <- base::matrix(ir_node(.sm_env$trace_graph, "const", val = 0), nr, nc)
    for (i in seq_len(min(nr, nc))) m[i, i] <- ids[(i - 1L) %% length(ids) + 1L]
    sym(as.vector(m), dim(m))
  },
  ifelse = function(test, yes, no) {
    if (!trace_any_sym(test, yes, no)) return(base::ifelse(test, yes, no))
    sym(sym_map("ifelse", test, yes, no))
  },
  pmin = function(..., na.rm = FALSE) trace_pminmax("pmin", base::pmin, ..., na.rm = na.rm), # nolint: object_name_linter.
  pmax = function(..., na.rm = FALSE) trace_pminmax("pmax", base::pmax, ..., na.rm = na.rm), # nolint: object_name_linter.
  pmin.int = function(..., na.rm = FALSE) trace_masks$pmin(..., na.rm = na.rm), # nolint: object_name_linter.
  pmax.int = function(..., na.rm = FALSE) trace_masks$pmax(..., na.rm = na.rm), # nolint: object_name_linter.
  cumsum = function(x) trace_cum_op(x, "+", base::cumsum),
  cumprod = function(x) trace_cum_op(x, "*", base::cumprod),
  diff = function(x, lag = 1L, differences = 1L, ...) {
    if (!is_sym(x)) return(base::diff(x, lag = lag, differences = differences, ...))
    if (!is.null(sym_dim(x))) stop("diff() on symbolic matrices cannot be compiled", call. = FALSE)
    lag <- as.integer(lag)
    differences <- as.integer(differences)
    if (length(lag) != 1L || is.na(lag) || lag < 1L ||
        length(differences) != 1L || is.na(differences) || differences < 1L) {
      stop("diff() requires positive integer lag and differences", call. = FALSE)
    }
    ids <- sym_ids(x)
    for (k in seq_len(differences)) {
      n <- length(ids)
      if (n <= lag) return(sym(integer()))
      ids <- vapply(seq_len(n - lag), function(i) ir_node(.sm_env$trace_graph, "-", c(ids[i + lag], ids[i])), integer(1))
    }
    sym(ids)
  },
  findInterval = function(x, vec, rightmost.closed = FALSE, all.inside = FALSE, left.open = FALSE) { # nolint: object_name_linter.
    if (!is_sym(x) && !is_sym(vec)) {
      return(base::findInterval(x, vec, rightmost.closed = rightmost.closed, all.inside = all.inside, left.open = left.open))
    }
    if (!is.logical(rightmost.closed) || length(rightmost.closed) != 1L || is.na(rightmost.closed) ||
        !is.logical(all.inside) || length(all.inside) != 1L || is.na(all.inside) ||
        !is.logical(left.open) || length(left.open) != 1L || is.na(left.open)) {
      stop("findInterval() flags must be scalar logical", call. = FALSE)
    }
    if (!is_sym(vec) && is.unsorted(vec)) stop("'vec' must be sorted non-decreasingly", call. = FALSE)
    g <- .sm_env$trace_graph
    xids <- sym_ids(x)
    flags <- as.double(as.integer(rightmost.closed) + 2L * as.integer(all.inside) + 4L * as.integer(left.open))
    emit_fi <- function(targs) {
      sym(vapply(xids, function(xi) ir_node(g, "sm_find_interval", c(xi, targs), val = flags), integer(1)), sym_dim(x))
    }
    if (is_table_sym(vec)) {
      if (vec$table_ref$len == 0L) return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
      return(emit_fi(sym_table_node(vec)))
    }
    if (!is_sym(vec)) {
      if (!length(vec)) return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
      return(emit_fi(trace_inline_table_node(vec)))
    }
    vids <- sym_ids(vec)
    nv <- length(vids)
    if (nv == 0L) return(sym(rep(ir_node(g, "const", val = 0), length(xids)), sym_dim(x)))
    if (all(g$op[vids] %in% c("const", "ext", "leaf")) &&
        !any(g$op[vids] == "leaf" & !grepl("[", g$name[vids], fixed = TRUE))) {
      return(emit_fi(vids))
    }
    cmp <- if (left.open) ">" else ">="
    out <- vapply(xids, function(xi) {
      idx <- sym(ir_node(g, "sum", vapply(vids, function(vi) ir_node(g, cmp, c(xi, vi)), integer(1))))
      if (rightmost.closed) {
        idx <- if (!left.open) {
          trace_masks$ifelse(sym(ir_node(g, "==", c(xi, vids[nv]))), nv - 1, idx)
        } else {
          trace_masks$ifelse(sym(ir_node(g, "==", c(xi, vids[1L]))), 1, idx)
        }
      }
      if (all.inside && nv >= 2L) idx <- trace_masks$pmin(trace_masks$pmax(idx, 1), nv - 1)
      sym_ids(idx)[1L]
    }, integer(1))
    sym(out, sym_dim(x))
  },
  sweep = function(x, MARGIN, STATS, FUN = "-", check.margin = TRUE, ...) { # nolint: object_name_linter.
    if (!is_sym(x) && !is_sym(STATS)) return(base::sweep(x, MARGIN, STATS, FUN = FUN, check.margin = check.margin, ...))
    d <- sym_dim(x)
    if (length(d) != 2L || length(MARGIN) != 1L || !MARGIN %in% c(1L, 2L)) {
      stop("sweep() supports 2D matrices with MARGIN 1 or 2", call. = FALSE)
    }
    s <- sym_ids(STATS)
    n_want <- d[as.integer(MARGIN)]
    if (length(s) != n_want && length(s) != 1L) stop("STATS length does not match MARGIN", call. = FALSE)
    s <- rep_len(s, n_want)
    st <- if (as.integer(MARGIN) == 1L) sym(rep(s, times = d[2L]), d) else sym(rep(s, each = d[1L]), d)
    trace_match_fun(FUN)(x, st, ...)
  },
  apply = function(X, MARGIN, FUN, ..., simplify = TRUE) { # nolint: object_name_linter.
    if (!is_sym(X)) return(base::apply(X, MARGIN, FUN, ..., simplify = simplify))
    d <- sym_dim(X)
    if (length(d) != 2L || length(MARGIN) != 1L || !MARGIN %in% c(1L, 2L) || !isTRUE(simplify)) {
      stop("apply() supports 2D matrices with MARGIN 1 or 2", call. = FALSE)
    }
    m <- sym_array(X)
    fn <- trace_match_fun(FUN)
    slices <- if (as.integer(MARGIN) == 1L) {
      lapply(seq_len(d[1L]), function(i) fn(sym(m[i, ]), ...))
    } else {
      lapply(seq_len(d[2L]), function(j) fn(sym(m[, j]), ...))
    }
    lens <- vapply(slices, function(z) length(sym_ids(z)), integer(1))
    if (length(unique(lens)) != 1L) stop("apply() results must have equal length", call. = FALSE)
    ids <- unlist(lapply(slices, sym_ids), use.names = FALSE)
    if (lens[1L] == 1L) sym(ids) else sym(ids, c(lens[1L], length(slices)))
  },
  matrix = function(data = NA, nrow = 1, ncol = 1, byrow = FALSE, dimnames = NULL) {
    symbolic <- is_sym(data)
    args <- list(data = if (symbolic) sym_ids(data) else data, byrow = byrow, dimnames = dimnames)
    if (!missing(nrow)) args$nrow <- nrow
    if (!missing(ncol)) args$ncol <- ncol
    m <- do.call(base::matrix, args)
    if (symbolic) sym(as.vector(m), dim(m)) else m
  },
  cbind = function(...) {
    if (!trace_any_sym(...)) return(base::cbind(...))
    m <- do.call(base::cbind, lapply(list(...), sym_array))
    sym(as.vector(m), dim(m))
  },
  rbind = function(...) {
    if (!trace_any_sym(...)) return(base::rbind(...))
    m <- do.call(base::rbind, lapply(list(...), sym_array))
    sym(as.vector(m), dim(m))
  },
  outer = function(X, Y, FUN = "*", ...) { # nolint: object_name_linter.
    if (!is_sym(X) && !is_sym(Y)) return(base::outer(X, Y, FUN, ...))
    a <- sym_ids(X); b <- sym_ids(Y)
    d <- c(sym_dim(X) %||% length(a), sym_dim(Y) %||% length(b))
    ids <- sym_ids(trace_match_fun(FUN)(sym(rep(a, times = length(b))), sym(rep(b, each = length(a))), ...))
    if (length(ids) != length(a) * length(b)) stop("outer() FUN did not return one value per pair", call. = FALSE)
    sym(ids, if (length(d) == 2L) d else c(length(a), length(b)))
  },
  `%o%` = function(X, Y) trace_masks$outer(X, Y), # nolint: object_name_linter.
  `%*%` = function(x, y) {
    if (!is_sym(x) && !is_sym(y)) return(base::`%*%`(x, y))
    ax <- sym_ids(x); ay <- sym_ids(y)
    dx <- sym_dim(x); dy <- sym_dim(y)
    if (is.null(dx) && is.null(dy)) {
      dx <- c(1L, length(ax))
      dy <- if (length(ax) == length(ay)) c(length(ay), 1L) else c(1L, length(ay))
    } else if (is.null(dx)) {
      dx <- if (length(ax) == dy[1L] || dy[1L] != 1L) c(1L, length(ax)) else c(length(ax), 1L)
    } else if (is.null(dy)) {
      dy <- if (dx[2L] == length(ay) || dx[2L] != 1L) c(length(ay), 1L) else c(1L, length(ay))
    }
    if (length(dx) != 2L || length(dy) != 2L || dx[2L] != dy[1L]) stop("non-conformable arguments", call. = FALSE)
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
    if (!is_sym(x) && (is.null(y) || !is_sym(y))) return(base::crossprod(x, y))
    if (is.null(y)) y <- x
    dx <- sym_dim(x) %||% c(length(sym_ids(x)), 1L)
    ny <- length(sym_ids(y))
    dy <- sym_dim(y) %||% if (dx[1L] == ny) c(ny, 1L) else c(1L, ny)
    trace_masks[["%*%"]](t.sm_sym(sym(sym_ids(x), dx)), sym(sym_ids(y), dy))
  },
  tcrossprod = function(x, y = NULL) {
    if (!is_sym(x) && (is.null(y) || !is_sym(y))) return(base::tcrossprod(x, y))
    if (is.null(y)) y <- x
    dx <- sym_dim(x) %||% c(length(sym_ids(x)), 1L)
    ny <- length(sym_ids(y))
    dy <- sym_dim(y) %||% if (dx[2L] == 1L) c(ny, 1L) else c(1L, ny)
    trace_masks[["%*%"]](sym(sym_ids(x), dx), t.sm_sym(sym(sym_ids(y), dy)))
  },
  array = function(data = NA, dim = length(data), dimnames = NULL) {
    if (!is_sym(data)) return(base::array(data = data, dim = dim, dimnames = dimnames))
    if (is_sym(dim)) stop("symbolic `dim` in array() cannot be compiled", call. = FALSE)
    a <- base::array(data = sym_ids(data), dim = as.integer(dim), dimnames = dimnames)
    sym(as.vector(a), dim(a))
  },
  aperm = function(a, perm = NULL, resize = TRUE, ...) {
    if (!is_sym(a)) return(base::aperm(a, perm = perm, resize = resize, ...))
    r <- base::aperm(sym_array(a), perm = perm, resize = resize, ...)
    sym(as.vector(r), dim(r))
  },
  head = function(x, n = 6L, ...) {
    if (!is_sym(x)) return(utils::head(x, n = n, ...))
    r <- utils::head(sym_array(x), n = n, ...)
    sym(as.vector(r), dim(r))
  },
  tail = function(x, n = 6L, ...) {
    if (!is_sym(x)) return(utils::tail(x, n = n, ...))
    r <- utils::tail(sym_array(x), n = n, ...)
    sym(as.vector(r), dim(r))
  },
  seq_len = function(length.out) {
    if (is_sym(length.out)) stop("symbolic loop bound in seq_len()", call. = FALSE)
    base::seq_len(length.out)
  },
  `:` = function(e1, e2) {
    if (is_sym(e1) || is_sym(e2)) stop("symbolic range in ':'", call. = FALSE)
    base::":"(e1, e2)
  },
  seq.int = function(...) {
    if (trace_any_sym(...)) stop("symbolic range in seq.int()", call. = FALSE)
    base::seq.int(...)
  },
  poly = function(x, ..., degree = 1, coefs = NULL, raw = FALSE, simple = FALSE) {
    extra <- list(...)
    if (!is_sym(x) && !any(vapply(extra, is_sym, logical(1)))) {
      return(stats::poly(x, ..., degree = degree, coefs = coefs, raw = raw, simple = simple))
    }
    if (length(extra) > 1L || (length(extra) == 1L && is_sym(extra[[1L]]))) {
      stop("multivariate poly() cannot be compiled; call poly() per variable", call. = FALSE)
    }
    if (length(extra) == 1L) degree <- extra[[1L]]
    if (!is.numeric(degree) || length(degree) != 1L || !is.finite(degree) || degree < 1 || degree != trunc(degree)) {
      stop("poly() degree must be a positive integer", call. = FALSE)
    }
    deg <- as.integer(degree)
    if (!is.logical(raw) || length(raw) != 1L || is.na(raw)) stop("poly() raw must be scalar logical", call. = FALSE)
    n <- length(sym_ids(x))
    cols <- vector("list", deg)
    if (raw) {
      cols[[1L]] <- x
      if (deg >= 2L) for (k in 2L:deg) cols[[k]] <- x^k
      return(sym(unlist(lapply(cols, sym_ids), use.names = FALSE), c(n, deg)))
    }
    if (is.null(coefs)) {
      stop("poly(raw = FALSE) requires `coefs` when compiled; pass raw = TRUE or fitted coefs", call. = FALSE)
    }
    alpha <- as.numeric(coefs$alpha)
    norm2 <- as.numeric(coefs$norm2)
    if (length(alpha) < deg || length(norm2) < deg + 2L) stop("poly() `coefs` does not match `degree`", call. = FALSE)
    z_prev2 <- rep(1, n)
    z_prev1 <- x - alpha[1L]
    cols[[1L]] <- z_prev1 / sqrt(norm2[3L])
    if (deg >= 2L) {
      for (k in 2L:deg) {
        z_cur <- (x - alpha[k]) * z_prev1 - (norm2[k + 1L] / norm2[k]) * z_prev2
        cols[[k]] <- z_cur / sqrt(norm2[k + 2L])
        z_prev2 <- z_prev1; z_prev1 <- z_cur
      }
    }
    sym(unlist(lapply(cols, sym_ids), use.names = FALSE), c(n, deg))
  },
  approx = function(x, y = NULL, xout, method = "linear", n = 50, yleft, yright, rule = 1, f = 0, ties = mean, na.rm = TRUE) { # nolint: object_name_linter.
    has_xout <- !missing(xout)
    if (!has_xout || !is_sym(xout)) {
      call_args <- list(x = x, y = y, method = method, n = n, rule = rule, f = f, ties = ties, na.rm = na.rm)
      if (has_xout) call_args$xout <- xout
      if (!missing(yleft)) call_args$yleft <- yleft
      if (!missing(yright)) call_args$yright <- yright
      return(do.call(stats::approx, call_args))
    }
    method <- match.arg(method, c("linear", "constant"))
    if (!is.numeric(rule) || !(length(rule) %in% c(1L, 2L)) || any(!rule %in% c(1, 2))) {
      stop("approx() `rule` must be 1 or 2 (length 1 or 2)", call. = FALSE)
    }
    if (!is.numeric(f) || length(f) != 1L || !is.finite(f) || f < 0 || f > 1) {
      stop("approx() `f` must be a scalar in [0, 1]", call. = FALSE)
    }
    g <- .sm_env$trace_graph
    if (is_sym(x) || is_sym(y)) {
      if (is.null(y)) stop("approx() with symbolic knots requires both `x` and `y`", call. = FALSE)
      xs <- x; ys <- y; m <- length(xs)
      if (m < 2L || length(ys) != m) stop("approx() `x` and `y` must have equal length >= 2", call. = FALSE)
    } else {
      xy <- trace_approx_xy(x, y, ties)
      xs <- xy$x; ys <- xy$y; m <- length(xs)
    }
    tbl_end <- function(v, first) {
      if (!is_table_sym(v)) return(if (first) v[1L] else v[length(v)])
      tnode <- sym_table_node(v)
      idx_n <- if (first) {
        ir_node(g, "const", val = 0)
      } else {
        ir_node(g, "-", c(ir_node(g, "sm_table_len", tnode), ir_node(g, "const", val = 1)))
      }
      sym(ir_node(g, "sm_lookup", c(idx_n, tnode)))
    }
    xs_first <- tbl_end(xs, TRUE); xs_last <- tbl_end(xs, FALSE)
    r_left <- rule[1L]; r_right <- if (length(rule) == 2L) rule[2L] else rule[1L]
    yl <- if (!missing(yleft)) yleft else if (r_left == 2) tbl_end(ys, TRUE) else NA_real_
    yr <- if (!missing(yright)) yright else if (r_right == 2) tbl_end(ys, FALSE) else NA_real_
    if (!is_sym(x) && !is_sym(y) && method == "linear" && m >= 2L) {
      dx <- (xs[m] - xs[1L]) / (m - 1L)
      if (is.finite(dx) && dx > 0 && max(abs(diff(xs) - dx)) <= 1e-12 * dx) {
        inner <- trace_table("sm_interp", ys, (xout - xs[1L]) * (1 / dx))
        out <- if (r_left == 2 && r_right == 2 && missing(yleft) && missing(yright)) {
          inner
        } else {
          trace_masks$ifelse(xout < xs_first, yl, trace_masks$ifelse(xout > xs_last, yr, inner))
        }
        return(list(x = xout, y = out))
      }
    }
    idx0 <- trace_masks$findInterval(xout, xs, rightmost.closed = TRUE, all.inside = TRUE) - 1
    x0 <- trace_table("sm_lookup", xs, idx0); x1 <- trace_table("sm_lookup", xs, idx0 + 1)
    y0 <- trace_table("sm_lookup", ys, idx0); y1 <- trace_table("sm_lookup", ys, idx0 + 1)
    inner <- if (method == "linear") {
      y0 + (y1 - y0) * ((xout - x0) / (x1 - x0))
    } else {
      trace_masks$ifelse(xout == x0, y0, trace_masks$ifelse(xout == x1, y1, (1 - f) * y0 + f * y1))
    }
    list(x = xout, y = trace_masks$ifelse(xout < xs_first, yl, trace_masks$ifelse(xout > xs_last, yr, inner)))
  },
  cut = function(x, breaks, labels = NULL, include.lowest = FALSE, right = TRUE, dig.lab = 3L, ordered_result = FALSE, ...) { # nolint: object_name_linter.
    if (!is_sym(x)) {
      return(base::cut(x, breaks = breaks, labels = labels, include.lowest = include.lowest, right = right, dig.lab = dig.lab, ordered_result = ordered_result, ...))
    }
    if (!identical(labels, FALSE)) stop("cut() requires labels = FALSE when compiled", call. = FALSE)
    if (!is.logical(include.lowest) || length(include.lowest) != 1L || is.na(include.lowest) ||
        !is.logical(right) || length(right) != 1L || is.na(right)) {
      stop("cut() flags must be scalar logical", call. = FALSE)
    }
    if (is_sym(breaks)) {
      br <- breaks; nb <- length(sym_ids(br))
      if (nb < 2L) stop("cut() requires at least two `breaks`", call. = FALSE)
    } else {
      if (!is.numeric(breaks) || length(breaks) < 2L || anyNA(breaks) || anyDuplicated(breaks) > 0L) {
        stop("cut() requires at least two unique numeric `breaks`", call. = FALSE)
      }
      br <- sort(as.numeric(breaks)); nb <- length(br)
    }
    idx <- trace_masks$findInterval(x, br, rightmost.closed = include.lowest, all.inside = FALSE, left.open = right)
    trace_masks$ifelse((idx >= 1) & (idx < nb), idx, NA_real_)
  }
)

# Construct the registry once, after the package sources have been loaded.
delayedAssign("trace_masks", c(.trace_mask_core, .trace_mask_distributions))
