# Base coercions, reductions, and elementwise branching.
# Keep Base R argument names so calls with named arguments trace correctly.

.trace_mask_generic <- list(
  c = function(...) {
    if (!any(vapply(list(...), is_sym, logical(1)))) {
      return(base::c(...))
    }
    sym(unlist(lapply(list(...), sym_ids)))
  },
  log = function(x, base = exp(1)) {
    if (!is_sym(x) && (missing(base) || !is_sym(base))) {
      return(base::log(x, base))
    }
    lx <- sym(sym_map("log", x), sym_dim(x))
    if (missing(base)) {
      return(lx)
    }
    lb <- sym(sym_map("log", base), sym_dim(base))
    sym(sym_map("/", lx, lb), sym_dim(x) %||% sym_dim(base))
  },
  as.vector = function(x, mode = "any") {
    if (!is_sym(x)) {
      return(base::as.vector(x, mode = mode))
    }
    if (!mode %in% c("any", "numeric", "double")) {
      stop("as.vector() with mode '", mode, "' cannot be compiled", call. = FALSE)
    }
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, NULL, tr$graph))
    }
    sym(sym_ids(x))
  },
  as.numeric = function(x, ...) {
    if (!is_sym(x)) {
      return(base::as.numeric(x, ...))
    }
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, NULL, tr$graph))
    }
    sym(sym_ids(x))
  },
  as.matrix = function(x, ...) {
    if (!is_sym(x)) {
      return(base::as.matrix(x, ...))
    }
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, sym_dim(x) %||% c(tr$len, 1L), tr$graph))
    }
    ids <- sym_ids(x)
    sym(ids, sym_dim(x) %||% c(length(ids), 1L))
  },
  drop = function(x) {
    if (!is_sym(x)) {
      return(base::drop(x))
    }
    d <- sym_dim(x)
    if (is.null(d)) {
      return(x)
    }
    d <- d[d != 1L]
    new_d <- if (length(d) > 1L) d else NULL
    if (is_table_sym(x)) {
      tr <- x$table_ref
      return(sym_table(tr$op, tr$name, tr$len, new_d, tr$graph))
    }
    sym(sym_ids(x), new_d)
  },
  rep.int = function(x, times) {
    if (!is_sym(x)) {
      return(base::rep.int(x, times))
    }
    sym(base::rep.int(sym_ids(x), times))
  },
  rep_len = function(x, length.out) {
    if (!is_sym(x)) {
      return(base::rep_len(x, length.out))
    }
    sym(base::rep_len(sym_ids(x), length.out))
  },
  mean = function(
    x,
    ...,
    na.rm = FALSE # nolint: object_name_linter.
  ) {
    if (!is_sym(x)) {
      return(base::mean(x, ..., na.rm = na.rm))
    }
    if (!identical(na.rm, FALSE) || length(list(...))) {
      stop("na.rm cannot be compiled", call. = FALSE)
    }
    ids <- sym_ids(x)
    if (!length(ids)) {
      stop("empty mean()", call. = FALSE)
    }
    if (length(ids) == 1L) {
      return(sym(ids))
    }
    sym(ir_node(.sm_env$trace_graph, "sum", ids)) / length(ids)
  },
  rowSums = function(
    x,
    na.rm = FALSE, # nolint: object_name_linter.
    dims = 1L
  ) {
    if (!is_sym(x)) {
      return(base::rowSums(x, na.rm = na.rm, dims = dims))
    }
    if (!identical(na.rm, FALSE) || !identical(as.integer(dims), 1L)) {
      stop("na.rm cannot be compiled", call. = FALSE)
    }
    m <- sym_array(x)
    if (length(dim(m)) != 2L) {
      stop("'x' must be an array of at least two dimensions", call. = FALSE)
    }
    if (ncol(m) == 0L) {
      return(sym(rep(ir_node(.sm_env$trace_graph, "const", val = 0), nrow(m))))
    }
    if (ncol(m) == 1L) {
      return(sym(as.vector(m)))
    }
    sym(vapply(
      seq_len(nrow(m)),
      function(i) ir_node(.sm_env$trace_graph, "sum", m[i, ]),
      integer(1)
    ))
  },
  colSums = function(
    x,
    na.rm = FALSE, # nolint: object_name_linter.
    dims = 1L
  ) {
    if (!is_sym(x)) {
      return(base::colSums(x, na.rm = na.rm, dims = dims))
    }
    if (!identical(na.rm, FALSE) || !identical(as.integer(dims), 1L)) {
      stop("na.rm cannot be compiled", call. = FALSE)
    }
    m <- sym_array(x)
    if (length(dim(m)) != 2L) {
      stop("'x' must be an array of at least two dimensions", call. = FALSE)
    }
    if (nrow(m) == 0L) {
      return(sym(rep(ir_node(.sm_env$trace_graph, "const", val = 0), ncol(m))))
    }
    if (nrow(m) == 1L) {
      return(sym(as.vector(m)))
    }
    sym(vapply(
      seq_len(ncol(m)),
      function(j) ir_node(.sm_env$trace_graph, "sum", m[, j]),
      integer(1)
    ))
  },
  rowMeans = function(
    x,
    na.rm = FALSE, # nolint: object_name_linter.
    dims = 1L
  ) {
    if (!is_sym(x)) {
      return(base::rowMeans(x, na.rm = na.rm, dims = dims))
    }
    m <- sym_array(x)
    if (length(dim(m)) != 2L || ncol(m) < 1L) {
      stop("'x' must be an array of at least two dimensions", call. = FALSE)
    }
    trace_masks$rowSums(x, na.rm = na.rm, dims = dims) / ncol(m)
  },
  colMeans = function(
    x,
    na.rm = FALSE, # nolint: object_name_linter.
    dims = 1L
  ) {
    if (!is_sym(x)) {
      return(base::colMeans(x, na.rm = na.rm, dims = dims))
    }
    m <- sym_array(x)
    if (length(dim(m)) != 2L || nrow(m) < 1L) {
      stop("'x' must be an array of at least two dimensions", call. = FALSE)
    }
    trace_masks$colSums(x, na.rm = na.rm, dims = dims) / nrow(m)
  },
  diag = function(x = 1, nrow, ncol, names = TRUE) {
    if (!is_sym(x)) {
      return(base::diag(x = x, nrow = nrow, ncol = ncol, names = names))
    }
    d <- sym_dim(x)
    if (!is.null(d)) {
      if (length(d) != 2L) {
        stop("'x' must be a matrix or vector", call. = FALSE)
      }
      m <- sym_array(x)
      k <- min(d[1L], d[2L])
      return(sym(vapply(seq_len(k), function(i) m[i, i], integer(1))))
    }
    ids <- sym_ids(x)
    nr <- if (missing(nrow)) {
      length(ids)
    } else {
      as.integer(nrow)
    }
    nc <- if (missing(ncol)) {
      nr
    } else {
      as.integer(ncol)
    }
    z <- ir_node(.sm_env$trace_graph, "const", val = 0)
    m <- base::matrix(z, nr, nc)
    k <- min(nr, nc)
    for (i in seq_len(k)) {
      m[i, i] <- ids[(i - 1L) %% length(ids) + 1L]
    }
    sym(as.vector(m), dim(m))
  },
  ifelse = function(test, yes, no) {
    if (!any(vapply(list(test, yes, no), is_sym, logical(1)))) {
      return(base::ifelse(test, yes, no))
    }
    sym(sym_map("ifelse", test, yes, no))
  },
  pmin = function(
    ...,
    na.rm = FALSE # nolint: object_name_linter.
  ) {
    if (!any(vapply(list(...), is_sym, logical(1)))) {
      return(base::pmin(..., na.rm = na.rm))
    }
    if (!identical(na.rm, FALSE)) {
      stop("na.rm cannot be compiled", call. = FALSE)
    }
    sym(sym_map("pmin", ...))
  },
  pmax = function(
    ...,
    na.rm = FALSE # nolint: object_name_linter.
  ) {
    if (!any(vapply(list(...), is_sym, logical(1)))) {
      return(base::pmax(..., na.rm = na.rm))
    }
    if (!identical(na.rm, FALSE)) {
      stop("na.rm cannot be compiled", call. = FALSE)
    }
    sym(sym_map("pmax", ...))
  },
  pmin.int = function(
    ...,
    na.rm = FALSE # nolint: object_name_linter.
  ) {
    trace_masks$pmin(..., na.rm = na.rm)
  },
  pmax.int = function(
    ...,
    na.rm = FALSE # nolint: object_name_linter.
  ) {
    trace_masks$pmax(..., na.rm = na.rm)
  }
)
