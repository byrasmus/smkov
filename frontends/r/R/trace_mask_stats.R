# Polynomial bases, 1D interpolation, and interval binning lowered into IR.
# Keep stats/base argument names so calls with named arguments trace correctly.

trace_approx_xy <- function(x, y, ties) {
  xy <- grDevices::xy.coords(x, y)
  ok <- is.finite(xy$x) & is.finite(xy$y)
  xs <- as.numeric(xy$x[ok])
  ys <- as.numeric(xy$y[ok])
  if (length(xs) < 2L) {
    stop("approx() requires at least two finite knot points", call. = FALSE)
  }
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

.trace_mask_stats <- list(
  poly = function(x, ..., degree = 1, coefs = NULL, raw = FALSE, simple = FALSE) {
    extra <- list(...)
    if (!is_sym(x) && !any(vapply(extra, is_sym, logical(1)))) {
      return(stats::poly(x, ..., degree = degree, coefs = coefs, raw = raw, simple = simple))
    }
    if (length(extra) > 1L) {
      stop("multivariate poly() cannot be compiled; call poly() per variable", call. = FALSE)
    }
    if (length(extra) == 1L) {
      if (is_sym(extra[[1L]])) {
        stop("multivariate poly() cannot be compiled; call poly() per variable", call. = FALSE)
      }
      degree <- extra[[1L]]
    }
    if (
      !is.numeric(degree) ||
        length(degree) != 1L ||
        !is.finite(degree) ||
        degree < 1 ||
        degree != trunc(degree)
    ) {
      stop("poly() degree must be a positive integer", call. = FALSE)
    }
    deg <- as.integer(degree)
    if (!is.logical(raw) || length(raw) != 1L || is.na(raw)) {
      stop("poly() raw must be scalar logical", call. = FALSE)
    }
    n <- length(sym_ids(x))
    if (raw) {
      cols <- vector("list", deg)
      cols[[1L]] <- x
      if (deg >= 2L) {
        for (k in 2L:deg) {
          cols[[k]] <- x^k
        }
      }
      ids <- unlist(lapply(cols, sym_ids), use.names = FALSE)
      return(sym(ids, c(n, deg)))
    }
    if (is.null(coefs)) {
      stop(
        "poly(raw = FALSE) requires `coefs` when compiled; pass raw = TRUE or fitted coefs",
        call. = FALSE
      )
    }
    alpha <- as.numeric(coefs$alpha)
    norm2 <- as.numeric(coefs$norm2)
    if (length(alpha) < deg || length(norm2) < deg + 2L) {
      stop("poly() `coefs` does not match `degree`", call. = FALSE)
    }
    z_prev2 <- rep(1, n)
    z_prev1 <- x - alpha[1L]
    cols <- vector("list", deg)
    cols[[1L]] <- z_prev1 / sqrt(norm2[3L])
    if (deg >= 2L) {
      for (k in 2L:deg) {
        z_cur <- (x - alpha[k]) * z_prev1 - (norm2[k + 1L] / norm2[k]) * z_prev2
        cols[[k]] <- z_cur / sqrt(norm2[k + 2L])
        z_prev2 <- z_prev1
        z_prev1 <- z_cur
      }
    }
    ids <- unlist(lapply(cols, sym_ids), use.names = FALSE)
    sym(ids, c(n, deg))
  },
  approx = function(
    x,
    y = NULL,
    xout,
    method = "linear",
    n = 50,
    yleft,
    yright,
    rule = 1,
    f = 0,
    ties = mean,
    na.rm = TRUE # nolint: object_name_linter.
  ) {
    has_xout <- !missing(xout)
    if (!has_xout || !is_sym(xout)) {
      call_args <- list(x = x, y = y, method = method, n = n, rule = rule, f = f, ties = ties)
      call_args$na.rm <- na.rm
      if (has_xout) {
        call_args$xout <- xout
      }
      if (!missing(yleft)) {
        call_args$yleft <- yleft
      }
      if (!missing(yright)) {
        call_args$yright <- yright
      }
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
      if (is.null(y)) {
        stop("approx() with symbolic knots requires both `x` and `y`", call. = FALSE)
      }
      xs <- x
      ys <- y
      m <- length(xs)
      if (m < 2L || length(ys) != m) {
        stop("approx() `x` and `y` must have equal length >= 2", call. = FALSE)
      }
    } else {
      xy <- trace_approx_xy(x, y, ties)
      xs <- xy$x
      ys <- xy$y
      m <- length(xs)
    }
    # Use O(1) table lookup for endpoints so table-backed knots stay dynamic-length safe
    # and never emit fixed leaf indices `p[1]`/`p[m]`.
    tbl_first <- function(v) {
      if (is_table_sym(v)) {
        tnode <- sym_table_node(v)
        sym(ir_node(g, "sm_lookup", c(ir_node(g, "const", val = 0), tnode)))
      } else {
        v[1L]
      }
    }
    tbl_last <- function(v) {
      if (is_table_sym(v)) {
        tnode <- sym_table_node(v)
        last_i <- ir_node(
          g,
          "-",
          c(ir_node(g, "sm_table_len", tnode), ir_node(g, "const", val = 1))
        )
        sym(ir_node(g, "sm_lookup", c(last_i, tnode)))
      } else {
        v[length(v)]
      }
    }
    xs_first <- tbl_first(xs)
    xs_last <- tbl_last(xs)
    r_left <- rule[1L]
    r_right <- if (length(rule) == 2L) {
      rule[2L]
    } else {
      rule[1L]
    }
    yl <- if (!missing(yleft)) {
      yleft
    } else if (r_left == 2) {
      tbl_first(ys)
    } else {
      NA_real_
    }
    yr <- if (!missing(yright)) {
      yright
    } else if (r_right == 2) {
      tbl_last(ys)
    } else {
      NA_real_
    }
    # Uniform static linear knots lower directly to O(1) sm_interp() instead of
    # O(log m) binary search + 4 table lookups + division.
    if (!is_sym(x) && !is_sym(y) && method == "linear" && m >= 2L) {
      dx <- (xs[m] - xs[1L]) / (m - 1L)
      if (is.finite(dx) && dx > 0 && max(abs(diff(xs) - dx)) <= 1e-12 * dx) {
        u <- (xout - xs[1L]) * (1 / dx)
        inner <- trace_table("sm_interp", ys, u)
        out <- if (r_left == 2 && r_right == 2 && missing(yleft) && missing(yright)) {
          inner
        } else {
          trace_masks$ifelse(
            xout < xs_first,
            yl,
            trace_masks$ifelse(xout > xs_last, yr, inner)
          )
        }
        return(list(x = xout, y = out))
      }
    }
    idx0 <- trace_masks$findInterval(xout, xs, rightmost.closed = TRUE, all.inside = TRUE) - 1
    x0 <- trace_table("sm_lookup", xs, idx0)
    x1 <- trace_table("sm_lookup", xs, idx0 + 1)
    y0 <- trace_table("sm_lookup", ys, idx0)
    y1 <- trace_table("sm_lookup", ys, idx0 + 1)
    inner <- if (method == "linear") {
      y0 + (y1 - y0) * ((xout - x0) / (x1 - x0))
    } else {
      trace_masks$ifelse(
        xout == x0,
        y0,
        trace_masks$ifelse(xout == x1, y1, (1 - f) * y0 + f * y1)
      )
    }
    out <- trace_masks$ifelse(
      xout < xs_first,
      yl,
      trace_masks$ifelse(xout > xs_last, yr, inner)
    )
    list(x = xout, y = out)
  },
  cut = function(
    x,
    breaks,
    labels = NULL,
    include.lowest = FALSE, # nolint: object_name_linter.
    right = TRUE,
    dig.lab = 3L, # nolint: object_name_linter.
    ordered_result = FALSE,
    ...
  ) {
    if (!is_sym(x)) {
      return(base::cut(
        x,
        breaks = breaks,
        labels = labels,
        include.lowest = include.lowest,
        right = right,
        dig.lab = dig.lab,
        ordered_result = ordered_result,
        ...
      ))
    }
    if (!identical(labels, FALSE)) {
      stop("cut() requires labels = FALSE when compiled", call. = FALSE)
    }
    if (
      !is.logical(include.lowest) ||
        length(include.lowest) != 1L ||
        is.na(include.lowest) ||
        !is.logical(right) ||
        length(right) != 1L ||
        is.na(right)
    ) {
      stop("cut() flags must be scalar logical", call. = FALSE)
    }
    if (is_sym(breaks)) {
      br <- breaks
      nb <- length(sym_ids(br))
      if (nb < 2L) {
        stop("cut() requires at least two `breaks`", call. = FALSE)
      }
    } else {
      if (
        !is.numeric(breaks) ||
          length(breaks) < 2L ||
          anyNA(breaks) ||
          anyDuplicated(breaks) > 0L
      ) {
        stop("cut() requires at least two unique numeric `breaks`", call. = FALSE)
      }
      br <- sort(as.numeric(breaks))
      nb <- length(br)
    }
    idx <- trace_masks$findInterval(
      x,
      br,
      rightmost.closed = include.lowest,
      all.inside = FALSE,
      left.open = right
    )
    trace_masks$ifelse((idx >= 1) & (idx < nb), idx, NA_real_)
  }
)
