# Multi-threaded exact C++ fast paths for common large-N formula transformations
# (splines::ns, splines::bs, integer powers I(x^k), and log(x) / offset(log(x))).
# Matches base R / splines outputs and falls back cleanly on any non-standard
# call, NA input, shadowed symbol, or edge-case warning path.

glm_resolve_call_fn <- function(head_expr, env) {
  if (is.symbol(head_expr)) {
    nm <- as.character(head_expr)
    return(tryCatch(get(nm, envir = env, mode = "function"), error = function(e) NULL))
  }
  if (
    is.call(head_expr) &&
      identical(head_expr[[1L]], as.symbol("::")) &&
      length(head_expr) == 3L &&
      is.symbol(head_expr[[2L]]) &&
      is.symbol(head_expr[[3L]])
  ) {
    pkg <- as.character(head_expr[[2L]])
    nm <- as.character(head_expr[[3L]])
    if (!requireNamespace(pkg, quietly = TRUE)) {
      return(NULL)
    }
    return(tryCatch(getExportedValue(pkg, nm), error = function(e) NULL))
  }
  NULL
}

# A symbol reads its column of `data`. Anything else is evaluated by R.
glm_eval_simple_arg <- function(expr, data, env) {
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    if (is.data.frame(data) && nm %in% names(data)) {
      return(data[[nm]])
    }
    if (is.list(data) && !is.null(data[[nm]])) {
      return(data[[nm]])
    }
  }
  eval(expr, envir = data, enclos = env)
}

glm_fast_eval_var <- function(expr, data, env, threads = 1L) {
  if (!is.call(expr)) {
    return(NULL)
  }
  fn <- glm_resolve_call_fn(expr[[1L]], env)
  if (is.null(fn)) {
    return(NULL)
  }
  if (identical(fn, base::I)) {
    return(glm_fast_eval_asis_pow(expr, data, env, threads))
  }
  if (identical(fn, stats::offset) && length(expr) == 2L) {
    return(glm_fast_eval_log(expr[[2L]], data, env, threads))
  }
  if (identical(fn, base::log)) {
    return(glm_fast_eval_log(expr, data, env, threads))
  }
  if (requireNamespace("splines", quietly = TRUE)) {
    if (identical(fn, splines::ns)) {
      return(glm_fast_eval_spline(expr, data, env, threads, natural = TRUE))
    }
    if (identical(fn, splines::bs)) {
      return(glm_fast_eval_spline(expr, data, env, threads, natural = FALSE))
    }
  }
  NULL
}

glm_fast_eval_asis_pow <- function(expr, data, env, threads) {
  if (length(expr) != 2L) {
    return(NULL)
  }
  inner <- expr[[2L]]
  if (!is.call(inner) || !identical(inner[[1L]], as.symbol("^")) || length(inner) != 3L) {
    return(NULL)
  }
  exp_val <- inner[[3L]]
  if (
    !is.numeric(exp_val) ||
      length(exp_val) != 1L ||
      !is.finite(exp_val) ||
      exp_val != floor(exp_val) ||
      exp_val < 2 ||
      exp_val > 16
  ) {
    return(NULL)
  }
  if (!is.symbol(inner[[2L]])) {
    return(NULL)
  }
  x <- glm_eval_simple_arg(inner[[2L]], data, env)
  if (!is.double(x) || !is.null(dim(x)) || !is.null(names(x)) || length(x) < 16384L) {
    return(NULL)
  }
  out <- .sm_glm_int_pow_cpp(x, as.integer(exp_val), as.integer(threads))
  class(out) <- "AsIs"
  out
}

glm_fast_eval_log <- function(expr, data, env, threads) {
  if (!is.call(expr) || length(expr) != 2L) {
    return(NULL)
  }
  fn <- glm_resolve_call_fn(expr[[1L]], env)
  if (!identical(fn, base::log) || !is.symbol(expr[[2L]])) {
    return(NULL)
  }
  x <- glm_eval_simple_arg(expr[[2L]], data, env)
  if (!is.double(x) || !is.null(dim(x)) || !is.null(names(x)) || length(x) < 16384L) {
    return(NULL)
  }
  .sm_glm_log_cpp(x, as.integer(threads))
}

glm_fast_spline_knots <- function(x, df, knots, n_iknots_mk, bk_expr, data, env, threads) {
  has_bk <- !is.null(bk_expr)
  if (!is.null(df) && is.null(knots)) {
    if (is.na(n_iknots_mk) || n_iknots_mk < 0L || has_bk) {
      return(NULL)
    }
    probs <- if (n_iknots_mk > 0L) {
      seq.int(from = 0, to = 1, length.out = n_iknots_mk + 2L)[-c(1L, n_iknots_mk + 2L)]
    } else {
      numeric(0)
    }
    rq <- .sm_glm_quantiles_cpp(x, probs, as.integer(threads))
    b_knots <- c(rq$min, rq$max)
    knots_out <- rq$quantiles
    if (!all(is.finite(b_knots)) || !(b_knots[2L] > b_knots[1L])) {
      return(NULL)
    }
    if (length(knots_out) && any(range(knots_out) %in% b_knots)) {
      return(NULL)
    }
    return(list(knots = knots_out, b_knots = b_knots, has_outside = FALSE))
  }
  if (!is.null(knots) && (!is.numeric(knots) || !all(is.finite(knots)))) {
    return(NULL)
  }
  knots_out <- as.numeric(knots %||% numeric(0))
  rq <- .sm_glm_quantiles_cpp(x, numeric(0), as.integer(threads))
  if (!is.finite(rq$min) || !is.finite(rq$max)) {
    return(NULL)
  }
  b_knots <- if (has_bk) {
    sort(as.numeric(eval(bk_expr, envir = data, enclos = env)))
  } else {
    c(rq$min, rq$max)
  }
  if (length(b_knots) != 2L || !all(is.finite(b_knots)) || !(b_knots[2L] > b_knots[1L])) {
    return(NULL)
  }
  if (length(knots_out) && any(knots_out <= b_knots[1L] | knots_out >= b_knots[2L])) {
    return(NULL)
  }
  list(
    knots = knots_out,
    b_knots = b_knots,
    has_outside = (rq$min < b_knots[1L]) || (rq$max > b_knots[2L])
  )
}

# The basis of a splines::ns() (`natural`) or splines::bs() call.
glm_fast_eval_spline <- function(expr, data, env, threads, natural) {
  mc <- tryCatch(
    match.call(if (natural) splines::ns else splines::bs, expr),
    error = function(e) NULL
  )
  if (is.null(mc) || is.null(mc$x)) {
    return(NULL)
  }
  x <- glm_eval_simple_arg(mc$x, data, env)
  if (!is.double(x) || !is.null(dim(x)) || !is.null(names(x)) || length(x) < 4096L || anyNA(x)) {
    return(NULL)
  }
  arg <- function(name) eval(mc[[name]], envir = data, enclos = env)
  degree <- as.integer(arg("degree") %||% 3L)
  if (is.na(degree) || degree < 1L) {
    return(NULL)
  }
  df <- arg("df")
  knots <- arg("knots")
  intercept <- isTRUE(arg("intercept"))
  # `df` counts the inner knots, the intercept and the degree. The boundary
  # conditions of a natural spline take two off its degree.
  inner_knots <- if (is.null(df)) {
    NA_integer_
  } else {
    as.integer(df) - intercept - if (natural) 1L else degree
  }
  kd <- glm_fast_spline_knots(x, df, knots, inner_knots, mc$Boundary.knots, data, env, threads)
  if (is.null(kd)) {
    return(NULL)
  }

  basis <- .sm_glm_spline_basis(
    x,
    kd$knots,
    kd$b_knots,
    degree,
    natural,
    intercept,
    kd$has_outside,
    as.integer(threads)
  )
  if (is.null(basis)) {
    return(NULL)
  }
  if (!natural && kd$has_outside && isTRUE(arg("warn.outside") %||% TRUE)) {
    warning(
      "some 'x' values beyond boundary knots may cause ill-conditioned bases",
      call. = FALSE
    )
  }
  dimnames(basis) <- list(NULL, as.character(seq_len(ncol(basis))))
  attr(basis, "degree") <- degree
  attr(basis, "knots") <- kd$knots
  attr(basis, "Boundary.knots") <- kd$b_knots
  attr(basis, "intercept") <- intercept
  class(basis) <- c(if (natural) "ns" else "bs", "basis", "matrix")
  basis
}
