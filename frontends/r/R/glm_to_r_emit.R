# Variable, basis (cut/poly/spline), factor, and link emitters for glm_to_r().

# Emit code for a single predictor variable (numeric, factor, poly, ns, bs, scale, cut, I).
glm_to_r_emit_var <- function(
  orig_expr,
  pred_expr,
  var_name,
  data_class,
  xlevels,
  factor_coding,
  subs,
  new_tmp,
  terms_env
) {
  head_nm <- glm_call_name(pred_expr)

  # ---- 0. cut(x, breaks, ...) -> pure IR-traceable interval indicators ----
  if (identical(head_nm, "cut")) {
    return(glm_to_r_emit_cut(
      pred_expr,
      xlevels[[var_name]],
      data_class,
      subs,
      new_tmp,
      terms_env
    ))
  }

  # ---- 1. Factor / character / logical ----
  if (data_class %in% c("factor", "ordered", "character") || var_name %in% names(xlevels)) {
    lvls <- xlevels[[var_name]]
    inner <- if (head_nm %in% c("factor", "as.factor", "ordered")) {
      pred_expr[[2L]]
    } else {
      orig_expr
    }
    sub_e <- glm_to_r_subst_expr(inner, subs)
    dom <- if (is.symbol(sub_e) && !(as.character(sub_e) %in% c("t", "d"))) {
      list(kind = factor_coding, var = as.character(sub_e), levels = lvls)
    }
    return(list(
      kind = "factor",
      var_expr = deparse1(sub_e),
      levels = lvls,
      factor_coding = factor_coding,
      was_logical = FALSE,
      domain = dom,
      lines = character(0),
      inputs = all.vars(sub_e)
    ))
  }
  if (identical(data_class, "logical")) {
    sub_e <- glm_to_r_subst_expr(orig_expr, subs)
    return(list(
      kind = "factor",
      var_expr = deparse1(sub_e),
      levels = c("FALSE", "TRUE"),
      factor_coding = factor_coding,
      was_logical = TRUE,
      lines = character(0),
      inputs = all.vars(sub_e)
    ))
  }

  # ---- 2. I(...) wrapper ----
  if (identical(head_nm, "I")) {
    sub_e <- glm_to_r_subst_expr(orig_expr[[2L]], subs)
    vname <- new_tmp(".i")
    return(list(
      kind = "numeric",
      col_exprs = vname,
      lines = paste0(vname, " <- ", deparse1(sub_e)),
      inputs = all.vars(sub_e)
    ))
  }

  # ---- 3. poly() (raw or orthogonal) ----
  if (identical(head_nm, "poly")) {
    return(glm_to_r_emit_poly(pred_expr, subs, new_tmp))
  }

  # ---- 4. splines::ns() and splines::bs() -> exact piecewise Horner ----
  if (head_nm %in% c("ns", "bs")) {
    return(glm_to_r_emit_spline(pred_expr, head_nm, subs, new_tmp))
  }

  # ---- 5. scale() ----
  if (identical(head_nm, "scale")) {
    mc <- match.call(base::scale.default, pred_expr)
    x_sub <- glm_to_r_subst_expr(mc$x, subs)
    ctr <- if (!is.null(mc$center)) {
      eval(mc$center, envir = baseenv())
    } else {
      FALSE
    }
    scl <- if (!is.null(mc$scale)) {
      eval(mc$scale, envir = baseenv())
    } else {
      FALSE
    }
    expr_txt <- deparse1(x_sub)
    if (is.numeric(ctr) && length(ctr) == 1L) {
      expr_txt <- paste0("(", expr_txt, " - ", glm_fmt_num(ctr), ")")
    }
    if (is.numeric(scl) && length(scl) == 1L) {
      expr_txt <- paste0("(", expr_txt, " / ", glm_fmt_num(scl), ")")
    }
    vname <- new_tmp(".sc")
    return(list(
      kind = "numeric",
      col_exprs = vname,
      lines = paste0(vname, " <- ", expr_txt),
      inputs = all.vars(x_sub)
    ))
  }

  # ---- 6. General scalar expression (x, log(x), sqrt(x), pmax(x, 0), ...) ----
  sub_e <- glm_to_r_subst_expr(orig_expr, subs)
  if (is.symbol(sub_e)) {
    return(list(
      kind = "numeric",
      col_exprs = as.character(sub_e),
      lines = character(0),
      inputs = as.character(sub_e)
    ))
  }
  vname <- new_tmp(".x")
  list(
    kind = "numeric",
    col_exprs = vname,
    lines = paste0(vname, " <- ", deparse1(sub_e)),
    inputs = all.vars(sub_e)
  )
}

glm_to_r_emit_cut <- function(pred_expr, fitted_levels, data_class, subs, new_tmp, terms_env) {
  mc <- match.call(base::cut.default, pred_expr)
  x_sub <- glm_to_r_subst_expr(mc$x, subs)
  breaks <- eval(mc$breaks, envir = baseenv())
  if (!is.numeric(breaks) || length(breaks) < 2L || anyNA(breaks) || anyDuplicated(breaks) > 0L) {
    sm_abort("glm_to_r(): `cut()` needs a vector of at least two distinct numeric breaks.")
  }
  breaks <- sort(as.double(breaks))
  right <- isTRUE(eval(mc$right %||% TRUE, envir = terms_env))
  inc_low <- isTRUE(eval(mc$include.lowest %||% FALSE, envir = terms_env))
  dom <- if (is.symbol(x_sub) && !(as.character(x_sub) %in% c("t", "d"))) {
    list(
      kind = "cut",
      var = as.character(x_sub),
      lo = breaks[1L],
      hi = breaks[length(breaks)],
      right = right,
      include_lowest = inc_low
    )
  }
  xv <- new_tmp(".cx")
  inputs <- all.vars(x_sub)
  bounds <- vapply(breaks, glm_fmt_num, "")
  lines <- paste0(xv, " <- ", deparse1(x_sub))
  predicates <- glm_to_r_cut_predicates(xv, bounds, right, inc_low)
  level_exprs <- sprintf("ifelse(%s, 1, 0)", predicates)
  if (identical(data_class, "numeric")) {
    code <- new_tmp(".bin")
    # Exactly one interval contributes its code. Zero means no interval matched.
    weighted <- paste(sprintf("%d * %s", seq_along(level_exprs), level_exprs), collapse = " + ")
    return(list(
      kind = "numeric",
      col_exprs = code,
      domain = dom,
      lines = c(lines, paste0(code, " <- ", weighted)),
      inputs = inputs,
      valid = paste0(code, " > 0")
    ))
  }

  unfitted <- integer()
  if (length(fitted_levels) != length(level_exprs)) {
    groups <- glm_to_r_cut_groups(mc, fitted_levels, breaks, right, inc_low, terms_env)
    fitted_levels <- levels(groups)
    unfitted <- which(is.na(groups))
    if (!is.null(dom) && length(unfitted)) {
      dom$breaks <- breaks
      dom$unfitted_intervals <- unfitted
    }
    per_level <- split(level_exprs, groups)
    if (any(lengths(per_level) == 0L)) {
      sm_abort("glm_to_r(): `cut()` labels must match the fitted levels. Use the original labels.")
    }
    level_exprs <- vapply(per_level, paste, "", collapse = " + ", USE.NAMES = FALSE)
    level_exprs <- paste0("(", level_exprs, ")")
  }
  valid <- if (is.null(dom)) {
    # Computed variables can leave the fitted intervals during the projection.
    if (length(unfitted)) {
      paste(sprintf("(%s)", predicates[-unfitted]), collapse = " | ")
    } else {
      glm_to_r_cut_predicates(xv, bounds[c(1L, length(bounds))], right, inc_low)
    }
  }
  list(
    kind = "factor",
    var_expr = xv,
    levels = fitted_levels,
    level_exprs = level_exprs,
    factor_coding = "expr",
    was_logical = FALSE,
    domain = dom,
    lines = lines,
    inputs = inputs,
    valid = valid
  )
}

# A label can cover several intervals, and fitting can drop unused levels.
glm_to_r_cut_groups <- function(call, fitted_levels, breaks, right, include_lowest, terms_env) {
  endpoints <- if (right) breaks[-1L] else breaks[-length(breaks)]
  bins <- cut(
    endpoints,
    breaks = breaks,
    labels = eval(call$labels, envir = terms_env),
    right = right,
    include.lowest = include_lowest,
    dig.lab = eval(call$dig.lab %||% 3L, envir = terms_env)
  )
  factor(bins, levels = fitted_levels %||% levels(bins))
}

glm_to_r_cut_predicates <- function(x, bounds, right, include_lowest) {
  intervals <- seq_len(length(bounds) - 1L)
  lower_op <- ifelse(!right | (include_lowest & intervals == 1L), ">=", ">")
  upper_op <- ifelse(right | (include_lowest & intervals == length(intervals)), "<=", "<")
  sprintf(
    "(%s %s %s) & (%s %s %s)",
    x,
    lower_op,
    bounds[intervals],
    x,
    upper_op,
    bounds[intervals + 1L]
  )
}

glm_call_name <- function(expr) {
  if (!is.call(expr)) {
    return("")
  }
  h <- expr[[1L]]
  if (
    is.call(h) &&
      length(h) == 3L &&
      (identical(h[[1L]], quote(`::`)) || identical(h[[1L]], quote(`:::`)))
  ) {
    return(as.character(h[[3L]]))
  }
  if (is.symbol(h)) {
    as.character(h)
  } else {
    ""
  }
}

# Exact poly() emission: raw powers or 3-term orthogonal recurrence from predvars.
glm_to_r_emit_poly <- function(pred_expr, subs, new_tmp) {
  mc <- match.call(stats::poly, pred_expr)
  x_arg <- if (!is.null(mc$x)) {
    mc$x
  } else {
    pred_expr[[2L]]
  }
  x_sub <- glm_to_r_subst_expr(x_arg, subs)
  raw_flag <- isTRUE(eval(mc$raw %||% FALSE, envir = baseenv()))
  coefs_p <- if (!is.null(mc$coefs)) {
    eval(mc$coefs, envir = baseenv())
  } else {
    NULL
  }
  deg <- if (!is.null(coefs_p) && !is.null(coefs_p$alpha)) {
    length(coefs_p$alpha)
  } else if (!is.null(mc$degree)) {
    as.integer(eval(mc$degree, envir = baseenv()))
  } else if (
    length(pred_expr) >= 3L && is.null(names(pred_expr)[3L]) || identical(names(pred_expr)[3L], "")
  ) {
    as.integer(eval(pred_expr[[3L]], envir = baseenv()))
  } else {
    1L
  }

  xv <- new_tmp(".px")
  lines <- paste0(xv, " <- ", deparse1(x_sub))
  col_exprs <- character(deg)

  if (raw_flag) {
    col_exprs[1L] <- xv
    for (k in seq_len(deg)[-1L]) {
      pk <- new_tmp(".p")
      lines <- c(lines, paste0(pk, " <- ", col_exprs[k - 1L], " * ", xv))
      col_exprs[k] <- pk
    }
    return(list(kind = "matrix", col_exprs = col_exprs, lines = lines, inputs = all.vars(x_sub)))
  }

  alpha <- as.numeric(coefs_p$alpha)
  norm2 <- as.numeric(coefs_p$norm2)

  # Z[, 1] = 1, Z[, 2] = x - alpha[1],
  # Z[, k+1] = (x - alpha[k]) * Z[, k] - (norm2[k+1] / norm2[k]) * Z[, k-1]
  # P[, k] = Z[, k+1] / sqrt(norm2[k+2])
  z_names <- character(deg + 1L)
  z_names[1L] <- "1"
  z1 <- new_tmp(".pz")
  lines <- c(lines, paste0(z1, " <- ", xv, " - ", glm_fmt_num(alpha[1L])))
  z_names[2L] <- z1
  p1 <- new_tmp(".pp")
  lines <- c(lines, paste0(p1, " <- ", z1, " * ", glm_fmt_num(1 / sqrt(norm2[3L]))))
  col_exprs[1L] <- p1

  if (deg >= 2L) {
    for (k in 2L:deg) {
      zk <- new_tmp(".pz")
      ratio <- norm2[k + 1L] / norm2[k]
      lines <- c(
        lines,
        paste0(
          zk,
          " <- (",
          xv,
          " - ",
          glm_fmt_num(alpha[k]),
          ") * ",
          z_names[k],
          " - ",
          glm_fmt_num(ratio),
          " * ",
          z_names[k - 1L]
        )
      )
      z_names[k + 1L] <- zk
      pk <- new_tmp(".pp")
      lines <- c(lines, paste0(pk, " <- ", zk, " * ", glm_fmt_num(1 / sqrt(norm2[k + 2L]))))
      col_exprs[k] <- pk
    }
  }
  list(kind = "matrix", col_exprs = col_exprs, lines = lines, inputs = all.vars(x_sub))
}

# Translate the fitted spline call, then emit the core's polynomial pieces as R.
glm_to_r_emit_spline <- function(pred_expr, kind_nm, subs, new_tmp) {
  if (!requireNamespace("splines", quietly = TRUE)) {
    sm_abort("glm_to_r(): package `splines` is required to lower ", kind_nm, "() terms.")
  }
  natural <- kind_nm == "ns"
  fn_sp <- if (natural) {
    splines::ns
  } else {
    splines::bs
  }
  mc <- match.call(fn_sp, pred_expr)
  x_sub <- glm_to_r_subst_expr(mc$x, subs)
  poly <- .sm_glm_spline_polynomial(
    sort(as.numeric(eval(mc$knots, envir = baseenv()))),
    as.numeric(eval(mc$Boundary.knots, envir = baseenv())),
    as.integer(eval(mc$degree %||% 3L, envir = baseenv())),
    natural,
    isTRUE(eval(mc$intercept, envir = baseenv()))
  )

  xv <- new_tmp(".sx")
  lines <- paste0(xv, " <- ", deparse1(x_sub))
  n_piece <- length(poly$pivots)
  col_exprs <- character(ncol(poly$coefficients[[1L]]))
  shifted <- paste0("(", xv, " - ", vapply(poly$pivots, glm_fmt_num, ""), ")")
  for (col in seq_along(col_exprs)) {
    expr <- glm_horner_expr(poly$coefficients[[n_piece]][, col], shifted[n_piece])
    for (piece in seq.int(n_piece - 1L, 1L)) {
      op <- if (piece == n_piece - 1L) {
        " <= "
      } else {
        " < "
      }
      bound <- glm_fmt_num(poly$breaks[piece])
      value <- glm_horner_expr(poly$coefficients[[piece]][, col], shifted[piece])
      expr <- paste0("ifelse(", xv, op, bound, ", ", value, ", ", expr, ")")
    }
    col_exprs[col] <- new_tmp(".sp")
    lines <- c(lines, paste0(col_exprs[col], " <- ", expr))
  }
  list(kind = "matrix", col_exprs = col_exprs, lines = lines, inputs = all.vars(x_sub))
}

glm_horner_expr <- function(coefs, u_txt) {
  d <- length(coefs)
  acc <- glm_fmt_num(coefs[d])
  if (d >= 2L) {
    for (k in rev(seq_len(d - 1L))) {
      acc <- paste0("(", acc, " * ", u_txt, " + ", glm_fmt_num(coefs[k]), ")")
    }
  }
  acc
}

# Emit indicator/contrast column expressions for a factor variable.
glm_to_r_factor_cols <- function(em, var_name, contrasts_used, full_indicator) {
  lvls <- em$levels
  n_lvl <- length(lvls)
  ve <- em$var_expr

  if (isTRUE(em$was_logical)) {
    if (full_indicator) {
      return(c(paste0("ifelse(", ve, ", 0, 1)"), paste0("ifelse(", ve, ", 1, 0)")))
    }
    return(paste0("ifelse(", ve, ", 1, 0)"))
  }

  level_cmp <- function(k) {
    if (!is.null(em$level_exprs)) {
      return(em$level_exprs[k])
    }
    if (identical(em$factor_coding, "code")) {
      paste0("ifelse(", ve, " == ", k, ", 1, 0)")
    } else {
      paste0("ifelse(", ve, " == ", deparse1(lvls[k]), ", 1, 0)")
    }
  }

  if (full_indicator) {
    return(vapply(seq_len(n_lvl), level_cmp, character(1)))
  }

  c_mat <- glm_contrast_matrix(contrasts_used[[var_name]] %||% "contr.treatment", lvls, var_name)
  nc <- ncol(c_mat)
  out <- character(nc)
  for (j in seq_len(nc)) {
    terms_j <- character(0)
    for (k in seq_len(n_lvl)) {
      w <- c_mat[k, j]
      if (w == 0) {
        next
      }
      cmp <- level_cmp(k)
      terms_j <- c(
        terms_j,
        if (w == 1) {
          cmp
        } else {
          paste0(glm_fmt_num(w), " * ", cmp)
        }
      )
    }
    out[j] <- if (length(terms_j)) {
      paste0("(", paste(terms_j, collapse = " + "), ")")
    } else {
      "0"
    }
  }
  out
}

# The inverse link of the linear predictor `eta` as R code.
glm_to_r_wrap_linkinv <- function(eta, link_name) {
  link <- .sm_glm_parse_link(link_name)
  if (link$kind == "power" && link$power == 0) {
    link$kind <- "log"
  }
  switch(
    link$kind,
    identity = eta,
    log = paste0("exp(", eta, ")"),
    logit = paste0("plogis(", eta, ")"),
    probit = paste0("pnorm(", eta, ")"),
    cauchit = paste0("0.5 + atan(", eta, ") / pi"),
    cloglog = paste0("-expm1(-exp(", eta, "))"),
    inverse = paste0("1 / ", eta),
    sqrt = paste0(eta, " * ", eta),
    "1/mu^2" = paste0("1 / sqrt(", eta, ")"),
    power = paste0("(", eta, ")^", glm_fmt_num(1 / link$power)),
    sm_abort("internal: no inverse for link kind '", link$kind, "'.")
  )
}
