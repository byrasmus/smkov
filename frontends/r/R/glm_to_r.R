# Convert fitted sm_glm / stats::glm / stats::lm objects into standalone,
# vectorised, IR-traceable R functions of (t, d, ...) for smkov's solver.
#
# Generated functions contain zero calls to predict(), model.matrix(), or
# splines::ns()/bs() at run time: orthogonal polynomials expand via their exact
# 3-term recurrence and B-splines / natural splines compile into exact
# piecewise Horner polynomials, so smkov's tracer automatically axis-splits
# them and lowers them to AVX2+FMA JIT and OpenCL FP64 GPU kernels.

#' Convert a fitted GLM into a standalone `smkov` R function
#'
#' Generates a self-contained, vectorised R function (typically of `(t, d, ...)`)
#' from an [sm_glm()], [stats::glm()], or [stats::lm()] object. The tracer can
#' split the generated function across time `t`, duration `d`, and individual
#' covariates and compile it for the CPU JIT and OpenCL FP64 kernels.
#'
#' Supports main effects, interactions (`:`, `*`, `^`), `I()`, `log()`,
#' `log1p()`, `exp()`, `sqrt()`, `abs()`, `pmax()`, `pmin()`, `scale()`,
#' `poly()` (raw and orthogonal), `splines::bs()`, `splines::ns()`, `cut()`,
#' `offset()`, factors (treatment and general contrast matrices), and all
#' standard and power link functions.
#' For `cut()` with explicit breakpoints, the generated function uses R's
#' interval order and preserves integer bin codes when `labels = FALSE`.
#' Natural splines extend linearly outside the boundary knots. B-splines
#' extend using the fitted basis's boundary polynomials.
#'
#' @param object A fitted [sm_glm()], [stats::glm()], or [stats::lm()] object.
#' @param t Optional name of the model variable mapped to solver calendar time
#'   `t` (for example `t = "calendar_time"`). If the model already uses a
#'   variable named `t`, it is mapped automatically.
#' @param d Optional name of the model variable mapped to solver duration `d`
#'   (for example `d = "dur"`). If the model already uses `d`, it is mapped
#'   automatically.
#' @param map Optional named list mapping model variable names to R formulas,
#'   expressions, or strings in terms of solver inputs, e.g.
#'   `list(age = ~ age + t)` or `list(d = "pmin(d, 5)")`.
#' @param constants Optional named list of scalar constants substituted into
#'   the model expressions (for example `list(exposure = 1)` to fix an
#'   `offset(log(exposure))` term at unit exposure).
#' @param type `"response"` (default, applies the inverse link function) or
#'   `"link"` (returns the linear predictor \eqn{\eta}).
#' @param offset Optional numeric scalar or expression added to the linear
#'   predictor (default `NULL` uses any formula `offset(...)` terms after
#'   substituting `constants`).
#' @param clamp_nonneg Logical; if `TRUE`, wraps the returned value in
#'   `pmax(..., 0)` (default `FALSE`).
#' @param factor_coding How factor comparisons are emitted: `"level"` (default,
#'   compares against character level names such as `sex == "M"`) or `"code"`
#'   (compares against 1-based integer factor codes such as `sex == 2`, which
#'   allows full IR/JIT/GPU compilation when passing numeric codes in `data`).
#'   When used inside [solve_model()] or [sm_prepare()], `smkov` validates
#'   fitted factor levels, integer codes (`1..nlevels`), and fitted `cut()`
#'   intervals for direct covariates before evaluating policy rates. This also
#'   applies to buckets that reuse a portfolio plan.
#'   Computed `cut()` inputs that fall outside the fitted intervals give
#'   missing values. During a projection, missing rates are rejected.
#' @param source Logical; if `TRUE`, returns the generated R function source
#'   code as a character string instead of a closure.
#' @return A standalone R function whose formal arguments declare its exact
#'   `(t, d, ...)` dependencies (with attribute `"sm_glm_source"` containing
#'   the source text), or a character string when `source = TRUE`.
#' @examples
#' set.seed(1)
#' train <- data.frame(
#'   age = runif(200, 30, 70),
#'   d = runif(200, 0, 5),
#'   exposure = runif(200, 0.5, 1.5)
#' )
#' rate <- 0.05 * exp(0.03 * (train$age - 45) - 0.25 * train$d)
#' train$events <- rpois(200, rate * train$exposure)
#' fit <- sm_glm(
#'   events ~ age + d + offset(log(exposure)),
#'   family = poisson(),
#'   data = train,
#'   threads = 1
#' )
#' haz <- glm_to_r(fit, map = list(age = ~ age + t), constants = list(exposure = 1))
#' haz(t = 1, d = c(0.5, 2), age = c(40, 55))
#' @export
glm_to_r <- function(
  object,
  t = NULL,
  d = NULL,
  map = NULL,
  constants = NULL,
  type = c("response", "link"),
  offset = NULL,
  clamp_nonneg = FALSE,
  factor_coding = c("level", "code"),
  source = FALSE
) {
  if (!inherits(object, c("sm_glm", "glm", "lm"))) {
    sm_abort("`object` must be an sm_glm, glm, or lm object.")
  }
  type <- match.arg(type)
  factor_coding <- match.arg(factor_coding)
  check_flag(clamp_nonneg, "`clamp_nonneg`")
  check_flag(source, "`source`")

  subs <- glm_to_r_build_subs(t, d, map, constants)
  tt <- stats::terms(object)
  coefs <- stats::coef(object)
  if (!length(coefs)) sm_abort("glm_to_r(): model has no coefficients.")
  coefs_clean <- stats::setNames(ifelse(is.na(coefs), 0.0, as.numeric(coefs)), names(coefs))

  emitted <- glm_to_r_emit_linear(object, tt, coefs_clean, subs, offset, factor_coding)
  link_name <- if (inherits(object, "glm")) glm_link_name(object$family) else "identity"
  final_expr <- if (identical(type, "response")) {
    glm_to_r_wrap_linkinv(emitted$eta_var, link_name)
  } else {
    emitted$eta_var
  }
  if (clamp_nonneg) final_expr <- paste0("pmax(", final_expr, ", 0)")

  vars <- unique(emitted$used_inputs)
  lead <- intersect(c("t", "d"), vars)
  formal_names <- c(lead, sort(setdiff(vars, lead)))
  fn_src <- paste0(
    "function(", paste(formal_names, collapse = ", "), ") {\n",
    paste0("  ", c(emitted$lines, final_expr), collapse = "\n"),
    "\n}"
  )
  if (source) return(fn_src)
  fn <- eval(parse(text = fn_src), envir = baseenv())
  environment(fn) <- asNamespace("stats")
  attr(fn, "sm_glm_source") <- fn_src
  if (length(emitted$domains)) attr(fn, "sm_glm_domains") <- emitted$domains
  fn
}

# ---- internal helpers for glm_to_r() ----------------------------------------

glm_fmt_num <- function(x) {
  if (!is.finite(x)) return(as.character(x))
  if (x == 0) return("0")
  s <- sprintf("%.17g", x)
  if (startsWith(s, "-")) paste0("(", s, ")") else s
}

glm_to_r_subst_expr <- function(expr, subs) {
  if (length(subs)) do.call(substitute, list(expr, subs)) else expr
}

glm_call_name <- function(expr) {
  if (!is.call(expr)) return("")
  h <- expr[[1L]]
  if (is.call(h) && length(h) == 3L && (identical(h[[1L]], quote(`::`)) || identical(h[[1L]], quote(`:::`)))) {
    return(as.character(h[[3L]]))
  }
  if (is.symbol(h)) as.character(h) else ""
}

glm_to_r_build_subs <- function(t, d, map, constants) {
  subs <- list()
  if (!is.null(t)) { check_name(t, "`t`"); subs[[t]] <- quote(t) }
  if (!is.null(d)) { check_name(d, "`d`"); subs[[d]] <- quote(d) }
  if (!is.null(map)) {
    if (!is.list(map) || is.null(names(map)) || any(!nzchar(names(map)))) {
      sm_abort("`map` must be a named list of formulas, expressions, or strings.")
    }
    for (nm in names(map)) {
      el <- map[[nm]]
      subs[[nm]] <- if (inherits(el, "formula")) {
        el[[length(el)]]
      } else if (is.character(el) && length(el) == 1L) {
        parse(text = el)[[1L]]
      } else if (is.call(el) || is.symbol(el) || is.numeric(el)) {
        el
      } else {
        sm_abort("`map[['", nm, "']]` must be a formula, call, symbol, or character string.")
      }
    }
  }
  if (!is.null(constants)) {
    if (!is.list(constants) || is.null(names(constants)) || any(!nzchar(names(constants)))) {
      sm_abort("`constants` must be a named list of scalar constants.")
    }
    for (nm in names(constants)) {
      v <- constants[[nm]]
      if (length(v) != 1L) sm_abort("`constants[['", nm, "']]` must be a scalar value.")
      subs[[nm]] <- v
    }
  }
  subs
}

glm_constant_offset <- function(value, label) {
  value <- unique(as.numeric(value))
  if (length(value) != 1L || !is.finite(value)) {
    sm_abort(
      "glm_to_r(): ", label,
      " must be one finite number, or an expression of the model's inputs such as ",
      "log(exposure). Pass the value to use for new data in `offset`."
    )
  }
  value
}

glm_to_r_emit_linear <- function(object, tt, coefs, subs, offset_override, factor_coding) {
  vars_call <- attr(tt, "variables")
  predvars <- attr(tt, "predvars") %||% vars_call
  var_exprs <- as.list(vars_call)[-1L]
  pred_exprs <- as.list(predvars)[-1L]
  var_names <- glm_terms_variable_names(tt, var_exprs)
  resp_idx <- attr(tt, "response")
  offset_idxs <- attr(tt, "offset")
  data_classes <- attr(tt, "dataClasses")
  xlevels <- object$xlevels
  contrasts_used <- object$contrasts
  fmat <- unname(attr(tt, "factors"))
  has_int <- as.integer(attr(tt, "intercept")) == 1L
  term_labels <- attr(tt, "term.labels")

  lines <- character(0)
  used_inputs <- character(0)
  domains <- list()
  valid <- character(0)
  emitter_frame <- environment() # nolint: object_usage_linter. Updated by new_tmp().
  tmp_id <- 0L
  new_tmp <- function(prefix = ".v") {
    emitter_frame$tmp_id <- tmp_id + 1L
    sprintf("%s%d", prefix, tmp_id)
  }

  var_emitted <- vector("list", length(var_exprs))
  active_vars <- if (length(fmat)) which(rowSums(fmat > 0L) > 0L) else integer(0)
  for (vi in setdiff(active_vars, c(resp_idx, offset_idxs))) {
    vn <- var_names[vi]
    dc <- if (!is.null(data_classes) && vn %in% names(data_classes)) data_classes[[vn]] else "numeric"
    em <- glm_to_r_emit_var(
      var_exprs[[vi]], pred_exprs[[vi]], vn, dc, xlevels,
      factor_coding, subs, new_tmp, environment(tt)
    )
    lines <- c(lines, em$lines)
    used_inputs <- c(used_inputs, em$inputs)
    valid <- c(valid, em$valid)
    if (!is.null(em$domain)) domains[[length(domains) + 1L]] <- em$domain
    var_emitted[[vi]] <- em
  }

  eta_terms <- character(0)
  col_pos <- 1L
  if (has_int) {
    if (coefs[1L] != 0) eta_terms <- c(eta_terms, sprintf("%.17g", coefs[1L]))
    col_pos <- 2L
  }

  used_full_ind <- has_int
  for (ti in seq_along(term_labels)) {
    fcol <- fmat[, ti]
    av <- which(fcol > 0L)
    codes_fmat <- fcol[av]
    part_exprs <- lapply(seq_along(av), function(m) {
      vi <- av[m]
      em <- var_emitted[[vi]]
      if (identical(em$kind, "factor")) {
        full_ind <- (length(av) == 1L && !used_full_ind) || (codes_fmat[m] == 2L)
        if (length(av) == 1L && full_ind) used_full_ind <<- TRUE
        glm_to_r_factor_cols(em, var_names[vi], contrasts_used, full_ind)
      } else {
        em$col_exprs
      }
    })
    cur_cols <- part_exprs[[1L]]
    if (length(part_exprs) > 1L) {
      for (m in 2L:length(part_exprs)) {
        cur_cols <- as.vector(outer(cur_cols, part_exprs[[m]], function(a, b) paste0("(", a, " * ", b, ")")))
      }
    }
    for (expr_j in cur_cols) {
      bj <- coefs[col_pos]
      col_pos <- col_pos + 1L
      if (!is.na(bj) && bj != 0) eta_terms <- c(eta_terms, paste0(glm_fmt_num(bj), " * ", expr_j))
    }
  }

  if (!is.null(offset_override)) {
    if (is.numeric(offset_override)) {
      val <- glm_constant_offset(offset_override, "`offset`")
      if (val != 0) eta_terms <- c(eta_terms, glm_fmt_num(val))
    } else {
      o_ex <- glm_to_r_subst_expr(if (is.character(offset_override)) parse(text = offset_override)[[1L]] else offset_override, subs)
      used_inputs <- c(used_inputs, all.vars(o_ex))
      eta_terms <- c(eta_terms, paste0("(", deparse1(o_ex), ")"))
    }
  } else if (length(offset_idxs)) {
    for (oi in offset_idxs) {
      raw_off <- var_exprs[[oi]]
      inner <- if (is.call(raw_off) && identical(raw_off[[1L]], quote(offset))) raw_off[[2L]] else raw_off
      sub_off <- glm_to_r_subst_expr(inner, subs)
      rem_vars <- all.vars(sub_off)
      if (!length(rem_vars)) {
        val <- glm_constant_offset(eval(sub_off, envir = baseenv()), paste0("The offset `", deparse1(inner), "`"))
        if (val != 0) eta_terms <- c(eta_terms, glm_fmt_num(val))
      } else {
        used_inputs <- c(used_inputs, rem_vars)
        eta_terms <- c(eta_terms, paste0("(", deparse1(sub_off), ")"))
      }
    }
  }

  eta_rhs <- if (length(eta_terms)) paste(eta_terms, collapse = " + ") else "0"
  if (length(valid)) {
    # Separate additive masks keep time and individual terms separable while
    # preserving the sign of a zero predictor via -0.
    eta_rhs <- paste(c(eta_rhs, sprintf("ifelse((%s), -0, 0 / 0)", valid)), collapse = " + ")
  }
  list(lines = c(lines, paste0(".eta <- ", eta_rhs)), eta_var = ".eta", used_inputs = used_inputs, domains = domains)
}

glm_to_r_emit_var <- function(orig_expr, pred_expr, var_name, data_class, xlevels, factor_coding, subs, new_tmp, terms_env) {
  head_nm <- glm_call_name(pred_expr)
  if (identical(head_nm, "cut")) {
    return(glm_to_r_emit_cut(pred_expr, xlevels[[var_name]], data_class, subs, new_tmp, terms_env))
  }
  if (data_class %in% c("factor", "ordered", "character") || var_name %in% names(xlevels)) {
    lvls <- xlevels[[var_name]]
    inner <- if (head_nm %in% c("factor", "as.factor", "ordered")) pred_expr[[2L]] else orig_expr
    sub_e <- glm_to_r_subst_expr(inner, subs)
    dom <- if (is.symbol(sub_e) && !(as.character(sub_e) %in% c("t", "d"))) {
      list(kind = factor_coding, var = as.character(sub_e), levels = lvls)
    }
    return(list(
      kind = "factor", var_expr = deparse1(sub_e), levels = lvls,
      factor_coding = factor_coding, was_logical = FALSE, domain = dom,
      lines = character(0), inputs = all.vars(sub_e)
    ))
  }
  if (identical(data_class, "logical")) {
    sub_e <- glm_to_r_subst_expr(orig_expr, subs)
    return(list(
      kind = "factor", var_expr = deparse1(sub_e), levels = c("FALSE", "TRUE"),
      factor_coding = factor_coding, was_logical = TRUE,
      lines = character(0), inputs = all.vars(sub_e)
    ))
  }
  if (identical(head_nm, "I")) {
    sub_e <- glm_to_r_subst_expr(orig_expr[[2L]], subs)
    vname <- new_tmp(".i")
    return(list(kind = "numeric", col_exprs = vname, lines = paste0(vname, " <- ", deparse1(sub_e)), inputs = all.vars(sub_e)))
  }
  if (identical(head_nm, "poly")) return(glm_to_r_emit_poly(pred_expr, subs, new_tmp))
  if (head_nm %in% c("ns", "bs")) return(glm_to_r_emit_spline(pred_expr, head_nm, subs, new_tmp))
  if (identical(head_nm, "scale")) {
    mc <- match.call(base::scale.default, pred_expr)
    x_sub <- glm_to_r_subst_expr(mc$x, subs)
    ctr <- if (!is.null(mc$center)) eval(mc$center, envir = baseenv()) else FALSE
    scl <- if (!is.null(mc$scale)) eval(mc$scale, envir = baseenv()) else FALSE
    expr_txt <- deparse1(x_sub)
    if (is.numeric(ctr) && length(ctr) == 1L) expr_txt <- paste0("(", expr_txt, " - ", glm_fmt_num(ctr), ")")
    if (is.numeric(scl) && length(scl) == 1L) expr_txt <- paste0("(", expr_txt, " / ", glm_fmt_num(scl), ")")
    vname <- new_tmp(".sc")
    return(list(kind = "numeric", col_exprs = vname, lines = paste0(vname, " <- ", expr_txt), inputs = all.vars(x_sub)))
  }
  sub_e <- glm_to_r_subst_expr(orig_expr, subs)
  if (is.symbol(sub_e)) {
    nm <- as.character(sub_e)
    return(list(kind = "numeric", col_exprs = nm, lines = character(0), inputs = nm))
  }
  vname <- new_tmp(".x")
  list(kind = "numeric", col_exprs = vname, lines = paste0(vname, " <- ", deparse1(sub_e)), inputs = all.vars(sub_e))
}

glm_to_r_cut_predicates <- function(x, bounds, right, include_lowest) {
  iv <- seq_len(length(bounds) - 1L)
  lo_op <- ifelse(!right | (include_lowest & iv == 1L), ">=", ">")
  hi_op <- ifelse(right | (include_lowest & iv == length(iv)), "<=", "<")
  sprintf("(%s %s %s) & (%s %s %s)", x, lo_op, bounds[iv], x, hi_op, bounds[iv + 1L])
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
    list(kind = "cut", var = as.character(x_sub), lo = breaks[1L], hi = breaks[length(breaks)], right = right, include_lowest = inc_low)
  }
  xv <- new_tmp(".cx")
  inputs <- all.vars(x_sub)
  bounds <- vapply(breaks, glm_fmt_num, "")
  lines <- paste0(xv, " <- ", deparse1(x_sub))
  predicates <- glm_to_r_cut_predicates(xv, bounds, right, inc_low)
  level_exprs <- sprintf("ifelse(%s, 1, 0)", predicates)
  if (identical(data_class, "numeric")) {
    code <- new_tmp(".bin")
    weighted <- paste(sprintf("%d * %s", seq_along(level_exprs), level_exprs), collapse = " + ")
    return(list(
      kind = "numeric", col_exprs = code, domain = dom,
      lines = c(lines, paste0(code, " <- ", weighted)), inputs = inputs, valid = paste0(code, " > 0")
    ))
  }
  unfitted <- integer()
  if (length(fitted_levels) != length(level_exprs)) {
    endpoints <- if (right) breaks[-1L] else breaks[-length(breaks)]
    bins <- cut(
      endpoints, breaks = breaks, labels = eval(mc$labels, envir = terms_env),
      right = right, include.lowest = inc_low, dig.lab = eval(mc$dig.lab %||% 3L, envir = terms_env)
    )
    groups <- factor(bins, levels = fitted_levels %||% levels(bins))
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
    level_exprs <- paste0("(", vapply(per_level, paste, "", collapse = " + ", USE.NAMES = FALSE), ")")
  }
  valid <- if (is.null(dom)) {
    if (length(unfitted)) {
      paste(sprintf("(%s)", predicates[-unfitted]), collapse = " | ")
    } else {
      glm_to_r_cut_predicates(xv, bounds[c(1L, length(bounds))], right, inc_low)
    }
  }
  list(
    kind = "factor", var_expr = xv, levels = fitted_levels, level_exprs = level_exprs,
    factor_coding = "expr", was_logical = FALSE, domain = dom, lines = lines, inputs = inputs, valid = valid
  )
}

glm_to_r_emit_poly <- function(pred_expr, subs, new_tmp) {
  mc <- match.call(stats::poly, pred_expr)
  x_sub <- glm_to_r_subst_expr(mc$x %||% pred_expr[[2L]], subs)
  raw_flag <- isTRUE(eval(mc$raw %||% FALSE, envir = baseenv()))
  coefs_p <- if (!is.null(mc$coefs)) eval(mc$coefs, envir = baseenv()) else NULL
  deg <- if (!is.null(coefs_p) && !is.null(coefs_p$alpha)) {
    length(coefs_p$alpha)
  } else if (!is.null(mc$degree)) {
    as.integer(eval(mc$degree, envir = baseenv()))
  } else if (length(pred_expr) >= 3L && (is.null(names(pred_expr)[3L]) || identical(names(pred_expr)[3L], ""))) {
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
  z_names <- c("1", character(deg))
  for (k in seq_len(deg)) {
    zk <- new_tmp(".pz")
    rhs <- if (k == 1L) {
      paste0(xv, " - ", glm_fmt_num(alpha[1L]))
    } else {
      paste0("(", xv, " - ", glm_fmt_num(alpha[k]), ") * ", z_names[k], " - ", glm_fmt_num(norm2[k + 1L] / norm2[k]), " * ", z_names[k - 1L])
    }
    pk <- new_tmp(".pp")
    lines <- c(lines, paste0(zk, " <- ", rhs), paste0(pk, " <- ", zk, " * ", glm_fmt_num(1 / sqrt(norm2[k + 2L]))))
    z_names[k + 1L] <- zk
    col_exprs[k] <- pk
  }
  list(kind = "matrix", col_exprs = col_exprs, lines = lines, inputs = all.vars(x_sub))
}

glm_to_r_emit_spline <- function(pred_expr, kind_nm, subs, new_tmp) {
  if (!requireNamespace("splines", quietly = TRUE)) {
    sm_abort("glm_to_r(): package `splines` is required to lower ", kind_nm, "() terms.")
  }
  natural <- kind_nm == "ns"
  mc <- match.call(if (natural) splines::ns else splines::bs, pred_expr)
  x_sub <- glm_to_r_subst_expr(mc$x, subs)
  poly <- .sm_glm_spline_polynomial(
    sort(as.numeric(eval(mc$knots, envir = baseenv()))),
    as.numeric(eval(mc$Boundary.knots, envir = baseenv())),
    as.integer(eval(mc$degree %||% 3L, envir = baseenv())),
    natural,
    isTRUE(eval(mc$intercept, envir = baseenv()))
  )
  horner <- function(coefs, u_txt) {
    acc <- glm_fmt_num(coefs[length(coefs)])
    for (k in rev(seq_len(length(coefs) - 1L))) acc <- paste0("(", acc, " * ", u_txt, " + ", glm_fmt_num(coefs[k]), ")")
    acc
  }
  xv <- new_tmp(".sx")
  lines <- paste0(xv, " <- ", deparse1(x_sub))
  n_piece <- length(poly$pivots)
  col_exprs <- character(ncol(poly$coefficients[[1L]]))
  shifted <- paste0("(", xv, " - ", vapply(poly$pivots, glm_fmt_num, ""), ")")
  for (col in seq_along(col_exprs)) {
    expr <- horner(poly$coefficients[[n_piece]][, col], shifted[n_piece])
    for (piece in seq.int(n_piece - 1L, 1L)) {
      op <- if (piece == n_piece - 1L) " <= " else " < "
      expr <- paste0("ifelse(", xv, op, glm_fmt_num(poly$breaks[piece]), ", ", horner(poly$coefficients[[piece]][, col], shifted[piece]), ", ", expr, ")")
    }
    col_exprs[col] <- new_tmp(".sp")
    lines <- c(lines, paste0(col_exprs[col], " <- ", expr))
  }
  list(kind = "matrix", col_exprs = col_exprs, lines = lines, inputs = all.vars(x_sub))
}

glm_to_r_factor_cols <- function(em, var_name, contrasts_used, full_indicator) {
  lvls <- em$levels
  n_lvl <- length(lvls)
  ve <- em$var_expr
  if (isTRUE(em$was_logical)) {
    return(if (full_indicator) c(paste0("ifelse(", ve, ", 0, 1)"), paste0("ifelse(", ve, ", 1, 0)")) else paste0("ifelse(", ve, ", 1, 0)"))
  }
  level_cmp <- function(k) {
    if (!is.null(em$level_exprs)) return(em$level_exprs[k])
    if (identical(em$factor_coding, "code")) paste0("ifelse(", ve, " == ", k, ", 1, 0)") else paste0("ifelse(", ve, " == ", deparse1(lvls[k]), ", 1, 0)")
  }
  if (full_indicator) return(vapply(seq_len(n_lvl), level_cmp, character(1)))
  c_mat <- glm_contrast_matrix(contrasts_used[[var_name]] %||% "contr.treatment", lvls, var_name)
  vapply(seq_len(ncol(c_mat)), function(j) {
    nz <- which(c_mat[, j] != 0)
    if (!length(nz)) return("0")
    terms_j <- vapply(nz, function(k) {
      w <- c_mat[k, j]
      cmp <- level_cmp(k)
      if (w == 1) cmp else paste0(glm_fmt_num(w), " * ", cmp)
    }, character(1))
    paste0("(", paste(terms_j, collapse = " + "), ")")
  }, character(1))
}

glm_to_r_wrap_linkinv <- function(eta, link_name) {
  link <- .sm_glm_parse_link(link_name)
  if (link$kind == "power" && link$power == 0) link$kind <- "log"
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

check_glm_domains <- function(domains, data, params) {
  for (dom in domains) {
    nm <- dom$var
    v <- if (nm %in% names(data)) data[[nm]] else if (nm %in% names(params)) params[[nm]] else next
    if (identical(dom$kind, "level")) {
      if (anyNA(v)) sm_abort("glm_to_r(): input '", nm, "' contains NA.")
      vals <- if (is.factor(v)) levels(v)[as.integer(v)] else as.character(v)
      bad <- setdiff(unique(vals), dom$levels)
      if (length(bad)) {
        sm_abort(
          "glm_to_r(): input '", nm, "' has unseen level(s): ",
          paste(sQuote(utils::head(bad, 5L)), collapse = ", "),
          ". Fitted levels: ", paste(sQuote(dom$levels), collapse = ", "), "."
        )
      }
    } else if (identical(dom$kind, "code")) {
      n_lvls <- length(dom$levels)
      if (!is.numeric(v) || anyNA(v) || any(v < 1 | v > n_lvls | v != floor(v))) {
        sm_abort(
          "glm_to_r(): factor code input '", nm, "' must contain whole numbers in 1..", n_lvls,
          " (matching fitted levels ", paste(sQuote(dom$levels), collapse = ", "), ")."
        )
      }
    } else if (identical(dom$kind, "cut")) {
      if (!is.numeric(v) || anyNA(v)) {
        sm_abort("glm_to_r(): cut() input '", nm, "' must be finite numeric values.")
      }
      lo_ok <- if (isTRUE(dom$right) && !isTRUE(dom$include_lowest)) all(v > dom$lo) else all(v >= dom$lo)
      hi_ok <- if (!isTRUE(dom$right) && !isTRUE(dom$include_lowest)) all(v < dom$hi) else all(v <= dom$hi)
      if (!lo_ok || !hi_ok) {
        sm_abort("glm_to_r(): cut() input '", nm, "' has values outside fitted breaks [", dom$lo, ", ", dom$hi, "].")
      }
      if (length(dom$unfitted_intervals) && any(.bincode(v, dom$breaks, dom$right, dom$include_lowest) %in% dom$unfitted_intervals)) {
        sm_abort(
          "glm_to_r(): input '", nm, "' falls in a `cut()` interval absent from the fitted data. ",
          "Use values in fitted intervals or refit with observations in that interval."
        )
      }
    }
  }
  invisible(NULL)
}
