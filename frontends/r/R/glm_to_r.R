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

  # Normalise variable rewrite rules from `t`, `d`, `map`, and `constants`.
  subs <- glm_to_r_build_subs(t, d, map, constants)

  tt <- stats::terms(object)
  coefs <- stats::coef(object)
  if (is.null(coefs) || !length(coefs)) {
    sm_abort("glm_to_r(): model has no coefficients.")
  }
  coefs_clean <- ifelse(is.na(coefs), 0.0, as.numeric(coefs))
  names(coefs_clean) <- names(coefs)

  # Build per-variable code expressions and per-column basis code.
  emitted <- glm_to_r_emit_linear(
    object = object,
    tt = tt,
    coefs = coefs_clean,
    subs = subs,
    offset_override = offset,
    factor_coding = factor_coding
  )

  # Wrap with inverse link when type == "response".
  link_name <- if (inherits(object, "glm")) {
    glm_link_name(object$family)
  } else {
    "identity"
  }
  final_expr <- if (identical(type, "response")) {
    glm_to_r_wrap_linkinv(emitted$eta_var, link_name)
  } else {
    emitted$eta_var
  }
  if (clamp_nonneg) {
    final_expr <- paste0("pmax(", final_expr, ", 0)")
  }
  # Order formal arguments cleanly: t, d, then remaining variables alphabetically.
  formal_names <- glm_to_r_order_formals(emitted$used_inputs)

  body_lines <- c(emitted$lines, final_expr)
  fn_src <- paste0(
    "function(",
    paste(formal_names, collapse = ", "),
    ") {\n",
    paste0("  ", body_lines, collapse = "\n"),
    "\n}"
  )

  if (source) {
    return(fn_src)
  }
  fn <- eval(parse(text = fn_src), envir = baseenv())
  environment(fn) <- asNamespace("stats")
  attr(fn, "sm_glm_source") <- fn_src
  if (length(emitted$domains)) {
    attr(fn, "sm_glm_domains") <- emitted$domains
  }
  fn
}

# ---- internal helpers for glm_to_r() ----------------------------------------

glm_fmt_num <- function(x) {
  if (!is.finite(x)) {
    return(as.character(x))
  }
  if (x == 0) {
    return("0")
  }
  s <- sprintf("%.17g", x)
  if (startsWith(s, "-")) {
    paste0("(", s, ")")
  } else {
    s
  }
}

glm_to_r_build_subs <- function(t, d, map, constants) {
  subs <- list()
  if (!is.null(t)) {
    check_name(t, "`t`")
    subs[[t]] <- quote(t)
  }
  if (!is.null(d)) {
    check_name(d, "`d`")
    subs[[d]] <- quote(d)
  }
  if (!is.null(map)) {
    if (!is.list(map) || is.null(names(map)) || any(!nzchar(names(map)))) {
      sm_abort("`map` must be a named list of formulas, expressions, or strings.")
    }
    for (nm in names(map)) {
      el <- map[[nm]]
      if (inherits(el, "formula")) {
        subs[[nm]] <- el[[length(el)]]
      } else if (is.character(el) && length(el) == 1L) {
        subs[[nm]] <- parse(text = el)[[1L]]
      } else if (is.call(el) || is.symbol(el) || is.numeric(el)) {
        subs[[nm]] <- el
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
      if (length(v) != 1L) {
        sm_abort("`constants[['", nm, "']]` must be a scalar value.")
      }
      subs[[nm]] <- v
    }
  }
  subs
}

# Substitute mapped variables and constants into an R language object.
glm_to_r_subst_expr <- function(expr, subs) {
  if (!length(subs)) {
    return(expr)
  }
  do.call(substitute, list(expr, subs))
}

glm_to_r_order_formals <- function(vars) {
  vars <- unique(vars)
  lead <- intersect(c("t", "d"), vars)
  rest <- sort(setdiff(vars, lead))
  c(lead, rest)
}

# The one number that a constant offset adds to every linear predictor. An offset
# that differs between the rows of the fit belongs to those rows only.
glm_constant_offset <- function(value, label) {
  value <- unique(as.numeric(value))
  if (length(value) != 1L || !is.finite(value)) {
    sm_abort(
      "glm_to_r(): ",
      label,
      " must be one finite number, or an expression of the model's inputs such as ",
      "log(exposure). Pass the value to use for new data in `offset`."
    )
  }
  value
}

# Extract per-variable basis columns as R expression strings, then combine
# across terms and interactions into linear predictor `eta`.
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

  # Emit per-variable helper assignments for predictors actually referenced in terms.
  var_emitted <- vector("list", length(var_exprs))
  active_vars <- if (length(fmat)) {
    which(rowSums(fmat > 0L) > 0L)
  } else {
    integer(0)
  }
  used_vars <- setdiff(active_vars, c(resp_idx, offset_idxs))

  for (vi in used_vars) {
    vn <- var_names[vi]
    p_expr <- pred_exprs[[vi]]
    o_expr <- var_exprs[[vi]]
    dc <- if (!is.null(data_classes) && vn %in% names(data_classes)) {
      data_classes[[vn]]
    } else {
      "numeric"
    }
    em <- glm_to_r_emit_var(
      orig_expr = o_expr,
      pred_expr = p_expr,
      var_name = vn,
      data_class = dc,
      xlevels = xlevels,
      factor_coding = factor_coding,
      subs = subs,
      new_tmp = new_tmp,
      terms_env = environment(tt)
    )
    lines <- c(lines, em$lines)
    used_inputs <- c(used_inputs, em$inputs)
    valid <- c(valid, em$valid)
    if (!is.null(em$domain)) {
      domains[[length(domains) + 1L]] <- em$domain
    }
    var_emitted[[vi]] <- em
  }

  # Walk columns in exact Wilkinson-Rogers order matching names(coefs).
  eta_terms <- character(0)
  col_pos <- 1L
  if (has_int) {
    b0 <- coefs[col_pos]
    if (b0 != 0) {
      eta_terms <- c(eta_terms, sprintf("%.17g", b0))
    }
    col_pos <- col_pos + 1L
  }

  used_full_ind <- has_int
  for (ti in seq_along(term_labels)) {
    fcol <- fmat[, ti]
    active_vars <- which(fcol > 0L)
    codes_fmat <- fcol[active_vars]

    # Build basis expression list for each variable in this term.
    part_exprs <- vector("list", length(active_vars))
    for (m in seq_along(active_vars)) {
      vi <- active_vars[m]
      vn <- var_names[vi]
      em <- var_emitted[[vi]]
      if (identical(em$kind, "factor")) {
        full_ind <- (length(active_vars) == 1L && !used_full_ind) || (codes_fmat[m] == 2L)
        if (length(active_vars) == 1L && full_ind) {
          used_full_ind <- TRUE
        }
        part_exprs[[m]] <- glm_to_r_factor_cols(
          em = em,
          var_name = vn,
          contrasts_used = contrasts_used,
          full_indicator = full_ind
        )
      } else {
        part_exprs[[m]] <- em$col_exprs
      }
    }

    # Combine interaction columns in exact R order (first varies fastest).
    cur_cols <- part_exprs[[1L]]
    if (length(part_exprs) > 1L) {
      for (m in 2L:length(part_exprs)) {
        nxt <- part_exprs[[m]]
        out_c <- character(length(cur_cols) * length(nxt))
        pos <- 1L
        for (j2 in seq_along(nxt)) {
          for (j1 in seq_along(cur_cols)) {
            out_c[pos] <- paste0("(", cur_cols[j1], " * ", nxt[j2], ")")
            pos <- pos + 1L
          }
        }
        cur_cols <- out_c
      }
    }

    for (j in seq_along(cur_cols)) {
      bj <- coefs[col_pos]
      col_pos <- col_pos + 1L
      if (!is.na(bj) && bj != 0) {
        eta_terms <- c(eta_terms, paste0(glm_fmt_num(bj), " * ", cur_cols[j]))
      }
    }
  }

  # Handle offset terms (explicit override or formula offset(...)).
  if (!is.null(offset_override)) {
    if (is.numeric(offset_override)) {
      offset_override <- glm_constant_offset(offset_override, "`offset`")
      if (offset_override != 0) {
        eta_terms <- c(eta_terms, glm_fmt_num(offset_override))
      }
    } else {
      o_ex <- if (is.character(offset_override)) {
        parse(text = offset_override)[[1L]]
      } else {
        offset_override
      }
      o_ex <- glm_to_r_subst_expr(o_ex, subs)
      used_inputs <- c(used_inputs, all.vars(o_ex))
      eta_terms <- c(eta_terms, paste0("(", deparse1(o_ex), ")"))
    }
  } else if (length(offset_idxs)) {
    for (oi in offset_idxs) {
      raw_off <- var_exprs[[oi]]
      inner <- if (is.call(raw_off) && identical(raw_off[[1L]], quote(offset))) {
        raw_off[[2L]]
      } else {
        raw_off
      }
      sub_off <- glm_to_r_subst_expr(inner, subs)
      rem_vars <- all.vars(sub_off)
      if (!length(rem_vars)) {
        val <- glm_constant_offset(
          eval(sub_off, envir = baseenv()),
          paste0("The offset `", deparse1(inner), "`")
        )
        if (val != 0) {
          eta_terms <- c(eta_terms, glm_fmt_num(val))
        }
      } else {
        used_inputs <- c(used_inputs, rem_vars)
        eta_terms <- c(eta_terms, paste0("(", deparse1(sub_off), ")"))
      }
    }
  }

  eta_rhs <- if (length(eta_terms)) {
    paste(eta_terms, collapse = " + ")
  } else {
    "0"
  }
  if (length(valid)) {
    # Separate additive masks keep time and individual terms separable. The
    # valid mask adds negative zero to preserve the sign of a zero predictor.
    masks <- sprintf("ifelse((%s), -0, 0 / 0)", valid)
    eta_rhs <- paste(c(eta_rhs, masks), collapse = " + ")
  }
  lines <- c(lines, paste0(".eta <- ", eta_rhs))
  list(lines = lines, eta_var = ".eta", used_inputs = used_inputs, domains = domains)
}

# Collect glm_to_r() domain metadata from every spec in a planned model IR.
glm_collect_domains <- function(ir) {
  out <- list()
  ir_map_roots(ir, function(spec) {
    out <<- c(out, spec$glm_domains)
    spec
  })
  out
}

# Validate glm_to_r() factor levels, integer codes, and cut() break bounds
# before evaluating a solve or portfolio bucket.
check_glm_domains <- function(domains, data, params) {
  for (dom in domains) {
    nm <- dom$var
    v <- if (nm %in% names(data)) {
      data[[nm]]
    } else if (nm %in% names(params)) {
      params[[nm]]
    } else {
      next
    }
    if (identical(dom$kind, "level")) {
      if (anyNA(v)) {
        sm_abort("glm_to_r(): input '", nm, "' contains NA.")
      }
      vals <- if (is.factor(v)) levels(v)[as.integer(v)] else as.character(v)
      bad <- setdiff(unique(vals), dom$levels)
      if (length(bad)) {
        sm_abort(
          "glm_to_r(): input '",
          nm,
          "' has unseen level(s): ",
          paste(sQuote(utils::head(bad, 5L)), collapse = ", "),
          ". Fitted levels: ",
          paste(sQuote(dom$levels), collapse = ", "),
          "."
        )
      }
    } else if (identical(dom$kind, "code")) {
      n_lvls <- length(dom$levels)
      if (!is.numeric(v) || anyNA(v) || any(v < 1 | v > n_lvls | v != floor(v))) {
        sm_abort(
          "glm_to_r(): factor code input '",
          nm,
          "' must contain whole numbers in 1..",
          n_lvls,
          " (matching fitted levels ",
          paste(sQuote(dom$levels), collapse = ", "),
          ")."
        )
      }
    } else if (identical(dom$kind, "cut")) {
      check_glm_cut_domain(dom, v)
    }
  }
  invisible(NULL)
}

check_glm_cut_domain <- function(domain, values) {
  if (!is.numeric(values) || anyNA(values)) {
    sm_abort("glm_to_r(): cut() input '", domain$var, "' must be finite numeric values.")
  }
  lo_ok <- if (isTRUE(domain$right) && !isTRUE(domain$include_lowest)) {
    all(values > domain$lo)
  } else {
    all(values >= domain$lo)
  }
  hi_ok <- if (!isTRUE(domain$right) && !isTRUE(domain$include_lowest)) {
    all(values < domain$hi)
  } else {
    all(values <= domain$hi)
  }
  if (!lo_ok || !hi_ok) {
    sm_abort(
      "glm_to_r(): cut() input '",
      domain$var,
      "' has values outside fitted breaks [",
      domain$lo,
      ", ",
      domain$hi,
      "]."
    )
  }
  if (!length(domain$unfitted_intervals)) {
    return(invisible(NULL))
  }
  intervals <- .bincode(
    values,
    breaks = domain$breaks,
    right = domain$right,
    include.lowest = domain$include_lowest
  )
  if (any(intervals %in% domain$unfitted_intervals)) {
    sm_abort(
      "glm_to_r(): input '",
      domain$var,
      "' falls in a `cut()` interval absent from the fitted data. ",
      "Use values in fitted intervals or refit with observations in that interval."
    )
  }
}
