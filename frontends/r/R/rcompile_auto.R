# ---- plain R functions & solve-time tracing ---------------------------------
#
# An intensity, payment or weight given as a plain R function is treated like
# an sm_r() function when it can be translated: split by input axes, with parts
# that read more than one kind of input compiled via the expression IR.
# exp() of a sum is not split here (unlike sm_r()).

auto_r_enabled <- function() {
  v <- getOption("smkov.auto_r", TRUE)
  if (!is.logical(v) || length(v) != 1L || is.na(v)) {
    sm_abort("options(smkov.auto_r = ) must be TRUE or FALSE.")
  }
  v
}

r_auto <- function(fn, label, table_only = FALSE, field_keys = NULL) {
  kinds <- nchar(r_names_key(names(formals(fn)), field_keys))
  if (kinds == 0L) return(NULL)
  translated <- r_auto_cached(fn, axis = kinds == 1L, field_keys = field_keys)
  spec <- translated$spec
  if (is.null(spec)) {
    if (is.null(translated$trace_failure) && is.null(translated$unused) && is.null(translated$rc)) return(NULL)
    leaf <- new_leaf(fn = fn, label = label, rc = translated$rc)
    leaf$trace_failure <- translated$trace_failure
    leaf$unused <- translated$unused
    if (!is.null(translated$rc)) leaf$auto <- TRUE
    return(spec_of_leaf(leaf))
  }
  spec$terms <- lapply(spec$terms, function(term) lapply(term, function(leaf) { leaf$label <- label; leaf }))
  spec
}

r_auto_cached <- function(fn, axis = FALSE, field_keys = NULL) {
  reg <- .sm_env$auto_r; fm <- formals(fn); b <- body(fn); env <- environment(fn)
  stale <- integer()
  for (i in seq_along(reg)) {
    hit <- reg[[i]]
    if (!identical(hit$body, b) || !identical(hit$formals, fm) || !identical(hit$axis, axis) || !identical(hit$field_keys, field_keys)) next
    if (identical(hit$env, env)) {
      if (is.null(hit$spec) || r_auto_fits(hit$needs, env)) return(hit)
      stale <- c(stale, i)
    } else if (!is.null(hit$spec) && r_auto_fits(hit$needs, env)) {
      return(list(spec = r_auto_instance(hit$spec, env)))
    }
  }
  out <- if (axis) r_auto_axis(fn, field_keys = field_keys) else r_auto_translate(fn, field_keys = field_keys)
  keep <- utils::tail(setdiff(seq_along(reg), stale), 255L)
  .sm_env$auto_r <- c(reg[keep], list(c(list(body = b, formals = fm, env = env, axis = axis, field_keys = field_keys), out)))
  out
}

r_auto_instance <- function(spec, env) {
  spec$terms <- lapply(spec$terms, function(term) {
    lapply(term, function(leaf) {
      leaf$uid <- new_identity()
      if (!is.null(leaf$fn)) environment(leaf$fn) <- env
      leaf
    })
  })
  spec
}

r_auto_fits <- function(needs, env) {
  for (nm in needs$calls) if (!calls_expected_function(nm, env)) return(FALSE)
  r_consts_fit(needs$consts, env) && r_static_fits(needs, env)
}

r_static_fits <- function(obj, env, params = NULL) {
  if (is.null(obj)) return(TRUE)
  for (nm in names(obj$static_ext)) {
    v <- tryCatch(r_const_value(nm, env), error = function(e) NULL)
    if (is.null(v) || !identical(as.double(v), as.double(obj$static_ext[[nm]]), num.eq = FALSE)) return(FALSE)
  }
  for (nm in names(obj$static_params)) {
    if (is.null(params) || !nm %in% names(params)) return(FALSE)
    v <- params[[nm]]
    if (!(is.numeric(v) || is.logical(v)) || !identical(as.double(v), as.double(obj$static_params[[nm]]), num.eq = FALSE)) return(FALSE)
  }
  TRUE
}

r_consts_fit <- function(consts, env) {
  for (nm in names(consts)) {
    if (startsWith(nm, "__sm_tbl_")) next
    cst <- consts[[nm]]
    v <- tryCatch(r_const_value(nm, env, allow_array = isTRUE(cst$table)), error = function(e) NULL)
    if (is.null(v) || (cst$plain && length(v) != 1L) || cst$index > length(v) ||
        (!is.null(cst$length) && cst$length != length(v))) return(FALSE)
  }
  TRUE
}

r_unused_fits <- function(unused, fn, args, data, params) {
  if (!auto_r_enabled() || !r_auto_fits(unused$needs, environment(fn))) return(FALSE)
  all(vapply(setdiff(args, c("t", "d", unused$args)), function(nm) {
    v <- data[[nm]] %||% params[[nm]]
    !is.object(v) && (is.numeric(v) || is.logical(v))
  }, TRUE))
}

r_calls <- function(e) {
  if (!is.call(e)) return(character())
  head <- if (is.symbol(e[[1L]])) as.character(e[[1L]]) else r_calls(e[[1L]])
  unique(c(head, unlist(lapply(as.list(e)[-1L], r_calls), use.names = FALSE)))
}

r_reduce_unused <- function(fn, args, unused) {
  rc <- tryCatch(r_translate(fn), error = function(e) NULL)
  if (is.null(rc)) return(NULL)
  used_args <- setdiff(args, unused)
  rc_red <- if (length(used_args) > 0L) {
    reduced <- fn; formals(reduced) <- formals(fn)[used_args]
    r <- tryCatch(r_translate(reduced), error = function(e) NULL)
    if (!is.null(r)) r$unused <- unused
    r
  }
  list(unused = list(args = unused, needs = list(calls = r_calls(body(fn)), consts = rc$consts)), rc = rc_red)
}

r_auto_axis <- function(fn, field_keys = NULL) {
  args <- names(formals(fn))
  unused <- args[!args %in% all.vars(body(fn))]
  if (length(unused)) {
    red <- r_reduce_unused(fn, args, unused)
    if (!is.null(red)) return(red)
  }
  rc <- tryCatch(r_translate(fn), error = function(e) NULL)
  if (!is.null(rc)) return(list(rc = rc, trace_failure = NULL))
  math_reason <- report_axis_math_reason(fn)
  if (!is.null(math_reason)) return(list(trace_failure = math_reason))
  if (!isTRUE(attr(fn, "sm_fitted_model", exact = TRUE)) && (is.null(field_keys) || !any(args %in% names(field_keys)))) {
    traced <- r_auto_traced(fn)
    if (!is.null(traced$spec)) return(traced)
  }
  list(trace_failure = NULL)
}

r_auto_translate <- function(fn, field_keys = NULL) {
  args <- names(formals(fn))
  unused <- args[!args %in% all.vars(body(fn))]
  if (length(unused)) return(r_reduce_unused(fn, args, unused))
  spec <- tryCatch({ r_check_formals(fn); r_spec(fn, split_exp = FALSE, field_keys = field_keys, direct_ir = TRUE) }, error = function(e) NULL)
  if (is.null(spec)) return(r_auto_traced(fn))
  consts <- list()
  for (leaf in spec_leaves(spec)) {
    for (nm in names(leaf$rc$consts)) {
      cst <- leaf$rc$consts[[nm]]
      old <- consts[[nm]] %||% list(plain = FALSE, index = 0L)
      consts[[nm]] <- list(plain = old$plain || cst$plain, index = max(old$index, cst$index))
    }
  }
  needs <- list(calls = r_calls(body(fn)), consts = consts)
  spec$terms <- lapply(spec$terms, function(term) lapply(term, function(leaf) { if (!is.null(leaf$rc)) leaf$auto <- TRUE; leaf }))
  parts <- Filter(function(l) !is.null(l$fn), spec_leaves(spec))
  compiled <- any(vapply(parts, function(l) !is.null(l$rc), logical(1)))
  kinds <- unique(vapply(parts, function(l) r_key(body(l$fn), names(formals(l$fn)), field_keys), ""))
  if (!compiled && length(kinds) < 2L) return(NULL)
  list(spec = spec, needs = needs)
}

r_auto_traced <- function(fn) {
  args <- names(formals(fn)) %||% character()
  if ("..." %in% args) return(NULL)
  out <- r_try_trace(fn, trace_arg_kinds(args))
  if (is.null(out$rc)) return(out)
  leaf <- new_leaf(fn = fn, label = "R function", rc = out$rc)
  leaf$auto <- TRUE; leaf$traced <- TRUE
  list(
    spec = structure(list(terms = list(list(leaf))), class = "sm_spec"),
    needs = list(calls = r_calls(body(fn)), consts = out$rc$consts, static_ext = out$rc$static_ext)
  )
}

r_try_trace <- function(fn, kinds, lower = ir_lower, param_values = NULL) {
  tr <- tryCatch(trace_function(fn, kinds, param_values = param_values), error = trace_error)
  rc <- tryCatch(lower(tr, fn), error = trace_error)
  if (is.null(rc) || identical(rc$ok, FALSE)) return(list(trace_failure = report_trace_reason(rc %||% tr, fn)))
  if (length(tr$static_ext)) rc$static_ext <- tr$static_ext
  if (length(tr$static_params)) rc$static_params <- tr$static_params
  list(rc = rc)
}

# ---- parameter shapes, solve-time tracing & warming -------------------------

param_shape_sig <- function(v) {
  d <- dim(v)
  if (!is.null(d)) paste(d, collapse = "x") else as.character(length(v))
}

r_arg_lens <- function(args, params) {
  keep <- setdiff(args, c("t", "d"))
  if (!length(keep)) return(character())
  vapply(keep, function(nm) if (nm %in% names(params)) param_shape_sig(params[[nm]]) else "col", character(1))
}

trace_arg_kinds <- function(args, params = NULL) {
  lapply(stats::setNames(nm = args), function(nm) {
    if (nm %in% c("t", "d")) nm else if (nm %in% names(params)) length(params[[nm]]) else "col"
  })
}

r_traced_leaf <- function(leaf, rc, reason = NULL) {
  if (is.null(rc)) {
    if (is.null(leaf$rc)) leaf$trace_failure <- reason
    return(leaf)
  }
  leaf$trace_failure <- NULL; leaf$rc <- rc; leaf$auto <- TRUE; leaf$traced <- TRUE; leaf$warm_lens <- NULL
  leaf
}

r_trace_at_solve <- function(leaf, params, fields) {
  fn <- leaf$fn; args <- names(formals(fn)) %||% character()
  if ("..." %in% args || any(args %in% names(fields))) return(leaf)
  kinds <- trace_arg_kinds(args, params)
  out_col <- if (!is.null(leaf$output)) as.integer(leaf$output) else NULL
  non_param_kinds <- ("t" %in% args) + ("d" %in% args) + any(!args %in% c("t", "d", names(params)))
  if (is.null(out_col) && (non_param_kinds < 1L || (non_param_kinds < 2L && !any(args %in% names(params))))) return(leaf)
  lens <- r_arg_lens(args, params)
  if (!is.null(leaf$rc) && !is.null(leaf$warm_lens) && identical(leaf$warm_lens, lens) &&
      r_consts_fit(leaf$rc$consts, environment(fn)) && r_static_fits(leaf$rc, environment(fn), params)) {
    return(leaf)
  }
  env <- environment(fn)
  b <- body(fn)
  fm <- formals(fn)
  if (!is.null(out_col)) {
    tr_hit <- NULL
    for (hit in .sm_env$multi_traced) {
      if (identical(hit$env, env) && identical(hit$lens, lens) &&
          identical(hit$body, b) && identical(hit$formals, fm) &&
          r_static_fits(hit$tr, env, params)) { tr_hit <- hit; break }
    }
    if (is.null(tr_hit)) {
      tr_hit <- list(body = b, formals = fm, env = env, lens = lens,
                     tr = tryCatch(trace_function(fn, kinds, param_values = params), error = trace_error))
      cache_append("multi_traced", tr_hit)
    }
    tr <- tr_hit$tr
    if (!isTRUE(tr$ok) || out_col < 1L || out_col > length(tr$out)) {
      return(r_traced_leaf(leaf, NULL, report_trace_reason(tr, fn)))
    }
    tr_k <- tr; tr_k$out <- tr$out[out_col]
    rc <- tryCatch(ir_lower_cached(tr_k, fn), error = trace_error)
    if (is.null(rc) || identical(rc$ok, FALSE)) return(r_traced_leaf(leaf, NULL, report_trace_reason(rc %||% tr_k, fn)))
    if (length(tr$static_ext)) rc$static_ext <- tr$static_ext
    if (length(tr$static_params)) rc$static_params <- tr$static_params
    rc$n_outputs <- length(tr$out)
    return(r_traced_leaf(leaf, rc, NULL))
  }
  for (hit in .sm_env$traced) {
    if (!identical(hit$env, env) || !identical(hit$lens, lens) ||
        !identical(hit$body, b) || !identical(hit$formals, fm)) next
    if (!is.null(hit$rc) && (!r_consts_fit(hit$rc$consts, env) || !r_static_fits(hit$rc, env, params))) next
    return(r_traced_leaf(leaf, hit$rc, hit$trace_failure))
  }
  out <- r_try_trace(fn, kinds, lower = ir_lower_cached, param_values = params)
  cache_append("traced", c(list(body = b, formals = fm, env = env, lens = lens), out))
  r_traced_leaf(leaf, out$rc, out$trace_failure)
}

r_warm_spec <- function(spec, data_names, params, fields) {
  if (!inherits(spec, "sm_spec") || !auto_r_enabled()) return(spec)
  param_names <- names(params) %||% character()
  warm_leaf <- function(leaf) {
    if (!is.function(leaf$fn) || !is.null(leaf$native) || !identical(leaf$transform, "identity") ||
        isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))) return(leaf)
    fargs <- names(formals(leaf$fn)) %||% character()
    if (!is.null(leaf$axis_ir) && is.null(leaf$rc) && !any(fargs %in% param_names)) return(leaf)
    lens <- r_arg_lens(fargs, params)
    if (is.null(leaf$rc) || is.null(leaf$warm_lens) || !identical(leaf$warm_lens, lens) ||
        !r_consts_fit(leaf$rc$consts, environment(leaf$fn)) || !r_static_fits(leaf$rc, environment(leaf$fn), params)) {
      probe <- leaf; probe$warm_lens <- NULL
      traced <- r_trace_at_solve(probe, params, fields)
      if (!is.null(traced$rc)) {
        traced$auto <- if (is.null(leaf$rc)) TRUE else isTRUE(leaf$auto)
        traced$unused <- NULL; traced$warm_lens <- lens; leaf <- traced
      }
    }
    if (!is.null(leaf$rc) && !is.null(leaf$rc$ir_graph)) {
      rc <- leaf$rc; d_names <- character(); p_names <- character()
      for (nm in rc$args) {
        if (nm %in% c("t", "d")) next
        if (if (!is.null(data_names)) nm %in% data_names else !nm %in% param_names) d_names <- c(d_names, nm)
        else if (nm %in% param_names) p_names <- c(p_names, nm)
      }
      if (length(rc$consts)) p_names <- c(p_names, paste0("ext:", names(rc$consts)))
      bridge_ir_handle(rc, d_names, p_names, exp_wrap = FALSE, split_axes = isTRUE((rc$split_terms %||% 0L) > 0L))
    }
    leaf
  }
  spec$terms <- lapply(spec$terms, function(term) lapply(term, warm_leaf))
  spec
}
