# Direct R bridge to smkov::model::solve() and smkov::model::prepare_projection().
#
# Translates R models, cashflows, views, derived fields, and callbacks into one
# call to the shared C++ engine.

# ---- fallback guard & IR cache ----------------------------------------------

allow_fallback_enabled <- function() {
  v <- getOption("smkov.allow_fallback", FALSE)
  if (!is.logical(v) || length(v) != 1L || is.na(v)) {
    sm_abort("options(smkov.allow_fallback = ) must be TRUE or FALSE.")
  }
  v
}

mark_r_fallback <- function(leaf, owner, ev, per_step = FALSE, dims = character()) {
  is_explicit_model <- isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))
  strict_mode <- isTRUE(getOption("smkov.strict", FALSE))
  is_derived_2d <- !per_step && identical(leaf$trace_failure$code %||% "", "N15")
  reject_fallback <- auto_r_enabled() && !allow_fallback_enabled() && !strict_mode &&
    !is_explicit_model && !is_derived_2d && (per_step || (length(dims) >= 2L && !is.null(leaf$trace_failure)))
  if (is.null(leaf$trace_failure) && (ev$hints || !is.null(ev$report) || reject_fallback) && auto_r_enabled()) {
    leaf$trace_failure <- if (is.function(leaf$fn) && (is_explicit_model || "..." %in% (names(formals(leaf$fn)) %||% character()))) {
      report_signature_reason(leaf$fn)
    } else {
      report_unlowered_reason(leaf$fn, per_step)
    }
  }
  if (reject_fallback) {
    who <- owner %||% leaf$owner %||% leaf$label %||% "A model function"
    reason <- leaf$trace_failure
    if (is.null(reason) && is.function(leaf$fn)) reason <- report_classify(leaf$fn, grouped = !is.null(leaf$output))
    code_txt <- if (nzchar(reason$code %||% "")) paste0(" (", reason$code, ")") else ""
    advice_txt <- if (nzchar(reason$advice %||% "")) {
      paste0(" ", reason$advice)
    } else if (per_step) {
      paste0(
        " It varies over individuals, time `t`, and duration `d` and fell back to ",
        "per-step R evaluation. Use sm_lookup()/sm_interp()/findInterval()/approx() ",
        "for tables and interpolation, ifelse() for conditions, or split separable ",
        "factors with sm_product()/sm_sum()."
      )
    } else {
      ""
    }
    sm_abort(
      who, " fell back to slow R evaluation", code_txt, ".", advice_txt,
      "\nTo opt out and allow slow R fallback, set options(smkov.allow_fallback = TRUE) ",
      "(or options(smkov.auto_r = FALSE) to disable automatic compilation)."
    )
  }
  if (!is.null(leaf$trace_failure)) {
    leaf$owner <- owner
    if (ev$hints) hint_reason(leaf$owner %||% leaf$label, leaf$trace_failure)
  }
  leaf
}

bridge_ir_cache <- function() {
  cache <- .sm_env$ir_fn_cache
  if (is.null(cache)) {
    cache <- new.env(parent = emptyenv())
    .sm_env$ir_fn_cache <- cache
  }
  cache
}

bridge_ir_handle <- function(rc, data_names, param_names, exp_wrap = FALSE, split_axes = FALSE) {
  allow_jit <- !identical(ir_jit_mode(), "interpret")
  key <- paste(
    rc$ir_key %||% "", if (exp_wrap) "exp" else "id", if (split_axes) "sp" else "wh",
    paste(data_names, collapse = ","), paste(param_names, collapse = ","),
    if (allow_jit) "jit" else "bc", sep = "|"
  )
  cache <- bridge_ir_cache()
  if (!is.null(cache[[key]])) return(cache[[key]])
  g <- rc$ir_graph
  out_id <- as.integer(rc$ir_out)
  if (exp_wrap) {
    g <- list(op = c(g$op, "exp"), args = c(g$args, list(out_id)), val = c(g$val, NA_real_), name = c(g$name, ""))
    out_id <- length(g$op)
  }
  handle <- tryCatch(
    .sm_ir_function(g, out_id, data_names, param_names, allow_jit, split_axes),
    error = function(e) structure(list(error = conditionMessage(e)), class = "sm_ir_error")
  )
  if (inherits(handle, "sm_ir_error")) return(handle)
  if (!is.null(handle)) {
    if (length(ls(cache)) >= 512L) rm(list = ls(cache), envir = cache)
    cache[[key]] <- handle
  }
  handle
}

# ---- leaf -> model::Function spec -------------------------------------------

bridge_axes_bits <- function(axes_chr) {
  as.integer(1L * ("n" %in% axes_chr) + 2L * ("k" %in% axes_chr) + 4L * ("b" %in% axes_chr))
}

bridge_bits_to_axes <- function(bits) {
  c(if (bitwAnd(bits, 4L) != 0L) "b", if (bitwAnd(bits, 1L) != 0L) "n", if (bitwAnd(bits, 2L) != 0L) "k")
}

bridge_arg_axes <- function(arg_names, ctx) {
  axes <- character()
  for (nm in arg_names) {
    if (nm == "t") axes <- c(axes, "n")
    else if (nm == "d") axes <- c(axes, "k")
    else if (nm %in% names(ctx$td_axes)) axes <- c(axes, ctx$td_axes[[nm]])
    else if (nm %in% names(ctx$data)) axes <- c(axes, "b")
  }
  unique(axes)
}

bridge_record_leaf <- function(ctx, leaf, owner, tier, axes, secs = 0, evals = NULL, recompute = 0L, key_suffix = "", shared_key = NULL) {
  r <- ctx$report
  if (is.null(r)) return(invisible())
  key <- if (!is.null(shared_key) && reuse_enabled()) shared_key else paste0(as.character(leaf$uid), key_suffix)
  dims <- c("b", "n", "k")
  dims <- dims[dims %in% axes]
  if (is.null(evals)) evals <- prod(ctx$sizes[dims])
  old <- r$n[[key]]
  if (is.null(old)) {
    r$info[[key]] <- list(
      label = owner %||% leaf$owner %||% leaf$label %||% "function",
      tier = tier, axes = dims, fn = if (tier %in% c("C", "D")) leaf$fn,
      grouped = !is.null(leaf$output),
      trace_failure = leaf$trace_failure %||% report_native_reason(tier, dims, leaf$native)
    )
    r$n[[key]] <- evals
    r$sec[[key]] <- secs
  } else if (is.null(shared_key) || !reuse_enabled()) {
    r$n[[key]] <- old + evals
    r$sec[[key]] <- r$sec[[key]] + secs
  }
  if (!is.null(recompute) && recompute != 0L) {
    r$recompute[[key]] <- bitwOr(r$recompute[[key]] %||% 0L, as.integer(recompute))
  }
  invisible()
}

bridge_collect_call_args <- function(arg_names, t_vec, d_vec, ind_vec, ctx, td_vals = list(), rep_scalar_param = FALSE, missing_fn = NULL) {
  out <- vector("list", length(arg_names))
  names(out) <- arg_names
  for (nm in arg_names) {
    out[[nm]] <- if (nm == "t") {
      t_vec
    } else if (nm == "d") {
      d_vec
    } else if (nm %in% names(td_vals)) {
      td_vals[[nm]]
    } else if (nm %in% names(ctx$data)) {
      ctx$data[[nm]][ind_vec]
    } else if (nm %in% names(ctx$params)) {
      v <- ctx$params[[nm]]
      if (rep_scalar_param && length(v) == 1L) rep(v, length(t_vec)) else v
    } else if (!is.null(missing_fn)) {
      missing_fn(nm)
    }
  }
  out
}

bridge_parity_grid <- function(ctx) {
  pts <- ctx$parity_pts
  if (!is.null(pts)) return(pts)
  n <- ctx$n
  idx <- if (n <= 16L) seq_len(n) else unique(as.integer(round(seq(1, n, length.out = 16L))))
  g <- ctx$grid_info
  t_pts <- if (g$N > 0L) unique(c(0.5 * g$h, (g$N - 0.5) * g$h)) else 0.0
  d_pts <- if (g$Wt > 1L) unique(c(0.5 * g$h, (min(g$Wt, 4L) - 0.5) * g$h, (g$Wt - 0.5) * g$h)) else 0.0
  ni <- length(idx); nt <- length(t_pts); nd <- length(d_pts)
  pts <- list(
    i = rep.int(idx, nt * nd),
    t = rep(rep(t_pts, each = ni), nd),
    d = rep(d_pts, each = ni * nt),
    n = ni * nt * nd
  )
  ctx$parity_pts <- pts
  pts
}

bridge_check_ir_parity <- function(leaf, handle, d_names, d_cols, p_vals, ctx, ir_key = "") {
  fn <- leaf$fn
  if (!is.function(fn) || !is.null(leaf$axis_ir$identity)) return(TRUE)
  key <- paste0("parchk:", leaf$uid, ":", leaf$output %||% 0L)
  hit <- ctx$global_cache[[key]]
  if (!is.null(hit)) return(hit)
  f_key <- paste0("parfn:", ir_key, "|", leaf$output %||% 0L, "|", leaf$transform %||% "id")
  bucket <- ctx$global_cache[[f_key]]
  if (!is.null(bucket)) {
    for (entry in bucket) {
      if (identical(entry$fn, fn)) {
        ctx$global_cache[[key]] <- entry$ok
        return(entry$ok)
      }
    }
  }
  pts <- bridge_parity_grid(ctx)
  ns <- pts$n
  s_cols <- lapply(d_cols, function(col) col[pts$i])
  compiled <- tryCatch(.sm_ir_function_eval(handle, pts$t, pts$d, s_cols, p_vals), error = function(e) NULL)
  if (is.null(compiled)) return(FALSE)
  fargs <- setdiff(names(formals(fn)) %||% character(), "...")
  call_args <- bridge_collect_call_args(fargs, pts$t, pts$d, pts$i, ctx)
  call_args <- call_args[!vapply(call_args, is.null, logical(1))]
  ref <- tryCatch(suppressWarnings(do.call(fn, call_args)), error = function(e) NULL)
  if (is.null(ref)) return(TRUE)
  if (!is.null(leaf$output)) {
    ref <- if (is.matrix(ref)) ref[, leaf$output] else if (is.list(ref)) ref[[leaf$output]] else ref[leaf$output]
  }
  ref <- as.double(ref)
  if (length(ref) == 1L && ns > 1L) ref <- rep(ref, ns)
  if (identical(leaf$transform, "exp")) ref <- exp(ref)
  if (length(ref) != ns) return(FALSE)
  ok <- .sm_table_check_deterministic(compiled, ref, engine_const("probe_rel_tol")) == 0L
  ctx$global_cache[[key]] <- ok
  ctx$global_cache[[f_key]] <- c(bucket, list(list(fn = fn, ok = ok)))
  ok
}

bridge_inline_single_field <- function(rc, field_nm, ctx) {
  fn_f <- ctx$fields[[field_nm]]
  if (!is.function(fn_f)) return(NULL)
  f_rc <- tryCatch(r_translate(fn_f), error = function(e) NULL)
  if (is.null(f_rc) || is.null(f_rc$ir_graph) || length(f_rc$consts) || any(f_rc$args %in% names(ctx$fields))) return(NULL)
  fg <- f_rc$ir_graph; rg <- rc$ir_graph
  k <- length(rg$op); map_id <- integer(k)
  new_op <- fg$op; new_args <- fg$args; new_val <- fg$val; new_name <- fg$name
  for (i in seq_len(k)) {
    if (identical(rg$op[[i]], "leaf") && identical(rg$name[[i]], field_nm)) {
      map_id[i] <- as.integer(f_rc$ir_out)
    } else {
      id <- length(new_op) + 1L
      map_id[i] <- id
      new_op <- c(new_op, rg$op[[i]])
      a <- rg$args[[i]]
      new_args[[id]] <- if (length(a)) as.integer(map_id[a]) else integer(0)
      new_val <- c(new_val, rg$val[[i]])
      new_name <- c(new_name, rg$name[[i]])
    }
  }
  rc$ir_graph <- list(op = new_op, args = new_args, val = new_val, name = new_name)
  rc$ir_out <- map_id[as.integer(rc$ir_out)]
  rc$ir_key <- paste0(rc$ir_key %||% "", "|f:", field_nm, ":", f_rc$ir_key %||% "")
  rc$args <- unique(c(setdiff(rc$args, field_nm), f_rc$args))
  rc$used[[field_nm]] <- NULL
  for (anm in names(f_rc$used)) rc$used[[anm]] <- f_rc$used[[anm]]
  rc
}

bridge_try_ir <- function(leaf, ctx, owner_label, allow_split = TRUE) {
  is_explicit <- !isTRUE(leaf$auto)
  if (!is_explicit && !auto_r_enabled()) return(list(spec = NULL, leaf = leaf))
  if (is.null(leaf$rc) && !is.null(leaf$axis_ir$identity)) {
    nm <- leaf$axis_ir$identity
    leaf$rc <- list(
      ir_graph = list(op = "leaf", args = list(integer(0)), val = NA_real_, name = nm),
      ir_out = 1L, ir_key = paste0("id:", nm), args = nm,
      used = stats::setNames(list(list(plain = TRUE, index = 0L, cond = FALSE, table = FALSE)), nm),
      consts = list(), uses_t = nm == "t", uses_d = nm == "d"
    )
  }
  if (is.null(leaf$rc) && identical(leaf$transform, "exp") && is.function(leaf$fn) && auto_r_enabled()) {
    tr_exp <- tryCatch(r_translate(leaf$fn), error = function(e) NULL)
    if (!is.null(tr_exp) && !is.null(tr_exp$ir_graph)) leaf$rc <- tr_exp
  }
  if (auto_r_enabled() && is.null(leaf$native) && is.function(leaf$fn) && !isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))) {
    fargs_fn <- names(formals(leaf$fn)) %||% character()
    vec_params <- ctx$vec_params
    need_trace <- (!is.null(leaf$output) && is.null(leaf$rc)) ||
      (!is.null(leaf$rc) && !r_static_fits(leaf$rc, environment(leaf$fn), ctx$params)) ||
      (is.null(leaf$warm_lens) && any(fargs_fn %in% vec_params)) ||
      (is.null(leaf$rc) && any(fargs_fn %in% ctx$param_names))
    if (need_trace) {
      traced <- tryCatch(r_trace_at_solve(leaf, ctx$params, ctx$fields), error = function(e) leaf)
      if (!is.null(traced$rc)) {
        traced$auto <- leaf$auto; traced$transform <- leaf$transform; leaf <- traced
      }
    }
  }
  if (!is.null(leaf$output) && !is.null(leaf$outputs) && !is.null(leaf$rc$n_outputs) && leaf$rc$n_outputs != leaf$outputs) {
    sm_abort(owner_label, " returned ", leaf$rc$n_outputs, " outputs; need ", leaf$outputs, ".")
  }
  rc <- leaf$rc
  if (is.null(rc) || is.null(rc$ir_graph) || is.null(rc$ir_out)) return(list(spec = NULL, leaf = leaf))
  env <- if (is.function(leaf$fn)) environment(leaf$fn) else baseenv()
  if (!is_explicit && (!r_consts_fit(rc$consts, env) || !r_static_fits(rc, env, ctx$params))) {
    return(list(spec = NULL, leaf = leaf))
  }
  inlined_field <- FALSE
  if (!is_explicit && length(rc$args) == 1L && rc$args[[1L]] %in% names(ctx$fields)) {
    rc_inlined <- bridge_inline_single_field(rc, rc$args[[1L]], ctx)
    if (!is.null(rc_inlined)) { rc <- rc_inlined; inlined_field <- TRUE }
  }

  d_names <- character(); d_cols <- list(); p_names <- character(); p_vals <- list()
  field_names <- ctx$field_names; data_names_all <- ctx$data_names; param_names_all <- ctx$param_names
  fail_or_null <- function(...) { if (is_explicit) sm_abort(owner_label, ...); list(spec = NULL, leaf = leaf) }

  for (nm in rc$args) {
    if (nm %in% c("t", "d")) next
    if (nm %in% field_names) {
      if (is_explicit) sm_abort(owner_label, ": '", nm, "' is a derived field, which an sm_r() function cannot take; write its expression in the function.")
      leaf$trace_failure <- report_reason("N15", paste0("'", nm, "' is a derived field; write its expression in the function."), as.name(nm))
      return(list(spec = NULL, leaf = leaf))
    }
    u <- rc$used[[nm]] %||% list(plain = FALSE, index = 0L, cond = FALSE, table = FALSE)
    if (nm %in% data_names_all) {
      v <- ctx$data[[nm]]
      if (is.object(v) || !(is.numeric(v) || is.logical(v))) return(fail_or_null(": data column '", nm, "' must be numeric."))
      if (u$index > 0L) return(fail_or_null(": '", nm, "' is a data column and cannot be indexed."))
      if (isTRUE(u$cond)) return(fail_or_null(": if () tests the data column '", nm, "'; use ifelse()."))
      dv <- if (is.double(v) && is.null(attributes(v))) v else as.double(v)
      bad_row <- ctx$data_bad[[nm]]
      if (is.null(bad_row)) {
        bad_row <- which(!is.finite(dv))[1L]
        ctx$data_bad[[nm]] <- bad_row
      }
      if (!is.na(bad_row)) {
        what_bad <- if (is.na(dv[bad_row])) "NA" else "an infinite value"
        sm_abort(owner_label, ": data column '", nm, "' has ", what_bad, " in row ", bad_row, ". Remove or fill that row before solving.")
      }
      d_names <- c(d_names, nm); d_cols[[length(d_cols) + 1L]] <- dv
    } else if (nm %in% param_names_all) {
      v <- ctx$params[[nm]]
      if (is.object(v) || !(is.numeric(v) || is.logical(v)) || !length(v)) return(fail_or_null(": parameter '", nm, "' must be numeric."))
      if (isTRUE(u$plain) && length(v) != 1L) {
        return(fail_or_null(": parameter '", nm, "' has ", length(v), " values; use one element, such as ", nm, "[1], or a data column for values per individual."))
      }
      if ((u$index %||% 0L) > length(v)) return(fail_or_null(": '", nm, "[", u$index, "]' reads past the end of parameter '", nm, "' (", length(v), " values)."))
      pv <- if (is.double(v) && is.null(attributes(v))) v else as.double(v)
      p_names <- c(p_names, nm); p_vals[[length(p_vals) + 1L]] <- pv
    } else {
      if (is_explicit) unknown_function_argument(owner_label, nm)
      return(list(spec = NULL, leaf = leaf))
    }
  }
  for (nm in rc$unused) {
    if (!nm %in% c("t", "d", data_names_all, param_names_all, field_names)) unknown_function_argument(owner_label, nm)
  }
  for (nm in names(rc$consts)) {
    cst <- rc$consts[[nm]]
    v <- if (!is.null(rc$inline_tables) && nm %in% names(rc$inline_tables)) {
      rc$inline_tables[[nm]]
    } else {
      tryCatch(r_const_value(nm, env, allow_array = isTRUE(cst$table)), error = function(e) NULL)
    }
    if (is.null(v)) return(fail_or_null(": '", nm, "' from the function's environment is not available."))
    if (is_explicit && isTRUE(cst$plain) && length(v) != 1L) {
      sm_abort(owner_label, ": '", nm, "' from the function's environment now has ", length(v), " values; it had one when sm_r() was called.")
    }
    if (is_explicit && (cst$index %||% 0L) > length(v)) {
      sm_abort(owner_label, ": '", nm, "[", cst$index, "]' reads past the end of '", nm, "' (", length(v), " values).")
    }
    p_names <- c(p_names, paste0("ext:", nm)); p_vals[[length(p_vals) + 1L]] <- as.double(v)
  }

  exp_wrap <- identical(leaf$transform, "exp")
  do_split <- isTRUE(allow_split) && isTRUE((rc$split_terms %||% 0L) > 0L) && identical(leaf$transform %||% "identity", "identity")
  handle <- bridge_ir_handle(rc, d_names, p_names, exp_wrap = exp_wrap, split_axes = do_split)
  if (is.null(handle) || inherits(handle, "sm_ir_error")) {
    err_txt <- if (inherits(handle, "sm_ir_error")) handle$error else "compilation failed"
    leaf$trace_failure <- report_reason("N16", paste0("The translated function could not be compiled (", err_txt, "); evaluated in R."), if (is.function(leaf$fn)) body(leaf$fn))
    if (ctx$hints) hint_reason(owner_label, leaf$trace_failure)
    return(list(spec = NULL, leaf = leaf))
  }
  if (!inlined_field && !bridge_check_ir_parity(leaf, handle, d_names, d_cols, p_vals, ctx, rc$ir_key %||% "")) {
    leaf$trace_failure <- report_reason("N05", "The compiled check differed from R; evaluated in R.", body(leaf$fn))
    if (ctx$hints) hint_reason(owner_label, leaf$trace_failure)
    return(list(spec = NULL, leaf = leaf))
  }

  same_covs <- ctx$n > 1L && length(d_cols) > 0L && all(vapply(d_cols, function(col) all(col == col[1L]), logical(1)))
  info <- .sm_ir_function_info(
    handle, as.integer(min(ctx$sizes[["b"]], ctx$batch_size)),
    as.integer(ctx$sizes[["n"]]), as.integer(ctx$sizes[["k"]]),
    same_covs, as.double(ctx$grid_info$h), ctx$dur_limit
  )
  axes <- bridge_bits_to_axes(info$axes)
  ctx$used_data <- unique(c(ctx$used_data, d_names))
  if (!is.null(ctx$report)) {
    f_axes <- info$factor_axes; f_keys <- info$factor_keys
    if (length(f_axes) > 1L && isTRUE(leaf$traced)) {
      for (fi in seq_along(f_axes)) {
        bridge_record_leaf(ctx, leaf, owner_label, "A", bridge_bits_to_axes(f_axes[[fi]]),
                           recompute = engine_const("recompute_table"),
                           key_suffix = paste0(":f", fi), shared_key = paste0("fac:", f_keys[[fi]]))
      }
    } else if (length(axes) == 3L) {
      if (info$stage_decision > 0L && length(info$stage_axes) > 0L) {
        st_sizes <- ctx$sizes; st_sizes[["k"]] <- as.double(info$stage_k)
        for (ci in seq_along(info$stage_axes)) {
          ca <- bridge_bits_to_axes(info$stage_axes[[ci]])
          bridge_record_leaf(ctx, leaf, owner_label, "A", ca, evals = prod(st_sizes[ca]),
                             recompute = engine_const("recompute_table"),
                             key_suffix = paste0(":c", ci), shared_key = paste0("cut:", info$stage_keys[[ci]]))
        }
        bridge_record_leaf(ctx, leaf, owner_label, "A", axes, recompute = info$stage_recompute)
      } else {
        bridge_record_leaf(ctx, leaf, owner_label, "A", axes, recompute = info$row_recompute)
      }
    } else {
      bridge_record_leaf(ctx, leaf, owner_label, "A", axes, recompute = engine_const("recompute_table"))
    }
  }
  list(spec = list(kind = "ir", handle = handle, data = d_cols, params = p_vals, scale = leaf$scale %||% 1, axes = info$axes), leaf = leaf)
}

bridge_bind_native <- function(leaf, ctx, owner_label) {
  nat <- leaf$native
  label <- owner_label %||% leaf$label %||% "native function"
  blk <- if (isTRUE(nat$table)) {
    table_block(nat, ctx$data, ctx$n, label, ctx$global_cache, leaf$uid)
  } else {
    native_block(nat, ctx$data, ctx$params, ctx$n, label, cache = ctx$global_cache)
  }
  fns <- blk$binding %||% native_pointer(nat)
  nx <- if (isTRUE(nat$table)) blk$nx else length((blk$binding %||% nat)$data)
  x <- blk$x
  if (isTRUE(nat$xgboost) && nat$n_jumps > 0L) {
    x <- .sm_xgboost_paths(x, blk$par, ctx$n, nx, ctx$threads)
    nx <- as.integer(nat$n_jumps)
  }
  axes_chr <- c(if (nx > 0L) "b", if (isTRUE(nat$uses_t)) "n", if (isTRUE(nat$uses_d)) "k")
  if (isTRUE(nat$xgboost) && !is.null(nat$xgb_code) && isTRUE(nat$uses_d) && (isTRUE(nat$uses_t) || nx > 0L)) {
    spec_fns <- xgb_specialized_pointers(nat)
    if (!is.null(spec_fns)) { fns <- spec_fns; .sm_gpu_register_xgboost(fns$ptr) }
  }
  if (isTRUE(nat$table)) {
    meta <- nat$table_meta
    if (any(meta$extrapolate == "error")) ctx$has_strict_table <- TRUE
    ctx$used_data <- unique(c(ctx$used_data, meta$by, meta$t_offset))
  } else {
    ctx$used_data <- unique(c(ctx$used_data, (blk$binding %||% nat)$data))
  }
  tier <- report_tier(leaf, dynamic = FALSE)
  if (ctx$hints) {
    nat_reason <- report_native_reason(tier, axes_chr, nat)
    if (!is.null(nat_reason)) hint_reason(label, nat_reason)
  }
  if (!is.null(ctx$report)) bridge_record_leaf(ctx, leaf, label, tier, axes_chr)
  list(kind = "native", ptr = fns$ptr, points = fns$points, x = x, nx = as.integer(nx),
       par = blk$par, axes = bridge_axes_bits(axes_chr), scale = leaf$scale %||% 1)
}

bridge_eval_td_fields <- function(needed, t_vec, d_vec, ind_vec, ctx) {
  out <- list()
  if (!length(needed)) return(out)
  count <- length(t_vec)
  for (nm in names(ctx$td_fields)) {
    if (!nm %in% needed) next
    fn <- ctx$td_fields[[nm]]
    fargs <- names(formals(fn)) %||% character()
    call_args <- bridge_collect_call_args(
      fargs, t_vec, d_vec, ind_vec, ctx, td_vals = out,
      missing_fn = function(a) sm_abort("Derived field '", nm, "': unknown input '", a, "'.")
    )
    val <- do.call(fn, call_args)
    if (length(val) == 1L && count > 1L) val <- rep(val, count)
    else if (length(val) != count) sm_abort("Derived field '", nm, "' returned ", length(val), " values; expected ", count, ".")
    out[[nm]] <- val
  }
  out
}

bridge_expand_deps <- function(arg_names, ctx) {
  td_need <- character(); data_need <- character(); queue <- arg_names; seen <- character()
  while (length(queue)) {
    nm <- queue[1L]; queue <- queue[-1L]
    if (nm %in% seen || nm %in% c("t", "d")) next
    seen <- c(seen, nm)
    if (nm %in% names(ctx$td_fields)) {
      td_need <- c(td_need, nm)
      queue <- c(queue, names(formals(ctx$td_fields[[nm]])) %||% character())
    } else if (nm %in% names(ctx$data)) {
      data_need <- c(data_need, nm)
    }
  }
  list(td = unique(td_need), data = unique(data_need))
}

bridge_bind_callback <- function(leaf, ctx, owner_label) {
  ctx$has_callbacks <- TRUE
  label <- owner_label %||% leaf$label %||% "function"

  if (!is.null(leaf$batch_predict)) {
    bp <- leaf$batch_predict
    deps <- bridge_expand_deps(bp$arg_names, ctx)
    ctx$used_data <- unique(c(ctx$used_data, deps$data))
    axes_chr <- bridge_arg_axes(bp$arg_names, ctx)
    bytes_one <- 8 * (if ("n" %in% axes_chr) ctx$sizes[["n"]] else 1) * (if ("k" %in% axes_chr) ctx$sizes[["k"]] else 1)
    if (bytes_one > bp$max_memory_mb * 1024 * 1024) {
      sm_abort(label, ": one individual requires ", sprintf("%.2f MB", bytes_one / (1024 * 1024)),
               ", exceeding max_memory (", bp$max_memory_mb, " MB).")
    }
    det_done <- FALSE
    cb <- function(t_vec, d_vec, ind_vec) {
      t0 <- if (!is.null(ctx$report)) report_clock()
      td_vals <- bridge_eval_td_fields(deps$td, t_vec, d_vec, ind_vec, ctx)
      args <- bridge_collect_call_args(
        bp$arg_names, t_vec, d_vec, ind_vec, ctx, td_vals = td_vals, rep_scalar_param = TRUE,
        missing_fn = function(nm) sm_abort(label, ": input '", nm, "' is not available in data, params, or derived fields.")
      )
      chk <- isTRUE(bp$check_deterministic) && !det_done
      vals <- batch_predict_call(bp, args, length(t_vec), label, check_det = chk)
      if (chk) det_done <<- TRUE
      if (!is.null(ctx$report)) {
        leaf$trace_failure <- NULL
        bridge_record_leaf(ctx, leaf, label, "C", axes_chr, report_clock() - t0, length(t_vec))
      }
      as.double(vals)
    }
    return(list(kind = "callback", fn = cb, axes = bridge_axes_bits(axes_chr)))
  }

  fn <- leaf$fn
  a_info <- fn_args(fn); fargs <- a_info$names; active_args <- fargs
  if (!is.null(leaf$unused) && r_unused_fits(leaf$unused, fn, fargs, ctx$data, ctx$params)) {
    active_args <- setdiff(fargs, leaf$unused$args)
  }
  known_inputs <- c("t", "d", names(ctx$data), names(ctx$params), names(ctx$td_fields))
  for (nm in fargs) if (!(nm %in% known_inputs) && arg_required(a_info, nm)) unknown_function_argument(label, nm)
  used_fargs <- if (isTRUE(a_info$dots)) unique(c(intersect(fargs, known_inputs), names(ctx$data), names(ctx$params), names(ctx$td_fields))) else intersect(fargs, known_inputs)
  deps <- bridge_expand_deps(if (isTRUE(a_info$dots)) used_fargs else intersect(active_args, known_inputs), ctx)
  ctx$used_data <- unique(c(ctx$used_data, deps$data))
  axes_chr <- if (isTRUE(a_info$dots)) c(if (length(ctx$data)) "b", "n", "k") else bridge_arg_axes(intersect(active_args, known_inputs), ctx)
  per_step <- length(axes_chr) == 3L

  eff_dims <- if (isFALSE(ctx$cur_has_density) && !"b" %in% axes_chr) setdiff(axes_chr, "k") else axes_chr
  leaf <- mark_r_fallback(leaf, label, list(hints = ctx$hints, report = ctx$report), per_step = per_step, dims = eff_dims)
  if (per_step && ctx$hints && is.null(leaf$trace_failure)) {
    sm_hint("per_step", label, ": evaluated in R at every time step, because the value varies over individuals, time `t` and duration `d` together. Write it with sm_product()/sm_sum(), sm_r(), or sm_cpp().")
  }
  tier <- if (per_step) "D" else "C"
  exp_wrap <- identical(leaf$transform, "exp")
  out_idx <- leaf$output; n_outputs <- leaf$outputs
  grp_cache <- if (!is.null(out_idx)) {
    k <- paste0("grp:", leaf$uid)
    if (is.null(ctx$group_memo[[k]])) ctx$group_memo[[k]] <- new.env(parent = emptyenv())
    ctx$group_memo[[k]]
  }

  cb <- function(t_vec, d_vec, ind_vec) {
    t0 <- if (!is.null(ctx$report)) report_clock()
    count <- length(t_vec)
    raw <- if (!is.null(grp_cache) && identical(grp_cache$t, t_vec) && identical(grp_cache$d, d_vec) && identical(grp_cache$i, ind_vec)) grp_cache$val
    if (is.null(raw)) {
      td_vals <- bridge_eval_td_fields(deps$td, t_vec, d_vec, ind_vec, ctx)
      raw <- do.call(fn, bridge_collect_call_args(used_fargs, t_vec, d_vec, ind_vec, ctx, td_vals = td_vals))
      if (!is.null(grp_cache)) { grp_cache$t <- t_vec; grp_cache$d <- d_vec; grp_cache$i <- ind_vec; grp_cache$val <- raw }
    }
    val <- if (is.null(out_idx)) {
      raw
    } else if (is.matrix(raw)) {
      if (ncol(raw) != n_outputs) sm_abort(label, " returned ", ncol(raw), " outputs; need ", n_outputs, ".")
      raw[, out_idx]
    } else if (is.list(raw)) {
      if (length(raw) != n_outputs) sm_abort(label, " returned ", length(raw), " outputs; need ", n_outputs, ".")
      raw[[out_idx]]
    } else if (is.numeric(raw) && length(raw) == n_outputs) {
      rep(raw[[out_idx]], count)
    } else {
      sm_abort(label, ": grouped function must return a matrix with ", n_outputs, " columns or a list.")
    }
    if (!(is.numeric(val) || is.logical(val))) sm_abort(label, " must return numeric values.")
    val <- as.double(val)
    if (length(val) == 1L && count > 1L) val <- rep(val, count)
    else if (length(val) != count) sm_abort(label, " returned ", length(val), " values; expected ", count, ".")
    if (exp_wrap) val <- exp(val)
    if (!is.null(ctx$report)) bridge_record_leaf(ctx, leaf, label, tier, axes_chr, report_clock() - t0, count)
    val
  }
  list(kind = "callback", fn = cb, axes = bridge_axes_bits(axes_chr))
}

bridge_bind_leaf <- function(leaf, ctx, owner_label, for_weight = FALSE, allow_split = TRUE) {
  if (!is.null(ctx$leaves)) ctx$leaves[[length(ctx$leaves) + 1L]] <- leaf
  if (!is.null(leaf$value)) {
    return(as.double(if (identical(leaf$transform, "exp")) exp(leaf$value) else leaf$value))
  }
  out <- if (!is.null(leaf$native)) {
    bridge_bind_native(leaf, ctx, owner_label)
  } else {
    res_ir <- bridge_try_ir(leaf, ctx, owner_label, allow_split = allow_split)
    if (!is.null(res_ir$spec)) {
      if (!is.null(ctx$leaves)) ctx$leaves[[length(ctx$leaves)]] <- res_ir$leaf
      res_ir$spec
    } else {
      bridge_bind_callback(res_ir$leaf, ctx, owner_label)
    }
  }
  if (for_weight && is.list(out) && bitwAnd(as.integer(out$axes %||% 0L), 2L) != 0L) {
    sm_abort(owner_label %||% leaf$label %||% "Weight", " cannot depend on `d`.")
  }
  out
}

bridge_bind_spec <- function(spec, ctx, owner_label = NULL, for_weight = FALSE) {
  if (is.null(spec)) return(1.0)
  if (is.numeric(spec) && length(spec) == 1L) return(as.double(spec))
  if (!inherits(spec, "sm_spec")) spec <- as_spec(spec, owner_label %||% "value")
  has_split <- any(vapply(spec$terms, function(term) any(vapply(term, function(leaf) !is.null(leaf$split), logical(1))), logical(1)))
  if (has_split && is.function(ctx$cpp_checker)) spec <- ctx$cpp_checker(spec)
  if (auto_r_enabled() && length(ctx$fields) && length(spec$terms) == 1L && length(spec$terms[[1L]]) == 1L) {
    lf <- spec$terms[[1L]][[1L]]
    if (is.null(lf$native) && is.function(lf$fn) && !isFALSE(lf$auto) && any((names(formals(lf$fn)) %||% character()) %in% names(ctx$fields))) {
      split_sp <- tryCatch(r_auto(lf$fn, owner_label %||% spec$label, field_keys = r_field_keys(ctx$fields)), error = function(e) NULL)
      if (!is.null(split_sp) && (length(split_sp$terms) > 1L || length(split_sp$terms[[1L]]) > 1L)) spec <- split_sp
    }
  }
  label <- owner_label %||% spec$label
  terms <- spec$terms
  if (length(terms) == 1L && length(terms[[1L]]) == 1L) {
    return(bridge_bind_leaf(terms[[1L]][[1L]], ctx, label, for_weight = for_weight, allow_split = TRUE))
  }
  bound_terms <- lapply(terms, function(term) {
    lapply(term, function(leaf) {
      bridge_bind_leaf(leaf, ctx, label, for_weight = for_weight, allow_split = (leaf$rc$split_terms %||% 0L) <= 1L)
    })
  })
  list(kind = "sum_of_products", terms = bound_terms)
}

# ---- derived fields, events & formatting ------------------------------------

bridge_spec_arg_names <- function(spec) {
  if (is.null(spec) || is.numeric(spec)) return(character())
  if (!inherits(spec, "sm_spec")) spec <- as_spec(spec)
  out <- character()
  for (term in spec$terms) {
    for (leaf in term) {
      out <- c(out, if (!is.null(leaf$native)) {
        if (isTRUE(leaf$native$table)) c(leaf$native$table_meta$by, leaf$native$table_meta$t_offset) else leaf$native$data
      } else if (!is.null(leaf$batch_predict)) {
        leaf$batch_predict$arg_names
      } else if (!is.null(leaf$rc)) {
        leaf$rc$args
      } else if (is.function(leaf$fn)) {
        names(formals(leaf$fn))
      })
    }
  }
  unique(out)
}

bridge_resolve_derived <- function(fields, live_names, data, params, n) {
  if (!length(fields)) return(list(data = data, td_fields = list(), td_axes = list()))
  live <- intersect(names(fields), live_names); work <- live
  while (length(work)) {
    deps <- unique(unlist(lapply(fields[work], function(f) names(formals(f))), use.names = FALSE))
    add <- setdiff(intersect(names(fields), deps), live)
    live <- c(live, add); work <- add
  }
  fields <- fields[names(fields) %in% live]
  td_fields <- list(); td_axes <- list()
  for (nm in names(fields)) {
    fn <- fields[[nm]]; fargs <- names(formals(fn)) %||% character()
    axes <- character()
    for (a in fargs) {
      if (a == "t") axes <- c(axes, "n")
      else if (a == "d") axes <- c(axes, "k")
      else if (a %in% names(td_axes)) axes <- c(axes, td_axes[[a]])
      else if (a %in% names(data)) axes <- c(axes, "b")
    }
    axes <- unique(axes)
    if (any(c("n", "k") %in% axes)) {
      td_fields[[nm]] <- fn; td_axes[[nm]] <- axes
    } else {
      call_args <- stats::setNames(lapply(fargs, function(a) if (a %in% names(data)) data[[a]] else params[[a]]), fargs)
      val <- do.call(fn, call_args)
      if (length(val) == 1L && n > 1L) val <- rep(val, n)
      else if (length(val) != n) sm_abort("Derived field '", nm, "' returned ", length(val), " values; expected 1 or ", n, ".")
      data[[nm]] <- val
    }
  }
  list(data = data, td_fields = td_fields, td_axes = td_axes)
}

bridge_eval_event_val <- function(x, data, params, n, label) {
  if (!is.function(x)) {
    v <- as.numeric(x)
    if (!length(v) %in% c(1L, n) || anyNA(v)) sm_abort(label, " must have length 1 or ", n, " without NA.")
    return(v)
  }
  fargs <- names(formals(x)) %||% character()
  call_args <- stats::setNames(lapply(fargs, function(a) {
    if (a %in% names(data)) data[[a]] else if (a %in% names(params)) params[[a]] else unknown_function_argument(label, a)
  }), fargs)
  v <- as.numeric(do.call(x, call_args))
  if (!length(v) %in% c(1L, n) || anyNA(v)) sm_abort(label, " must return numeric values of length 1 or ", n, " without NA.")
  v
}

bridge_format_probability <- function(raw_prob, prob_type, states, has_point, times, durations, id, dur_limit) {
  tnames <- as.character(times)
  id_names <- if (!is.null(id)) as.character(id) else NULL
  name_3d <- function(a) { dimnames(a) <- list(tnames, id_names, states); a }
  name_4d <- function(a) { dimnames(a) <- list(tnames, id_names, states, NULL); a }
  make_point <- function() {
    v <- raw_prob$point_mass; idx <- which(has_point)
    stats::setNames(lapply(idx, function(s) {
      m <- array(v[, , s], dim = dim(v)[1:2]); dimnames(m) <- list(tnames, id_names); m
    }), states[idx])
  }
  make_tail <- function() list(mass = name_3d(raw_prob$tail_mass), duration = name_3d(raw_prob$tail_duration))
  switch(
    prob_type,
    state = name_3d(raw_prob$occupancy),
    density_marginal = name_3d(raw_prob$density_marginal),
    density = name_4d(raw_prob$density),
    point_mass = make_point(),
    components = list(density = name_3d(raw_prob$density_marginal), point_mass = make_point()),
    tail = make_tail(),
    full = {
      out <- list(density = name_4d(raw_prob$density), point_mass = make_point())
      if (!is.null(dur_limit)) out$tail <- make_tail()
      out
    }
  )
}

bridge_format_cashflows <- function(raw_outputs, planned_views, times, id, has_cashflows = FALSE) {
  if (!has_cashflows) return(NULL)
  if (!length(planned_views)) return(list())
  stream_rows <- as.character(times[-1L])
  id_names <- if (!is.null(id)) as.character(id) else NULL
  cf_out <- vector("list", length(planned_views)); names(cf_out) <- names(planned_views)
  for (v in planned_views) {
    formatted <- lapply(raw_outputs[[paste0("view:", v$name)]], function(val) {
      if (isTRUE(v$terminal)) { if (!is.null(id_names)) names(val) <- id_names; val }
      else { dimnames(val) <- list(stream_rows, id_names); val }
    })
    cf_out[[v$name]] <- if (identical(v$output, "single")) formatted[[1L]] else formatted
  }
  cf_out
}

bridge_initial_spec <- function(init, n) {
  if (!is.null(init$indices)) {
    dur <- as.numeric(init$duration)
    lapply(seq_along(init$states), function(j) list(state = init$states[[j]], mass = .sm_indexed_initial_mass(init$indices, j - 1L), duration = dur))
  } else {
    lapply(seq_along(init$states), function(j) list(state = init$states[[j]], mass = as.numeric(init$masses[[j]]), duration = as.numeric(init$durations[[j]])))
  }
}

bridge_view_spec_list <- function(views, view_type_codes) {
  if (is.null(views) || !length(views)) return(list())
  Map(function(v, nm) {
    code <- switch(
      v$type,
      raw = if (is.null(v$name)) view_type_codes[["raw_all"]] else view_type_codes[["raw_one"]],
      group = view_type_codes[["group"]], total = view_type_codes[["total"]],
      by_state = view_type_codes[["by_state"]], by_kind = view_type_codes[["by_kind"]],
      table = view_type_codes[["table"]], sm_abort("Unknown view type '", v$type, "'.")
    )
    members <- if (v$type == "raw" && !is.null(v$name)) as.character(v$name) else if (v$type == "group") as.character(v$members) else character()
    cols <- if (v$type == "table") {
      lapply(names(v$columns), function(cn) {
        cdef <- v$columns[[cn]]
        if (is.list(cdef)) list(name = cn, members = as.character(cdef$members), coeffs = if (!is.null(cdef$coeffs)) as.double(cdef$coeffs))
        else list(name = cn, members = as.character(cdef), coeffs = NULL)
      })
    }
    list(name = nm, type = as.integer(code), members = members, weighted = !is.null(v$weight),
         terminal = isTRUE(v$cumulate), frame = isTRUE(v$as_df) || identical(v$type, "table"),
         coeffs = if (!is.null(v$coeffs)) as.double(v$coeffs), columns = cols)
  }, views, names(views))
}

bridge_normalize_inputs <- function(model, initial, initial_duration, data, params, horizon = NULL) {
  check_model(model)
  ss <- model$state_space
  inputs <- normalize_solve_data(data)
  data_in <- inputs$data
  init <- canonical_initial(as_initial(initial, initial_duration), ss$states)
  h_n <- if (length(horizon) > 1L) length(horizon) else NA_integer_
  n_vals <- unique(c(inputs$n, init$n, h_n))
  n_vals <- n_vals[!is.na(n_vals)]
  if (length(n_vals) > 1L) {
    if (!is.na(h_n)) sm_abort("`horizon`, initial distribution, and `data` have different numbers of individuals.")
    sm_abort("Initial distribution and `data` have different numbers of individuals.")
  }
  n <- if (length(n_vals)) as.integer(n_vals[1L]) else 1L
  check_initial_lengths(init, n)
  check_solve_params(params)
  bad <- intersect(c(names(data_in), names(params)), .reserved_names)
  if (length(bad)) sm_abort("Reserved input name '", bad[1L], "'.")
  both <- intersect(names(data_in), names(params))
  if (length(both)) sm_abort("'", both[1L], "' appears in both `data` and `params`.")
  list(ss = ss, data = data_in, init = init, n = n)
}

collect_glm_domains <- function(model, cashflows, views) {
  doms <- list()
  add_spec <- function(sp) if (inherits(sp, "sm_spec") && length(sp$glm_domains)) doms <<- c(doms, sp$glm_domains)
  for (sp in model$intensity) add_spec(sp)
  if (!is.null(cashflows)) {
    for (comp in cashflows$components) for (p in comp$payments) add_spec(if (inherits(p, "sm_scaled")) p$weight else p)
    for (sp in cashflows$cores) add_spec(sp)
  }
  for (v in views) add_spec(v$weight)
  doms
}

# ---- shared planning, binding, solve, prepare & check -----------------------

bridge_plan_and_bind <- function(
  model, ss, init, n, data, params, probability, cashflows, views, derived,
  n_steps, spu, st, threads, allow_partial_record = FALSE, hints = FALSE,
  report = NULL, check_cpp = FALSE, collect_leaves = FALSE, batch_size = 2000L
) {
  if (!is.null(views) && is.null(cashflows)) sm_abort("`views` requires `cashflows`.")
  if (!is.null(cashflows)) {
    if (!inherits(cashflows, "sm_cashflows")) sm_abort("`cashflows` must come from cashflows().")
    if (!same_state_space(cashflows$state_space, ss)) sm_abort("`cashflows` must be declared on the model's state space.")
    if (is.null(views)) views <- list(raw = view_raw())
    check_views(views)
    views <- resolve_view_formulas(plan_views(views), names(cashflows$components))
  }
  if (!is.null(probability) && !inherits(probability, "sm_prob") && !is.function(probability)) {
    sm_abort("`probability` must be a prob_*() output, a function or NULL.")
  }
  probability <- plan_probability(probability)

  solve_derived <- check_derived(derived, "solve")
  binds_initial_duration <- model_uses_initial_duration(model, cashflows, views, solve_derived)
  data_names <- names(data) %||% character(0)
  if (binds_initial_duration) data <- bind_initial_duration_data(data, init, n)
  fields <- build_field_graph(list(model = model$derived, cashflows = if (!is.null(cashflows)) cashflows$derived, solve = solve_derived), names(data), names(params))
  glm_domains <- collect_glm_domains(model, cashflows, views)
  if (length(glm_domains)) check_glm_domains(glm_domains, data, params)

  consts <- engine_const()
  kind_codes <- consts$cashflow_kind; view_type_codes <- consts$view_type; prob_codes <- consts$probability_output
  core_names <- if (!is.null(cashflows)) names(cashflows$cores) else character()
  views_meta <- bridge_view_spec_list(views, view_type_codes)
  pay_target <- function(is_lump, k) {
    if (is_lump) { edge <- ss$transitions[match(k, ss$keys), ]; list(from = edge[[1L]], to = edge[[2L]]) } else list(state = k)
  }
  cf_meta <- if (!is.null(cashflows)) {
    Map(function(comp, cname) {
      pkeys <- names(comp$payments); is_lump <- comp$kind == "transition_lump"
      is_ev <- comp$kind %in% c("scheduled_event", "duration_event")
      pays <- lapply(seq_along(pkeys), function(j) {
        p <- comp$payments[[j]]; entry <- pay_target(is_lump, pkeys[[j]])
        if (inherits(p, "sm_scaled")) { entry$core <- match(p$core, core_names); entry$weighted <- !is.null(p$weight) }
        if (is_ev) entry$event_key <- paste0(cname, ":", j)
        entry
      })
      list(name = cname, kind = as.integer(kind_codes[[comp$kind]]), payments = pays)
    }, cashflows$components, names(cashflows$components))
  }

  active <- .sm_plan_active(ss$states, ss$transitions[, 1L], ss$transitions[, 2L], init$states, cf_meta, views_meta, !is.null(probability))
  active_tr_idx <- unique(active$active_transitions)
  live_arg_names <- unlist(lapply(active_tr_idx, function(ti) bridge_spec_arg_names(model$intensity[[ss$keys[ti]]])), use.names = FALSE)
  if (!is.null(cashflows)) {
    for (tk in active$active_tasks) {
      comp <- cashflows$components[[tk$component]]; p <- comp$payments[[tk$payment]]
      live_arg_names <- c(live_arg_names, if (tk$core > 0L) bridge_spec_arg_names(cashflows$cores[[tk$core]]) else bridge_spec_arg_names(p))
      ev_src <- if (comp$kind == "scheduled_event") comp$when else if (comp$kind == "duration_event") comp$at[[names(comp$payments)[[tk$payment]]]]
      if (is.function(ev_src)) live_arg_names <- c(live_arg_names, names(formals(ev_src)))
    }
    for (at in active$active_atts) if (isTRUE(at$weighted)) live_arg_names <- c(live_arg_names, bridge_spec_arg_names(cashflows$components[[at$component]]$payments[[at$payment]]$weight))
  }
  for (v in views) if (!is.null(v$weight)) live_arg_names <- c(live_arg_names, bridge_spec_arg_names(v$weight))

  resolved <- bridge_resolve_derived(fields, unique(live_arg_names), data, params, n)
  data_eval <- resolved$data
  grid_info <- .sm_grid(
    as.integer(n_steps), as.integer(spu), as.integer(st$record_every),
    st$limits$probability, st$limits$intensity, st$limits$payment,
    steps = as.integer(n_steps), allow_partial_record = allow_partial_record, materialize = FALSE
  )
  ctx <- new.env(parent = emptyenv())
  ctx$data <- data_eval; ctx$params <- params; ctx$fields <- fields
  ctx$data_names <- names(data_eval) %||% character()
  ctx$param_names <- names(params) %||% character()
  ctx$field_names <- names(fields) %||% character()
  ctx$vec_params <- ctx$param_names[lengths(params) > 1L | vapply(params, function(v) !is.null(dim(v)), logical(1))]
  ctx$data_bad <- new.env(parent = emptyenv())
  ctx$td_fields <- resolved$td_fields; ctx$td_axes <- resolved$td_axes
  ctx$n <- n; ctx$batch_size <- as.integer(batch_size); ctx$grid_info <- grid_info
  ctx$cpp_checker <- if (check_cpp) cpp_split_checker(data_eval, params, grid_info, n)
  ctx$threads <- threads; ctx$hints <- hints; ctx$report <- report
  ctx$sizes <- c(b = as.double(n), n = as.double(grid_info$N), k = as.double(grid_info$Wt))
  ctx$global_cache <- new.env(parent = emptyenv()); ctx$group_memo <- new.env(parent = emptyenv())
  ctx$used_data <- character(); ctx$has_callbacks <- FALSE; ctx$has_strict_table <- FALSE
  ctx$dur_limit <- st$limits$intensity
  if (collect_leaves) ctx$leaves <- list()

  incoming_states <- unique(ss$transitions[active_tr_idx, 2L])
  transitions_spec <- lapply(seq_along(ss$keys), function(ti) {
    k <- ss$keys[[ti]]; src_st <- ss$transitions[ti, 1L]
    ctx$cur_has_density <- src_st %in% incoming_states
    fn_spec <- if (ti %in% active_tr_idx) bridge_bind_spec(model$intensity[[k]], ctx, paste0("Intensity '", k, "'")) else 0.0
    ctx$cur_has_density <- TRUE
    list(from = src_st, to = ss$transitions[ti, 2L], fn = fn_spec)
  })
  model_spec <- list(states = ss$states, transitions = transitions_spec)

  cf_spec <- if (!is.null(cashflows)) {
    active_task_keys <- vapply(active$active_tasks, function(tk) paste0(tk$component, ":", tk$payment), "")
    active_att_keys <- vapply(active$active_atts, function(at) if (isTRUE(at$weighted)) paste0(at$component, ":", at$payment) else "", "")
    active_core_idx <- unique(vapply(active$active_tasks, `[[`, 0L, "core"))
    active_core_idx <- active_core_idx[active_core_idx > 0L]
    comps_spec <- Map(function(comp, cname, ci) {
      pkeys <- names(comp$payments); is_lump <- comp$kind == "transition_lump"
      pays <- lapply(seq_along(pkeys), function(j) {
        k <- pkeys[[j]]; p <- comp$payments[[j]]; tk_key <- paste0(ci, ":", j); is_act <- tk_key %in% active_task_keys
        entry <- pay_target(is_lump, k)
        if (inherits(p, "sm_scaled")) {
          entry$core <- p$core; entry$amount <- 1.0
          entry$weight <- if (tk_key %in% active_att_keys && !is.null(p$weight)) {
            bridge_bind_spec(p$weight, ctx, paste0("Weight of '", cname, "' (", k, ")"), for_weight = TRUE)
          } else 1.0
        } else {
          entry$amount <- if (is_act) bridge_bind_spec(p, ctx, paste0("Payment '", cname, "' (", k, ")")) else 0.0
          entry$weight <- 1.0
        }
        if (comp$kind %in% c("scheduled_event", "duration_event")) {
          ev_src <- if (comp$kind == "scheduled_event") comp$when else comp$at[[k]]
          ev_lbl <- if (comp$kind == "scheduled_event") "`when`" else "Duration target"
          entry$event <- if (is_act) {
            if (is.function(ev_src)) ctx$used_data <- unique(c(ctx$used_data, intersect(names(formals(ev_src)), names(data_eval))))
            bridge_eval_event_val(ev_src, data_eval, params, n, ev_lbl)
          } else 0.0
        }
        entry
      })
      list(name = cname, kind = as.integer(kind_codes[[comp$kind]]), payments = pays)
    }, cashflows$components, names(cashflows$components), seq_along(cashflows$components))
    cores_spec <- stats::setNames(lapply(seq_along(cashflows$cores), function(ci) {
      if (ci %in% active_core_idx) bridge_bind_spec(cashflows$cores[[ci]], ctx, paste0("Payment core '", core_names[[ci]], "'")) else 0.0
    }), core_names)
    list(components = comps_spec, cores = cores_spec)
  }

  views_bound <- lapply(seq_along(views_meta), function(i) {
    vm <- views_meta[[i]]; v <- views[[i]]
    vm$weight <- if (!is.null(v$weight)) bridge_bind_spec(v$weight, ctx, paste0("Weight of view '", vm$name, "'"), for_weight = TRUE) else 1.0
    vm
  })
  is_custom_prob <- is.function(probability)
  outputs_spec <- list(prob_type = if (!is.null(probability) && !is_custom_prob) as.integer(prob_codes[[probability$type]]), views = views_bound)
  list(
    model_spec = model_spec, cf_spec = cf_spec, outputs_spec = outputs_spec, active = active,
    grid_info = grid_info, probability = probability, is_custom_prob = is_custom_prob,
    data_eval = data_eval, data_names = data_names, resolved = resolved, ctx = ctx
  )
}

bridge_grid_request <- function(horizon, steps_per_unit, record_interval, duration_limits, probability, n) {
  spu <- as_int_param(steps_per_unit, "`steps_per_unit`")
  horizons_vec <- NULL
  if (is_portfolio_horizon(horizon)) {
    if (is.function(probability)) {
      sm_abort("A vector `horizon` requires a prob_*() output or `probability = NULL`. Use a scalar `horizon` for a custom probability function.")
    }
    hr <- resolve_portfolio_horizons(horizon, spu, n)
    horizons_vec <- hr$horizons
    n_steps <- max(hr$n_steps)
    st <- resolve_grid_settings(spu, record_interval, duration_limits)
  } else {
    st <- solve_settings(horizon, spu, record_interval, duration_limits)
    n_steps <- horizon_steps(horizon, spu)
  }
  list(
    spu = spu, n_steps = n_steps, st = st, horizons_vec = horizons_vec,
    grid_spec = list(
      steps = as.integer(n_steps), steps_per_unit = as.integer(spu),
      record_every = as.integer(st$record_every), probability = st$limits$probability,
      intensity = st$limits$intensity, payment = st$limits$payment
    )
  )
}

bridge_solve <- function(
  model, initial, horizon, steps_per_unit, data = NULL, params = list(), initial_duration = 0,
  probability = prob_state(), cashflows = NULL, views = NULL, record_interval = NULL,
  derived = NULL, duration_limits = NULL, batch_size = 2000L, threads = NULL, id = NULL,
  device = NULL, aggregate = FALSE, weights = NULL, selection = NULL,
  clock = new_clock(), prepared_ptr = NULL
) {
  check_model(model)
  check_aggregate_args(aggregate, weights, id, probability)
  batch_size <- as_int_param(batch_size, "`batch_size`")
  device <- check_device(device)
  threads <- resolve_threads(threads)
  if (is.factor(initial)) initial <- as.character(initial)
  norm <- bridge_normalize_inputs(model, initial, initial_duration, data, params, horizon = horizon)
  ss <- norm$ss; data <- norm$data; init <- norm$init; n <- norm$n
  if (!is.null(id) && length(id) != n) sm_abort("`id` must have one value per individual.")

  gr <- bridge_grid_request(horizon, steps_per_unit, record_interval, duration_limits, probability, n)
  spu <- gr$spu; n_steps <- gr$n_steps; st <- gr$st; horizons_vec <- gr$horizons_vec; grid_spec <- gr$grid_spec

  strict <- isTRUE(getOption("smkov.strict", FALSE))
  rep_env <- if (strict || isTRUE(getOption("smkov.report", FALSE))) report_new()
  pb <- bridge_plan_and_bind(
    model, ss, init, n, data, params, probability, cashflows, views, derived,
    n_steps, spu, st, threads, allow_partial_record = !is.null(horizons_vec),
    hints = isTRUE(getOption("smkov.hints", TRUE)), report = rep_env,
    check_cpp = TRUE, collect_leaves = FALSE, batch_size = batch_size
  )
  active <- pb$active; grid_info <- pb$grid_info; probability <- pb$probability
  is_custom_prob <- pb$is_custom_prob; data_eval <- pb$data_eval; ctx <- pb$ctx

  if (is.null(record_interval) && !aggregate) {
    hint_large_output(list(n = n, S = length(active$states), has_point = active$has_point, grid = grid_info,
                           probability = probability, ir = list(cf = if (length(active$views)) list(views = active$views))))
  }

  agg_spec <- if (aggregate) {
    w_vec <- if (is.null(weights)) numeric(0) else {
      if (!is.numeric(weights) || !length(weights) %in% c(1L, n) || any(!is.finite(weights)) || any(weights < 0)) {
        sm_abort("`weights` must be finite, non-negative numbers of length 1 or ", n, ".")
      }
      as.double(weights)
    }
    d_keys <- list(); i_keys <- list()
    for (col_nm in unique(ctx$used_data)) {
      col <- data_eval[[col_nm]]
      if (is.null(col)) next
      if (is.double(col) && !is.object(col)) d_keys[[length(d_keys) + 1L]] <- col
      else if (is.integer(col) && !is.object(col)) i_keys[[length(i_keys) + 1L]] <- col
      else if (is.logical(col) && !is.object(col)) i_keys[[length(i_keys) + 1L]] <- as.integer(col)
      else i_keys[[length(i_keys) + 1L]] <- as.integer(match(col, unique(col)))
    }
    list(weights = w_vec, explicit_keys = TRUE, double_keys = d_keys, int_keys = i_keys)
  }

  frame_ctx <- if (!is.null(selection)) prob_frame_context(selection, init, grid_info, aggregate, active$states, n, id)
  view_filters <- if (!is.null(selection)) view_frame_context(selection, grid_info, aggregate, n, id)

  finish_result <- function(states, times, prob_out, cf_out, kernel, dev, dev_name, rg, plan_df = NULL, agg_attr = NULL, run_strict = FALSE) {
    res_fields <- list(states = states, times = times, probability = prob_out, cashflows = cf_out)
    if (!is.null(horizons_vec)) res_fields$horizons <- horizons_vec
    out <- structure(
      res_fields, class = "sm_result", individuals = if (aggregate) 1L else as.integer(n),
      kernel = kernel, device = dev, device_name = dev_name, row_groups = as.integer(rg %||% 0L)
    )
    if (!is.null(plan_df)) attr(out, "portfolio_plan") <- plan_df
    if (!is.null(agg_attr)) attr(out, "aggregated") <- agg_attr
    if (clock$on && run_strict) { clock$lap("assemble"); attr(out, "timing") <- clock$report() }
    if (!is.null(rep_env)) attr(out, "report") <- report_finish(rep_env, kernel, NULL, device = dev, device_name = dev_name, row_groups = rg)
    if (run_strict && strict) report_require_optimal(out)
    attach_outputs(out, selection, frame_ctx, view_filters)
  }

  if (is.null(probability) && !length(active$views)) {
    n_rec <- recording_intervals(n_steps, st$record_every)
    rec_times <- pmin((0:n_rec) * st$record_every, n_steps) * grid_info$h
    cf_empty <- bridge_format_cashflows(list(), active$views, rec_times, if (aggregate) NULL else id, has_cashflows = !is.null(cashflows))
    return(finish_result(active$states, rec_times, NULL, cf_empty, "compiled", "cpu", "CPU", 0L))
  }

  custom_batches <- list(); on_record_fn <- NULL
  if (is_custom_prob) {
    if (ctx$hints) hint_reason("`probability`", report_probability_reason(probability))
    if (startsWith(device, "gpu")) {
      why <- "step-major models with per-step R functions or custom probability callbacks run on CPU"
      if (isFALSE(getOption("smkov.gpu_fallback", TRUE))) sm_abort("GPU execution unavailable for this model: ", why, ".")
      if (!is.null(rep_env) && is.null(rep_env$gpu_fallback_reason)) rep_env$gpu_fallback_reason <- why
      gpu_warn_fallback(why)
    }
    init_d0_all <- stats::setNames(bridge_initial_spec(init, n), init$states)
    cur_batch <- 0L
    on_record_fn <- function(r, dens, pt, tl, rows) {
      if (r == 0L) { cur_batch <<- cur_batch + 1L; custom_batches[[cur_batch]] <<- list() }
      nb <- dim(dens)[[1L]]; ns <- dim(dens)[[2L]]
      st_list <- stats::setNames(lapply(seq_len(ns), function(s) {
        sname <- active$states[[s]]
        d0_val <- if (active$has_point[[s]]) {
          raw_d0 <- init_d0_all[[sname]]$duration
          if (length(raw_d0) == 1L) rep(raw_d0, nb) else if (is.null(rows)) raw_d0 else raw_d0[rows]
        }
        list(
          density = matrix(dens[, s, ], nrow = nb),
          point_mass = if (active$has_point[[s]]) list(value = pt[, s], d0 = d0_val),
          tail = if (!is.null(st$limits$probability)) list(mass = tl[, s], duration = rep(st$limits$probability, nb))
        )
      }), active$states)
      t0 <- if (!is.null(rep_env)) report_clock()
      val <- probability(st_list)
      if (is.null(val)) sm_abort("Custom `probability` returned NULL. Return a numeric vector, array or list.")
      if (!is.null(rep_env)) report_record_probability(rep_env, report_clock() - t0, probability)
      custom_batches[[cur_batch]][[r + 1L]] <<- val
    }
  }

  device_prepare(device)
  clock$lap("plan"); clock$lap("tabulate")
  raw <- tryCatch(
    .sm_solve_model(
      pb$model_spec, grid_spec, bridge_initial_spec(init, n), as.integer(n),
      pb$cf_spec, pb$outputs_spec, as.integer(threads), as.integer(batch_size),
      device, "", horizons_vec, agg_spec, prepared_ptr, on_record_fn, reuse_enabled()
    ),
    error = function(e) {
      msg <- conditionMessage(e)
      if (isTRUE(ctx$has_strict_table) && grepl("NaN|non-finite", msg)) sm_abort(msg, " (outside table bounds with extrapolate = 'error').")
      stop(e)
    }
  )
  clock$lap("solve")

  rep_info <- raw$report
  device_after_solve(device)
  if (isTRUE(rep_info$fell_back) && nzchar(rep_info$fallback_reason %||% "") && !is.null(rep_env) && is.null(rep_env$gpu_fallback_reason)) {
    rep_env$gpu_fallback_reason <- rep_info$fallback_reason
  }
  if (nzchar(rep_info$plan_reason %||% "") && !is.null(rep_env) && is.null(rep_env$gpu_plan_reason)) {
    rep_env$gpu_plan_reason <- rep_info$plan_reason
  }

  prob_out <- if (is_custom_prob) {
    res_p <- bind_individuals(lapply(custom_batches, stack_time, callback = TRUE), callback = TRUE, threads = threads)
    check_finite_tree(res_p, "probability", threads)
    res_p
  } else if (!is.null(probability)) {
    bridge_format_probability(raw$outputs$probability, probability$type, raw$states, raw$states %in% init$states,
                              raw$times, raw$durations, if (aggregate) NULL else id, st$limits$probability)
  }
  cf_out <- bridge_format_cashflows(raw$outputs, active$views, raw$times, if (aggregate) NULL else id, has_cashflows = !is.null(cashflows))
  finish_result(raw$states, raw$times, prob_out, cf_out, rep_info$kernel, rep_info$device,
                rep_info$device_name, rep_info$row_groups, raw$portfolio_plan, raw$aggregation, run_strict = TRUE)
}

bridge_prepare_projection <- function(
  model, initial, horizon, steps_per_unit, data, params, initial_duration,
  probability, cashflows, views, record_interval, derived, duration_limits, threads
) {
  norm <- bridge_normalize_inputs(model, initial, initial_duration, data, params)
  gr <- bridge_grid_request(horizon, steps_per_unit, record_interval, duration_limits, probability, norm$n)
  pb <- bridge_plan_and_bind(
    model, norm$ss, norm$init, norm$n, norm$data, params, probability, cashflows, views, derived,
    gr$n_steps, gr$spu, gr$st, threads, allow_partial_record = FALSE, hints = FALSE, report = NULL,
    check_cpp = FALSE, collect_leaves = TRUE
  )
  cpp_ptr <- if (!pb$is_custom_prob) {
    .sm_prepare_projection(pb$model_spec, gr$grid_spec, bridge_initial_spec(norm$init, norm$n),
                           as.integer(norm$n), pb$cf_spec, pb$outputs_spec, NULL, NULL)
  }
  list(
    cpp_ptr = cpp_ptr,
    fast_cpp = !pb$is_custom_prob && !isTRUE(pb$ctx$has_callbacks) && !length(pb$resolved$td_fields),
    leaves = pb$ctx$leaves, active = pb$active, grid = pb$grid_info, init = norm$init,
    data_names = pb$data_names, param_names = names(params) %||% character(0)
  )
}

bridge_describe <- function(
  model, initial, horizon, steps_per_unit, data, params, initial_duration, probability,
  cashflows, views, record_interval, derived, duration_limits, batch_size, device, id
) {
  if (is.factor(initial)) initial <- as.character(initial)
  norm <- bridge_normalize_inputs(model, initial, initial_duration, data, params, horizon = horizon)
  ss <- norm$ss; data <- norm$data; init <- norm$init; n <- norm$n
  if (!is.null(id) && length(id) != n) sm_abort("`id` must have one value per individual.")
  gr <- bridge_grid_request(horizon, steps_per_unit, record_interval, duration_limits, probability, n)
  pb <- bridge_plan_and_bind(
    model, ss, init, n, data, params, probability, cashflows, views, derived,
    gr$n_steps, gr$spu, gr$st, 1L, allow_partial_record = !is.null(gr$horizons_vec), hints = FALSE,
    report = NULL, check_cpp = FALSE, collect_leaves = FALSE, batch_size = batch_size
  )
  desc <- .sm_describe_model(
    pb$model_spec, gr$grid_spec, bridge_initial_spec(init, n), as.integer(n),
    pb$cf_spec, pb$outputs_spec, as.integer(batch_size), device, gr$horizons_vec, pb$is_custom_prob
  )
  list(desc = desc, probability = pb$probability, is_custom_prob = pb$is_custom_prob, limits = gr$st$limits)
}
