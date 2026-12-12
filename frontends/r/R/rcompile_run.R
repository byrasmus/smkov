# Returns a function that replaces the sm_r() leaves of a spec with compiled
# functions bound to this solve's data and parameters. Each distinct function
# (one uid) is compiled and checked once per solve.
r_compiler <- function(data, params, fields, grid, n, batch_size, cache = NULL) {
  done <- new.env(parent = emptyenv())
  shared_tables <- NULL
  compiler_frame <- environment()
  # parameters: a plain function that reads a vector parameter (or a scalar
  # parameter table such as sm_lookup/sm_interp of length 1) can be traced now
  # that the solve supplies the parameters' lengths (r_trace_at_solve())
  vec_params <- names(params)[
    lengths(params) > 1L | vapply(params, function(v) !is.null(dim(v)), logical(1))
  ]
  all_params <- names(params)
  tracing <- length(all_params) > 0L && auto_r_enabled()
  traceable <- function(leaf) {
    if (
      !auto_r_enabled() ||
        !is.null(leaf$native) ||
        !is.function(leaf$fn) ||
        !identical(leaf$transform, "identity") ||
        isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE))
    ) {
      return(FALSE)
    }
    if (!is.null(leaf$rc) && !r_static_fits(leaf$rc, environment(leaf$fn), params)) {
      return(TRUE)
    }
    if (!is.null(leaf$warm_lens)) {
      fargs <- names(formals(leaf$fn)) %||% character()
      if (!identical(leaf$warm_lens, r_arg_lens(fargs, params))) {
        return(TRUE)
      }
      if (!r_consts_fit(leaf$rc$consts, environment(leaf$fn))) {
        return(TRUE)
      }
      return(FALSE)
    }
    if (!is.null(leaf$output)) {
      return(
        is.null(leaf$rc) &&
          is.numeric(leaf$output) &&
          length(leaf$output) == 1L &&
          leaf$output >= 1L
      )
    }
    if (!tracing || !(is.null(leaf$rc) || isTRUE(leaf$traced))) {
      return(FALSE)
    }
    fargs <- names(formals(leaf$fn))
    if (any(fargs %in% vec_params)) {
      return(TRUE)
    }
    is.null(leaf$rc) && is.null(leaf$axis_ir) && any(fargs %in% all_params)
  }
  # A function of `t`, `d` and data columns that the syntax translation
  # compiles whole is traced too: the trace's lowering stages its expensive
  # parts on fewer axes as tables (smkov::ir::stage_roots()). The traced
  # leaf replaces it only when it has such a stage and rows are long enough
  # to read one, so every other function keeps its translation.
  stageable <- function(leaf) {
    auto_r_enabled() &&
      grid$Wt >= engine_const("stage_min_cells") &&
      !is.null(leaf$rc) &&
      !isTRUE(leaf$traced) &&
      is.null(leaf$rc$stage) &&
      is.null(leaf$native) &&
      is.null(leaf$output) &&
      is.function(leaf$fn) &&
      !isTRUE(attr(leaf$fn, "sm_fitted_model", exact = TRUE)) &&
      all(c("t", "d") %in% names(formals(leaf$fn))) &&
      any(names(formals(leaf$fn)) %in% names(data))
  }
  compile_leaf <- function(leaf, separate = FALSE) {
    if (traceable(leaf)) {
      leaf <- r_trace_at_solve(leaf, params, fields)
    } else if (stageable(leaf)) {
      # Whether a trace has a stage depends on the code, the kinds of its
      # inputs and the functions it calls from its environment: solving the
      # same model again does not trace it again only to find that it has none.
      fn <- leaf$fn
      kinds <- trace_arg_kinds(names(formals(fn)), params)
      key <- list(body(fn), formals(fn), kinds, environment(fn))
      seen <- .sm_env$unstaged
      if (!any(vapply(seen, identical, TRUE, key))) {
        traced <- r_trace_at_solve(leaf, params, fields)
        if (!is.null(traced$rc$stage)) {
          traced$auto <- leaf$auto
          leaf <- traced
        } else {
          cache_append("unstaged", key)
        }
      }
    }
    if (is.null(leaf$rc)) {
      return(leaf)
    }
    separate <- separate && !is.null(leaf$rc$tables) && identical(leaf$transform, "identity")
    key <- paste0(
      if (separate) {
        "s"
      } else {
        "u"
      },
      leaf$uid,
      ":",
      leaf$output %||% 0L
    )
    hit <- done[[key]]
    if (is.null(hit)) {
      if (is.null(shared_tables) && reuse_enabled()) {
        assign("shared_tables", r_table_interner(), envir = compiler_frame)
      }
      hit <- r_compile_leaf(
        leaf,
        data,
        params,
        fields,
        grid,
        n,
        batch_size,
        separate = separate,
        shared_tables = shared_tables,
        cache = cache
      )
      assign(key, hit, envir = done)
    }
    hit
  }
  function(spec) {
    # most specs have no sm_r() leaves: leave them as they are, cheaply,
    # since this runs for every intensity and payment in every solve
    if (is.null(spec)) {
      return(spec)
    }
    leaves <- unlist(spec$terms, recursive = FALSE)
    if (
      !length(leaves) || all(vapply(leaves, function(l) is.null(l$rc) && !traceable(l), logical(1)))
    ) {
      return(spec)
    }
    if (length(leaves) == 1L) {
      leaf <- compile_leaf(leaves[[1L]], separate = TRUE)
      spec$terms <- leaf$separated_terms %||% list(list(leaf))
      return(spec)
    }
    spec$terms <- lapply(spec$terms, function(term) {
      out <- list()
      expanded <- FALSE
      for (lf in term) {
        res <- compile_leaf(lf, separate = TRUE)
        if (!is.null(res$separated_terms) && length(res$separated_terms) == 1L) {
          out <- c(out, res$separated_terms[[1L]])
          expanded <- TRUE
        } else if (!is.null(res$separated_terms)) {
          out <- c(out, list(compile_leaf(lf, separate = FALSE)))
        } else {
          out <- c(out, list(res))
        }
      }
      if (expanded && length(out) > 2L) {
        is_num <- vapply(
          out,
          function(x) {
            is.null(x$fn) &&
              is.null(x$native) &&
              is.numeric(x$value) &&
              length(x$value) == 1L &&
              is.finite(x$value) &&
              identical(x$transform %||% "identity", "identity")
          },
          logical(1)
        )
        is_1d_non_b <- vapply(
          out,
          function(x) {
            nat <- x$native
            !is.null(nat) &&
              is.null(nat$stage) &&
              !isTRUE(nat$xgboost) &&
              !length(nat$data) &&
              identical(x$transform %||% "identity", "identity") &&
              (isTRUE(nat$uses_t) != isTRUE(nat$uses_d))
          },
          logical(1)
        )
        if (any(is_num) && any(is_1d_non_b)) {
          sc <- prod(vapply(out[is_num], function(x) x$value, numeric(1)))
          tgt <- which(is_1d_non_b)[[1L]]
          lf_t <- out[[tgt]]
          lf_t$scale <- (lf_t$scale %||% 1) * sc
          lf_t$native$scale <- lf_t$scale
          lf_t$uid <- new_identity()
          out[[tgt]] <- lf_t
          out <- out[!is_num]
        }
      }
      out
    })
    spec
  }
}

# A plain function that reads a parameter with several values, traced now
# that the solve gives the parameters' lengths, as a leaf for the compiled
# path (or the original leaf with the reason it stays in R). The session keeps traces by the
# function's code and environment and the lengths (.sm_env$traced, at most
# 64), since a trace can take a quarter of a second and a model is often
# solved many times; the values of the parameters are not part of it.
r_trace_at_solve <- function(leaf, params, fields) {
  fn <- leaf$fn
  args <- names(formals(fn)) %||% character()
  if ("..." %in% args || any(args %in% names(fields))) {
    return(leaf)
  }
  kinds <- trace_arg_kinds(args, params)
  out_col <- if (!is.null(leaf$output)) {
    as.integer(leaf$output)
  } else {
    NULL
  }
  # at least two kinds of input, or one axis with a parameter table/vector (or multi-output)
  non_param_kinds <- ("t" %in% args) + ("d" %in% args) + any(!args %in% c("t", "d", names(params)))
  if (
    is.null(out_col) &&
      (non_param_kinds < 1L || (non_param_kinds < 2L && !any(args %in% names(params))))
  ) {
    return(leaf)
  }
  warm_lens <- r_arg_lens(args, params)
  lens <- warm_lens
  if (
    !is.null(leaf$rc) &&
      !is.null(leaf$warm_lens) &&
      identical(leaf$warm_lens, warm_lens) &&
      r_consts_fit(leaf$rc$consts, environment(fn)) &&
      r_static_fits(leaf$rc, environment(fn), params)
  ) {
    return(leaf)
  }
  if (!is.null(out_col)) {
    # Multi-output function (exits =, intensity_group(), bind_intensity()):
    # trace once across all outputs and lower output column `out_col` with
    # shared IR graph nodes so staged/axis tables are interned across exits.
    mreg <- .sm_env$multi_traced
    tr_hit <- NULL
    for (hit in mreg) {
      if (
        identical(hit$body, body(fn)) &&
          identical(hit$formals, formals(fn)) &&
          identical(hit$env, environment(fn)) &&
          identical(hit$lens, lens) &&
          r_static_fits(hit$tr, environment(fn), params)
      ) {
        tr_hit <- hit
        break
      }
    }
    if (is.null(tr_hit)) {
      tr <- tryCatch(trace_function(fn, kinds, param_values = params), error = trace_error)
      tr_hit <- list(
        body = body(fn),
        formals = formals(fn),
        env = environment(fn),
        lens = lens,
        tr = tr
      )
      cache_append("multi_traced", tr_hit)
    }
    tr <- tr_hit$tr
    if (!isTRUE(tr$ok) || out_col < 1L || out_col > length(tr$out)) {
      return(r_traced_leaf(leaf, NULL, report_trace_reason(tr, fn)))
    }
    tr_k <- tr
    tr_k$out <- tr$out[out_col]
    rc <- tryCatch(ir_lower_cached(tr_k, fn), error = trace_error)
    if (is.null(rc) || identical(rc$ok, FALSE)) {
      return(r_traced_leaf(leaf, NULL, report_trace_reason(rc %||% tr_k, fn)))
    }
    if (length(tr$static_ext)) {
      rc$static_ext <- tr$static_ext
    }
    if (length(tr$static_params)) {
      rc$static_params <- tr$static_params
    }
    return(r_traced_leaf(leaf, rc, NULL))
  }
  reg <- .sm_env$traced
  for (hit in reg) {
    if (
      !identical(hit$body, body(fn)) ||
        !identical(hit$formals, formals(fn)) ||
        !identical(hit$env, environment(fn)) ||
        !identical(hit$lens, lens)
    ) {
      next
    }
    if (!is.null(hit$rc)) {
      if (
        !r_consts_fit(hit$rc$consts, environment(fn)) ||
          !r_static_fits(hit$rc, environment(fn), params)
      ) {
        next
      }
    }
    return(r_traced_leaf(leaf, hit$rc, hit$trace_failure))
  }
  out <- r_try_trace(fn, kinds, lower = ir_lower_cached, param_values = params)
  entry <- c(list(body = body(fn), formals = formals(fn), env = environment(fn), lens = lens), out)
  cache_append("traced", entry)
  r_traced_leaf(leaf, out$rc, out$trace_failure)
}
r_traced_leaf <- function(leaf, rc, reason = NULL) {
  if (is.null(rc)) {
    if (is.null(leaf$rc)) {
      leaf$trace_failure <- reason
    }
    return(leaf)
  }
  leaf$trace_failure <- NULL
  leaf$rc <- rc
  leaf$auto <- TRUE
  leaf$traced <- TRUE
  leaf$warm_lens <- NULL
  leaf
}
