# Intern tabulated IR parts by code and bindings, within this solve. For a
# captured number, the name and lexical environment identify its source.
# Equality of run-time numbers alone does not identify a shared expression.
r_table_interner <- function() {
  seen <- new.env(parent = emptyenv())
  function(native, constants, env) {
    if (!length(constants)) {
      env <- NULL
    }
    code_key <- if (nzchar(native$code %||% "")) {
      native$code
    } else {
      native$ir_key %||% ""
    }
    key <- as.character(nchar(code_key, type = "bytes"))
    inputs <- list(
      native$data,
      native$params,
      native$cpp_data,
      native$cpp_params,
      native$flags,
      native$uses_t,
      native$uses_d,
      native$static_params,
      native$static_ext,
      native$scale %||% 1,
      constants,
      env
    )
    bucket <- seen[[key]]
    for (entry in bucket) {
      if (
        identical(entry$code, code_key) &&
          identical(entry$inputs, inputs) &&
          identical(entry$values, native$values, num.eq = FALSE)
      ) {
        return(entry$uid)
      }
    }
    uid <- new_identity()
    assign(
      key,
      c(bucket, list(list(code = code_key, inputs = inputs, values = native$values, uid = uid))),
      envir = seen
    )
    uid
  }
}

r_compile_tables <- function(tables, env, data, params, fields) {
  lapply(tables, function(term) {
    lapply(term, function(rc) {
      if (is.numeric(rc)) {
        return(rc)
      }
      nat <- r_bind(rc, env, data, params, fields)
      if (nat$uses_t && nat$uses_d && length(nat$data)) {
        stop("part needs all three axes")
      }
      mod <- ir_jit_module(rc$ir_graph, rc$ir_out, nat, rc)
      if (is.null(mod)) {
        mod <- native_module(nat, NA)
      }
      r_bound_module(nat, mod, rc, params)
    })
  })
}

r_table_leaf <- function(part, rc, leaf, env, shared_tables) {
  if (is.numeric(part)) {
    return(new_leaf(value = part, label = leaf$label))
  }
  if (length(leaf$rc$static_params)) {
    part$static_params <- leaf$rc$static_params
  }
  if (length(leaf$rc$static_ext)) {
    part$static_ext <- leaf$rc$static_ext
  }
  uid <- if (!is.null(shared_tables)) {
    shared_tables(part, names(rc$consts), env)
  }
  out <- new_leaf(uid = uid, label = leaf$label, native = part)
  out$ir_key <- rc$ir_key
  out
}

r_bind_stage <- function(leaf, env, data, params, fields, shared_tables, grid, n) {
  bind <- function(stage) {
    tables <- lapply(stage$tables, function(rc) {
      native <- r_bind(rc, env, data, params, fields)
      mod <- ir_jit_module(rc$ir_graph, rc$ir_out, native, rc)
      if (!is.null(mod)) {
        native <- r_bound_module(native, mod, rc, params)
      }
      native$simd <- TRUE
      native
    })
    row <- r_bind(stage$row, env, data, params, fields)
    row$stage_count <- length(tables)
    row$stage_duration <- vapply(tables, function(part) part$uses_d, logical(1))
    row$simd <- TRUE
    if (length(stage$row$ir_cuts)) {
      row$ir_cuts <- as.integer(stage$row$ir_cuts)
      row$gpu_const_map <- rc_const_map(stage$row)
      st_cfg <- ir_stage_config(row, row$ir_cuts, row$stage_duration)
      mod <- ir_jit_module(stage$row$ir_graph, stage$row$ir_out, row, stage$row, stage = st_cfg)
      if (!is.null(mod)) {
        row <- cpp_loaded(row, mod)
        if (isTRUE(mod$jit) && length(row$values) && !is.object(params)) {
          user <- setdiff(row$params, names(row$values))
          if (!any(grepl("[,|]", c(row$data, user))) && !any(startsWith(user, "ext:"))) {
            row <- r_shared_module(row, stage$row, user, staged = TRUE)
          }
        }
      }
    }
    tables <- Map(
      function(part, rc) r_table_leaf(part, rc, leaf, env, shared_tables),
      tables,
      stage$tables
    )
    list(row = row, tables = tables, recompute = stage$recompute %||% 0L)
  }
  stage <- leaf$rc$stage
  out <- bind(stage)
  if (!is.null(stage$extended)) {
    # An upper bound before the batch and its duration cutoff are known.
    points <- n * (grid$Wt * (grid$N - (grid$Kr - 1) / 2))
    if (points >= engine_const("stage_extra_min_points")) {
      out$extended <- tryCatch(bind(stage$extended), error = function(e) NULL)
    }
  }
  out
}

# The whole row in place of a stage, for the caller's reasons
# (smkov::ir::recompute_by_caller()).
recompute_by_caller <- function(bits) .sm_ir_recompute_by_caller(as.integer(bits))

r_compile_leaf <- function(
  leaf,
  data,
  params,
  fields,
  grid,
  n,
  batch_size,
  separate = FALSE,
  shared_tables = NULL,
  cache = NULL
) {
  # A plain R function translated automatically can go back to R at bind
  # time. An explicit sm_r() function still requires valid bindings.
  auto <- isTRUE(leaf$auto)
  plain <- leaf
  plain$rc <- NULL
  plain$auto <- NULL
  # The option is also read here: switched off after the model was built, it
  # still means that nothing of a plain function is compiled.
  if (auto && !auto_r_enabled()) {
    return(plain)
  }
  if (
    !is.null(leaf$unused) &&
      !r_unused_fits(leaf$unused, leaf$fn, names(formals(leaf$fn)), data, params)
  ) {
    plain$axis_ir <- NULL
    return(plain)
  }
  rc <- leaf$rc
  native <- if (auto) {
    tryCatch(r_bind(rc, environment(leaf$fn), data, params, fields), error = identity)
  } else {
    r_bind(rc, environment(leaf$fn), data, params, fields)
  }
  if (inherits(native, "error")) {
    if (inherits(native, "sm_r_derived_field") && ir_axis_enabled()) {
      plain$axis_ir <- r_auto_cached(leaf$fn, axis = TRUE, axis_tables = TRUE)$axis_ir
    }
    return(r_compile_fallback(plain, report_r_binding(native, leaf$fn)))
  }
  # A one-axis table can use the interpreter without building a module
  # (only for single-output leaves; multi-output leaves compile each column).
  if (is.null(leaf$output) && native$uses_t + native$uses_d + (length(native$data) > 0L) < 2L) {
    if (ir_axis_enabled()) {
      plain$axis_ir <- r_auto_cached(leaf$fn, axis = TRUE, axis_tables = TRUE)$axis_ir
    }
    if (!is.null(plain$axis_ir) || !ir_axis_enabled() || !isTRUE(leaf$traced)) {
      return(plain)
    }
  }
  env <- environment(leaf$fn)
  tables <- if (separate && length(leaf$rc$tables)) {
    try_fast_path(
      "separate tables",
      r_compile_tables(leaf$rc$tables, env, data, params, fields)
    )
  }
  compile_whole <- function() {
    jit_mod <- ir_jit_module(rc$ir_graph, rc$ir_out, native, rc)
    if (!is.null(jit_mod)) {
      return(r_bound_module(native, jit_mod, rc, params))
    }
    mod <- tryCatch(native_module(native, NA), error = function(e) e)
    if (inherits(mod, "error")) {
      return(mod)
    }
    cpp_loaded(native, mod)
  }
  if (is.null(tables)) {
    loaded <- compile_whole()
    if (inherits(loaded, "error")) {
      return(r_compile_fallback(plain, report_r_compilation(loaded, leaf$fn)))
    }
    native <- loaded
  }
  bad <- r_check(
    leaf$fn,
    native,
    data,
    params,
    grid,
    n,
    batch_size,
    parts = tables,
    cache = cache,
    output = leaf$output,
    outputs = leaf$outputs
  )
  # If factored tables diverge (e.g. exp(u + v) where a single factor overflows
  # while the unsplit sum stays finite), retry the unsplit compiled leaf cleanly.
  if (!is.null(bad) && !is.null(tables)) {
    tables <- NULL
    loaded <- compile_whole()
    if (inherits(loaded, "error")) {
      return(r_compile_fallback(plain, report_r_compilation(loaded, leaf$fn)))
    }
    native <- loaded
    bad <- r_check(
      leaf$fn,
      native,
      data,
      params,
      grid,
      n,
      batch_size,
      parts = NULL,
      cache = cache,
      output = leaf$output,
      outputs = leaf$outputs
    )
  }
  if (!is.null(bad)) {
    expr <- body(leaf$fn)
    return(r_compile_fallback(
      plain,
      if (inherits(bad, "sm_vector_shape")) {
        report_vector_shape(expr)
      } else {
        report_trace_mismatch(bad, expr)
      }
    ))
  }
  if (!is.null(tables)) {
    terms <- Map(
      function(term, code) {
        Map(function(part, rc) r_table_leaf(part, rc, leaf, env, shared_tables), term, code)
      },
      tables,
      leaf$rc$tables
    )
    return(list(separated_terms = terms))
  }
  if (
    !is.null(leaf$rc$stage) &&
      native$uses_t &&
      native$uses_d &&
      length(native$data) &&
      grid$Wt >= engine_const("stage_min_cells")
  ) {
    native$stage <- tryCatch(
      r_bind_stage(leaf, env, data, params, fields, shared_tables, grid, n),
      error = function(e) NULL
    )
  }
  # Attach traced IR graph for optional GPU OpenCL inlining of 3-axis functions.
  if (!is.null(rc$gpu_ir)) {
    native$gpu_ir <- rc$gpu_ir
    native$gpu_const_map <- rc_const_map(rc)
  }
  # Why parts on fewer axes are computed at each point of the whole row: a
  # stage the caller did not bind counts as the caller's choice.
  counting <- report_wanted() || isTRUE(getOption("smkov.kernel_counters", FALSE))
  native$recompute <- leaf$rc$recompute %||%
    if (counting) {
      ir_recompute_of(leaf$fn, params)
    } else {
      0L
    }
  if (
    is.null(native$stage) && (!is.null(leaf$rc$stage) || grid$Wt < engine_const("stage_min_cells"))
  ) {
    native$recompute <- recompute_by_caller(native$recompute)
  }
  out_uid <- if (!is.null(leaf$output)) {
    new_identity()
  } else if (
    !is.null(shared_tables) &&
      is.null(native$stage) &&
      !isTRUE(native$xgboost) &&
      nzchar(native$code %||% native$ir_key %||% "")
  ) {
    shared_tables(native, names(rc$consts), env)
  } else {
    leaf$uid
  }
  out <- new_leaf(uid = out_uid, label = leaf$label, native = native)
  out$ir_key <- rc$ir_key
  out
}

# Deparse the source and format the reason only when a solve can show it.
r_compile_fallback <- function(leaf, reason) {
  if (
    !isFALSE(getOption("smkov.hints", TRUE)) ||
      isTRUE(getOption("smkov.report", FALSE)) ||
      isTRUE(getOption("smkov.strict", FALSE))
  ) {
    leaf$trace_failure <- reason
  }
  leaf
}
