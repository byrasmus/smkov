# ---- axis sets (pass 2: bind contexts) ------------------------------------------

# The axis set of every node of a trace (smkov::ir::axes()), as a character
# vector per node (a subset of `order`, in that order). `leaf_axes` gives each
# leaf's axes in the context: list(t = "n", d = "k", age = "b"), say; a leaf
# not in it (a params entry, an `ext` number) and every constant has none. A
# node's axis set is the union of its arguments'.
ir_axes <- function(tr, leaf_axes, order = c("b", "n", "k")) {
  .sm_ir_axes(ir_graph_data(tr$g), leaf_axes, order)
}

# ---- splitting by axes ----------------------------------------------------------

# The result of a trace with one output as a sum of products, each factor on
# the smallest axis set it can have (smkov::ir::split()). Returns a list of
# terms, each a list of parts list(axes, ids, inverse), where `ids` are the
# trace's node ids whose product is the part. A negative term gets a factor
# const(-1), added to the trace's graph when it is new.
ir_split <- function(tr, leaf_axes) {
  if (length(tr$out) != 1L) {
    stop("ir_split() takes a trace with one output", call. = FALSE)
  }
  sp <- .sm_ir_split(ir_graph_data(tr$g), tr$out, leaf_axes)
  for (i in seq_along(sp$added$op)) {
    old <- .sm_env$trace_graph
    .sm_env$trace_graph <- tr$g
    id <- ir_node(tr$g, sp$added$op[i], val = sp$added$val[i])
    .sm_env$trace_graph <- old
    if (id != tr$g$n) {
      stop("internal: the split added an unexpected node", call. = FALSE)
    }
  }
  sp$terms
}

# Cut an expression on all three grid axes into smaller tables
# (smkov::ir::table_roots()). Preserve the original binary operations: a
# root sum can have two terms, and a term's product can be cut at its root.
ir_table_roots <- function(tr, leaf_axes) {
  if (length(tr$out) != 1L) {
    return(NULL)
  }
  .sm_ir_table_roots(ir_graph_data(tr$g), tr$out, leaf_axes)
}

# A new closure is traced in its own environment. Reuse the lowering only
# after that trace proves that the graph and input shapes match. Keep exact
# node order because the emitted code and operation counters use its ids.
ir_lower_needs_cpp <- function() {
  identical(ir_jit_mode(), "off") ||
    isTRUE(.sm_env$recording) ||
    isTRUE(getOption("smkov.kernel_counters", FALSE))
}

ir_lower_cached <- function(tr, fn) {
  if (!isTRUE(tr$ok)) {
    return(NULL)
  }
  g <- tr$g
  # Large parameter blocks can create many leaf nodes even when the emitted
  # function is short. Bound the graphs retained by this process-local cache.
  if (!reuse_enabled() || g$n > 4096L) {
    return(ir_lower(tr, fn))
  }
  gd <- ir_graph_data(g)
  emit_code <- ir_lower_needs_cpp()
  key <- list(
    tr$out,
    tr$args,
    names(formals(fn)),
    tr$ext_lengths,
    emit_code,
    gd$op,
    gd$args,
    gd$val,
    gd$name,
    tr$inline_tables
  )
  cache <- .sm_env$lowered_ir
  for (entry in cache) {
    if (identical(entry$key, key, num.eq = FALSE)) {
      return(entry$rc)
    }
  }
  rc <- ir_lower(tr, fn)
  if (!is.null(rc)) {
    cache_append("lowered_ir", list(key = key, rc = rc))
  }
  rc
}

# The compiled sources of a trace (smkov::ir::lower()): the whole function
# and, for a function of `t`, `d` and data columns, either smaller tables or
# staged subexpressions. Each source carries the key of the part it computes.
ir_lower <- function(tr, fn) {
  emit_code <- ir_lower_needs_cpp()
  if (!isTRUE(tr$ok) || length(tr$out) != 1L) {
    return(NULL)
  }
  columns <- names(tr$args)[vapply(tr$args, identical, logical(1), "col")]
  g_data <- ir_graph_data(tr$g)
  formals_nm <- names(formals(fn)) %||% character()
  lw <- .sm_ir_lower(g_data, tr$out, tr$ext_lengths, formals_nm, columns, emit_code)
  if (is.null(lw)) {
    return(NULL)
  }
  keyed <- function(
    x,
    part_flag = FALSE,
    cuts = integer(),
    dur_cuts = integer(),
    graph_data = g_data,
    trace_obj = tr
  ) {
    if (is.numeric(x)) {
      return(x)
    }
    part <- trace_obj
    part$out <- x$out
    lazy <- if (!emit_code) {
      list(
        graph = graph_data,
        out = as.integer(x$out),
        ext_lengths = trace_obj$ext_lengths,
        formals = formals_nm,
        part = part_flag,
        cuts = as.integer(cuts),
        duration_cuts = as.integer(dur_cuts)
      )
    }
    res <- c(
      list(
        ir_key = ir_program_key(part),
        ir_graph = graph_data,
        ir_out = as.integer(x$out),
        ir_lazy_cpp = lazy
      ),
      x$rc
    )
    if (length(trace_obj$inline_tables)) {
      res$inline_tables <- trace_obj$inline_tables
    }
    res
  }
  stage <- function(s) {
    cuts <- as.integer(s$cuts)
    dcuts <- as.integer(s$duration_cuts)
    row <- keyed(s$row, part_flag = TRUE, cuts = cuts, dur_cuts = dcuts)
    row$ir_cuts <- cuts
    row$ir_duration_cuts <- dcuts
    out <- list(
      tables = lapply(s$tables, keyed, part_flag = TRUE),
      row = row,
      recompute = s$recompute
    )
    if (!is.null(s$extended)) {
      out$extended <- stage(s$extended)
    }
    out
  }
  rc <- keyed(lw$main, part_flag = FALSE)
  rc$recompute <- lw$recompute
  rc$gpu_ir <- list(graph = g_data, out = as.integer(tr$out[1L]))
  if (!is.null(lw$tables)) {
    tg_data <- lw$table_graph %||% g_data
    table_tr <- tr
    if (!is.null(lw$table_graph)) {
      tg_env <- new.env(parent = emptyenv())
      tg_env$op <- lw$table_graph$op
      tg_env$args <- lw$table_graph$args
      tg_env$val <- lw$table_graph$val
      tg_env$name <- lw$table_graph$name
      tg_env$n <- length(lw$table_graph$op)
      tg_env$inline_tables <- tr$inline_tables
      table_tr$g <- tg_env
    }
    rc$tables <- lapply(lw$tables, function(term) {
      lapply(term, keyed, part_flag = TRUE, graph_data = tg_data, trace_obj = table_tr)
    })
  }
  if (!is.null(lw$stage)) {
    rc$stage <- stage(lw$stage)
  }
  rc
}

# ---- in-process IR evaluator and SIMD JIT -----------------------------------

# options(smkov.ir_jit = "auto" | "jit" | "interpret" | "off")
# "auto" (default): native AVX2+FMA machine code when supported, else portable
# SIMD bytecode evaluator; "jit": same as "auto"; "interpret": force portable
# SIMD bytecode (zero W^X pages); "off": use external C++ compiler (R CMD SHLIB).
ir_jit_mode <- function() {
  v <- getOption("smkov.ir_jit", "auto")
  if (isTRUE(v)) {
    return("auto")
  }
  if (isFALSE(v)) {
    return("off")
  }
  if (!is.character(v) || length(v) != 1L || !v %in% c("auto", "jit", "interpret", "off")) {
    sm_abort(
      "`options(smkov.ir_jit)` must be \"auto\", \"jit\", \"interpret\", \"off\", TRUE or FALSE."
    )
  }
  v
}

ir_jit_param_names <- function(native, rc) {
  if (!length(native$params)) {
    return(character())
  }
  out <- native$params
  from_env <- rc_const_map(rc)[out]
  known <- !is.na(from_env)
  out[known] <- paste0("ext:", from_env[known])
  out
}

# Compile an IR graph root in process (session-cached). Returns NULL when
# in-process compilation is disabled or unavailable for this graph.
ir_jit_module <- function(graph, out, native, rc, stage = NULL) {
  mode <- ir_jit_mode()
  if (identical(mode, "off")) {
    return(NULL)
  }
  if (isTRUE(.sm_env$recording)) {
    return(NULL)
  }
  if (isTRUE(getOption("smkov.kernel_counters", FALSE))) {
    return(NULL)
  }
  if (is.null(graph) || is.null(out)) {
    return(NULL)
  }
  allow_jit <- !identical(mode, "interpret")
  dnames <- as.character(native$data %||% character())
  pnames <- ir_jit_param_names(native, rc)
  stage_key <- if (!is.null(stage)) {
    paste(
      stage$stage_par_start,
      stage$b_data_col,
      paste(stage$cuts, collapse = ","),
      paste(as.integer(stage$cut_varies_d), collapse = ","),
      sep = ":"
    )
  } else {
    ""
  }
  cache_key <- if (nzchar(rc$ir_key %||% "")) {
    paste(
      rc$ir_key,
      paste(dnames, collapse = ","),
      paste(pnames, collapse = ","),
      as.integer(allow_jit),
      stage_key,
      sep = "|"
    )
  } else {
    ""
  }
  tryCatch(
    .sm_ir_compile(graph, as.integer(out), dnames, pnames, allow_jit, stage, cache_key),
    error = function(e) NULL
  )
}

# A subtree on fewer axes can be shared across the missing coordinates
# (smkov::ir::stage_roots()): at most three roots; attr(, "optional") holds
# those with a single costly operation.
ir_stage_roots <- function(tr, leaf_axes) .sm_ir_stage_roots(ir_graph_data(tr$g), tr$out, leaf_axes)

# For a function compiled as one row without the IR's lowering (a part of a
# split function, say): why its operations on fewer axes are computed at
# each point (smkov::ir::Recompute bits). 0 when it does not trace or is
# not a function of `t`, `d` and data columns.
ir_recompute_of <- function(fn, params) {
  args <- names(formals(fn)) %||% character()
  if (!all(c("t", "d") %in% args)) {
    return(0L)
  }
  kinds <- trace_arg_kinds(args, params)
  # The reasons follow from the code, the kinds of its inputs and the
  # functions it calls from its environment; the same model is traced once.
  key <- list(body(fn), formals(fn), kinds, environment(fn))
  seen <- .sm_env$recompute_of
  for (hit in seen) {
    if (identical(hit$key, key)) {
      return(hit$bits)
    }
  }
  tr <- tryCatch(trace_function(fn, kinds), error = function(e) NULL)
  bits <- if (!isTRUE(tr$ok) || length(tr$out) != 1L) {
    0L
  } else {
    columns <- names(kinds)[vapply(kinds, identical, logical(1), "col")]
    leaf_axes <- c(
      list(t = "n", d = "k"),
      stats::setNames(rep(list("b"), length(columns)), columns)
    )
    .sm_ir_recompute(ir_graph_data(tr$g), tr$out, leaf_axes)
  }
  cache_append("recompute_of", list(key = key, bits = bits))
  bits
}

# ---- C++ from the IR (the front end of the compiled path for traced functions) --

# The trace of `fn` as the translation sm_r() makes (r_translate()): C++ code
# for the body of a compiled function (smkov::ir::to_cpp()), and what the
# code reads, so that the compiled path (r_bind(), r_check(),
# r_compile_leaf()) handles it as any translated function.
ir_cpp <- function(tr, fn, part = FALSE, cuts = integer(), duration_cuts = integer()) {
  if (length(tr$out) != 1L) {
    stop("ir_cpp() takes a trace with one output", call. = FALSE)
  }
  rc <- .sm_ir_cpp(
    ir_graph_data(tr$g),
    tr$out,
    tr$ext_lengths,
    names(formals(fn)) %||% character(),
    part,
    as.integer(cuts),
    as.integer(duration_cuts)
  )
  c(list(ir_key = ir_program_key(tr)), rc)
}
