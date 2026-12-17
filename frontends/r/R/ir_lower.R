# ---- axis sets (pass 2: bind contexts) ------------------------------------------

# The axis set of every node of a trace (smkov::ir::axes()), as a character
# vector per node (a subset of `order`, in that order). `leaf_axes` gives each
# leaf's axes in the context: list(t = "n", d = "k", age = "b"), say; a leaf
# not in it (a params entry, an `ext` number) and every constant has none. A
# node's axis set is the union of its arguments'.
ir_axes <- function(tr, leaf_axes, order = c("b", "n", "k")) {
  .sm_ir_axes(ir_graph_data(tr$g), leaf_axes, order)
}

ir_size <- function(tr) .sm_ir_size(ir_graph_data(tr$g), as.integer(tr$out))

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

.ir_stats_calls <- c(
  "plogis",
  "qlogis",
  "dlogis",
  "dnorm",
  "dexp",
  "pexp",
  "dweibull",
  "pweibull",
  "dlnorm"
)

expected_function <- function(nm) {
  if (nm %in% c("sm_exp", "sm_lookup", "sm_interp")) {
    get(nm, envir = asNamespace("smkov"))
  } else if (nm %in% .ir_stats_calls) {
    get(nm, envir = asNamespace("stats"))
  } else {
    get0(nm, envir = baseenv(), mode = "function")
  }
}

calls_expected_function <- function(nm, env) {
  identical(get0(nm, envir = env, mode = "function"), expected_function(nm))
}

# Limits, recompute bits and tolerances of the shared C++ engine
# (`.sm_engine_constants()`), read once per session.
engine_const <- function(name = NULL) {
  constants <- .sm_env$engine_constants
  if (is.null(constants)) {
    constants <- .sm_engine_constants()
    .sm_env$engine_constants <- constants
  }
  if (is.null(name)) constants else constants[[name]]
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
  key <- list(
    tr$out,
    tr$args,
    names(formals(fn)),
    tr$ext_lengths,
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

# The lowered IR metadata of a trace (smkov::ir::lower()): input/const metadata,
# graph key, and whether C++ IrFunction should split along axes.
ir_lower <- function(tr, fn) {
  if (!isTRUE(tr$ok) || length(tr$out) != 1L) {
    return(NULL)
  }
  columns <- names(tr$args)[vapply(tr$args, identical, logical(1), "col")]
  g_data <- ir_graph_data(tr$g)
  formals_nm <- names(formals(fn)) %||% character()
  lw <- .sm_ir_lower(g_data, tr$out, tr$ext_lengths, formals_nm, columns)
  if (is.null(lw)) {
    return(NULL)
  }
  part <- tr
  part$out <- lw$main$out
  rc <- c(
    list(
      ir_key = ir_program_key(part),
      ir_graph = g_data,
      ir_out = as.integer(lw$main$out)
    ),
    lw$main$rc
  )
  if (length(tr$inline_tables)) {
    rc$inline_tables <- tr$inline_tables
  }
  rc$recompute <- lw$recompute
  rc$gpu_ir <- list(graph = g_data, out = as.integer(tr$out[1L]))
  rc$split_terms <- as.integer(lw$split_terms %||% 0L)
  rc
}

# ---- in-process IR evaluator and SIMD JIT -----------------------------------

# options(smkov.ir_jit = "auto" | "jit" | "interpret")
# "auto" (default): native AVX2+FMA machine code when supported, else portable
# SIMD bytecode evaluator; "jit": same as "auto"; "interpret": force portable
# SIMD bytecode (zero W^X pages).
ir_jit_mode <- function() {
  v <- getOption("smkov.ir_jit", "auto")
  if (isTRUE(v)) {
    return("auto")
  }
  if (isFALSE(v)) {
    return("interpret")
  }
  if (!is.character(v) || length(v) != 1L || !v %in% c("auto", "jit", "interpret")) {
    sm_abort(
      "`options(smkov.ir_jit)` must be \"auto\", \"jit\", \"interpret\", TRUE or FALSE."
    )
  }
  v
}

# A subtree on fewer axes can be shared across the missing coordinates
# (smkov::ir::stage_roots()): at most three roots; attr(, "optional") holds
# those with a single costly operation.
ir_stage_roots <- function(tr, leaf_axes) .sm_ir_stage_roots(ir_graph_data(tr$g), tr$out, leaf_axes)
