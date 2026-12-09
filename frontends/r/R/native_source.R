# Build the C++ spec passed to smkov/module/module_source.h.
native_module_spec <- function(native, headers = NULL) {
  nodes <- native$ir_nodes
  hdr_scope <- if (length(native$includes) && any(grepl("smkov", native$includes, fixed = TRUE))) {
    "all"
  } else {
    "native"
  }
  list(
    code = as.character(native$code %||% "")[1L],
    data_names = as.character(native$cpp_data %||% native$data %||% character()),
    param_names = as.character(native$cpp_params %||% native$params %||% character()),
    includes = as.character(native$includes %||% character()),
    flags = as.character(native$flags %||% "")[1L],
    headers_hash = as.character(headers %||% headers_hash(hdr_scope))[1L],
    xgb_specialized = isTRUE(native$xgb_specialized),
    has_stage = !is.null(native$stage_count),
    stage_count = as.integer(native$stage_count %||% 0L),
    stage_duration = as.logical(native$stage_duration %||% logical()),
    ir_node_ids = as.integer(nodes$node %||% integer()),
    ir_node_lines = as.integer(nodes$line %||% integer()),
    ir_node_ops = as.character(nodes$op %||% character())
  )
}

# The module source. Layout of the parameter block handed to the function:
# one offset per parameter (as doubles), then the parameter values.
native_source <- function(native, simd) {
  .sm_emit_native_module(native_module_spec(native), isTRUE(simd))
}

# Only arm counters around a table or the whole native solve. Preparatory
# calls, including parallel probes, run with counters disarmed. Draining
# them ends the scope even if the calculation being observed fails.
ir_count_begin <- function(modules) {
  active <- logical(length(modules))
  counter_frame <- environment() # nolint: object_usage_linter. Written by finish().
  finish <- function() {
    counts <- vector("list", length(modules))
    for (i in which(active)) {
      m <- modules[[i]]
      index <- seq_along(m$nodes$node)
      work <- .sm_ir_control(m$ptr, length(index), FALSE)
      counter_frame$active[i] <- FALSE
      counts[[i]] <- data.frame(
        node = m$nodes$node,
        op = m$nodes$op,
        required = m$required,
        visits = work[index],
        padding = work[length(index) + index],
        leaves = paste(m$leaves, collapse = " | "),
        recompute = m$recompute %||% 0L
      )
    }
    names(counts) <- names(modules)
    counts
  }
  armed <- FALSE
  on.exit(
    if (!armed) {
      finish()
    }
  )
  for (i in seq_along(modules)) {
    m <- modules[[i]]
    .sm_ir_control(m$ptr, length(m$nodes$node), TRUE)
    active[i] <- TRUE
  }
  armed <- TRUE
  finish
}
