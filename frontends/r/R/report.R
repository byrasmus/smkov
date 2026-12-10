# The report: for every leaf of a solve, how
# it was evaluated, on which axes, how many values that took and its share
# of the time spent evaluating leaves. A solve records this cheaply as it goes
# (report_leaf() in answer_table() and answer_factor()); sm_report() turns it into the table.
# A failed trace keeps its reason. The report checks unclassified R functions
# only when the user asks for the report.

report_new <- function() {
  r <- new.env(parent = emptyenv())
  # by uid: what a leaf is (set once), and counters updated in place, so that
  # recording costs a few environment lookups per leaf and batch (or step)
  r$info <- new.env(parent = emptyenv())
  r$n <- new.env(parent = emptyenv())
  r$sec <- new.env(parent = emptyenv())
  r$recompute <- new.env(parent = emptyenv())
  r
}

# Seconds as a plain number (Sys.time() without the difftime arithmetic).
report_clock <- function() unclass(Sys.time())

# The kind of evaluation of a leaf: "A" compiled from an R function (sm_r(),
# or a plain function split and compiled), "A-opaque" sm_cpp() code, "B" an
# sm_native() pointer, "C" an R function evaluated in R on its own grid, "D"
# an R function evaluated in R at every step.
report_tier <- function(leaf, dynamic = FALSE) {
  if (dynamic) {
    return("D")
  }
  if (is.null(leaf$native)) {
    return("C")
  }
  switch(
    leaf$label %||% "",
    "sm_cpp() function" = "A-opaque",
    "sm_native() function" = if (isTRUE(leaf$native$has_source)) {
      "A-opaque"
    } else {
      "B"
    },
    "A"
  )
}

# Whether this solve records a report (options smkov.report or smkov.strict).
report_wanted <- function() {
  isTRUE(getOption("smkov.report", FALSE)) || isTRUE(getOption("smkov.strict", FALSE))
}

# Why a compiled function computes parts on fewer axes than its grid at
# every point (smkov::ir::Recompute), merged over the places it is used.
report_recompute <- function(ev, leaf, bits) {
  r <- ev$report
  if (is.null(r) || is.null(bits) || !bits) {
    return(NULL)
  }
  key <- as.character(leaf$uid)
  r$recompute[[key]] <- bitwOr(r$recompute[[key]] %||% 0L, as.integer(bits))
  NULL
}

report_recompute_text <- function(bits) {
  if (is.null(bits) || !bits) {
    return("")
  }
  .sm_ir_recompute_text(as.integer(bits))
}

report_leaf <- function(
  ev,
  leaf,
  dims,
  sizes,
  secs,
  dynamic = FALSE,
  tier = report_tier(leaf, dynamic)
) {
  r <- ev$report
  if (is.null(r)) {
    return(NULL)
  }
  key <- as.character(leaf$uid)
  n <- prod(sizes[dims])
  old <- r$n[[key]]
  if (is.null(old)) {
    r$info[[key]] <- list(
      label = leaf$owner %||% leaf$label %||% "function",
      tier = tier,
      axes = dims,
      fn = if (is.null(leaf$native)) {
        leaf$fn
      },
      grouped = !is.null(leaf$output),
      trace_failure = leaf$trace_failure %||% report_native_reason(tier, dims, leaf$native)
    )
    r$n[[key]] <- n
    r$sec[[key]] <- secs
    return(NULL)
  }
  if (dynamic && r$info[[key]]$tier != "D") {
    r$info[[key]]$tier <- "D"
  }
  if (!is.null(leaf$axis_ir) && tier == "C") {
    if (r$info[[key]]$tier == "A") {
      r$info[[key]]$tier <- "C"
    }
    if (!is.null(leaf$trace_failure)) {
      r$info[[key]]$trace_failure <- leaf$trace_failure
    }
  }
  if (
    is.null(r$info[[key]]$trace_failure) && r$info[[key]]$tier == "A-opaque" && length(dims) == 3L
  ) {
    r$info[[key]]$trace_failure <- report_native_reason("A-opaque", dims, leaf$native)
  }
  # (the axes are those of the leaf in the first context it is evaluated in)
  r$n[[key]] <- old + n
  if (!is.na(secs)) {
    r$sec[[key]] <- r$sec[[key]] + secs
  }
  NULL
}

report_native_reason <- function(tier, dims, native = NULL) {
  if (tier == "B") {
    return(list(
      traceable = FALSE,
      code = "N10",
      advice = paste0(
        "This sm_native() pointer has no source text. Define it with SM_POINT_SOURCE() ",
        "in your package, or supply a plain R function or sm_cpp() code. See ?sm_native."
      )
    ))
  }
  if (tier == "A-opaque" && isTRUE(native$scalar_fallback)) {
    return(report_reason(
      "N09",
      paste0(
        "The code compiled in scalar mode. Use real for expressions that depend on t or d ",
        "and select() for their conditions. See ?sm_cpp."
      ),
      native$code
    ))
  }
  if (tier == "A-opaque" && length(dims) == 3L) {
    return(report_reason(
      "N08",
      paste0(
        "This sm_cpp() code varies over individuals, time and duration. ",
        "Use a plain R function or split separable parts with sm_product() ",
        "or sm_sum(). See ?sm_cpp."
      ),
      native$code
    ))
  }
  NULL
}

report_probability_reason <- function(fn) {
  report_reason(
    "N11",
    paste0(
      "The probability callback runs at each recording time. Use prob_state() or ",
      "another prob_*() output if it records what you need. See ?prob_state."
    ),
    body(fn)
  )
}

report_record_probability <- function(r, secs, fn) {
  if (is.null(r$info$probability)) {
    r$info$probability <- list(
      label = "`probability` callback",
      tier = "D",
      axes = c("b", "n"),
      trace_failure = report_probability_reason(fn)
    )
    r$n$probability <- 0
    r$sec$probability <- 0
  }
  r$n$probability <- r$n$probability + 1
  r$sec$probability <- r$sec$probability + secs
}

report_no_toolchain <- function() {
  list(
    code = "N12",
    advice = paste0(
      "No working C++ compiler was found. This batch uses the generic kernel. ",
      "Install a C++ toolchain (Rtools on Windows) to use the fused kernel. See ?solve_model."
    )
  )
}

report_kernel_memory <- function(detail) {
  list(
    code = "N17",
    advice = paste0(
      "The compiler ran out of memory compiling a kernel for this model. ",
      "This batch uses the generic kernel. Request fewer outputs if you need only ",
      "some of them, or compile on a machine with more memory. See ?solve_model.\n",
      detail
    )
  )
}

report_kernel_failure <- function(message, detail) {
  list(
    code = "N16",
    advice = paste0(
      message,
      ". This batch uses the generic kernel. ",
      "Report this package error with the model and the details below. See ?solve_model.\n",
      detail
    )
  )
}

# The record a result carries (attr "report"): no functions' values, only the
# functions themselves for the classification later.
report_finish <- function(
  r,
  kernel,
  layout = NULL,
  device = "cpu",
  device_name = NULL,
  row_groups = 0L
) {
  if (is.null(r)) {
    return(NULL)
  }
  keys <- ls(r$info)
  leaves <- lapply(keys, function(k) {
    l <- r$info[[k]]
    l$evaluations <- r$n[[k]]
    l$seconds <- r$sec[[k]]
    l$recompute <- r$recompute[[k]] %||% 0L
    l
  })
  structure(
    list(
      kernel = kernel,
      kernel_layout = layout,
      device = device %||% "cpu",
      device_name = device_name,
      row_groups = as.integer(row_groups %||% 0L),
      leaves = leaves,
      kernel_reason = r$kernel_reason,
      gpu_fallback_reason = r$gpu_fallback_reason,
      gpu_plan_reason = r$gpu_plan_reason
    ),
    class = "sm_report_record"
  )
}

#' Report on how a solve evaluated its intensities and payments
#'
#' For every function evaluated for the requested outputs, how it was
#' evaluated: compiled (tier `A`, or `A-opaque` for [sm_cpp()] code, `B` for
#' an [sm_native()] pointer), in R on its own grid (`C`), or in R at every
#' time step (`D`, the slowest); the axes it varies over in the first place
#' it is evaluated (`b` individuals,
#' `n` time steps, `k` duration cells); how many values that took; and its
#' share of the time spent evaluating functions. For a custom probability callback,
#' `evaluations` counts callback invocations. For a compiled function the
#' kernel evaluates along duration rows (axes `b,n,k`), `evaluations` counts
#' the points of its grid in each place it is used and `seconds` only the
#' preparation: the kernel evaluates such a row once per individual and
#' step for all uses on equal durations, and only on the cells reached so far
#' and the tail, so it computes fewer values, and that time is part of the
#' solve. The solve records this only
#' with `options(smkov.report = TRUE)` (about 0.1 ms per call, a few
#' per cent of the smallest calls). For a function evaluated in
#' R, the report says whether it can be traced (written so the package can
#' see its arithmetic) and, if not, why, with a reason code and what to write
#' instead. When an attempted translation, input binding, compilation or
#' numerical check keeps a function in R, the solve gives the same reason
#' once per code per R session, including the source expression when available.
#' For example, `N15` reports an input that the compiled function cannot bind
#' and `N16` reports a failure to compile or load a translated function.
#' Set `options(smkov.hints = FALSE)` to mute the hints and still record
#' reasons in the report.
#' Set `options(smkov.strict = TRUE)` to record the report and turn an
#' `optimal = FALSE` result into an error. This check is about the execution
#' path and does not measure speed or prove that every operation is necessary.
#'
#' @param x A result of [solve_model()].
#' @return An object of class `sm_report`: a list with `kernel` (`"compiled"`,
#'   `"generic"` or `"mixed"` if batches used both), `kernel_layout` (for a
#'   fused kernel, `"inlined"`, or `"separate"` for a model with more than 32
#'   states, whose kernel compiles each state's code as a function of its own
#'   so that compile time grows about linearly with the model; `NULL` for the
#'   generic kernel), `device` (`"cpu"`, `"gpu-1d"`, `"gpu-2d-coop"`,
#'   `"gpu-cohort"`, or `"mixed"`), `device_name` (human-readable device
#'   description), `row_groups` (how many groups of compiled rows that share a
#'   subexpression of time, duration and individual the solver evaluated
#'   together; 0 when there were none), `optimal` (`TRUE` when
#'   every batch used the fused kernel and the report found no per-step R
#'   functions or tracing limitations), and
#'   `table`, a data frame with one row per function: `leaf`, `tier`, `axes`,
#'   `evaluations`, `seconds`, `share`, `traceable`, `code`, `advice` and
#'   `recomputed`. `recomputed` says why a compiled function computes parts
#'   that vary over fewer axes at every point of its grid instead of once on
#'   their own axes: `"cheap"` (only arithmetic and `exp()`, cheaper to
#'   recompute than to read from a table), `"one costly operation"` (one
#'   `log()`, `sin()` or similar, tabulated only on large rows),
#'   `"duration branch"` (a comparison or rounding of a duration-dependent
#'   value, which must see the exact value), `"table limit"`,
#'   `"row too small"` (too few duration cells to pay for reading tables) or
#'   `"compiled table"` (a compiled function tabulated on fewer than three
#'   axes). `"unexplained"` marks a part the package should have tabulated.
#'   It is empty for functions that compute each part once on its own axes.
#'   `kernel_reason` gives the first reason code and advice when a requested
#'   fused kernel cannot be built or loaded, including when the compiler runs
#'   out of memory on a very large model (`N17`). It is `NULL` when there was
#'   no such failure.
#' @examples
#' # solved in R without compiling (see ?solve_model)
#' old <- options(smkov.kernel = "generic", smkov.auto_r = FALSE,
#'                smkov.report = TRUE)
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' mortality <- function(t, age) 0.001 * exp(0.08 * (age + t - 40))
#' m <- build_model(ss, transitions = list("alive -> dead" = mortality))
#' res <- solve_model(m, "alive", 5, 4, data = data.frame(age = c(40, 50)))
#' sm_report(res)
#' options(old)
#' @export
sm_report <- function(x) {
  rec <- attr(x, "report")
  if (!inherits(x, "sm_result")) {
    sm_abort("`x` must be a result of solve_model().")
  }
  if (is.null(rec)) {
    sm_abort(
      "This result has no report: solve with options(smkov.report = TRUE) to record one ",
      "(it costs about 0.1 ms per call)."
    )
  }
  leaves <- rec$leaves
  total <- sum(vapply(leaves, `[[`, 0, "seconds"))
  rows <- lapply(leaves, function(l) {
    cls <- l$trace_failure
    if (is.null(cls)) {
      cls <- if (l$tier %in% c("C", "D") && is.function(l$fn)) {
        report_classify(l$fn, grouped = isTRUE(l$grouped))
      } else {
        list(traceable = NA, code = "", advice = "")
      }
    }
    data.frame(
      leaf = l$label,
      tier = l$tier,
      axes = paste(l$axes, collapse = ","),
      evaluations = l$evaluations,
      seconds = l$seconds,
      share = if (!is.na(total) && total > 0) {
        l$seconds / total
      } else {
        NA_real_
      },
      traceable = cls$traceable,
      code = cls$code,
      advice = cls$advice,
      recomputed = report_recompute_text(l$recompute),
      stringsAsFactors = FALSE
    )
  })
  table <- if (length(rows)) {
    do.call(rbind, rows)
  } else {
    data.frame(
      leaf = character(),
      tier = character(),
      axes = character(),
      evaluations = numeric(),
      seconds = numeric(),
      share = numeric(),
      traceable = logical(),
      code = character(),
      advice = character(),
      recomputed = character(),
      stringsAsFactors = FALSE
    )
  }
  classification <- report_classification(rec$kernel, table)
  structure(
    list(
      kernel = rec$kernel,
      kernel_layout = rec$kernel_layout,
      device = rec$device %||% "cpu",
      device_name = rec$device_name,
      row_groups = as.integer(rec$row_groups %||% 0L),
      optimal = classification$optimal,
      table = table,
      kernel_reason = rec$kernel_reason,
      gpu_fallback_reason = rec$gpu_fallback_reason,
      gpu_plan_reason = rec$gpu_plan_reason
    ),
    class = "sm_report"
  )
}

report_classification <- function(kernel, table) {
  .sm_report_classify(identical(kernel, "compiled"), table$tier == "D" | nzchar(table$code))
}

report_require_optimal <- function(x) {
  report <- sm_report(x)
  if (report$optimal) {
    return(invisible())
  }
  table <- report$table
  i <- report_classification(report$kernel, table)$first
  if (i > 0L) {
    detail <- if (nzchar(table$code[i])) {
      paste0(" (", table$code[i], "): ", table$advice[i])
    } else {
      " is evaluated in R at every time step. See ?solve_model."
    }
    sm_abort("Strict solve requires an optimal execution path. ", table$leaf[i], detail)
  }
  if (!is.null(report$kernel_reason)) {
    sm_abort(
      "Strict solve requires the fused kernel (",
      report$kernel_reason$code,
      "). ",
      report$kernel_reason$advice
    )
  }
  sm_abort(
    "Strict solve requires the fused kernel for every batch, but this solve used the ",
    report$kernel,
    " path. See ?solve_model."
  )
}

#' @export
print.sm_report <- function(x, ...) {
  layout <- if (identical(x$kernel_layout, "separate")) {
    " (each state compiled separately)"
  }
  dev <- x$device_name %||% x$device %||% "cpu"
  rg <- as.integer(x$row_groups %||% 0L)
  rg_txt <- if (rg > 0L) {
    paste0(" | row groups: ", rg)
  }
  cat(
    "Kernel: ",
    x$kernel,
    layout,
    " | device: ",
    dev,
    rg_txt,
    if (isTRUE(x$optimal)) {
      " | optimal"
    } else {
      " | not optimal"
    },
    "\n",
    sep = ""
  )
  if (!is.null(x$kernel_reason)) {
    cat("  ", x$kernel_reason$code, ": ", x$kernel_reason$advice, "\n", sep = "")
  }
  if (!is.null(x$gpu_fallback_reason)) {
    cat("  GPU fallback: ", x$gpu_fallback_reason, "\n", sep = "")
  }
  t <- x$table
  if (!nrow(t)) {
    cat("No functions: every intensity and payment is a number.\n")
    return(invisible(x))
  }
  show <- data.frame(
    leaf = t$leaf,
    tier = t$tier,
    axes = ifelse(nzchar(t$axes), t$axes, "-"),
    evaluations = format(t$evaluations, big.mark = ",", scientific = FALSE),
    share = ifelse(is.na(t$share), "", sprintf("%.0f%%", 100 * t$share)),
    code = t$code,
    stringsAsFactors = FALSE
  )
  print(show, row.names = FALSE, right = FALSE)
  for (i in which(nzchar(t$advice))) {
    cat("  ", t$leaf[i], " (", t$code[i], "): ", t$advice[i], "\n", sep = "")
  }
  invisible(x)
}
