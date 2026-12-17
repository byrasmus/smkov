# Execution report and leaf diagnostics (sm_report()).

report_new <- function() {
  r <- new.env(parent = emptyenv())
  r$info <- new.env(parent = emptyenv())
  r$n <- new.env(parent = emptyenv())
  r$sec <- new.env(parent = emptyenv())
  r$recompute <- new.env(parent = emptyenv())
  r
}

report_clock <- function() unclass(Sys.time())

report_tier <- function(leaf, dynamic = FALSE) {
  if (dynamic) return("D")
  if (is.null(leaf$native)) return("C")
  switch(leaf$label %||% "",
    "sm_cpp() function" = "A-opaque",
    "sm_native() function" = if (isTRUE(leaf$native$has_source)) "A-opaque" else "B",
    "A"
  )
}

report_recompute_text <- function(bits) if (is.null(bits) || !bits) "" else .sm_ir_recompute_text(as.integer(bits))

report_expression <- function(expr) {
  if (!is.character(expr)) return(r_show(expr))
  code <- trimws(gsub("[[:space:]]+", " ", expr))
  if (nchar(code) > 100L) code <- paste0(substr(code, 1L, 97L), "...")
  paste0("`", code, "`")
}

report_reason <- function(code, advice, expr = NULL, traceable = FALSE) {
  if (!is.null(expr)) advice <- paste0("Expression ", report_expression(expr), ". ", advice)
  list(traceable = traceable, code = code, advice = advice)
}

report_trace_mismatch <- function(detail = NULL, expr = NULL) {
  report_reason(
    "N05",
    paste0(if (!is.null(detail)) paste0("The compiled check differed (", detail, "). "),
           "Write the function so each point depends only on its own inputs, ",
           "for example use pmax() instead of max() over points. See ?sm_report."),
    expr
  )
}

report_vector_shape <- function(expr = NULL) {
  report_reason("N04", "Return one value per input point as a vector, or one number shared by every point. See ?solve_model.", expr)
}

report_signature_reason <- function(fn) {
  if (isTRUE(attr(fn, "sm_fitted_model", exact = TRUE))) {
    return(report_reason("N13", "intensity_from_model() uses predict() in R. For compilation, express the fitted calculation as a plain R model function. See ?intensity_from_model.", quote(stats::predict)))
  }
  if ("..." %in% names(formals(fn))) {
    return(report_reason("N06", "Name every input as an argument instead of `...`. See ?sm_r.", quote(...)))
  }
  NULL
}

report_native_reason <- function(tier, dims, native = NULL) {
  if (tier == "B") {
    return(list(traceable = FALSE, code = "N10",
                advice = "This sm_native() pointer has no source text. Define it with SM_POINT_SOURCE() in your package, or supply a plain R function or sm_cpp() code. See ?sm_native."))
  }
  if (tier == "A-opaque" && isTRUE(native$scalar_fallback)) {
    return(report_reason("N09", "The code compiled in scalar mode. Use real for expressions that depend on t or d and select() for their conditions. See ?sm_cpp.", native$code))
  }
  if (tier == "A-opaque" && length(dims) == 3L) {
    return(report_reason("N08", "This sm_cpp() code varies over individuals, time and duration. Use a plain R function or split separable parts with sm_product() or sm_sum(). See ?sm_cpp.", native$code))
  }
  NULL
}

report_probability_reason <- function(fn) {
  report_reason("N11", "The probability callback runs at each recording time. Use prob_state() or another prob_*() output if it records what you need. See ?prob_state.", body(fn))
}

report_trace_reason <- function(tr, fn, grouped = FALSE) {
  expr <- tr$call %||% body(fn)
  if (isTRUE(tr$ok)) {
    if (!grouped && length(tr$out) != 1L) return(report_vector_shape(expr))
    size <- ir_size(tr)
    if (size > engine_const("max_compiled")) {
      return(report_reason(
        "N14",
        sprintf("The trace has %d operations, above the unrolled limit of %d. Use a closed-form expression in R if one exists, or write the loop in sm_cpp(). See ?sm_cpp.", size, engine_const("max_compiled")),
        expr, traceable = TRUE
      ))
    }
    return(NULL)
  }
  reason <- tr$reason
  if (grepl("invalid subscript type 'list'", reason, fixed = TRUE)) {
    return(report_reason("N03", "Use sm_lookup(table, index - 1) for one-based integer indices, or sm_interp() for interpolation. See ?sm_lookup.", expr))
  }
  if (grepl("symbolic loop bound|symbolic range", reason, ignore.case = TRUE)) {
    return(report_reason("N01", "Loop bound or sequence depends on a varying input (`t`, `d`, or a data column). Use a constant or scalar parameter bound, or express the calculation with ifelse(). See ?sm_r.", expr))
  }
  if (grepl("condition|invalid.*[xy].*type.*(&&|[|][|])", reason)) {
    if (r_is_call(expr, "if") || r_is_call(expr, "while")) expr <- expr[[2L]]
    return(report_reason("N01", "Use ifelse(), pmin() or pmax(), or multiply by a comparison for a condition on values. See ?sm_r.", expr))
  }
  if (grepl("is not in the IR", reason, fixed = TRUE)) {
    return(report_reason("N07", paste0(reason, ". Rewrite it using supported operations or write it in sm_cpp(). See ?sm_r."), expr))
  }
  report_reason("N02", paste0("Tracing stopped with: ", reason, ". Write the arithmetic in R using supported operations, or use sm_cpp(). See ?sm_r."), expr)
}

.unlowered_axis_math <- c("signif", "gamma", "lgamma", "digamma", "trigamma", "acos", "asin", "atan", "cospi", "sinpi", "tanpi")

report_axis_math_reason <- function(fn) {
  calls <- r_calls(body(fn))
  unsupported <- intersect(calls, .unlowered_axis_math)
  known_calls <- c(.r_supported, .ir_stats_calls, "tan", "sinh", "cosh", "sign", "pmin.int", "pmax.int", "as.integer", .unlowered_axis_math)
  if (!length(unsupported) || !all(calls %in% known_calls) || !r_auto_fits(list(calls = calls, consts = list()), environment(fn))) return(NULL)
  expr <- trace_named_calls(body(fn), unsupported)[[1L]]
  reason <- report_trace_reason(list(ok = FALSE, reason = paste0(as.character(expr[[1L]]), "() is not in the IR"), call = expr), fn)
  reason$base_calls <- calls
  reason
}

hint_reason <- function(label, reason) {
  if (!is.null(reason)) sm_hint(reason$code, reason$code, ": ", label, ". ", reason$advice)
}

report_unlowered_reason <- function(fn, per_step) {
  path <- if (per_step) {
    "It runs in R at every time step because it uses individuals, time and duration together."
  } else {
    "It runs in R on its input grid because no compiled expression could be used."
  }
  report_reason("N02", paste(path, "Write the calculation at one point using the arithmetic in ?sm_r. For an intensity or payment, sm_cpp() can also supply the pointwise calculation."), body(fn), traceable = NA)
}

report_classify <- function(fn, grouped = FALSE) {
  signature <- report_signature_reason(fn)
  if (!is.null(signature)) return(signature)
  args <- names(formals(fn)) %||% character()
  tr <- tryCatch(trace_function(fn, trace_arg_kinds(args)), error = trace_error)
  reason <- report_trace_reason(tr, fn, grouped)
  if (!is.null(reason)) return(reason)
  n_pts <- 25L
  pts <- list(t = seq(0.1, 30, length.out = n_pts), d = seq(0.05, 15, length.out = n_pts))
  for (nm in setdiff(args, c("t", "d"))) pts[[nm]] <- seq(20, 70, length.out = n_pts)
  if (!isTRUE(tryCatch(trace_check(tr, pts, n_pts), error = function(e) FALSE))) {
    return(report_trace_mismatch(expr = body(fn)))
  }
  list(traceable = TRUE, code = "", advice = "")
}

report_record_probability <- function(r, secs, fn) {
  if (is.null(r$info$probability)) {
    r$info$probability <- list(label = "`probability` callback", tier = "D", axes = c("b", "n"), trace_failure = report_probability_reason(fn))
    r$n$probability <- 0; r$sec$probability <- 0
  }
  r$n$probability <- r$n$probability + 1
  r$sec$probability <- r$sec$probability + secs
}

report_finish <- function(r, kernel, layout = NULL, device = "cpu", device_name = NULL, row_groups = 0L) {
  if (is.null(r)) return(NULL)
  leaves <- lapply(ls(r$info), function(k) {
    l <- r$info[[k]]
    l$evaluations <- r$n[[k]]; l$seconds <- r$sec[[k]]; l$recompute <- r$recompute[[k]] %||% 0L; l
  })
  structure(
    list(kernel = kernel, kernel_layout = layout, device = device %||% "cpu", device_name = device_name,
         row_groups = as.integer(row_groups %||% 0L), leaves = leaves, kernel_reason = r$kernel_reason,
         gpu_fallback_reason = r$gpu_fallback_reason, gpu_plan_reason = r$gpu_plan_reason, actions = character()),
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
#' @return An object of class `sm_report`: a list with `kernel` (`"compiled"`),
#'   `kernel_layout` (`NULL` or layout label when reported), `device` (`"cpu"`,
#'   `"gpu-1d"`, `"gpu-2d-coop"`, `"gpu-cohort"`, or `"mixed"`), `device_name`
#'   (human-readable device description), `row_groups` (how many groups of
#'   compiled rows that share a subexpression of time, duration and individual
#'   the solver evaluated together; 0 when there were none), `optimal` (`TRUE`
#'   when the report found no per-step R functions or tracing limitations), and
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
#'   `kernel_reason` is `NULL` unless a kernel build error was recorded.
#'   `actions` says what you can do to make the solve faster (empty when the
#'   report knows nothing to do).
#' @examples
#' old <- options(smkov.auto_r = FALSE, smkov.report = TRUE)
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' mortality <- function(t, age) 0.001 * exp(0.08 * (age + t - 40))
#' m <- build_model(ss, transitions = list("alive -> dead" = mortality))
#' res <- solve_model(m, "alive", 5, 4, data = data.frame(age = c(40, 50)))
#' sm_report(res)
#' options(old)
#' @export
sm_report <- function(x) {
  rec <- attr(x, "report")
  if (!inherits(x, "sm_result")) sm_abort("`x` must be a result of solve_model().")
  if (is.null(rec)) sm_abort("This result has no report: solve with options(smkov.report = TRUE) to record one (it costs about 0.1 ms per call).")
  leaves <- rec$leaves
  total <- sum(vapply(leaves, `[[`, 0, "seconds"))
  rows <- lapply(leaves, function(l) {
    cls <- l$trace_failure %||% if (l$tier %in% c("C", "D") && is.function(l$fn)) {
      report_classify(l$fn, grouped = isTRUE(l$grouped))
    } else {
      list(traceable = NA, code = "", advice = "")
    }
    data.frame(
      leaf = l$label, tier = l$tier, axes = paste(l$axes, collapse = ","),
      evaluations = l$evaluations, seconds = l$seconds,
      share = if (!is.na(total) && total > 0) l$seconds / total else NA_real_,
      traceable = cls$traceable, code = cls$code, advice = cls$advice,
      recomputed = report_recompute_text(l$recompute), stringsAsFactors = FALSE
    )
  })
  table <- if (length(rows)) do.call(rbind, rows) else data.frame(
    leaf = character(), tier = character(), axes = character(), evaluations = numeric(),
    seconds = numeric(), share = numeric(), traceable = logical(), code = character(),
    advice = character(), recomputed = character(), stringsAsFactors = FALSE
  )
  classification <- report_classification(rec$kernel, table)
  structure(
    list(kernel = rec$kernel, kernel_layout = rec$kernel_layout, device = rec$device %||% "cpu",
         device_name = rec$device_name, row_groups = as.integer(rec$row_groups %||% 0L),
         optimal = classification$optimal, table = table, kernel_reason = rec$kernel_reason,
         gpu_fallback_reason = rec$gpu_fallback_reason, gpu_plan_reason = rec$gpu_plan_reason,
         actions = as.character(rec$actions)),
    class = "sm_report"
  )
}

report_classification <- function(kernel, table) {
  .sm_report_classify(identical(kernel, "compiled"), table$tier == "D" | nzchar(table$code))
}

report_require_optimal <- function(x) {
  report <- sm_report(x)
  if (report$optimal) return(invisible())
  table <- report$table
  i <- report_classification(report$kernel, table)$first
  if (i > 0L) {
    detail <- if (nzchar(table$code[i])) paste0(" (", table$code[i], "): ", table$advice[i]) else " is evaluated in R at every time step. See ?solve_model."
    sm_abort("Strict solve requires an optimal execution path. ", table$leaf[i], detail)
  }
  if (!is.null(report$kernel_reason)) {
    sm_abort("Strict solve requires the fused kernel (", report$kernel_reason$code, "). ", report$kernel_reason$advice)
  }
  sm_abort("Strict solve requires the fused kernel for every batch, but this solve used the ", report$kernel, " path. See ?solve_model.")
}

#' @export
print.sm_report <- function(x, ...) {
  layout <- if (identical(x$kernel_layout, "separate")) " (each state compiled separately)"
  dev <- x$device_name %||% x$device %||% "cpu"
  rg <- as.integer(x$row_groups %||% 0L)
  cat("Kernel: ", x$kernel, layout, " | device: ", dev, if (rg > 0L) paste0(" | row groups: ", rg),
      if (isTRUE(x$optimal)) " | optimal" else " | not optimal", "\n", sep = "")
  if (!is.null(x$kernel_reason)) cat("  ", x$kernel_reason$code, ": ", x$kernel_reason$advice, "\n", sep = "")
  if (!is.null(x$gpu_fallback_reason)) cat("  GPU fallback: ", x$gpu_fallback_reason, "\n", sep = "")
  for (action in x$actions) cat("To do: ", action, "\n", sep = "")
  t <- x$table
  if (!nrow(t)) { cat("No functions: every intensity and payment is a number.\n"); return(invisible(x)) }
  show <- data.frame(
    leaf = t$leaf, tier = t$tier, axes = ifelse(nzchar(t$axes), t$axes, "-"),
    evaluations = format(t$evaluations, big.mark = ",", scientific = FALSE),
    share = ifelse(is.na(t$share), "", sprintf("%.0f%%", 100 * t$share)),
    code = t$code, stringsAsFactors = FALSE
  )
  print(show, row.names = FALSE, right = FALSE)
  for (i in which(nzchar(t$advice))) cat("  ", t$leaf[i], " (", t$code[i], "): ", t$advice[i], "\n", sep = "")
  invisible(x)
}
