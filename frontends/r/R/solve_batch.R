batch_rows <- function(individuals, batch_size) {
  if (individuals > 0L && individuals <= batch_size) {
    return(list(seq_len(individuals)))
  }
  starts <- seq.int(1L, individuals, by = batch_size)
  max_offset <- batch_size - 1L
  last_full_start <- individuals - max_offset
  lapply(starts, function(first) {
    # Check the start so the end of a full batch fits in the index range.
    last <- if (first <= last_full_start) {
      first + max_offset
    } else {
      individuals
    }
    seq.int(first, last)
  })
}

# ---- one batch --------------------------------------------------------------

eval_input <- function(x, ev, label) {
  if (!is.function(x)) {
    return(as.numeric(x))
  }
  ctx <- new_context("input", c(b = ev$B, n = 1L, k = 1L))
  eval_leaf_values(new_leaf(fn = x, label = label), ctx, ev)$v
}

# Leaves that R evaluates at every time step without a reason shown elsewhere.
hint_per_step <- function(dyn) {
  unclassified <- Filter(function(x) is.null(x$leaf$trace_failure), dyn$leaves)
  if (!length(unclassified)) {
    return(invisible())
  }
  labels <- unique(vapply(unclassified, function(x) x$leaf$label %||% "A function", ""))
  shown <- labels[seq_len(min(3L, length(labels)))]
  sm_hint(
    "per_step",
    paste(shown, collapse = ", "),
    if (length(labels) > 3L) {
      ", ..."
    },
    ": evaluated in R at every time step, because the value varies over individuals, ",
    "time `t` and duration `d` together. This is by far the slowest way a function can ",
    "be evaluated. If it is a product or a sum of a part without `d` and a part of `d` ",
    "alone, write it with sm_product() or sm_sum() (see ?sm_combinators); otherwise ",
    "wrap it in sm_r(), which compiles a function written in base R, or write it with ",
    "sm_cpp()."
  )
}

run_batch <- function(plan, rows, threads) {
  individuals <- length(rows)
  grid <- plan$grid
  full_batch <- individuals == plan$n && identical(rows, seq_len(individuals))
  slice <- function(v) {
    if (length(v) == 1L) {
      rep(v, individuals)
    } else if (full_batch) {
      v
    } else {
      v[rows]
    }
  }
  initial <- prepared_initial_blocks(plan$init, match(plan$states, plan$init$states), slice)
  d0 <- initial$durations # for a probability function (custom_state())
  ev <- batch_evaluator(plan, rows, full_batch, threads)
  answered <- answer_batch(plan, ev, initial)
  dyn <- answered$dyn
  callback <- is.function(plan$probability)
  # Without per-step R evaluation and without a custom probability function,
  # the kernel solves each individual over the whole horizon in one go and
  # records the outputs itself.
  whole <- !length(dyn$leaves) && !callback
  if (ev$hints) {
    if (callback) {
      hint_reason("`probability`", report_probability_reason(plan$probability))
    }
    hint_per_step(dyn)
  }
  ptr <- answered_solver(
    plan,
    answered,
    if (!full_batch) {
      rows
    }
  )
  ir_modules <- if (length(ev$ir_rows)) {
    ir_row_required(ev$ir_rows, grid, individuals)
  }
  plan$clock$lap("tabulate")
  if (whole) {
    solve_whole_batch(ptr, plan, ev, rows, ir_modules, threads)
  } else {
    solve_step_batch(ptr, plan, ev, dyn, d0, rows, ir_modules, threads)
  }
}

# Solve a batch over the whole horizon, on the CPU or a GPU, and collect what
# the engine recorded.
solve_whole_batch <- function(ptr, plan, ev, rows, ir_modules, threads) {
  individuals <- length(rows)
  grid <- plan$grid
  has_cashflows <- !is.null(plan$ir$cf)
  kernel <- if (!is.null(plan$prepared_kernel)) {
    plan$prepared_kernel
  } else if (isTRUE(getOption("smkov.strict", FALSE))) {
    whole_kernel(ptr, plan$count_kernel, wait = TRUE)
  } else {
    whole_kernel(ptr, plan$count_kernel)
  }
  # the structure's solves count towards its compile (kernel_choice())
  waiting <- if (is.list(kernel) && isTRUE(kernel$waiting)) kernel$key
  if (is.list(kernel) && (isTRUE(kernel$pending) || isTRUE(kernel$waiting))) {
    kernel <- NULL
  }
  reason <- kernel$reason
  if (!is.null(reason)) {
    kernel <- NULL
    if (!is.null(plan$report) && is.null(plan$report$kernel_reason)) {
      plan$report$kernel_reason <- reason
    }
    if (ev$hints) {
      sm_hint(reason$code, reason$code, ": ", reason$advice)
    }
  }
  # a compiled kernel that may solve groups gets a measured thread count
  # (thread_choice() in R/utils.R); everything else gets every thread
  key <- if (!plan$count_kernel && isTRUE(kernel$group) && .sm_shared_states(ptr)) {
    thread_key(ptr, individuals, threads)
  }
  used <- if (is.null(key)) {
    threads
  } else {
    thread_choice(key, threads)
  }
  if (length(ir_modules)) {
    read_counts <- ir_count_begin(ir_modules)
    on.exit(read_counts(), add = TRUE)
  }
  seconds <- .sm_run_whole(ptr, used, kernel, plan$device)
  if (!is.null(waiting)) {
    .sm_kernel_solve_time(waiting, seconds)
  }
  dev_rep <- device_after_solve(plan$device)
  if (!is.null(plan$report)) {
    if (
      isTRUE(dev_rep$fell_back) &&
        nzchar(dev_rep$fallback_reason %||% "") &&
        is.null(plan$report$gpu_fallback_reason)
    ) {
      plan$report$gpu_fallback_reason <- dev_rep$fallback_reason
    }
    if (nzchar(dev_rep$plan_reason %||% "") && is.null(plan$report$gpu_plan_reason)) {
      plan$report$gpu_plan_reason <- dev_rep$plan_reason
    }
  }
  ir_rows <- if (length(ir_modules)) {
    read_counts()
  }
  if (!is.null(key) && identical(dev_rep$mode, "cpu")) {
    thread_record(key, threads, used, seconds)
  }
  plan$clock$lap("solve")
  out <- list(
    rows = rows,
    threads = threads,
    kernel = if (is.null(kernel)) {
      "generic"
    } else {
      "compiled"
    },
    device = dev_rep$mode %||% "cpu",
    device_name = dev_rep$device %||% paste0("CPU (", used, " threads)"),
    row_groups = as.integer(dev_rep$row_groups %||% 0L),
    probability = if (!is.null(plan$probability)) {
      recorded_probability(ptr, plan)
    },
    stream_mats = if (has_cashflows) {
      r_cnt <- recording_intervals(grid$N, grid$record_every)
      .sm_streams(
        ptr,
        as.character(seq_len(r_cnt) * as.double(grid$record_every) * grid$h),
        as.integer(threads)
      )
    },
    terminal = if (has_cashflows) {
      .sm_take_cashflows(ptr, FALSE)$terminal
    }
  )
  if (plan$count_kernel) {
    out$ir_counts <- list(tables = ev$ir_tables, kernel = ir_rows)
    counts <- .sm_kernel_counts(ptr)
    if (!is.null(counts)) {
      for (key in c("point_updates", grep("^density_", names(counts), value = TRUE))) {
        names(counts[[key]]) <- plan$states
      }
      out$kernel_counts <- counts
    }
  }
  plan$clock$lap("collect")
  out
}

# Solve a batch one step at a time: R evaluates the leaves of `dyn` at every
# step, and a probability function reads the engine's state at every recording.
solve_step_batch <- function(ptr, plan, ev, dyn, d0, rows, ir_modules, threads) {
  individuals <- length(rows)
  grid <- plan$grid
  has_cashflows <- !is.null(plan$ir$cf)
  callback <- is.function(plan$probability)
  interval_count <- recording_intervals(grid$N, grid$record_every)
  probs <- vector("list", interval_count + 1L)
  streams <- vector("list", interval_count)
  record <- !is.null(plan$probability)
  ir_rows <- NULL
  run_steps <- .sm_run
  if (length(ir_modules)) {
    batch_frame <- environment() # nolint: object_usage_linter. Updated by run_steps().
    run_steps <- function(ptr, from, to, values, threads) {
      # An R callback can do its own solve, so evaluate it before arming.
      force(values)
      read_counts <- ir_count_begin(ir_modules)
      on.exit(read_counts())
      .sm_run(ptr, from, to, values, threads)
      span <- read_counts()
      if (is.null(ir_rows)) {
        assign("ir_rows", span, envir = batch_frame)
      } else {
        for (i in seq_along(span)) {
          batch_frame$ir_rows[[i]]$visits <- ir_rows[[i]]$visits + span[[i]]$visits
          batch_frame$ir_rows[[i]]$padding <- ir_rows[[i]]$padding + span[[i]]$padding
        }
      }
    }
  }
  if (record) {
    probs[[1L]] <- record_probability(ptr, plan, d0, individuals)
  }
  n <- 0L
  for (r in seq_len(interval_count)) {
    n_end <- n + min(grid$N - n, grid$record_every)
    if (!length(dyn$leaves)) {
      run_steps(ptr, n, n_end, list(), threads)
    } else {
      for (m in n:(n_end - 1L)) {
        run_steps(ptr, m, m + 1L, eval_dynamic(dyn, ev, m, grid), threads)
      }
    }
    n <- n_end
    if (record) {
      probs[[r + 1L]] <- record_probability(ptr, plan, d0, individuals)
    }
    if (has_cashflows) {
      streams[[r]] <- .sm_take_cashflows(ptr, TRUE)$stream
    }
  }
  terminal <- if (has_cashflows) {
    .sm_take_cashflows(ptr, FALSE)$terminal
  }
  if (startsWith(plan$device, "gpu")) {
    why <- "step-major models with per-step R functions or custom probability callbacks run on CPU"
    if (isFALSE(getOption("smkov.gpu_fallback", TRUE))) {
      sm_abort("GPU execution unavailable for this model: ", why, ".")
    }
    if (!is.null(plan$report) && is.null(plan$report$gpu_fallback_reason)) {
      plan$report$gpu_fallback_reason <- why
    }
    gpu_warn_fallback(why)
  }
  plan$clock$lap("solve")
  list(
    rows = rows,
    threads = threads,
    kernel = "generic",
    device = "cpu",
    device_name = paste0("CPU (", threads, " threads)"),
    probability = if (record) {
      stack_time(probs, callback)
    },
    streams = streams,
    terminal = terminal,
    ir_counts = if (plan$count_kernel) {
      list(tables = ev$ir_tables, kernel = ir_rows)
    }
  )
}
