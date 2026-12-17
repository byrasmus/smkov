# Execution devices (CPU and optional zero-SDK OpenCL GPU):
# - sm_devices() lists the host CPU and any detected OpenCL GPUs with memory,
#   strict IEEE-754 float64 capability, and unavailability reasons.
# - A one-time isolated subprocess probe verifies each unseen GPU driver before
#   the main R session compiles OpenCL kernels on it; crashing drivers are
#   blocked and fall back cleanly to CPU.
# - Runtime CPU-vs-GPU calibration timings are persisted across sessions in
#   `devices.tsv` next to `threads.tsv` via the shared C++ calibration store
#   (timings and launch mode names only, never numerical solve results).

.sm_device_choices <- c("auto", "cpu", "gpu", "gpu:1d", "gpu:2d", "gpu:cohort")

check_device <- function(device) {
  if (is.null(device)) {
    device <- getOption("smkov.device", "auto")
  }
  if (
    !is.character(device) ||
      length(device) != 1L ||
      is.na(device) ||
      !device %in% .sm_device_choices
  ) {
    sm_abort(
      "`device` / `smkov.device` must be one of ",
      paste0("\"", .sm_device_choices, "\"", collapse = ", "),
      "."
    )
  }
  device
}

#' Execution devices available to the solver
#'
#' Lists the host CPU (always available) and every OpenCL GPU detected at run
#' time, together with memory, strict IEEE-754 float64 capability, and the
#' reason a device cannot be used if unavailable.
#'
#' GPU support loads the system OpenCL driver dynamically at run time and
#' requires no GPU SDK at installation. When OpenCL finds no GPU,
#' `sm_devices()` returns only the host CPU. GPUs that lack suitable float64
#' support are listed as unusable, and [solve_model()] uses the CPU automatically
#' when no usable GPU is available.
#'
#' Set `options(smkov.gpu_device = n)` to select the whole-number GPU index
#' shown here, or use `-1` for automatic selection. `smkov.gpu_max_chunk`
#' accepts a non-negative whole number, with `0` for automatic GPU chunking.
#'
#' @return A data frame of class `sm_devices` with one row per device and
#'   columns:
#'   * `index`: `NA` for the host CPU, or the zero-based OpenCL device index,
#'   * `type`: `"cpu"` or `"gpu"`,
#'   * `name`: device name (with the SIMD instruction set available to the
#'     compiled CPU backend),
#'   * `vendor`: `"host"`, `"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`, or
#'     `"Other"`,
#'   * `driver`: driver version string for GPUs (empty for the CPU),
#'   * `compute_units`: OpenMP thread count for the CPU, compute units for GPUs,
#'   * `vram_gb`: device memory in GiB (`NA` for the CPU),
#'   * `fp64_ok`: whether the device supports strict IEEE-754 float64,
#'   * `usable`: whether the device can run solves in this session,
#'   * `reason`: empty when usable, otherwise why the device cannot be used.
#' @examples
#' sm_devices()
#' @seealso [solve_model()] for the `device` argument and `smkov.device`
#'   option.
#' @export
sm_devices <- function() {
  cpu <- data.frame(
    index = NA_integer_,
    type = "cpu",
    name = paste0("CPU (", .sm_cpu_isa(), ")"),
    vendor = "host",
    driver = "",
    compute_units = as.integer(.sm_openmp_procs()),
    vram_gb = NA_real_,
    fp64_ok = TRUE,
    usable = TRUE,
    reason = "",
    stringsAsFactors = FALSE
  )
  if (isTRUE(getOption("smkov.gpu_simulate_unavailable", FALSE))) {
    return(structure(cpu, class = c("sm_devices", "data.frame")))
  }
  gpus <- tryCatch(.sm_gpu_devices(), error = function(e) NULL)
  if (is.null(gpus) || !nrow(gpus)) {
    return(structure(cpu, class = c("sm_devices", "data.frame")))
  }
  probes <- gpu_probe_saved()
  n <- nrow(gpus)
  usable <- as.logical(gpus$fp64_ok)
  reason <- as.character(gpus$reason)
  for (i in seq_len(n)) {
    fp <- gpus$fingerprint[i]
    pr <- probes[[fp]]
    if (is.list(pr) && isFALSE(pr$ok)) {
      usable[i] <- FALSE
      if (!nzchar(reason[i])) {
        reason[i] <- as.character(pr$reason %||% "driver safety probe failed")
      }
    }
  }
  gpu_rows <- data.frame(
    index = as.integer(gpus$index),
    type = rep("gpu", n),
    name = as.character(gpus$name),
    vendor = as.character(gpus$vendor),
    driver = as.character(gpus$driver),
    compute_units = as.integer(gpus$compute_units),
    vram_gb = as.numeric(gpus$vram_gb),
    fp64_ok = as.logical(gpus$fp64_ok),
    usable = usable,
    reason = reason,
    stringsAsFactors = FALSE
  )
  out <- rbind(cpu, gpu_rows)
  rownames(out) <- NULL
  structure(out, class = c("sm_devices", "data.frame"))
}

#' @export
print.sm_devices <- function(x, ...) {
  cat(
    "<sm_devices> ",
    nrow(x),
    " device",
    if (nrow(x) == 1L) {
      ""
    } else {
      "s"
    },
    "\n",
    sep = ""
  )
  show <- data.frame(
    type = x$type,
    name = x$name,
    vendor = x$vendor,
    units = x$compute_units,
    vram_gb = ifelse(is.na(x$vram_gb), "-", sprintf("%.2f", x$vram_gb)),
    fp64 = ifelse(x$fp64_ok, "yes", "no"),
    usable = ifelse(x$usable, "yes", "no"),
    reason = x$reason,
    stringsAsFactors = FALSE
  )
  print(show, row.names = FALSE, right = FALSE)
  if (!any(x$type == "gpu")) {
    cat("No OpenCL GPU detected; CPU backend active.\n")
  }
  invisible(x)
}

# ---- one-time isolated GPU driver safety probe -------------------------------

gpu_probe_file <- function() file.path(cpp_cache_dir(), "gpu_probe.tsv")

gpu_probe_saved <- function() {
  tryCatch(.sm_load_gpu_probes(gpu_probe_file()), error = function(e) list())
}

gpu_probe_save <- function(fingerprint, ok, reason) {
  try(
    .sm_save_gpu_probe(
      gpu_probe_file(),
      as.character(fingerprint)[1L],
      isTRUE(ok),
      as.character(reason %||% "")[1L],
      as.numeric(Sys.time())
    ),
    silent = TRUE
  )
  invisible()
}

gpu_probe_subprocess <- function(index, runner = NULL) {
  if (is.function(runner)) {
    return(runner(index))
  }
  rscript <- file.path(
    R.home("bin"),
    if (.Platform$OS.type == "windows") {
      "Rscript.exe"
    } else {
      "Rscript"
    }
  )
  if (!file.exists(rscript)) {
    rscript <- Sys.which("Rscript")
  }
  if (!nzchar(rscript)) {
    return(list(ok = TRUE, reason = ""))
  }
  libs_r <- paste(vapply(.libPaths(), function(p) deparse1(p), ""), collapse = ", ")
  code <- sprintf(
    paste0(
      ".libPaths(c(%s)); res <- smkov:::.sm_gpu_probe_device(%dL); ",
      "if (isTRUE(res$ok)) cat('SMKOV_PROBE_OK\\n') ",
      "else cat('SMKOV_PROBE_FAIL:', res$reason, '\\n', sep = '')"
    ),
    libs_r,
    as.integer(index)
  )
  out <- tryCatch(
    suppressWarnings(system2(
      rscript,
      c("--vanilla", "-e", shQuote(code)),
      stdout = TRUE,
      stderr = TRUE,
      timeout = 30
    )),
    error = function(e) structure(character(), status = 1L, err = conditionMessage(e))
  )
  status <- attr(out, "status") %||% 0L
  if (!identical(as.integer(status), 0L)) {
    err <- attr(out, "err")
    detail <- if (!is.null(err)) {
      err
    } else {
      paste0("driver probe subprocess exited with status ", status)
    }
    return(list(ok = FALSE, reason = detail))
  }
  if (any(grepl("SMKOV_PROBE_OK", out, fixed = TRUE))) {
    return(list(ok = TRUE, reason = ""))
  }
  fail_line <- grep("SMKOV_PROBE_FAIL:", out, fixed = TRUE, value = TRUE)
  reason <- if (length(fail_line)) {
    sub("^.*SMKOV_PROBE_FAIL:", "", fail_line[1L])
  } else {
    "driver probe did not confirm IEEE-754 float64 execution"
  }
  list(ok = FALSE, reason = trimws(reason))
}

gpu_ensure_probed <- function(runner = NULL) {
  if (isTRUE(.sm_env$gpu_probed) && is.null(runner)) {
    return(invisible())
  }
  if (isTRUE(getOption("smkov.gpu_simulate_unavailable", FALSE))) {
    .sm_env$gpu_probed <- TRUE
    return(invisible())
  }
  gpus <- tryCatch(.sm_gpu_devices(), error = function(e) NULL)
  if (is.null(gpus) || !nrow(gpus)) {
    .sm_env$gpu_probed <- TRUE
    return(invisible())
  }
  saved <- gpu_probe_saved()
  for (i in seq_len(nrow(gpus))) {
    if (!isTRUE(gpus$fp64_ok[i])) {
      next
    }
    fp <- gpus$fingerprint[i]
    entry <- saved[[fp]]
    if (is.list(entry) && is.null(runner)) {
      if (isFALSE(entry$ok)) {
        .sm_gpu_block_device(fp, as.character(entry$reason %||% "driver safety probe failed"))
      }
      next
    }
    res <- gpu_probe_subprocess(gpus$index[i], runner = runner)
    gpu_probe_save(fp, res$ok, res$reason)
    if (!isTRUE(res$ok)) {
      why <- paste0("GPU driver safety probe failed on ", gpus$name[i], ": ", res$reason)
      .sm_gpu_block_device(fp, why)
      gpu_warn_fallback(why)
    }
  }
  .sm_env$gpu_probed <- TRUE
  invisible()
}

gpu_reset_probe_state <- function() {
  .sm_env$gpu_probed <- FALSE
  .sm_env$gpu_warned <- NULL
  .sm_env$device_cache_loaded <- FALSE
  .sm_env$device_cache_revision <- 0
  .sm_gpu_clear_blocked()
  invisible()
}

# ---- persistent device calibration cache (timings and device modes only) -----

device_cache_file <- function() file.path(cpp_cache_dir(), "devices.tsv")

device_cache_load <- function() {
  if (isTRUE(.sm_env$device_cache_loaded)) {
    return(invisible())
  }
  .sm_env$device_cache_loaded <- TRUE
  rev <- tryCatch(
    .sm_gpu_cache_load(device_cache_file(), thread_machine()),
    error = function(e) .sm_gpu_cache_revision()
  )
  .sm_env$device_cache_revision <- rev
  invisible()
}

device_cache_save <- function() {
  try(silent = TRUE, {
    rev <- .sm_gpu_cache_save(device_cache_file(), thread_machine())
    if (is.numeric(rev) && length(rev) == 1L && is.finite(rev) && rev >= 0) {
      .sm_env$device_cache_revision <- rev
    }
  })
  invisible()
}

# ---- fallback warning & per-batch hooks --------------------------------------

gpu_warn_fallback <- function(reason) {
  if (is.null(reason) || !nzchar(reason)) {
    return(invisible())
  }
  if (is.null(.sm_env$gpu_warned)) {
    .sm_env$gpu_warned <- new.env(parent = emptyenv())
  }
  if (isTRUE(.sm_env$gpu_warned[[reason]])) {
    return(invisible())
  }
  .sm_env$gpu_warned[[reason]] <- TRUE
  warning(
    "GPU execution fell back to CPU: ",
    reason,
    " (shown once per session for this reason).",
    call. = FALSE
  )
  invisible()
}

gpu_binary_cache_configure <- function() {
  dir <- file.path(cpp_cache_dir(), "opencl")
  if (!dir.exists(dir)) {
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  }
  if (dir.exists(dir)) {
    try(.sm_gpu_set_cache_dir(normalizePath(dir, winslash = "/", mustWork = FALSE)), silent = TRUE)
  }
  invisible()
}

device_prepare <- function(device) {
  if (identical(device, "cpu")) {
    return(invisible())
  }
  gpu_binary_cache_configure()
  device_cache_load()
  gpu_ensure_probed()
  invisible()
}

device_after_solve <- function(device) {
  rep <- .sm_gpu_last_report()
  if (isTRUE(rep$fell_back)) {
    gpu_warn_fallback(rep$fallback_reason)
  }
  if (!identical(device, "cpu")) {
    revision <- .sm_gpu_cache_revision()
    if (revision != (.sm_env$device_cache_revision %||% 0)) {
      device_cache_save()
    }
  }
  rep
}
