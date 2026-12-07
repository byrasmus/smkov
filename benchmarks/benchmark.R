# Run from the repository root with Rscript --vanilla.
source("benchmarks/benchmark-cases.R")

results_path <- "benchmarks/benchmark-results.csv"
suite_files <- c("benchmarks/benchmark.R", "benchmarks/benchmark-cases.R")
r_package <- "frontends/r"
source_paths <- c(
  "core/include",
  "compiler/include",
  "runtime/include",
  "abi/include",
  file.path(r_package, c("R", "src", "inst/include", "NAMESPACE"))
)
start_marker <- "<!-- benchmark-results:start -->"
end_marker <- "<!-- benchmark-results:end -->"
rounds <- 4L
load_limit <- 15

run_command <- function(command, args) {
  out <- suppressWarnings(system2(command, args, stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(out, "status"))) {
    stop(
      command,
      " failed: ",
      paste(tail(out, 12L), collapse = "\n"),
      call. = FALSE
    )
  }
  out
}

git <- function(...) run_command("git", c(...))
resolve_commit <- function(ref) {
  git(
    "rev-parse",
    "--verify",
    "--end-of-options",
    shQuote(paste0(ref, "^{commit}"))
  )
}
suite_id <- function() {
  paste(git("hash-object", "--", suite_files), collapse = "/")
}
# Identifies the measured content, which a squash merge keeps while it drops the commit.
source_id <- function(commit, description) {
  config <- tempfile()
  on.exit(unlink(config), add = TRUE)
  # Binary mode and no filters give Windows and Linux the same hash.
  connection <- file(config, "wb")
  writeLines(package_config(description), connection, sep = "\n")
  close(connection)
  trees <- git("rev-parse", shQuote(paste0(commit, ":", source_paths)))
  hash <- git("hash-object", "--no-filters", "--", shQuote(config))
  paste(c(trees, hash), collapse = "/")
}

snapshot_package <- function(commit) {
  candidates <- file.path(c(r_package, "r"), "DESCRIPTION")
  descriptions <- git("ls-tree", "-r", "--name-only", commit, "--", candidates)
  if (length(descriptions) != 1L) {
    stop("Expected one smkov R package in ", commit, ".", call. = FALSE)
  }
  dirname(descriptions)
}

elapsed <- function() proc.time()[["elapsed"]]

package_config <- function(lines) {
  connection <- textConnection(lines)
  on.exit(close(connection), add = TRUE)
  read.dcf(
    connection,
    fields = c(
      "Version",
      "Depends",
      "Imports",
      "LinkingTo",
      "SystemRequirements",
      "Collate"
    ),
    all = FALSE
  )
}

cpu_load <- function() {
  if (identical(.Platform$OS.type, "windows")) {
    query <- paste0(
      "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor ",
      "-Filter 'Name = ''_Total''').PercentProcessorTime"
    )
    value <- run_command(
      "powershell",
      c("-NoProfile", "-NonInteractive", "-Command", shQuote(query))
    )
    return(as.numeric(tail(value, 1L)))
  }
  if (file.exists("/proc/stat")) {
    counters <- function() {
      scan(text = substring(readLines("/proc/stat", n = 1L), 5L), quiet = TRUE)
    }
    before <- counters()
    Sys.sleep(1)
    change <- counters() - before
    return(100 * (1 - sum(change[4:5]) / sum(change[1:8])))
  }
  value <- run_command("top", c("-l", "2", "-s", "1", "-n", "0"))
  idle <- tail(grep("CPU usage:", value, value = TRUE), 1L)
  100 - as.numeric(sub("^.*[ ,]([0-9.]+)% idle.*$", "\\1", idle))
}

check_load <- function() {
  load <- cpu_load()
  for (attempt in seq_len(6L)) {
    if (length(load) != 1L || !is.finite(load) || load <= load_limit) {
      break
    }
    message(
      "Waiting for CPU load to fall below ",
      load_limit,
      "% (observed ",
      load,
      "%)."
    )
    Sys.sleep(10)
    load <- cpu_load()
  }
  if (length(load) != 1L || !is.finite(load) || load < 0 || load > load_limit) {
    stop(
      "Benchmark needs a quiet machine (at most ",
      load_limit,
      "% CPU load before each pass). Observed: ",
      paste(load, collapse = "/"),
      ".",
      call. = FALSE
    )
  }
  load
}

install_snapshot <- function(stage, role, commit) {
  path <- file.path(stage, role)
  dir.create(path)
  lib <- file.path(path, "lib")
  dir.create(lib)
  archive <- file.path(path, "source.tar")
  package <- snapshot_package(commit)
  git("archive", "--format=tar", "-o", shQuote(archive), commit, package)
  utils::untar(archive, exdir = path, tar = "internal")
  message("Building ", role, " ", commit)
  start <- elapsed()
  log <- run_command(
    file.path(R.home("bin"), "R"),
    c(
      "CMD",
      "INSTALL",
      "--no-multiarch",
      "--no-test-load",
      "--no-docs",
      "--no-help",
      "--no-html",
      paste0("--library=", shQuote(lib)),
      shQuote(file.path(path, package))
    )
  )
  stopifnot(any(grepl("\\* DONE \\(smkov\\)", log)))
  list(path = path, lib = lib, install_s = elapsed() - start)
}

time_case <- function(scenario, threads, capture) {
  request <- benchmark_request(scenario, threads)
  gc(verbose = FALSE)
  start <- elapsed()
  result <- do.call(smkov::solve_model, request)
  first_s <- elapsed() - start
  answer <- if (capture) {
    check_case_output(result, scenario, request)
    result$outputs
  }
  rm(result)
  gc(verbose = FALSE)
  start <- elapsed()
  calls <- 0L
  repeat {
    invisible(do.call(smkov::solve_model, request))
    calls <- calls + 1L
    seconds <- elapsed() - start
    if (calls >= 2L && seconds >= 0.5) {
      break
    }
  }
  list(
    output = answer,
    first_s = first_s,
    warm_s = seconds / calls,
    calls = calls
  )
}

benchmark_worker <- function(lib, cache, output, threads, round) {
  library(smkov, lib.loc = lib)
  options(
    smkov.cpp_cache = cache,
    smkov.hints = FALSE,
    smkov.gpu_simulate_unavailable = TRUE
  )
  load <- check_load()
  cases <- benchmark_cases()
  order <- seq_len(nrow(cases))
  if (round %% 2L == 0L) {
    order <- rev(order)
  }
  results <- lapply(order, function(i) {
    time_case(cases[i, ], threads, capture = round == 1L)
  })
  names(results) <- cases$id[order]
  saveRDS(list(load = load, cases = results), output, compress = FALSE)
}

readme_block <- function(results) {
  cases <- benchmark_cases()
  candidate <- results[results$role == "candidate", ]
  warm <- vapply(
    cases$id,
    function(id) median(candidate$warm_s[candidate$scenario == id]),
    numeric(1)
  )
  warm_min <- vapply(
    cases$id,
    function(id) min(candidate$warm_s[candidate$scenario == id]),
    numeric(1)
  )
  warm_max <- vapply(
    cases$id,
    function(id) max(candidate$warm_s[candidate$scenario == id]),
    numeric(1)
  )
  format_seconds <- function(sec) {
    format(signif(sec, 3L), scientific = FALSE, trim = TRUE)
  }
  c(
    start_marker,
    "",
    sprintf(
      "CPU measurements on %s with %d requested threads. Measured %s at `%s`.",
      candidate$host[1L],
      candidate$threads[1L],
      candidate$date[1L],
      substr(candidate$candidate[1L], 1L, 12L)
    ),
    "Each time is the median (min-max) warm solve across four paired rounds. Grid steps are monthly.",
    "",
    "| Workload | Population | Horizon | Outputs | Warm solve (min-max) |",
    "|---|---:|---:|---|---:|",
    sprintf(
      "| %s | %s | %d years | %s | **%s s** (%s-%s s) |",
      cases$workload,
      format(cases$population, big.mark = ",", trim = TRUE),
      cases$years,
      cases$outputs,
      unname(vapply(warm, format_seconds, "")),
      unname(vapply(warm_min, format_seconds, "")),
      unname(vapply(warm_max, format_seconds, ""))
    ),
    "",
    end_marker
  )
}

readme_section <- function() {
  lines <- readLines("README.md", encoding = "UTF-8", warn = FALSE)
  begin <- which(lines == start_marker)
  end <- which(lines == end_marker)
  if (length(begin) != 1L || length(end) != 1L || begin >= end) {
    stop("README.md needs one pair of benchmark result markers.", call. = FALSE)
  }
  list(lines = lines, rows = seq.int(begin, end))
}

check_receipt <- function(results) {
  keys <- expand.grid(
    scenario = benchmark_cases()$id,
    role = c("baseline", "candidate"),
    round = seq_len(rounds)
  )
  key <- function(x) paste(x$scenario, x$role, x$round)
  metadata <- c(
    "candidate",
    "baseline",
    "suite",
    "sources",
    "date",
    "host",
    "system",
    "r_version",
    "rcpp_version",
    "compiler",
    "threads",
    "device"
  )
  if (
    !all(
      c(
        metadata,
        names(keys),
        "install_s",
        "cache_state",
        "first_s",
        "warm_s",
        "calls",
        "load",
        "scaled_error"
      ) %in%
        names(results)
    ) ||
      anyNA(results) ||
      nrow(results) != nrow(keys) ||
      !setequal(key(results), key(keys)) ||
      !all(results$cache_state == ifelse(results$round == 1L, "cold", "warm")) ||
      !all(vapply(
        results[metadata],
        function(x) length(unique(x)) == 1L && nzchar(x[1L]),
        logical(1)
      )) ||
      !all(vapply(
        results[c(
          "install_s",
          "first_s",
          "warm_s",
          "calls",
          "load",
          "scaled_error",
          "threads"
        )],
        function(x) is.numeric(x) && all(is.finite(x) & x >= 0),
        logical(1)
      )) ||
      !grepl("^[0-9]{4}-[0-9]{2}-[0-9]{2}$", results$date[1L]) ||
      any(
        results$scaled_error > 1 |
          results$warm_s <= 0 |
          results$calls < 2 |
          results$load > load_limit |
          results$threads < 1 |
          results$device != "cpu"
      )
  ) {
    stop(
      "Incomplete or invalid benchmark results. Rerun the public benchmark.",
      call. = FALSE
    )
  }
}

check_public_results <- function() {
  if (!file.exists(results_path)) {
    section <- readme_section()
    initial <- c(
      start_marker,
      "",
      "The first public release establishes the baseline for future paired measurements.",
      "The live notebook measures the installed release and checks numerical agreement.",
      "",
      end_marker
    )
    if (
      !identical(section$lines[section$rows], initial) ||
        length(git("log", "-1", "--format=%H", "HEAD", "--", results_path))
    ) {
      stop(
        "Published benchmark evidence is missing. See docs/benchmark.md.",
        call. = FALSE
      )
    }
    message(
      "Initial public baseline. Run the live notebook to measure this release."
    )
    return(invisible(NULL))
  }
  results <- read.csv(results_path, stringsAsFactors = FALSE)
  check_receipt(results)
  stopifnot(results$candidate[1L] != results$baseline[1L])
  current <- source_id(
    "HEAD",
    readLines(file.path(r_package, "DESCRIPTION"), warn = FALSE)
  )
  changed <- c(
    git("diff", "--name-only", "HEAD", "--", source_paths),
    git("ls-files", "--others", "--exclude-standard", "--", source_paths)
  )
  if (
    length(changed) ||
      results$sources[1L] != current ||
      results$suite[1L] != suite_id()
  ) {
    stop(
      "Published benchmark results do not cover these sources or workloads. See docs/benchmark.md.",
      if (length(changed)) {
        paste0(
          "\nUncommitted: ",
          paste(head(unique(changed), 5L), collapse = ", ")
        )
      },
      call. = FALSE
    )
  }
  section <- readme_section()
  if (!identical(section$lines[section$rows], readme_block(results))) {
    stop(
      "README benchmark table differs from the measured results. See docs/benchmark.md.",
      call. = FALSE
    )
  }
  message("Published benchmark results and README agree.")
}

measure_round <- function(installs, stage, threads, round) {
  order <- names(installs)
  if (round %% 2L == 0L) {
    order <- rev(order)
  }
  samples <- lapply(order, function(role) {
    build <- installs[[role]]
    path <- file.path(stage, paste(role, round, "rds", sep = "."))
    message("Measuring round ", round, " / ", rounds, " on ", role)
    run_command(
      file.path(R.home("bin"), "Rscript"),
      c(
        "--vanilla",
        "benchmarks/benchmark.R",
        "--worker",
        shQuote(build$lib),
        shQuote(file.path(build$path, "cache")),
        shQuote(path),
        threads,
        round
      )
    )
    value <- readRDS(path)
    unlink(path)
    value
  })
  stats::setNames(samples, order)
}

benchmark_public_results <- function(baseline, candidate, host, threads) {
  stopifnot(
    baseline != candidate,
    nzchar(host),
    !grepl("[|<>\r\n]", host),
    !is.na(threads),
    threads >= 1L
  )
  git("merge-base", "--is-ancestor", baseline, candidate)
  suite <- suite_id()
  temporary_root <- normalizePath(tempdir(), winslash = "/")
  stage <- tempfile("smkov-public-benchmark-")
  stopifnot(dir.create(stage))
  stage <- normalizePath(stage, winslash = "/")
  stopifnot(identical(dirname(stage), temporary_root))
  on.exit(unlink(stage, recursive = TRUE), add = TRUE)
  installs <- list(
    baseline = install_snapshot(stage, "baseline", baseline),
    candidate = install_snapshot(stage, "candidate", candidate)
  )
  cases <- benchmark_cases()$id
  rows <- vector("list", rounds)
  ids <- list(
    candidate = candidate,
    baseline = baseline,
    suite = suite,
    sources = source_id(
      candidate,
      git(
        "show",
        paste0(candidate, ":", snapshot_package(candidate), "/DESCRIPTION")
      )
    ),
    date = format(Sys.Date()),
    host = host,
    system = paste(
      Sys.info()[c("sysname", "release", "machine")],
      collapse = " "
    ),
    r_version = R.version.string,
    rcpp_version = as.character(packageVersion("Rcpp")),
    compiler = paste(
      run_command(file.path(R.home("bin"), "R"), c("CMD", "config", "CXX17")),
      collapse = " "
    ),
    threads = threads,
    device = "cpu"
  )
  for (round in seq_len(rounds)) {
    samples <- measure_round(installs, stage, threads, round)
    if (round == 1L) {
      errors <- vapply(
        cases,
        function(id) {
          benchmark_parity(
            samples$baseline$cases[[id]]$output,
            samples$candidate$cases[[id]]$output,
            id
          )
        },
        numeric(1)
      )
    }
    rows[[round]] <- do.call(
      rbind,
      lapply(names(installs), function(role) {
        sample <- samples[[role]]
        do.call(
          rbind,
          lapply(cases, function(id) {
            timing <- sample$cases[[id]][c("first_s", "warm_s", "calls")]
            as.data.frame(c(
              ids,
              list(
                scenario = id,
                role = role,
                round = round,
                cache_state = if (round == 1L) "cold" else "warm",
                install_s = installs[[role]]$install_s,
                load = sample$load,
                scaled_error = errors[[id]]
              ),
              timing
            ))
          })
        )
      })
    )
  }
  results <- do.call(rbind, rows)
  check_receipt(results)
  stopifnot(identical(suite, suite_id()))
  section <- readme_section()
  write.csv(results, results_path, row.names = FALSE)
  # From the log as written: its decimals can round a median to another digit.
  results <- read.csv(results_path, stringsAsFactors = FALSE)
  writeLines(
    c(
      head(section$lines, min(section$rows) - 1L),
      readme_block(results),
      tail(section$lines, length(section$lines) - max(section$rows))
    ),
    "README.md",
    useBytes = TRUE
  )
  message(
    "Wrote ",
    results_path,
    " and regenerated the README benchmark table."
  )
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (identical(args, "--check")) {
    check_public_results()
  } else if (length(args) == 6L && args[1L] == "--worker") {
    benchmark_worker(
      args[2L],
      args[3L],
      args[4L],
      as.integer(args[5L]),
      as.integer(args[6L])
    )
  } else if (length(args) %in% 3:4) {
    benchmark_public_results(
      resolve_commit(args[1L]),
      resolve_commit(args[2L]),
      args[3L],
      if (length(args) == 4L) as.integer(args[4L]) else 4L
    )
  } else {
    stop(
      "Usage: Rscript --vanilla benchmarks/benchmark.R BASELINE CANDIDATE CPU_LABEL [THREADS]\n",
      "       Rscript --vanilla benchmarks/benchmark.R --check",
      call. = FALSE
    )
  }
}
