# Flags every module is compiled with, also in a package (sm_precompile()):
# without -fopenmp-simd the kernel's `omp simd` loops are not vectorised (a
# precompiled kernel was 1.3 times slower without these flags, measured
# 2026-11-16).
.cpp_openmp_simd <- "-DSMKOV_OPENMP_SIMD"
.cpp_base_flags <- paste("-ftree-vectorize -fopenmp-simd -fno-math-errno", .cpp_openmp_simd)

# The lines of a src/Makevars.win that let the headers build their AVX2 copies
# (sm_package_flags(), sm_precompile()). GCC on Windows does not align the
# stack to 32 bytes (GCC bug 54412), so the assembler must emit unaligned
# 256-bit moves. The flags are for x86-64 only; the test runs when a file is
# compiled, after R's Makeconf has set CXX, so Windows on ARM builds the
# baseline code. Use as PKG_CXXFLAGS = ... $(SM_WIN_AVX2).
.win_avx2_flags <- "-DSMKOV_WIN_AVX2 -Wa,-muse-unaligned-vector-move"
.win_avx2_lines <- c(
  "# AVX2 copies chosen at run time; x86-64 only (see smkov::sm_package_flags())",
  "SM_COMMA = ,",
  paste0(
    "SM_WIN_AVX2 = $(if $(findstring x86_64,$(shell $(CXX) -dumpmachine)),",
    sub(",", "$(SM_COMMA)", .win_avx2_flags, fixed = TRUE),
    ")"
  )
)

# Optimization flags for runtime-compiled modules (sm_cpp(), sm_r(), and fused
# kernels). Probed once per session against the active C++ compiler so GCC,
# Clang, Apple Clang and Windows/Linux/macOS on x86-64 or ARM64 each receive
# the fastest IEEE-754-safe flags they actually accept (never -ffast-math).
# The flags are embedded in the module source key, so a shared cache never
# loads code compiled for a different ISA.

# Version of the toolchain file below. Raise it when
# resolve_compile_flags() can choose other flags: an older file would keep
# serving the previous ones.
.cpp_toolchain_version <- 4L

cpp_file_stamp <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path) || !file.exists(path)) {
    return(list(path = "", size = NA_real_, mtime = NA_real_))
  }
  info <- tryCatch(file.info(path), error = function(e) NULL)
  if (is.null(info) || nrow(info) != 1L) {
    return(list(path = path, size = NA_real_, mtime = NA_real_))
  }
  list(
    path = path,
    size = as.numeric(info$size[1L]),
    mtime = as.numeric(info$mtime[1L])
  )
}

cpp_makeconf_stamps <- function() {
  etc_dir <- file.path(R.home("etc"), Sys.getenv("R_ARCH"))
  makeconf <- file.path(etc_dir, "Makeconf")
  user_mv <- Sys.getenv("R_MAKEVARS_USER", path.expand("~/.R/Makevars"))
  list(
    makeconf = cpp_file_stamp(makeconf),
    makevars = cpp_file_stamp(user_mv),
    env_cxx17 = Sys.getenv("CXX17", ""),
    env_cxx = Sys.getenv("CXX", "")
  )
}

# Disk-cached toolchain configuration + probed optimization flags. Avoids
# spawning R CMD config / compiler probes on every new R session (~0.8 s saved
# per session) while invalidating automatically if R.home(), R version, CPU
# ISA, Makeconf/Makevars, or the resolved compiler binary changes.
cpp_toolchain_cache_file <- function() {
  dir <- tryCatch(cpp_cache_dir(), error = function(e) "")
  if (!nzchar(dir)) {
    return("")
  }
  sig <- paste(R.home(), R.version.string, .Platform$r_arch, .sm_cpu_flags(), sep = "|")
  file.path(dir, paste0("sm_toolchain_", source_hash(sig), ".rds"))
}

cpp_toolchain_read_disk <- function() {
  f <- cpp_toolchain_cache_file()
  if (!nzchar(f) || !file.exists(f)) {
    return(NULL)
  }
  dat <- tryCatch(readRDS(f), error = function(e) NULL)
  if (
    !is.list(dat) ||
      !identical(dat$version, .cpp_toolchain_version) ||
      !identical(dat$r_home, R.home()) ||
      !identical(dat$r_version, R.version.string) ||
      !identical(dat$cpu_isa, .sm_cpu_flags()) ||
      !identical(dat$makeconf_stamps, cpp_makeconf_stamps())
  ) {
    return(NULL)
  }
  if (!is.null(dat$cxx_stamp)) {
    bin <- cpp_resolve_bin(dat$cfg$cxx_bin %||% "")
    if (!nzchar(bin) || !identical(cpp_file_stamp(bin), dat$cxx_stamp)) {
      return(NULL)
    }
  }
  dat
}

cpp_toolchain_new <- function() {
  list(
    version = .cpp_toolchain_version,
    r_home = R.home(),
    r_version = R.version.string,
    cpu_isa = .sm_cpu_flags(),
    makeconf_stamps = cpp_makeconf_stamps()
  )
}

cpp_toolchain_write_disk <- function(dat) {
  f <- cpp_toolchain_cache_file()
  if (!nzchar(f)) {
    return(invisible())
  }
  tmp <- paste0(f, ".", Sys.getpid())
  tryCatch(
    {
      saveRDS(dat, tmp)
      if (!file.exists(f)) {
        file.rename(tmp, f)
      } else {
        file.copy(tmp, f, overwrite = TRUE)
      }
      unlink(tmp)
    },
    error = function(e) unlink(tmp)
  )
  invisible()
}

cpp_resolve_bin <- function(cmd) {
  if (is.na(cmd) || !nzchar(cmd)) {
    return("")
  }
  if (file.exists(cmd)) {
    return(normalizePath(cmd, winslash = "/", mustWork = FALSE))
  }
  found <- unname(Sys.which(cmd))
  if (nzchar(found)) {
    return(normalizePath(found, winslash = "/", mustWork = FALSE))
  }
  if (.Platform$OS.type == "windows") {
    for (env_var in c("RTOOLS45_HOME", "RTOOLS44_HOME", "RTOOLS43_HOME")) {
      rt <- Sys.getenv(env_var)
      if (!nzchar(rt)) {
        next
      }
      cand <- file.path(
        rt,
        "x86_64-w64-mingw32.static.posix",
        "bin",
        if (grepl("\\.exe$", cmd, ignore.case = TRUE)) {
          cmd
        } else {
          paste0(cmd, ".exe")
        }
      )
      if (file.exists(cand)) {
        return(normalizePath(cand, winslash = "/", mustWork = FALSE))
      }
    }
  }
  ""
}

# Parse R's Makeconf directly in R (0.4 ms, zero subprocesses) and expand simple
# $(VAR) references. Falls back to `R CMD config` only when a variable is absent
# or contains non-trivial make syntax (e.g. $(shell ...)).
cpp_read_makeconf <- function(etc = R.home("etc")) {
  mc <- file.path(etc, .Platform$r_arch, "Makeconf")
  if (!file.exists(mc)) {
    mc <- file.path(etc, "Makeconf")
  }
  if (!file.exists(mc)) {
    return(NULL)
  }
  lines <- tryCatch(readLines(mc, warn = FALSE), error = function(e) character())
  if (!length(lines)) {
    return(NULL)
  }
  vars <- new.env(parent = emptyenv())
  for (ln in lines) {
    if (!grepl("^[A-Za-z0-9_]+[[:space:]]*=", ln)) {
      next
    }
    pos <- regexpr("=", ln, fixed = TRUE)[1L]
    nm <- trimws(substr(ln, 1L, pos - 1L))
    # Make starts a comment at an unescaped `#`, also without a space before it.
    val <- sub("(?<!\\\\)#.*$", "", substr(ln, pos + 1L, nchar(ln)), perl = TRUE)
    val <- trimws(val)
    vars[[nm]] <- val
  }
  expand_var <- function(nm) {
    val <- vars[[nm]]
    if (is.null(val)) {
      return(NULL)
    }
    for (iter in seq_len(8L)) {
      m <- gregexpr("\\$\\(([A-Za-z0-9_]+)\\)", val, perl = TRUE)[[1L]]
      if (length(m) == 1L && m[1L] == -1L) {
        break
      }
      refs <- regmatches(val, list(m))[[1L]]
      changed <- FALSE
      for (r in unique(refs)) {
        key <- substr(r, 3L, nchar(r) - 1L)
        subv <- vars[[key]]
        if (is.null(subv)) {
          subv <- ""
        }
        val <- gsub(r, subv, val, fixed = TRUE)
        changed <- TRUE
      }
      if (!changed) {
        break
      }
    }
    if (grepl("\\$", val)) {
      return(NULL)
    }
    trimws(val)
  }
  expand_var
}

cpp_toolchain_config <- function() {
  if (!is.null(.sm_env$toolchain_cfg)) {
    return(.sm_env$toolchain_cfg)
  }
  disk <- cpp_toolchain_read_disk()
  if (!is.null(disk$cfg)) {
    bin <- cpp_resolve_bin(disk$cfg$cxx_bin %||% "")
    if (nzchar(bin)) {
      cfg <- disk$cfg
      cfg$cxx_bin <- bin
      .sm_env$toolchain_cfg <- cfg
      return(cfg)
    }
  }
  mc_get <- cpp_read_makeconf()
  rbin <- file.path(R.home("bin"), "R")
  get_cfg <- function(var) {
    if (is.function(mc_get)) {
      v <- mc_get(var)
      if (!is.null(v)) {
        return(v)
      }
    }
    out <- tryCatch(
      suppressWarnings(system2(rbin, c("CMD", "config", var), stdout = TRUE, stderr = FALSE)),
      error = function(e) character()
    )
    if (!length(out) || is.na(out[1L])) {
      ""
    } else {
      trimws(out[1L])
    }
  }
  cxx_raw <- get_cfg("CXX17")
  if (!nzchar(cxx_raw)) {
    cxx_raw <- get_cfg("CXX")
  }
  parts <- strsplit(cxx_raw, " +", perl = TRUE)[[1L]]
  parts <- parts[nzchar(parts)]
  cxx_bin <- if (length(parts)) {
    cpp_resolve_bin(parts[1L])
  } else {
    ""
  }
  split_tok <- function(s) {
    if (!nzchar(s)) {
      return(character())
    }
    t <- strsplit(s, "[[:space:]]+", perl = TRUE)[[1L]]
    t[nzchar(t)]
  }
  cfg <- list(
    cxx_bin = cxx_bin,
    cxx_extra = if (length(parts) > 1L) {
      parts[-1L]
    } else {
      character()
    },
    cxx_std = split_tok(get_cfg("CXX17STD")),
    cxx_flags = split_tok(get_cfg("CXX17FLAGS")),
    pic_flags = split_tok(get_cfg("CXX17PICFLAGS")),
    shlib_ldflags = split_tok(get_cfg("SHLIB_CXX17LDFLAGS"))
  )
  .sm_env$toolchain_cfg <- cfg
  if (nzchar(cfg$cxx_bin)) {
    dat <- cpp_toolchain_read_disk() %||% cpp_toolchain_new()
    dat$cfg <- cfg
    dat$cxx_stamp <- cpp_file_stamp(cfg$cxx_bin)
    cpp_toolchain_write_disk(dat)
  }
  cfg
}

cpp_compile_flags <- function() {
  native_isa <- isTRUE(getOption("smkov.cpp_native_isa", TRUE))
  key <- if (native_isa) {
    "compile_flags_native"
  } else {
    "compile_flags_base"
  }
  cached <- .sm_env[[key]]
  if (!is.null(cached)) {
    return(cached)
  }
  disk <- cpp_toolchain_read_disk()
  if (!is.null(disk[[key]])) {
    .sm_env[[key]] <- disk[[key]]
    return(disk[[key]])
  }
  res <- .sm_resolve_compile_flags(
    native_isa,
    identical(.Platform$OS.type, "windows"),
    cpp_probe_flags
  )
  .sm_env[[key]] <- res
  if (nzchar(res)) {
    dat <- cpp_toolchain_read_disk() %||% cpp_toolchain_new()
    dat[[key]] <- res
    cpp_toolchain_write_disk(dat)
  }
  res
}

# Check whether the active C++ compiler accepts a vector of flags without error
# (using strict exit code on a tiny probe).
with_cxx_path <- function(cxx_bin, expr) {
  if (.Platform$OS.type == "windows" && nzchar(cxx_bin)) {
    bdir <- dirname(cxx_bin)
    old_path <- Sys.getenv("PATH")
    if (!grepl(bdir, old_path, fixed = TRUE)) {
      Sys.setenv(PATH = paste0(bdir, ";", old_path))
      on.exit(Sys.setenv(PATH = old_path), add = TRUE)
    }
  }
  force(expr)
}

cpp_probe_flags <- function(flags) {
  if (!length(flags)) {
    return(TRUE)
  }
  tryCatch(
    {
      cfg <- cpp_toolchain_config()
      if (!nzchar(cfg$cxx_bin)) {
        return(FALSE)
      }
      src <- tempfile(fileext = ".cpp")
      obj <- tempfile(fileext = ".o")
      on.exit(unlink(c(src, obj)), add = TRUE)
      writeLines("double sm_probe(double x) { return 2.0 * x; }", src)
      args <- c(cfg$cxx_extra, "-c", flags, shQuote(src), "-o", shQuote(obj))
      out <- with_cxx_path(
        cfg$cxx_bin,
        suppressWarnings(system2(cfg$cxx_bin, args, stdout = TRUE, stderr = TRUE))
      )
      status <- attr(out, "status")
      ok <- (is.null(status) || identical(as.integer(status), 0L)) && file.exists(obj)
      if (!ok) {
        return(FALSE)
      }
      !.sm_unknown_flag_warning(as.character(out))
    },
    error = function(e) FALSE
  )
}
