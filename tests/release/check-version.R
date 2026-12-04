# Run from the repository root.

read_version <- function(path, pattern) {
  matches <- grep(pattern, readLines(path, warn = FALSE), value = TRUE)
  if (length(matches) != 1L) {
    stop("Expected one version in ", path, call. = FALSE)
  }
  sub(pattern, "\\1", matches)
}

version <- read.dcf("frontends/r/DESCRIPTION", fields = "Version")[1L, 1L]
version_pattern <- "[0-9]+[.][0-9]+[.][0-9]+"
if (!grepl(paste0("^", version_pattern, "$"), version)) {
  stop("The R package version must have three numeric parts.", call. = FALSE)
}
versions <- c(
  CMake = read_version(
    "CMakeLists.txt",
    paste0("^project[(]smkov VERSION (", version_pattern, ") LANGUAGES .*$")
  ),
  citation = read_version(
    "CITATION.cff",
    paste0('^version: "(', version_pattern, ')"$')
  ),
  Python = read_version(
    "frontends/python/pyproject.toml",
    paste0('^version = "(', version_pattern, ')"$')
  )
)
news <- grep(
  "^# smkov ",
  readLines("frontends/r/NEWS.md", warn = FALSE),
  value = TRUE
)
released <- setdiff(news, "# smkov (development version)")
if (
  any(versions != version) ||
    !identical(released[1L], paste("# smkov", version))
) {
  stop(
    "Align the R, Python, CMake, citation, and NEWS release versions.",
    call. = FALSE
  )
}
args <- commandArgs(TRUE)
if (
  length(args) &&
    (!identical(args, paste0("v", version)) || length(news) != length(released))
) {
  stop(
    "Use the matching release tag and finalize the development NEWS section.",
    call. = FALSE
  )
}
message("Release metadata agrees on ", version, ".")
