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
news_headings <- function(path) {
  grep("^# smkov ", readLines(path, warn = FALSE), value = TRUE)
}
news <- lapply(
  c(R = "frontends/r/NEWS.md", Python = "frontends/python/NEWS.md"),
  news_headings
)
released <- lapply(news, setdiff, "# smkov (development version)")
# A frontend that has not been released yet has only its development section.
current <- vapply(
  released,
  function(headings) {
    !length(headings) || identical(headings[1L], paste("# smkov", version))
  },
  logical(1L)
)
if (any(versions != version) || !all(current)) {
  stop(
    "Align the R, Python, CMake, citation, and NEWS release versions.",
    call. = FALSE
  )
}
args <- commandArgs(TRUE)
if (
  length(args) &&
    (!identical(args, paste0("v", version)) ||
      !identical(lengths(news), lengths(released)))
) {
  stop(
    "Use the matching release tag and finalize the development NEWS sections.",
    call. = FALSE
  )
}
message("Release metadata agrees on ", version, ".")
