# The R tests may only use options and report fields that the package reads.
#
# A test that turns a path off with an option that no longer exists compares the
# path with itself, and a test that reads a missing report field compares nothing.
# Both always pass.
#
# Usage (from the repository root):
#   Rscript tests/release/check-test-options.R

package <- "frontends/r"
if (!dir.exists(file.path(package, "tests", "testthat"))) {
  stop(
    "run tests/release/check-test-options.R from the repository root",
    call. = FALSE
  )
}

read_code <- function(dir, pattern) {
  files <- list.files(file.path(package, dir), pattern, full.names = TRUE)
  names(files) <- basename(files)
  lapply(files, function(file) {
    sub("^\\s*#.*", "", readLines(file, encoding = "UTF-8"))
  })
}
matches <- function(lines, pattern) {
  unlist(
    regmatches(lines, gregexpr(pattern, lines, perl = TRUE)),
    use.names = FALSE
  )
}

sources <- unlist(c(read_code("R", "\\.R$"), read_code("src", "\\.(cpp|h)$")))
known_options <- unique(matches(
  sources,
  "(?<=[\"'`])smkov\\.[a-z0-9_]+(?=[\"'`])"
))

# The fields of sm_report(): the names that its source assigns or lists.
report <- unlist(read_code("R", "^report.*\\.R$"))
known_fields <- unique(matches(
  report,
  "\\b[a-z][a-z0-9_]*(?=\\s*(=|<-))|(?<=\\$)[a-z][a-z0-9_]*"
))

problems <- character()
tests <- read_code(file.path("tests", "testthat"), "\\.R$")
for (file in names(tests)) {
  set <- matches(tests[[file]], "\\bsmkov\\.[a-z0-9_]+(?=\\s*=[^=])")
  for (name in setdiff(set, known_options)) {
    problems <- c(
      problems,
      paste0(file, ": the package does not read options(", name, ")")
    )
  }
  read <- matches(tests[[file]], "(?<=sm_report\\()[^()]*\\)\\$[a-z0-9_]+")
  for (name in setdiff(sub(".*\\$", "", read), known_fields)) {
    problems <- c(
      problems,
      paste0(file, ": sm_report() has no field `", name, "`")
    )
  }
}

if (length(known_options) < 10L || length(known_fields) < 10L) {
  problems <- c(
    problems,
    "found too few options or report fields in the package sources"
  )
}
if (length(problems)) {
  writeLines(problems)
  quit(status = 1L)
}
cat(
  "The tests use",
  length(known_options),
  "known options and existing report fields.\n"
)
