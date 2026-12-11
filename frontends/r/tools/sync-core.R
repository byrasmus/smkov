# Mirror the native engine headers into the R package's installed header tree.
#
# The engine is written once and shared by every language binding. An R source
# package can only contain files below its own folder, and the installed
# headers are also what run-time compiled modules and plugin packages
# (LinkingTo: smkov) include, so the R package carries a byte-identical
# copy. Edit smkov/, never the copy, then run from the repository root:
#
#   Rscript frontends/r/tools/sync-core.R           # update the copy
#   Rscript frontends/r/tools/sync-core.R --check   # fail if the copy differs
#
# The headers are copied, not linked: symbolic links do not survive on
# Windows checkouts nor in R CMD build.

args <- commandArgs(TRUE)
check <- identical(args, "--check")
if (length(args) && !check) {
  stop("usage: Rscript frontends/r/tools/sync-core.R [--check]", call. = FALSE)
}

script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
pkg <- normalizePath(file.path(dirname(script), ".."), winslash = "/")
root <- file.path(pkg, "..", "..")
src_root <- file.path(root, "smkov")
to <- file.path(pkg, "inst", "include", "smkov")
if (!dir.exists(src_root)) {
  stop("cannot find the native headers in ", src_root, call. = FALSE)
}

names_in_tree <- list.files(src_root, pattern = "\\.h$", recursive = TRUE)
duplicates <- unique(names_in_tree[duplicated(tolower(names_in_tree))])
if (length(duplicates)) {
  stop(
    "native headers share case-insensitive paths: ",
    paste(duplicates, collapse = ", "),
    call. = FALSE
  )
}
files <- file.path(src_root, names_in_tree)
source_files <- stats::setNames(files, names_in_tree)
src <- sort(names_in_tree)
dst <- if (dir.exists(to)) sort(list.files(to, recursive = TRUE)) else character()
same <- function(f) {
  file.exists(file.path(to, f)) &&
    identical(unname(tools::md5sum(source_files[[f]])), unname(tools::md5sum(file.path(to, f))))
}
changed <- src[!vapply(src, same, logical(1))]
stale <- setdiff(dst, src)

if (check) {
  if (length(changed) || length(stale)) {
    message(
      "inst/include/smkov differs from native headers: ",
      paste(c(changed, stale), collapse = ", "),
      "\nRun Rscript frontends/r/tools/sync-core.R"
    )
    quit(status = 1L)
  }
  cat("inst/include/smkov matches native headers (", length(src), " files)\n", sep = "")
} else {
  for (f in changed) {
    dir.create(dirname(file.path(to, f)), recursive = TRUE, showWarnings = FALSE)
    stopifnot(file.copy(source_files[[f]], file.path(to, f), overwrite = TRUE))
  }
  unlink(file.path(to, stale))
  # Prune now-empty directories left behind by removed headers.
  dirs <- sort(list.dirs(to, recursive = TRUE, full.names = TRUE), decreasing = TRUE)
  for (d in dirs) {
    if (!identical(d, to) && !length(list.files(d, all.files = TRUE, no.. = TRUE))) {
      unlink(d, recursive = TRUE)
    }
  }
  cat(
    "copied ",
    length(changed),
    ", removed ",
    length(stale),
    ", unchanged ",
    length(src) - length(changed),
    "\n",
    sep = ""
  )
}
