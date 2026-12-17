# Enforce the flat C++ layout and acyclic layer order under smkov/.
#
# Usage (from the repository root):
#   Rscript tests/release/check-layers.R

root <- normalizePath(".", winslash = "/")
smkov_dir <- file.path(root, "smkov")
if (!dir.exists(smkov_dir)) {
  stop(
    "run tests/release/check-layers.R from the repository root",
    call. = FALSE
  )
}

# Leftmost topics have no cross-topic dependencies; each topic may only include
# headers in itself or strictly earlier topics.
layer_order <- c(
  "base",
  "model",
  "cpu",
  "ir",
  "jit",
  "module",
  "table",
  "xgboost",
  "gpu",
  "glm",
  "solve"
)
rank_of <- stats::setNames(seq_along(layer_order), layer_order)

headers <- sort(list.files(smkov_dir, pattern = "\\.h$", recursive = TRUE))
errors <- character()

for (rel in headers) {
  parts <- strsplit(rel, "/", fixed = TRUE)[[1L]]
  is_umbrella <- identical(rel, "smkov.h")
  if (!is_umbrella) {
    if (length(parts) != 2L) {
      errors <- c(
        errors,
        sprintf("smkov/%s: expected smkov/<topic>/<file>.h (max depth 2)", rel)
      )
      next
    }
    topic <- parts[[1L]]
    if (!(topic %in% layer_order)) {
      errors <- c(errors, sprintf("smkov/%s: unknown topic '%s'", rel, topic))
      next
    }
  } else {
    topic <- NA_character_
  }

  lines <- readLines(file.path(smkov_dir, rel), warn = FALSE)
  for (i in seq_along(lines)) {
    line <- lines[[i]]
    if (!grepl("^\\s*#\\s*include\\b", line)) {
      next
    }
    m_quoted <- regexec('^\\s*#\\s*include\\s*"([^"]+)"', line)
    q <- regmatches(line, m_quoted)[[1L]]
    if (length(q) >= 2L) {
      errors <- c(
        errors,
        sprintf(
          "smkov/%s:%d: use angle-bracket <smkov/...> include instead of \"%s\"",
          rel,
          i,
          q[[2L]]
        )
      )
      next
    }
    m_angled <- regexec("^\\s*#\\s*include\\s*<([^>]+)>", line)
    a <- regmatches(line, m_angled)[[1L]]
    if (length(a) < 2L) {
      next
    }
    inc <- a[[2L]]
    if (!startsWith(inc, "smkov/")) {
      next
    }
    target_rel <- substring(inc, nchar("smkov/") + 1L)
    if (!file.exists(file.path(smkov_dir, target_rel))) {
      errors <- c(
        errors,
        sprintf("smkov/%s:%d: missing included header <%s>", rel, i, inc)
      )
      next
    }
    if (is_umbrella) {
      next
    }
    target_parts <- strsplit(target_rel, "/", fixed = TRUE)[[1L]]
    if (length(target_parts) != 2L) {
      errors <- c(
        errors,
        sprintf(
          "smkov/%s:%d: cannot include <%s> from inside a topic",
          rel,
          i,
          inc
        )
      )
      next
    }
    target_topic <- target_parts[[1L]]
    if (!(target_topic %in% layer_order)) {
      errors <- c(
        errors,
        sprintf("smkov/%s:%d: unknown target topic '%s'", rel, i, target_topic)
      )
      next
    }
    if (rank_of[[target_topic]] > rank_of[[topic]]) {
      errors <- c(
        errors,
        sprintf(
          "smkov/%s:%d: layer violation (%s -> %s via <%s>)",
          rel,
          i,
          topic,
          target_topic,
          inc
        )
      )
    }
    if (
      identical(inc, "smkov/ir/emit_opencl.h") &&
        (identical(topic, "ir") || identical(rel, "solve/row_groups.h"))
    ) {
      errors <- c(
        errors,
        sprintf(
          "smkov/%s:%d: backend coupling (shared header must not include <%s>)",
          rel,
          i,
          inc
        )
      )
    }
  }
}

if (length(errors)) {
  cat(paste(errors, collapse = "\n"), "\n", sep = "")
  quit(save = "no", status = 1L)
}
cat(sprintf(
  "Layer check passed (%d headers across %d topics).\n",
  length(headers),
  length(layer_order)
))
