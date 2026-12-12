# ---- internal helpers for sm_table() ----------------------------------------

table_num_col <- function(v, what) {
  if (!is.numeric(v)) {
    sm_abort(what, " must be numeric.")
  }
  out <- as.numeric(v)
  if (anyNA(out) || !all(is.finite(out))) {
    sm_abort(what, " must contain only finite non-missing numbers.")
  }
  out
}

table_axis_opt <- function(x, what, choices, default) {
  if (!is.character(x) || !length(x) || anyNA(x)) {
    sm_abort(what, " must be a character vector.")
  }
  nms <- names(x)
  if (length(x) == 1L && is.null(nms)) {
    if (!x %in% choices) {
      sm_abort(what, " must be one of: ", paste(choices, collapse = ", "), ".")
    }
    return(c(t = x, d = x))
  }
  if (is.null(nms) || any(!nms %in% c("t", "d")) || anyDuplicated(nms) > 0L) {
    sm_abort(what, " must be one string or a named vector with names 't' and/or 'd'.")
  }
  bad <- setdiff(unname(x), choices)
  if (length(bad)) {
    sm_abort(what, " must contain only: ", paste(choices, collapse = ", "), ".")
  }
  out <- c(t = default, d = default)
  out[nms] <- unname(x)
  out
}

table_col_kind <- function(v, col_name) {
  if (is.character(v) || is.factor(v)) {
    return("character")
  }
  if (is.numeric(v)) {
    return("numeric")
  }
  if (is.logical(v)) {
    return("logical")
  }
  sm_abort("`by` column '", col_name, "' must be character, factor, numeric, integer, or logical.")
}

table_coerce_by <- function(v, kind, col_name, label) {
  if (kind == "character") {
    if (!is.character(v) && !is.factor(v)) {
      sm_abort(label, ": column '", col_name, "' must be character or factor.")
    }
    return(as.character(v))
  }
  if (kind == "numeric") {
    if (!is.numeric(v)) {
      sm_abort(label, ": column '", col_name, "' must be numeric.")
    }
    return(as.numeric(v))
  }
  if (!is.logical(v)) {
    sm_abort(label, ": column '", col_name, "' must be logical.")
  }
  as.logical(v)
}

table_build_groups <- function(data, by) {
  n_rows <- nrow(data)
  if (!length(by)) {
    return(list(
      row_order = seq.int(0L, n_rows - 1L),
      group_starts = 0L,
      group_ends = as.integer(n_rows),
      n_groups = 1L,
      by_types = character(0),
      by_levels = list(),
      key_cols = list(),
      cardinalities = integer(0),
      group_labels = "all",
      pack_labels = "table"
    ))
  }
  n_by <- length(by)
  by_types <- character(n_by)
  by_levels <- vector("list", n_by)
  row_codes <- vector("list", n_by)
  cards <- integer(n_by)
  for (j in seq_len(n_by)) {
    nm <- by[j]
    raw <- data[[nm]]
    if (anyNA(raw)) {
      sm_abort("`by` column '", nm, "' in `data` cannot contain NA.")
    }
    kind <- table_col_kind(raw, nm)
    by_types[j] <- kind
    coerced <- table_coerce_by(raw, kind, nm, "sm_table()")
    if (kind == "numeric" && !all(is.finite(coerced))) {
      sm_abort("`by` column '", nm, "' in `data` must contain only finite numbers.")
    }
    lvls <- sort(unique(coerced))
    by_levels[[j]] <- lvls
    cards[j] <- length(lvls)
    row_codes[[j]] <- match(coerced, lvls) - 1L
  }

  # Contiguous runs of rows per group, in the order of the level codes
  # (smkov::interp_table::group_table_rows()).
  grouped <- .sm_table_group_rows(row_codes, cards, n_rows)
  key_cols <- grouped$key_cols
  n_groups <- length(grouped$group_starts)
  group_labels <- vapply(
    seq_len(n_groups),
    function(g) {
      parts <- vapply(
        seq_len(n_by),
        function(j) paste0(by[j], "=", as.character(by_levels[[j]][key_cols[[j]][g] + 1L])),
        ""
      )
      paste(parts, collapse = ", ")
    },
    ""
  )

  list(
    row_order = grouped$row_order,
    group_starts = grouped$group_starts,
    group_ends = grouped$group_ends,
    n_groups = n_groups,
    by_types = by_types,
    by_levels = by_levels,
    key_cols = key_cols,
    cardinalities = cards,
    group_labels = group_labels,
    pack_labels = paste0("group (", group_labels, ")")
  )
}

table_predict_axis <- function(explicit, src, active, axis_name, col_name, offset_name = NULL) {
  if (!active) {
    if (!is.null(explicit)) {
      sm_abort("sm_table() does not depend on `", axis_name, "`.")
    }
    return(NULL)
  }
  if (!is.null(explicit)) {
    if (!is.numeric(explicit)) {
      sm_abort("`", axis_name, "` must be numeric.")
    }
    return(as.numeric(explicit))
  }
  if (is.null(src)) {
    sm_abort("Supply `", axis_name, "` or include it in `newdata`.")
  }
  nms <- names(src)
  pick <- if (axis_name %in% nms) {
    axis_name
  } else if (!is.null(col_name) && !identical(col_name, offset_name) && col_name %in% nms) {
    col_name
  } else {
    NULL
  }
  if (is.null(pick)) {
    if (!is.null(offset_name) && identical(col_name, offset_name)) {
      sm_abort(
        "Supply `",
        axis_name,
        "` (solver time) because `t_offset` shares column name '",
        offset_name,
        "'."
      )
    }
    sm_abort("Supply `", axis_name, "` or include column '", col_name, "' in `newdata`.")
  }
  v <- src[[pick]]
  if (!is.numeric(v)) {
    sm_abort("Column '", pick, "' in `newdata` must be numeric.")
  }
  as.numeric(v)
}

table_resolve_groups <- function(meta, data, n_rows, label) {
  by <- meta$by
  n_by <- length(by)
  miss <- setdiff(by, names(data))
  if (length(miss)) {
    sm_abort(label, ": '", miss[1L], "' is not a data column.")
  }
  if (n_by == 1L) {
    col <- table_coerce_by(data[[by[1L]]], meta$by_types[1L], by[1L], label)
    gid <- match(col, meta$by_levels[[1L]]) - 1L
    gid[is.na(gid)] <- -1L
  } else {
    q_cols <- vector("list", n_by)
    for (j in seq_len(n_by)) {
      col <- table_coerce_by(data[[by[j]]], meta$by_types[j], by[j], label)
      code <- match(col, meta$by_levels[[j]]) - 1L
      code[is.na(code)] <- -1L
      q_cols[[j]] <- as.integer(code)
    }
    gid <- .sm_table_match_groups(q_cols, meta$key_cols, meta$cardinalities, n_rows, meta$n_groups)
  }
  if (!meta$has_missing_val) {
    bad <- which(gid < 0L)
    if (length(bad)) {
      i <- bad[1L]
      desc <- vapply(
        by,
        function(nm) paste0(nm, "=", as.character(data[[nm]][i])),
        ""
      )
      sm_abort(
        label,
        ": individual ",
        i,
        " has unknown group (",
        paste(desc, collapse = ", "),
        ")."
      )
    }
  }
  as.integer(gid)
}

table_resolve_offset <- function(meta, data, n_rows, label) {
  nm <- meta$t_offset
  if (!nm %in% names(data)) {
    sm_abort(label, ": '", nm, "' is not a data column.")
  }
  v <- data[[nm]]
  if (!is.numeric(v)) {
    sm_abort(label, ": data column '", nm, "' must be numeric.")
  }
  out <- as.numeric(v)
  if (length(out) != n_rows) {
    sm_abort(label, ": data column '", nm, "' has unexpected length.")
  }
  if (anyNA(out) || !all(is.finite(out))) {
    sm_abort(label, ": data column '", nm, "' contains NA or non-finite values.")
  }
  out
}

# Build covariate matrix x and parameter buffer par for solve_model() batch.
table_block <- function(nat, data, individuals, label, cache = NULL, uid = NULL) {
  meta <- nat$table_meta
  cols <- list()
  if (meta$has_by) {
    cols[[length(cols) + 1L]] <- as.numeric(table_resolve_groups(meta, data, individuals, label))
  }
  if (meta$has_t_offset) {
    cols[[length(cols) + 1L]] <- table_resolve_offset(meta, data, individuals, label)
  }
  nx <- length(cols)
  # Only the group codes and time offsets vary across batches.
  table <- nat$values[[".table"]]
  share <- !is.null(cache) && !is.null(uid) && length(table) >= .shared_parameter_min
  par <- NULL
  if (share) {
    key <- paste0("table_par:", uid)
    par <- cache[[key]]
  }
  packed <- .sm_native_pack_block(
    cols,
    as.integer(individuals),
    FALSE,
    if (is.null(par)) list(table) else list(),
    engine_const()$par_layout[["raw"]],
    NULL
  )
  if (share && is.null(par)) {
    cache[[key]] <- packed$par
  }
  list(x = packed$x, par = par %||% packed$par, nx = nx)
}
