# ---- internal helpers for sm_table_from_model() -----------------------------

parse_verify_count <- function(verify) {
  if (isFALSE(verify)) {
    return(0L)
  }
  if (isTRUE(verify)) {
    return(200L)
  }
  if (is.numeric(verify) && length(verify) == 1L && is.finite(verify) && verify >= 0) {
    v <- as.integer(verify)
    if (v == verify) {
      return(v)
    }
  }
  sm_abort("`verify` must be TRUE, FALSE, or a non-negative integer.")
}

table_clean_knots <- function(x, what) {
  if (!is.numeric(x) || !length(x)) {
    sm_abort(what, " must be a non-empty numeric vector of knots.")
  }
  x <- as.numeric(x)
  if (anyNA(x) || !all(is.finite(x))) {
    sm_abort(what, " knots must be finite non-missing numbers.")
  }
  sort(unique(x))
}

table_expand_by <- function(by) {
  if (is.null(by)) {
    return(NULL)
  }
  if (is.data.frame(by)) {
    if (nrow(by) < 1L || ncol(by) < 1L) {
      sm_abort("`by` data.frame must have at least one row and one column.")
    }
    nms <- names(by)
    if (is.null(nms) || any(!nzchar(nms)) || anyDuplicated(nms) > 0L) {
      sm_abort("`by` data.frame must have unique non-empty column names.")
    }
    out <- unique(by)
    rownames(out) <- NULL
    return(out)
  }
  if (!is.list(by) || !length(by)) {
    sm_abort("`by` must be NULL, a named list of levels, or a data.frame.")
  }
  nms <- names(by)
  if (is.null(nms) || any(!nzchar(nms)) || anyDuplicated(nms) > 0L) {
    sm_abort("`by` list must have unique non-empty names.")
  }
  clean <- lapply(seq_along(by), function(j) {
    v <- by[[j]]
    if (!length(v) || anyNA(v)) {
      sm_abort("`by` entry '", nms[j], "' must be non-empty without NA.")
    }
    if (is.factor(v)) {
      factor(unique(as.character(v)), levels = levels(v))
    } else {
      unique(v)
    }
  })
  names(clean) <- nms
  out <- expand.grid(clean, KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  rownames(out) <- NULL
  out
}

table_check_constants <- function(constants, forbidden) {
  if (is.null(constants)) {
    return(list())
  }
  if (!is.list(constants) || !length(constants)) {
    sm_abort("`constants` must be NULL or a non-empty named list of scalar values.")
  }
  nms <- names(constants)
  if (is.null(nms) || any(!nzchar(nms)) || anyDuplicated(nms) > 0L) {
    sm_abort("`constants` must have unique non-empty names.")
  }
  clash <- intersect(nms, forbidden)
  if (length(clash)) {
    sm_abort("`constants` cannot reuse column name '", clash[1L], "'.")
  }
  for (i in seq_along(constants)) {
    if (length(constants[[i]]) != 1L) {
      sm_abort("`constants` entry '", nms[i], "' must have length 1.")
    }
  }
  constants
}

table_build_grid <- function(by_df, t_knots, d_knots, t_name, d_name) {
  ng <- if (is.null(by_df)) {
    1L
  } else {
    nrow(by_df)
  }
  nt <- if (is.null(t_knots)) {
    1L
  } else {
    length(t_knots)
  }
  nd <- if (is.null(d_knots)) {
    1L
  } else {
    length(d_knots)
  }
  total <- as.double(ng) * as.double(nt) * as.double(nd)
  if (total > 5e7) {
    sm_abort("Tabulation grid has %.0f rows (limit 5e7); use fewer knots or groups.", total)
  }
  cols <- list()
  if (!is.null(by_df)) {
    rep_g <- rep(seq_len(ng), each = nt * nd)
    for (nm in names(by_df)) {
      cols[[nm]] <- by_df[[nm]][rep_g]
    }
  }
  if (!is.null(t_knots)) {
    cols[[t_name]] <- rep(rep(t_knots, each = nd), times = ng)
  }
  if (!is.null(d_knots)) {
    cols[[d_name]] <- rep(d_knots, times = ng * nt)
  }
  if (!length(cols)) {
    return(data.frame(.row = 1L))
  }
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

table_attach_constants <- function(df, constants) {
  if (!length(constants)) {
    return(df)
  }
  out <- df
  nr <- nrow(out)
  for (nm in names(constants)) {
    out[[nm]] <- rep(constants[[nm]], nr)
  }
  out
}

table_call_model <- function(model, newdata, type, dots, clamp_nonneg, label) {
  raw <- if (is.function(model)) {
    do.call(model, c(list(newdata), dots))
  } else {
    args <- c(
      list(model, newdata = newdata),
      if (!is.null(type)) {
        list(type = type)
      },
      dots
    )
    do.call(stats::predict, args)
  }
  if (is.list(raw) && !is.data.frame(raw) && is.numeric(raw$predictions)) {
    raw <- raw$predictions
  }
  rows <- nrow(newdata)
  count <- if (is.array(raw)) {
    length(raw)
  } else {
    rows
  }
  if (count == rows) {
    raw <- as.numeric(raw)
    count <- length(raw)
  }
  if (count != rows) {
    sm_abort(label, ": model returned ", count, " value(s) for ", rows, " grid row(s).")
  }
  if (anyNA(raw) || !all(is.finite(raw))) {
    sm_abort(label, ": model returned NA or non-finite predictions.")
  }
  if (clamp_nonneg) {
    raw <- pmax(raw, 0.0)
  }
  raw
}

table_verify_midpoints <- function(tbl, meta, model, type, dots, clamp_nonneg, max_n) {
  sc <- meta$model_schema
  t_mid <- if (length(sc$t_knots) >= 2L) {
    0.5 * (sc$t_knots[-length(sc$t_knots)] + sc$t_knots[-1L])
  } else {
    sc$t_knots
  }
  d_mid <- if (length(sc$d_knots) >= 2L) {
    0.5 * (sc$d_knots[-length(sc$d_knots)] + sc$d_knots[-1L])
  } else {
    sc$d_knots
  }
  if (length(sc$t_knots) < 2L && length(sc$d_knots) < 2L) {
    return(NULL)
  }
  ng <- if (is.null(sc$by_df)) {
    1L
  } else {
    nrow(sc$by_df)
  }
  nt <- max(1L, length(t_mid))
  nd <- max(1L, length(d_mid))
  total <- as.double(ng) * as.double(nt) * as.double(nd)

  # Deterministic evenly-spaced index selection (no RNG side effects).
  if (total <= max_n) {
    idx <- seq_len(as.integer(total))
  } else {
    idx <- unique(as.integer(round(seq(1, total, length.out = max_n))))
  }
  n_sel <- length(idx)
  i0 <- idx - 1L
  id_i <- (i0 %% nd) + 1L
  rem <- i0 %/% nd
  it_i <- (rem %% nt) + 1L
  ig_i <- (rem %/% nt) + 1L

  mid_df <- list()
  if (!is.null(sc$by_df)) {
    for (nm in names(sc$by_df)) {
      mid_df[[nm]] <- sc$by_df[[nm]][ig_i]
    }
  }
  if (!is.null(t_mid)) {
    mid_df[[sc$t_name]] <- t_mid[it_i]
  }
  if (!is.null(d_mid)) {
    mid_df[[sc$d_name]] <- d_mid[id_i]
  }
  mid_df <- as.data.frame(mid_df, stringsAsFactors = FALSE, check.names = FALSE)

  pred_df <- table_attach_constants(mid_df, sc$constants)
  want <- table_call_model(model, pred_df, type, dots, clamp_nonneg, "sm_table_check()")

  # Evaluate packed sm_table at the exact same coordinates.
  got <- if (meta$has_t && meta$has_t_offset) {
    # With t = 0 the table reads the knot from the t_offset column, which the
    # model's own column name (t_col) need not match.
    tbl_df <- mid_df
    tbl_df[[meta$t_offset]] <- mid_df[[sc$t_name]]
    stats::predict(
      tbl,
      newdata = tbl_df,
      t = rep(0.0, n_sel),
      d = if (meta$has_d) {
        mid_df[[sc$d_name]]
      }
    )
  } else {
    stats::predict(
      tbl,
      newdata = if (meta$has_by) {
        mid_df[meta$by]
      },
      t = if (meta$has_t) {
        mid_df[[sc$t_name]]
      },
      d = if (meta$has_d) {
        mid_df[[sc$d_name]]
      }
    )
  }
  table_error_summary(mid_df, got, want)
}

table_error_summary <- function(df, got, want) {
  abs_err <- abs(got - want)
  denom <- pmax(abs(want), 1e-12)
  rel_err <- abs_err / denom
  wi <- which.max(abs_err)
  worst <- df[wi, , drop = FALSE]
  worst$model <- want[wi]
  worst$table <- got[wi]
  worst$abs_err <- abs_err[wi]
  structure(
    list(
      n = length(got),
      max_abs_err = max(abs_err),
      max_rel_err = max(rel_err),
      max_combined_err = max(pmin(abs_err, rel_err)),
      rmse = sqrt(mean(abs_err^2)),
      worst = worst
    ),
    class = "sm_table_check"
  )
}
