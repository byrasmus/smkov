# Prediction design-matrix assembly for sm_glm().

# How predict.sm_glm() reads each formula variable; NULL for the response and
# offsets.
glm_predictor_meta <- function(pred_info) {
  lapply(pred_info, function(info) {
    if (is.null(info)) {
      return(NULL)
    }
    if (!identical(info$kind, "factor")) {
      return(list(kind = info$kind))
    }
    list(kind = "factor", levels = info$levels, was_logical = isTRUE(info$was_logical))
  })
}

# Build zero-copy C++ blocks on `newdata` for predict.sm_glm() without model.matrix().
glm_build_design_predict <- function(
  spec,
  newdata,
  env,
  data_classes,
  threads = 1L,
  call_offset = NULL
) {
  if (!is.data.frame(newdata)) {
    sm_abort("`newdata` must be a data.frame with one observation per row.")
  }
  n_raw <- nrow(newdata)
  if (n_raw == 0L) {
    return(list(blocks = list(), offset = NULL, n_raw = 0L, n_valid = 0L, valid_idx = NULL))
  }
  columns <- glm_eval_prediction_columns(
    spec,
    newdata,
    env,
    n_raw,
    data_classes,
    threads = threads,
    call_offset = call_offset
  )
  keep_mask <- columns$keep_mask
  valid_idx <- if (is.null(keep_mask)) {
    NULL
  } else {
    which(keep_mask)
  }
  n_valid <- if (is.null(valid_idx)) {
    n_raw
  } else {
    length(valid_idx)
  }

  list(
    blocks = if (n_valid > 0L) {
      glm_predict_blocks(spec$block_specs, columns, valid_idx, n_raw, threads)
    } else {
      list()
    },
    offset = if (is.null(valid_idx)) {
      columns$offset
    } else {
      columns$offset[valid_idx]
    },
    n_raw = n_raw,
    n_valid = n_valid,
    valid_idx = valid_idx
  )
}

glm_eval_prediction_columns <- function(
  spec,
  newdata,
  env,
  n_raw,
  data_classes,
  threads = 1L,
  call_offset = NULL
) {
  n_vars <- length(spec$var_names)
  predvars <- as.list(spec$predvars)[-1L]
  needed <- setdiff(seq_len(n_vars), spec$resp_idx)
  off_vec <- NULL
  # A complete data set does not need a row mask.
  keep_mask <- NULL
  codes_cache <- vector("list", n_vars)
  num_cache <- vector("list", n_vars)

  for (i in needed) {
    v <- glm_eval_var(predvars[[i]], newdata, env, threads = threads)
    name <- spec$var_names[i]
    is_matrix <- is.matrix(v)
    size <- if (is_matrix) {
      nrow(v)
    } else {
      length(v)
    }
    if (size != n_raw) {
      sm_abort(sprintf(
        "Predictor '%s' has %s rows. Supply %s rows to match `newdata`.",
        name,
        size,
        n_raw
      ))
    }
    vm <- spec$var_meta[[i]]
    # Offsets have no design block metadata.
    if (is.null(vm)) {
      if ((!is_matrix && (!is.null(dim(v)) || is.list(v))) || (is_matrix && ncol(v) != 1L)) {
        sm_abort("Offset '", name, "' must supply one value per row.")
      }
      values <- if (is.double(v)) {
        v
      } else {
        as.numeric(v)
      }
      off_vec <- if (is.null(off_vec)) {
        values
      } else {
        off_vec + values
      }
    } else if (identical(vm$kind, "factor")) {
      if (!is.null(dim(v)) || is.list(v)) {
        sm_abort("Predictor '", name, "' must supply one value per row as a vector.")
      }
      codes <- glm_prediction_codes(v, vm, name)
      if (anyNA(codes)) {
        keep_mask <- glm_prediction_complete_rows(keep_mask, !is.na(codes))
      }
      codes_cache[[i]] <- codes
    } else {
      if (identical(vm$kind, "matrix")) {
        glm_check_prediction_matrix(v, is_matrix, name, data_classes[i])
        if (storage.mode(v) != "double") {
          storage.mode(v) <- "double"
        }
        if (anyNA(v)) {
          keep_mask <- glm_prediction_complete_rows(keep_mask, stats::complete.cases(v))
        }
      } else {
        if (!is.null(dim(v)) || is.list(v)) {
          sm_abort("Predictor '", name, "' must supply one value per row as a vector.")
        }
        if (is.character(v) || is.factor(v)) {
          sm_abort(
            "Predictor '",
            name,
            "' was numeric in the fit but is text or a factor in `newdata`. ",
            "Convert it with as.numeric(as.character(...))."
          )
        }
        if (!is.double(v)) {
          v <- as.numeric(v)
        }
        if (anyNA(v)) {
          keep_mask <- glm_prediction_complete_rows(keep_mask, !is.na(v))
        }
      }
      num_cache[[i]] <- v
    }
  }
  if (!is.null(call_offset)) {
    # stats::predict.lm() adds the fit's `offset` argument, evaluated in `newdata`
    # and then in the caller of predict().
    label <- paste(deparse(call_offset$expr), collapse = " ")
    v <- tryCatch(
      glm_eval_var(call_offset$expr, newdata, call_offset$env, threads = threads),
      error = function(e) {
        sm_abort(
          "The fit's `offset` argument (",
          label,
          ") cannot be evaluated in `newdata`: ",
          conditionMessage(e),
          ". Add its variables as columns of `newdata`."
        )
      }
    )
    if (!(is.numeric(v) || is.logical(v)) || !is.null(dim(v)) || length(v) != n_raw) {
      sm_abort(
        "The fit's `offset` argument (",
        label,
        ") gives ",
        length(v),
        " values for ",
        n_raw,
        " rows of `newdata`. Supply its variables as columns of `newdata`, ",
        "or fit with offset() in the formula."
      )
    }
    v <- as.numeric(v)
    off_vec <- if (is.null(off_vec)) {
      v
    } else {
      off_vec + v
    }
  }
  if (!is.null(off_vec) && anyNA(off_vec)) {
    keep_mask <- glm_prediction_complete_rows(keep_mask, !is.na(off_vec))
  }

  list(num = num_cache, codes = codes_cache, offset = off_vec, keep_mask = keep_mask)
}

glm_prediction_complete_rows <- function(current, complete) {
  if (is.null(current)) {
    return(complete)
  }
  current & complete
}

glm_check_prediction_matrix <- function(value, is_matrix, name, data_class) {
  if (!is_matrix || !is.numeric(value)) {
    sm_abort("Predictor '", name, "' must be a numeric matrix, as used for fitting.")
  }
  # The saved terms record the number of columns, including for previously saved fits.
  if (length(data_class) && startsWith(data_class, "nmatrix.")) {
    expected <- as.integer(substring(data_class, 9L))
    if (ncol(value) != expected) {
      sm_abort(sprintf(
        "Predictor '%s' requires %d columns as fitted. `newdata` supplied %d.",
        name,
        expected,
        ncol(value)
      ))
    }
  }
}

glm_prediction_codes <- function(value, meta, name) {
  if (is.factor(value) && !isTRUE(meta$was_logical)) {
    val_levels <- levels(value)
    raw_codes <- unclass(value)
    if (identical(val_levels, meta$levels)) {
      return(raw_codes)
    }
    level_map <- match(val_levels, meta$levels)
    codes <- level_map[raw_codes]
    if (anyNA(level_map) && anyNA(codes)) {
      unseen <- which(!is.na(raw_codes) & is.na(codes))
      if (length(unseen)) {
        sm_abort(
          "Factor '",
          name,
          "' has new level '",
          val_levels[raw_codes[unseen[1L]]],
          "'. ",
          "Use levels supplied during fitting."
        )
      }
    }
    return(codes)
  }
  labels <- if (isTRUE(meta$was_logical)) {
    as.character(as.logical(value))
  } else {
    as.character(value)
  }
  codes <- match(labels, meta$levels)
  if (anyNA(codes)) {
    unseen <- which(!is.na(labels) & is.na(codes))
    if (length(unseen)) {
      sm_abort(
        "Factor '",
        name,
        "' has new level '",
        labels[unseen[1L]],
        "'. ",
        "Use levels supplied during fitting."
      )
    }
  }
  codes
}

glm_predict_blocks <- function(block_specs, columns, valid_idx, n_raw, threads = 1L) {
  num_cache <- columns$num
  codes_cache <- columns$codes
  kinds <- c(
    intercept = glm_block_kind("intercept"),
    dense = glm_block_kind("dense"),
    categorical = glm_block_kind("categorical"),
    cat_num = glm_block_kind("cat_num"),
    cat_cat = glm_block_kind("cat_cat"),
    num_num = glm_block_kind("num_num")
  )
  blocks <- vector("list", length(block_specs))
  for (bi in seq_along(block_specs)) {
    bs <- block_specs[[bi]]
    if (bs$kind == kinds[["intercept"]]) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = 1L,
        term_index = 0L
      )
    } else if (bs$kind == kinds[["dense"]]) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        num = glm_take_rows(num_cache[[bs$var_idx]], valid_idx)
      )
    } else if (bs$kind == kinds[["categorical"]]) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        codes = glm_take_rows(codes_cache[[bs$var_idx]], valid_idx),
        n_levels = bs$n_levels,
        ref_level = bs$ref_level,
        contrasts = bs$contrasts
      )
    } else if (bs$kind == kinds[["cat_num"]]) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        codes = glm_take_rows(codes_cache[[bs$var_idx_cat]], valid_idx),
        n_levels = bs$n_levels,
        ref_level = bs$ref_level,
        contrasts = bs$contrasts,
        cat_fastest = !isFALSE(bs$cat_first),
        num = glm_take_rows(num_cache[[bs$var_idx_num]], valid_idx)
      )
    } else if (bs$kind == kinds[["cat_cat"]]) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        codes = glm_take_rows(codes_cache[[bs$var_idx_a]], valid_idx),
        n_levels = bs$n_levels,
        ref_level = bs$ref_level,
        contrasts = bs$contrasts,
        codes_b = glm_take_rows(codes_cache[[bs$var_idx_b]], valid_idx),
        n_levels_b = bs$n_levels_b,
        ref_level_b = bs$ref_level_b,
        contrasts_b = bs$contrasts_b
      )
    } else if (bs$kind == kinds[["num_num"]]) {
      first <- glm_take_rows(num_cache[[bs$var_idx_a]], valid_idx)
      second <- glm_take_rows(num_cache[[bs$var_idx_b]], valid_idx)
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        num_a = glm_prediction_matrix_columns(first, bs$idx_a),
        num_b = glm_prediction_matrix_columns(second, bs$idx_b)
      )
    } else if (bs$kind == glm_block_kind("interaction")) {
      blocks[[bi]] <- list(
        kind = bs$kind,
        col_offset = bs$col_offset,
        n_cols = bs$n_cols,
        term_index = bs$term_index,
        parts = glm_predict_interaction_parts(bs$part_specs, columns, valid_idx)
      )
    } else {
      sm_abort("internal: unknown GLM design spec kind ", bs$kind, ".")
    }
  }

  blocks
}

glm_prediction_matrix_columns <- function(values, indices) {
  if (!is.matrix(values)) {
    return(rep(list(values), length(indices)))
  }
  lapply(indices, function(index) values[, index])
}

# Unexpanded interaction parts on the kept rows, streamed directly by C++.
glm_predict_interaction_parts <- function(parts, columns, valid_idx) {
  lapply(parts, function(ps) {
    if (identical(ps$kind, "factor")) {
      return(glm_factor_part(
        glm_take_rows(columns$codes[[ps$var_idx]], valid_idx),
        length(ps$levels),
        ps$ref_level,
        ps$contrasts
      ))
    }
    list(values = glm_take_rows(columns$num[[ps$var_idx]], valid_idx))
  })
}
