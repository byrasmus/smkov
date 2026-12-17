# Zero-copy formula parser and structured design-matrix builder for sm_glm()
# and predict.sm_glm(). Never materialises an O(N * P) dense model.matrix().

glm_block_kind <- function(name) {
  kinds <- .sm_env$glm_block_kinds
  if (is.null(kinds)) {
    kinds <- .sm_glm_block_kinds()
    .sm_env$glm_block_kinds <- kinds
  }
  kinds[[name]]
}

glm_eval_var <- function(expr, data, env, threads = 1L) {
  glm_fast_eval_var(expr, data, env, threads = threads) %||% glm_eval_simple_arg(expr, data, env)
}

glm_take_rows <- function(value, indices) {
  if (is.null(indices)) return(value)
  if (is.matrix(value)) value[indices, , drop = FALSE] else value[indices]
}

glm_terms_variable_names <- function(terms, expressions) {
  factors <- attr(terms, "factors")
  if (length(factors)) return(rownames(factors))
  vapply(expressions, deparse1, character(1))
}

glm_contrast_matrix <- function(spec, lvls, var_name) {
  f <- factor(lvls, levels = lvls)
  tryCatch(
    {
      if (is.matrix(spec)) stats::contrasts(f, ncol(spec)) <- spec else stats::contrasts(f) <- spec
      stats::contrasts(f)
    },
    error = function(e) sm_abort("Invalid `contrasts` for '", var_name, "': ", conditionMessage(e), ".")
  )
}

glm_factor_coding <- function(x, var_name, contrasts_arg, full_indicator = FALSE) {
  lvls <- levels(x)
  n_lvl <- length(lvls)
  if (n_lvl < 2L && !full_indicator) {
    sm_abort("Factor '", var_name, "' has only ", n_lvl, " level(s); contrasts require at least 2 levels.")
  }
  if (full_indicator) {
    return(list(ref_level = 0L, contrasts_mat = NULL, col_suffixes = lvls, contrast_attr = NULL, n_cols = n_lvl))
  }
  c_spec <- as.list(contrasts_arg)[[var_name]] %||% attr(x, "contrasts", exact = TRUE) %||%
    as.character(getOption("contrasts"))[1L + is.ordered(x)]
  if (identical(c_spec, "contr.treatment")) {
    return(list(ref_level = 1L, contrasts_mat = NULL, col_suffixes = lvls[-1L], contrast_attr = c_spec, n_cols = n_lvl - 1L))
  }
  c_mat <- as.matrix(glm_contrast_matrix(c_spec, lvls, var_name))
  storage.mode(c_mat) <- "double"
  col_suffixes <- colnames(c_mat) %||% as.character(seq_len(ncol(c_mat)))
  rownames(c_mat) <- lvls
  contrast_attr <- if (is.character(c_spec)) c_spec else c_mat
  ref_level <- .sm_glm_classify_contrast_cpp(unname(c_mat))
  one_hot <- ref_level > 0L
  list(
    ref_level = if (one_hot) ref_level else 1L,
    contrasts_mat = if (!one_hot) unname(c_mat),
    col_suffixes = col_suffixes,
    contrast_attr = contrast_attr,
    n_cols = ncol(c_mat)
  )
}

glm_code_predictor <- function(predictor, name, contrasts_arg, full_indicator) {
  cls <- if (predictor$ordered) c("ordered", "factor") else "factor"
  glm_factor_coding(structure(predictor$codes, levels = predictor$levels, class = cls), name, contrasts_arg, full_indicator)
}

glm_prepare_var_train <- function(val, var_name) {
  if (is.factor(val)) {
    lvls <- levels(val)
    codes <- unclass(val)
    used <- tabulate(codes[seq_len(min(length(codes), 4096L))], length(lvls)) > 0L
    if (!all(used)) used <- tabulate(codes, length(lvls)) > 0L
    if (!all(used)) {
      if (!is.null(attr(codes, "contrasts"))) {
        warning("contrasts dropped from factor ", var_name, " due to missing levels", call. = FALSE)
      }
      codes <- cumsum(used)[codes]
      lvls <- lvls[used]
    }
    return(list(kind = "factor", codes = codes, levels = lvls, ordered = is.ordered(val)))
  }
  if (is.character(val)) {
    f <- factor(val)
    return(list(kind = "factor", codes = unclass(f), levels = levels(f), ordered = FALSE))
  }
  if (is.logical(val)) {
    f <- factor(val, levels = c(FALSE, TRUE))
    return(list(kind = "factor", codes = unclass(f), levels = c("FALSE", "TRUE"), ordered = FALSE, was_logical = TRUE))
  }
  if (is.matrix(val)) {
    if (!is.numeric(val)) sm_abort("Matrix predictor '", var_name, "' must be numeric.")
    if (storage.mode(val) != "double") storage.mode(val) <- "double"
    cn <- if (ncol(val) == 1L) "" else (colnames(val) %||% as.character(seq_len(ncol(val))))
    return(list(kind = "matrix", values = val, col_suffixes = cn, n_cols = ncol(val)))
  }
  if (is.numeric(val)) {
    return(list(kind = "numeric", values = val, col_suffixes = "", n_cols = 1L))
  }
  sm_abort("Unsupported predictor type '", class(val)[1L], "' for '", var_name, "'.")
}

glm_predictor_meta <- function(pred_info) {
  lapply(pred_info, function(info) {
    if (is.null(info)) return(NULL)
    if (!identical(info$kind, "factor")) return(list(kind = info$kind))
    list(kind = "factor", levels = info$levels, was_logical = isTRUE(info$was_logical))
  })
}

glm_design_spec <- function(tt, var_names, var_exprs, assembled, var_meta) {
  list(
    var_names = var_names,
    var_exprs = var_exprs,
    predvars = attr(tt, "predvars") %||% attr(tt, "variables"),
    resp_idx = attr(tt, "response"),
    offset_idxs = attr(tt, "offset"),
    block_specs = assembled$block_specs,
    col_names = assembled$col_names,
    assign = assembled$assign,
    n_cols = assembled$n_cols,
    n_terms = assembled$n_terms,
    term_labels = attr(tt, "term.labels"),
    has_intercept = assembled$has_intercept,
    intercept_col = assembled$intercept_col,
    var_meta = var_meta
  )
}

glm_apply_na_action <- function(keep_mask, na_action) {
  if (is.null(keep_mask) || all(keep_mask)) return(list(keep_idx = NULL, na_action = NULL))
  na_fn <- na_action %||% getOption("na.action", default = stats::na.omit)
  if (is.character(na_fn)) na_fn <- get(na_fn, mode = "function")
  omit <- which(!keep_mask)
  if (identical(na_fn, stats::na.fail)) {
    sm_abort("Missing values in observations (`na.action = na.fail`).")
  }
  if (!identical(na_fn, stats::na.omit) && !identical(na_fn, stats::na.exclude)) {
    sm_abort("`data` has missing values in ", length(omit), " row(s), and `na.action` must be na.omit, na.exclude or na.fail to handle them.")
  }
  cls <- if (identical(na_fn, stats::na.exclude)) "exclude" else "omit"
  list(keep_idx = which(keep_mask), na_action = structure(omit, class = cls))
}

glm_and_mask <- function(current, ok) if (is.null(current)) ok else (current & ok)

# Shared block hydration for both training (expand_interactions = TRUE) and
# prediction (expand_interactions = FALSE, streamed directly by C++).
glm_materialize_blocks <- function(
  block_specs,
  num_cache,
  codes_cache,
  valid_idx = NULL,
  expand_interactions = FALSE,
  n_obs = 0L,
  threads = 1L
) {
  k_int <- glm_block_kind("intercept")
  k_den <- glm_block_kind("dense")
  k_cat <- glm_block_kind("categorical")
  k_cn <- glm_block_kind("cat_num")
  k_cc <- glm_block_kind("cat_cat")
  k_nn <- glm_block_kind("num_num")
  k_ix <- glm_block_kind("interaction")

  take_mat_cols <- function(values, indices) {
    if (!is.matrix(values)) rep(list(values), length(indices)) else lapply(indices, function(j) values[, j])
  }

  lapply(block_specs, function(bs) {
    base <- list(kind = bs$kind, col_offset = bs$col_offset, n_cols = bs$n_cols, term_index = bs$term_index)
    if (bs$kind == k_int) {
      base
    } else if (bs$kind == k_den) {
      c(base, list(num = glm_take_rows(num_cache[[bs$var_idx]], valid_idx)))
    } else if (bs$kind == k_cat) {
      c(base, list(
        codes = glm_take_rows(codes_cache[[bs$var_idx]], valid_idx),
        n_levels = bs$n_levels, ref_level = bs$ref_level, contrasts = bs$contrasts
      ))
    } else if (bs$kind == k_cn) {
      c(base, list(
        codes = glm_take_rows(codes_cache[[bs$var_idx_cat]], valid_idx),
        n_levels = bs$n_levels, ref_level = bs$ref_level, contrasts = bs$contrasts,
        cat_fastest = !isFALSE(bs$cat_first),
        num = glm_take_rows(num_cache[[bs$var_idx_num]], valid_idx)
      ))
    } else if (bs$kind == k_cc) {
      c(base, list(
        codes = glm_take_rows(codes_cache[[bs$var_idx_a]], valid_idx),
        n_levels = bs$n_levels, ref_level = bs$ref_level, contrasts = bs$contrasts,
        codes_b = glm_take_rows(codes_cache[[bs$var_idx_b]], valid_idx),
        n_levels_b = bs$n_levels_b, ref_level_b = bs$ref_level_b, contrasts_b = bs$contrasts_b
      ))
    } else if (bs$kind == k_nn) {
      first <- glm_take_rows(num_cache[[bs$var_idx_a]], valid_idx)
      second <- glm_take_rows(num_cache[[bs$var_idx_b]], valid_idx)
      c(base, list(num_a = take_mat_cols(first, bs$idx_a), num_b = take_mat_cols(second, bs$idx_b)))
    } else if (bs$kind == k_ix) {
      parts <- lapply(bs$part_specs, function(ps) {
        if (identical(ps$kind, "factor")) {
          list(
            codes = glm_take_rows(codes_cache[[ps$var_idx]], valid_idx),
            n_levels = as.integer(length(ps$levels)),
            ref_level = as.integer(ps$ref_level),
            contrasts = ps$contrasts
          )
        } else {
          list(values = glm_take_rows(num_cache[[ps$var_idx]], valid_idx))
        }
      })
      if (expand_interactions) {
        values <- .sm_glm_expand_interaction(parts, n_obs, NULL, as.integer(threads))
        list(kind = k_den, col_offset = bs$col_offset, n_cols = ncol(values), term_index = bs$term_index, num = values)
      } else {
        c(base, list(parts = parts))
      }
    } else {
      sm_abort("internal: unknown GLM design spec kind ", bs$kind, ".")
    }
  })
}

# Build persistent block_specs + column metadata for one formula term, then hydrate blocks.
glm_build_term_spec <- function(
  active_vars, codes_fmat, var_names, pred_info, contrasts_arg,
  used_full_indicator, col_off, term_index
) {
  contrasts_used <- list()
  code_var <- function(idx, full_ind) {
    nm <- var_names[idx]
    cd <- glm_code_predictor(pred_info[[idx]], nm, contrasts_arg, full_ind)
    if (!is.null(cd$contrast_attr)) contrasts_used[[nm]] <<- cd$contrast_attr
    cd
  }
  num_names <- function(idx) {
    pr <- pred_info[[idx]]
    if (identical(pr$kind, "matrix")) paste0(var_names[idx], pr$col_suffixes) else var_names[idx]
  }
  finish <- function(spec, col_names, n_cols, used_full = used_full_indicator) {
    list(spec = spec, col_names = col_names, n_cols = n_cols,
         used_full_indicator = used_full, contrasts_used = contrasts_used)
  }

  size <- length(active_vars)
  if (size == 1L) {
    i1 <- active_vars[1L]; p1 <- pred_info[[i1]]
    if (!identical(p1$kind, "factor")) {
      return(finish(
        list(kind = glm_block_kind("dense"), col_offset = col_off, n_cols = p1$n_cols, term_index = term_index, var_idx = i1),
        num_names(i1), p1$n_cols
      ))
    }
    full_ind <- !used_full_indicator || codes_fmat[1L] == 2L
    cd <- code_var(i1, full_ind)
    return(finish(
      list(kind = glm_block_kind("categorical"), col_offset = col_off, n_cols = cd$n_cols,
           term_index = term_index, var_idx = i1, levels = p1$levels,
           n_levels = length(p1$levels), ref_level = cd$ref_level, contrasts = cd$contrasts_mat),
      paste0(var_names[i1], cd$col_suffixes), cd$n_cols, used_full_indicator || full_ind
    ))
  }

  if (size == 2L) {
    i1 <- active_vars[1L]; i2 <- active_vars[2L]
    p1 <- pred_info[[i1]]; p2 <- pred_info[[i2]]
    f1 <- identical(p1$kind, "factor"); f2 <- identical(p2$kind, "factor")
    if (!f1 && !f2) {
      na <- paste0(var_names[i1], p1$col_suffixes); nb <- paste0(var_names[i2], p2$col_suffixes)
      idx_a <- rep(seq_along(na), times = length(nb)); idx_b <- rep(seq_along(nb), each = length(na))
      return(finish(
        list(kind = glm_block_kind("num_num"), col_offset = col_off, n_cols = length(idx_a),
             term_index = term_index, var_idx_a = i1, var_idx_b = i2, idx_a = idx_a, idx_b = idx_b),
        paste0(na[idx_a], ":", nb[idx_b], recycle0 = TRUE), length(idx_a)
      ))
    }
    if (f1 && f2) {
      ca <- code_var(i1, codes_fmat[1L] == 2L); cb <- code_var(i2, codes_fmat[2L] == 2L)
      nc <- ca$n_cols * cb$n_cols
      return(finish(
        list(kind = glm_block_kind("cat_cat"), col_offset = col_off, n_cols = nc, term_index = term_index,
             var_idx_a = i1, var_idx_b = i2, levels_a = p1$levels, levels_b = p2$levels,
             n_levels = length(p1$levels), ref_level = ca$ref_level, contrasts = ca$contrasts_mat,
             n_levels_b = length(p2$levels), ref_level_b = cb$ref_level, contrasts_b = cb$contrasts_mat),
        as.vector(outer(paste0(var_names[i1], ca$col_suffixes), paste0(var_names[i2], cb$col_suffixes), paste, sep = ":")), nc
      ))
    }
    fslot <- if (f1) 1L else 2L
    fi <- active_vars[fslot]; ni <- active_vars[3L - fslot]
    pf <- pred_info[[fi]]; pn <- pred_info[[ni]]
    cd <- code_var(fi, codes_fmat[fslot] == 2L)
    fnames <- paste0(var_names[fi], cd$col_suffixes); nnames <- paste0(var_names[ni], pn$col_suffixes)
    cat_first <- fslot == 1L
    nc <- cd$n_cols * pn$n_cols
    return(finish(
      list(kind = glm_block_kind("cat_num"), col_offset = col_off, n_cols = nc, term_index = term_index,
           var_idx_cat = fi, var_idx_num = ni, cat_first = cat_first, levels = pf$levels,
           n_levels = length(pf$levels), ref_level = cd$ref_level, contrasts = cd$contrasts_mat),
      if (cat_first) as.vector(outer(fnames, nnames, paste, sep = ":")) else as.vector(outer(nnames, fnames, paste, sep = ":")), nc
    ))
  }

  col_lists <- vector("list", size); part_specs <- vector("list", size); nc <- 1L
  for (i in seq_along(active_vars)) {
    idx <- active_vars[i]; pr <- pred_info[[idx]]
    if (identical(pr$kind, "factor")) {
      cd <- code_var(idx, codes_fmat[i] == 2L)
      col_lists[[i]] <- paste0(var_names[idx], cd$col_suffixes)
      part_specs[[i]] <- list(var_idx = idx, kind = "factor", levels = pr$levels, ref_level = cd$ref_level, contrasts = cd$contrasts_mat)
      nc <- nc * cd$n_cols
    } else {
      col_lists[[i]] <- num_names(idx)
      part_specs[[i]] <- list(var_idx = idx, kind = pr$kind)
      nc <- nc * pr$n_cols
    }
  }
  cnames <- Reduce(function(a, b) paste(rep(a, times = length(b)), rep(b, each = length(a)), sep = ":"), col_lists[-1L], col_lists[[1L]])
  finish(list(kind = glm_block_kind("interaction"), col_offset = col_off, n_cols = nc, term_index = term_index, part_specs = part_specs), cnames, nc)
}

glm_assemble_blocks <- function(tt, var_names, pred_info, contrasts_arg, n_obs, threads = 1L) {
  fmat <- unname(attr(tt, "factors"))
  has_int <- as.integer(attr(tt, "intercept")) == 1L
  n_terms <- length(attr(tt, "term.labels"))
  block_specs <- list()
  col_names <- character(0)
  assign_vec <- integer(0)
  contrasts_used <- list()
  col_off <- 0L

  if (has_int) {
    block_specs[[1L]] <- list(kind = glm_block_kind("intercept"), col_offset = 0L, n_cols = 1L, term_index = 0L)
    col_names <- "(Intercept)"
    assign_vec <- 0L
    col_off <- 1L
  }
  used_full_indicator <- has_int
  for (ti in seq_len(n_terms)) {
    fcol <- fmat[, ti]
    active_vars <- which(fcol > 0L)
    built <- glm_build_term_spec(
      active_vars, fcol[active_vars], var_names, pred_info, contrasts_arg,
      used_full_indicator, col_off, ti
    )
    used_full_indicator <- built$used_full_indicator
    for (nm in names(built$contrasts_used)) contrasts_used[[nm]] <- built$contrasts_used[[nm]]
    block_specs[[length(block_specs) + 1L]] <- built$spec
    col_names <- c(col_names, built$col_names)
    assign_vec <- c(assign_vec, rep(ti, built$n_cols))
    col_off <- col_off + built$n_cols
  }

  num_cache <- lapply(pred_info, function(p) if (!is.null(p) && !identical(p$kind, "factor")) p$values)
  codes_cache <- lapply(pred_info, function(p) if (!is.null(p) && identical(p$kind, "factor")) p$codes)
  blocks <- glm_materialize_blocks(block_specs, num_cache, codes_cache, NULL, expand_interactions = TRUE, n_obs = n_obs, threads = threads)

  list(
    blocks = blocks,
    block_specs = block_specs,
    col_names = col_names,
    assign = assign_vec,
    n_cols = col_off,
    n_terms = n_terms,
    has_intercept = has_int,
    intercept_col = if (has_int) 0L else -1L,
    contrasts_used = contrasts_used
  )
}

glm_prepare_formula_rows <- function(expressions, variable_names, offset_indices, data, env, inputs, subset, na_action, threads = 1L) {
  variables <- vector("list", length(expressions))
  for (i in seq_along(expressions)) {
    value <- glm_eval_var(expressions[[i]], data, env, threads = threads)
    cnt <- if (is.matrix(value)) nrow(value) else length(value)
    if (i == 1L) {
      source_count <- cnt
    } else if (cnt != source_count) {
      sm_abort("`", variable_names[i], "` must have one value per observation (", source_count, " rows).")
    }
    variables[[i]] <- glm_take_rows(value, subset)
  }
  count <- if (is.null(subset)) source_count else NROW(variables[[1L]])
  if (count == 0L) sm_abort("`data` has zero observations after applying `subset`.")

  for (name in names(inputs)) {
    v <- inputs[[name]]
    if (is.null(v)) next
    if (!is.null(dim(v)) || length(v) != source_count) {
      sm_abort("`", name, "` must have one value per observation (", source_count, " rows).")
    }
    if (!is.numeric(v) && !is.logical(v)) sm_abort("`", name, "` must be a numeric vector.")
    inputs[[name]] <- as.numeric(if (is.null(subset)) v else v[subset])
  }
  for (i in offset_indices) {
    off <- as.numeric(variables[[i]])
    inputs$offset <- if (is.null(inputs$offset)) off else (inputs$offset + off)
  }

  keep <- NULL
  for (v in variables) {
    if (anyNA(v)) keep <- glm_and_mask(keep, if (is.matrix(v)) stats::complete.cases(v) else !is.na(v))
  }
  for (v in inputs) {
    if (anyNA(v)) keep <- glm_and_mask(keep, !is.na(v))
  }
  selected <- glm_apply_na_action(keep, na_action)
  if (!is.null(selected$keep_idx)) {
    variables <- lapply(variables, glm_take_rows, indices = selected$keep_idx)
    inputs <- lapply(inputs, `[`, selected$keep_idx)
    count <- length(selected$keep_idx)
    if (count == 0L) sm_abort("`data` has zero complete observations. Check the inputs or `na.action`.")
  }
  list(variables = variables, inputs = inputs, count = count, na_action = selected$na_action)
}

glm_build_design_train <- function(formula, data, subset, na_action, row_inputs, contrasts, env, threads = 1L) {
  tt <- stats::terms(formula, data = data)
  vars_call <- attr(tt, "variables")
  var_exprs <- as.list(vars_call)[-1L]
  var_names <- glm_terms_variable_names(tt, var_exprs)
  resp_idx <- attr(tt, "response")
  offset_idxs <- attr(tt, "offset")
  if (resp_idx < 1L) sm_abort("`formula` must specify a response variable on the left-hand side.")

  rows <- glm_prepare_formula_rows(var_exprs, var_names, offset_idxs, data, env, row_inputs, subset, na_action, threads = threads)
  eval_vals <- rows$variables
  n_obs <- rows$count
  n_vars <- length(eval_vals)

  predvars <- vars_call
  for (i in seq_len(n_vars)) predvars[[i + 1L]] <- stats::makepredictcall(eval_vals[[i]], var_exprs[[i]])
  attr(tt, "predvars") <- predvars

  pred_info <- vector("list", n_vars)
  data_classes <- stats::setNames(character(n_vars), var_names)
  xlevels <- list()
  for (i in seq_len(n_vars)) {
    v <- eval_vals[[i]]
    data_classes[i] <- stats::.MFclass(v)
    if (i == resp_idx || i %in% offset_idxs) next
    pi <- glm_prepare_var_train(v, var_names[i])
    pred_info[[i]] <- pi
    if (identical(pi$kind, "factor") && !isTRUE(pi$was_logical)) xlevels[[var_names[i]]] <- pi$levels
  }
  attr(tt, "dataClasses") <- data_classes

  assembled <- glm_assemble_blocks(tt, var_names, pred_info, contrasts, n_obs, threads = threads)
  list(
    terms = tt, y_raw = eval_vals[[resp_idx]],
    weights = rows$inputs$weights, offset = rows$inputs$offset,
    etastart = rows$inputs$etastart, mustart = rows$inputs$mustart,
    na_action = rows$na_action, n_obs = n_obs,
    xlevels = if (length(xlevels)) xlevels,
    contrasts = if (length(assembled$contrasts_used)) assembled$contrasts_used,
    blocks = assembled$blocks, col_names = assembled$col_names, assign = assembled$assign,
    n_cols = assembled$n_cols, n_terms = assembled$n_terms,
    has_intercept = assembled$has_intercept, intercept_col = assembled$intercept_col,
    spec = glm_design_spec(tt, var_names, var_exprs, assembled, glm_predictor_meta(pred_info))
  )
}

glm_prediction_codes <- function(value, meta, name) {
  if (is.factor(value) && !isTRUE(meta$was_logical)) {
    val_levels <- levels(value)
    raw_codes <- unclass(value)
    if (identical(val_levels, meta$levels)) return(raw_codes)
    level_map <- match(val_levels, meta$levels)
    codes <- level_map[raw_codes]
    if (anyNA(level_map) && anyNA(codes)) {
      unseen <- which(!is.na(raw_codes) & is.na(codes))
      if (length(unseen)) {
        sm_abort("Factor '", name, "' has new level '", val_levels[raw_codes[unseen[1L]]], "'. Use levels supplied during fitting.")
      }
    }
    return(codes)
  }
  labels <- as.character(if (isTRUE(meta$was_logical)) as.logical(value) else value)
  codes <- match(labels, meta$levels)
  if (anyNA(codes)) {
    unseen <- which(!is.na(labels) & is.na(codes))
    if (length(unseen)) {
      sm_abort("Factor '", name, "' has new level '", labels[unseen[1L]], "'. Use levels supplied during fitting.")
    }
  }
  codes
}

# Build zero-copy C++ blocks on `newdata` for predict.sm_glm() without model.matrix().
glm_build_design_predict <- function(spec, newdata, env, data_classes, threads = 1L, call_offset = NULL) {
  if (!is.data.frame(newdata)) sm_abort("`newdata` must be a data.frame with one observation per row.")
  n_raw <- nrow(newdata)
  if (n_raw == 0L) return(list(blocks = list(), offset = NULL, n_raw = 0L, n_valid = 0L, valid_idx = NULL))

  n_vars <- length(spec$var_names)
  predvars <- as.list(spec$predvars)[-1L]
  off_vec <- NULL
  keep_mask <- NULL
  codes_cache <- vector("list", n_vars)
  num_cache <- vector("list", n_vars)

  for (i in setdiff(seq_len(n_vars), spec$resp_idx)) {
    v <- glm_eval_var(predvars[[i]], newdata, env, threads = threads)
    name <- spec$var_names[i]
    is_mat <- is.matrix(v)
    sz <- if (is_mat) nrow(v) else length(v)
    if (sz != n_raw) {
      sm_abort(sprintf("Predictor '%s' has %s rows. Supply %s rows to match `newdata`.", name, sz, n_raw))
    }
    vm <- spec$var_meta[[i]]
    if (is.null(vm)) {
      if ((!is_mat && (!is.null(dim(v)) || is.list(v))) || (is_mat && ncol(v) != 1L)) {
        sm_abort("Offset '", name, "' must supply one value per row.")
      }
      vals <- if (is.double(v)) v else as.numeric(v)
      off_vec <- if (is.null(off_vec)) vals else (off_vec + vals)
    } else if (identical(vm$kind, "factor")) {
      if (!is.null(dim(v)) || is.list(v)) sm_abort("Predictor '", name, "' must supply one value per row as a vector.")
      codes <- glm_prediction_codes(v, vm, name)
      if (anyNA(codes)) keep_mask <- glm_and_mask(keep_mask, !is.na(codes))
      codes_cache[[i]] <- codes
    } else {
      if (identical(vm$kind, "matrix")) {
        if (!is_mat || !is.numeric(v)) sm_abort("Predictor '", name, "' must be a numeric matrix, as used for fitting.")
        dc <- data_classes[i]
        if (length(dc) && startsWith(dc, "nmatrix.")) {
          expected <- as.integer(substring(dc, 9L))
          if (ncol(v) != expected) {
            sm_abort(sprintf("Predictor '%s' requires %d columns as fitted. `newdata` supplied %d.", name, expected, ncol(v)))
          }
        }
        if (storage.mode(v) != "double") storage.mode(v) <- "double"
        if (anyNA(v)) keep_mask <- glm_and_mask(keep_mask, stats::complete.cases(v))
      } else {
        if (!is.null(dim(v)) || is.list(v)) sm_abort("Predictor '", name, "' must supply one value per row as a vector.")
        if (is.character(v) || is.factor(v)) {
          sm_abort("Predictor '", name, "' was numeric in the fit but is text or a factor in `newdata`. Convert it with as.numeric(as.character(...)).")
        }
        if (!is.double(v)) v <- as.numeric(v)
        if (anyNA(v)) keep_mask <- glm_and_mask(keep_mask, !is.na(v))
      }
      num_cache[[i]] <- v
    }
  }
  if (!is.null(call_offset)) {
    label <- paste(deparse(call_offset$expr), collapse = " ")
    v <- tryCatch(
      glm_eval_var(call_offset$expr, newdata, call_offset$env, threads = threads),
      error = function(e) {
        sm_abort("The fit's `offset` argument (", label, ") cannot be evaluated in `newdata`: ",
                 conditionMessage(e), ". Add its variables as columns of `newdata`.")
      }
    )
    if (!(is.numeric(v) || is.logical(v)) || !is.null(dim(v)) || length(v) != n_raw) {
      sm_abort("The fit's `offset` argument (", label, ") gives ", length(v), " values for ", n_raw,
               " rows of `newdata`. Supply its variables as columns of `newdata`, or fit with offset() in the formula.")
    }
    v <- as.numeric(v)
    off_vec <- if (is.null(off_vec)) v else (off_vec + v)
  }
  if (!is.null(off_vec) && anyNA(off_vec)) keep_mask <- glm_and_mask(keep_mask, !is.na(off_vec))

  valid_idx <- if (!is.null(keep_mask)) which(keep_mask)
  n_valid <- if (is.null(valid_idx)) n_raw else length(valid_idx)
  list(
    blocks = if (n_valid > 0L) glm_materialize_blocks(spec$block_specs, num_cache, codes_cache, valid_idx) else list(),
    offset = if (is.null(valid_idx)) off_vec else off_vec[valid_idx],
    n_raw = n_raw, n_valid = n_valid, valid_idx = valid_idx
  )
}
