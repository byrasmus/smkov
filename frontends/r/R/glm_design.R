# Zero-copy formula parser and structured design-matrix builder for sm_glm().
#
# Never materialises an O(N * P) dense model.matrix(). Evaluates each formula
# variable once (preserving exact predvars via stats::makepredictcall()), keeps
# numeric columns and 1-based factor codes as borrowed C++ views, and builds
# exact Wilkinson-Rogers column names, contrasts, and xlevels matching stats::glm.

# Evaluate one formula variable expression in `data` (falling back to `env`).
glm_eval_var <- function(expr, data, env, threads = 1L) {
  glm_fast_eval_var(expr, data, env, threads = threads) %||% glm_eval_simple_arg(expr, data, env)
}

# The contrast matrix of a factor with levels `lvls`: a function or its name, or
# a matrix, read by the rules of stats::model.matrix().
glm_contrast_matrix <- function(spec, lvls, var_name) {
  f <- factor(lvls, levels = lvls)
  tryCatch(
    {
      if (is.matrix(spec)) {
        stats::contrasts(f, ncol(spec)) <- spec
      } else {
        stats::contrasts(f) <- spec
      }
      stats::contrasts(f)
    },
    error = function(e) {
      sm_abort("Invalid `contrasts` for '", var_name, "': ", conditionMessage(e), ".")
    }
  )
}

# Build contrast matrix for a factor variable matching stats::model.matrix().
# Returns list(ref_level, contrasts_mat, col_suffixes, contrast_attr) where
# contrasts_mat is NULL when fast 1-hot coding applies.
glm_factor_coding <- function(x, var_name, contrasts_arg, full_indicator = FALSE) {
  lvls <- levels(x)
  n_lvl <- length(lvls)
  if (n_lvl < 2L && !full_indicator) {
    sm_abort(
      "Factor '",
      var_name,
      "' has only ",
      n_lvl,
      " level(s); contrasts require at least 2 levels."
    )
  }
  if (full_indicator) {
    return(list(
      ref_level = 0L,
      contrasts_mat = NULL,
      col_suffixes = lvls,
      contrast_attr = NULL,
      n_cols = n_lvl
    ))
  }

  c_spec <- as.list(contrasts_arg)[[var_name]] %||% attr(x, "contrasts", exact = TRUE)
  if (is.null(c_spec)) {
    c_spec <- as.character(getOption("contrasts"))[1L + is.ordered(x)]
  }
  if (identical(c_spec, "contr.treatment")) {
    return(list(
      ref_level = 1L,
      contrasts_mat = NULL,
      col_suffixes = lvls[-1L],
      contrast_attr = c_spec,
      n_cols = n_lvl - 1L
    ))
  }
  glm_classify_contrast_mat(glm_contrast_matrix(c_spec, lvls, var_name), lvls, c_spec)
}

# Detect if a contrast matrix is exact standard treatment coding (0 on ref row,
# identity on remaining rows) so we can still use the O(N) 1-hot fast path.
# A contrast given by name is recorded by name and any other as its matrix.
glm_classify_contrast_mat <- function(c_mat, lvls, c_spec) {
  c_mat <- as.matrix(c_mat)
  storage.mode(c_mat) <- "double"
  col_suffixes <- colnames(c_mat) %||% as.character(seq_len(ncol(c_mat)))
  rownames(c_mat) <- lvls
  contrast_attr <- if (is.character(c_spec)) c_spec else c_mat
  c_mat <- unname(c_mat)
  ref_level <- .sm_glm_classify_contrast_cpp(c_mat)
  one_hot <- ref_level > 0L
  list(
    ref_level = if (one_hot) ref_level else 1L,
    contrasts_mat = if (!one_hot) c_mat,
    col_suffixes = col_suffixes,
    contrast_attr = contrast_attr,
    n_cols = ncol(c_mat)
  )
}

# Coerce a predictor vector/matrix to canonical training representation.
glm_prepare_var_train <- function(val, var_name) {
  if (is.factor(val)) {
    lvls <- levels(val)
    codes <- unclass(val)
    # stats::glm() fits with drop.unused.levels = TRUE: a level without rows
    # (also after `subset` and missing values) has no column.
    # Most factors show every level within the first rows; only the others
    # pay for a full pass.
    used <- tabulate(codes[seq_len(min(length(codes), 4096L))], length(lvls)) > 0L
    if (!all(used)) {
      used <- tabulate(codes, length(lvls)) > 0L
    }
    if (!all(used)) {
      if (!is.null(attr(codes, "contrasts"))) {
        warning(
          "contrasts dropped from factor ",
          var_name,
          " due to missing levels",
          call. = FALSE
        )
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
    return(list(
      kind = "factor",
      codes = unclass(f),
      levels = c("FALSE", "TRUE"),
      ordered = FALSE,
      was_logical = TRUE
    ))
  }
  if (is.matrix(val)) {
    if (!is.numeric(val)) {
      sm_abort("Matrix predictor '", var_name, "' must be numeric.")
    }
    if (storage.mode(val) != "double") {
      storage.mode(val) <- "double"
    }
    # stats::model.matrix() names a single column after the variable alone.
    cn <- if (ncol(val) == 1L) {
      ""
    } else {
      colnames(val) %||% as.character(seq_len(ncol(val)))
    }
    return(list(kind = "matrix", values = val, col_suffixes = cn, n_cols = ncol(val)))
  }
  if (is.numeric(val)) {
    return(list(kind = "numeric", values = val, col_suffixes = "", n_cols = 1L))
  }
  sm_abort("Unsupported predictor type '", class(val)[1L], "' for '", var_name, "'.")
}

# Build structured design blocks, response, weights, offset, and metadata from a formula.
glm_build_design_train <- function(
  formula,
  data,
  subset,
  na_action,
  row_inputs,
  contrasts,
  env,
  threads = 1L
) {
  tt <- stats::terms(formula, data = data)
  vars_call <- attr(tt, "variables")
  var_exprs <- as.list(vars_call)[-1L]
  var_names <- glm_terms_variable_names(tt, var_exprs)
  resp_idx <- attr(tt, "response")
  offset_idxs <- attr(tt, "offset")
  if (resp_idx < 1L) {
    sm_abort("`formula` must specify a response variable on the left-hand side.")
  }
  rows <- glm_prepare_formula_rows(
    var_exprs,
    var_names,
    offset_idxs,
    data,
    env,
    row_inputs,
    subset,
    na_action,
    threads = threads
  )
  eval_vals <- rows$variables
  n_obs <- rows$count
  n_vars <- length(eval_vals)

  # Record predvars on terms (critical for poly(), ns(), bs(), scale() in predict!).
  predvars <- vars_call
  for (i in seq_len(n_vars)) {
    predvars[[i + 1L]] <- stats::makepredictcall(eval_vals[[i]], var_exprs[[i]])
  }
  attr(tt, "predvars") <- predvars

  # Prepare predictor descriptors and record dataClasses / xlevels.
  pred_info <- vector("list", n_vars)
  data_classes <- character(n_vars)
  names(data_classes) <- var_names
  xlevels <- list()

  for (i in seq_len(n_vars)) {
    v <- eval_vals[[i]]
    data_classes[i] <- stats::.MFclass(v)
    if (i == resp_idx || i %in% offset_idxs) {
      next
    }
    pi <- glm_prepare_var_train(v, var_names[i])
    pred_info[[i]] <- pi
    if (identical(pi$kind, "factor") && !isTRUE(pi$was_logical)) {
      xlevels[[var_names[i]]] <- pi$levels
    }
  }
  attr(tt, "dataClasses") <- data_classes

  # Build structured C++ DesignBlocks following Wilkinson-Rogers term order.
  assembled <- glm_assemble_blocks(
    tt = tt,
    var_names = var_names,
    pred_info = pred_info,
    contrasts_arg = contrasts,
    n_obs = n_obs,
    threads = threads
  )

  list(
    terms = tt,
    y_raw = eval_vals[[resp_idx]],
    weights = rows$inputs$weights,
    offset = rows$inputs$offset,
    etastart = rows$inputs$etastart,
    mustart = rows$inputs$mustart,
    na_action = rows$na_action,
    n_obs = n_obs,
    xlevels = if (length(xlevels)) {
      xlevels
    } else {
      NULL
    },
    contrasts = if (length(assembled$contrasts_used)) {
      assembled$contrasts_used
    } else {
      NULL
    },
    blocks = assembled$blocks,
    col_names = assembled$col_names,
    assign = assembled$assign,
    n_cols = assembled$n_cols,
    n_terms = assembled$n_terms,
    has_intercept = assembled$has_intercept,
    intercept_col = assembled$intercept_col,
    spec = glm_design_spec(
      tt,
      var_names,
      var_exprs,
      assembled,
      glm_predictor_meta(pred_info)
    )
  )
}

# What predict.sm_glm() needs to build the design for new rows.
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

glm_terms_variable_names <- function(terms, expressions) {
  factors <- attr(terms, "factors")
  if (length(factors)) {
    # R canonicalises expressions such as I(x^2L) in terms and model frames.
    return(rownames(factors))
  }
  vapply(expressions, deparse1, character(1))
}

glm_apply_na_action <- function(keep_mask, na_action) {
  if (is.null(keep_mask) || all(keep_mask)) {
    return(list(keep_idx = NULL, na_action = NULL))
  }
  na_fn <- na_action %||% getOption("na.action", default = stats::na.omit)
  if (is.character(na_fn)) {
    na_fn <- get(na_fn, mode = "function")
  }
  omit <- which(!keep_mask)
  if (identical(na_fn, stats::na.fail)) {
    sm_abort("Missing values in observations (`na.action = na.fail`).")
  }
  if (!identical(na_fn, stats::na.omit) && !identical(na_fn, stats::na.exclude)) {
    sm_abort(
      "`data` has missing values in ",
      length(omit),
      " row(s), and `na.action` must be na.omit, na.exclude or na.fail to handle them."
    )
  }
  cls <- if (identical(na_fn, stats::na.exclude)) {
    "exclude"
  } else {
    "omit"
  }
  attr_na <- structure(omit, class = cls)
  list(keep_idx = which(keep_mask), na_action = attr_na)
}

# Assemble zero-copy C++ blocks and persistent block_specs from terms + predictors.
glm_assemble_blocks <- function(tt, var_names, pred_info, contrasts_arg, n_obs, threads = 1L) {
  # The terms factor rows follow the same order as the formula variables.
  fmat <- unname(attr(tt, "factors"))
  has_int <- as.integer(attr(tt, "intercept")) == 1L
  term_labels <- attr(tt, "term.labels")
  n_terms <- length(term_labels)

  blocks <- list()
  block_specs <- list()
  col_names <- character(0)
  assign_vec <- integer(0)
  contrasts_used <- list()
  col_off <- 0L

  if (has_int) {
    intercept <- glm_block_kind("intercept")
    blocks[[length(blocks) + 1L]] <- list(
      kind = intercept,
      col_offset = col_off,
      n_cols = 1L,
      term_index = 0L
    )
    block_specs[[length(block_specs) + 1L]] <- list(
      kind = intercept,
      col_offset = col_off,
      n_cols = 1L,
      term_index = 0L
    )
    col_names <- c(col_names, "(Intercept)")
    assign_vec <- c(assign_vec, 0L)
    col_off <- col_off + 1L
  }

  # Track whether any preceding factor in a 0-intercept model already absorbed
  # the full indicator set (Wilkinson-Rogers rule matching stats::model.matrix).
  used_full_indicator <- has_int

  for (ti in seq_len(n_terms)) {
    fcol <- fmat[, ti]
    active_vars <- which(fcol > 0L)
    # R puts code == 2 when a factor is coded with full indicators (no lower-order
    # intercept/margin present); code == 1 uses contrasts.
    codes_fmat <- fcol[active_vars]

    built <- glm_build_term_block(
      active_vars = active_vars,
      codes_fmat = codes_fmat,
      var_names = var_names,
      pred_info = pred_info,
      contrasts_arg = contrasts_arg,
      used_full_indicator = used_full_indicator,
      col_off = col_off,
      term_index = ti,
      n_obs = n_obs,
      threads = threads
    )
    used_full_indicator <- built$used_full_indicator
    if (length(built$contrasts_used)) {
      for (nm in names(built$contrasts_used)) {
        contrasts_used[[nm]] <- built$contrasts_used[[nm]]
      }
    }
    blocks[[length(blocks) + 1L]] <- built$block
    block_specs[[length(block_specs) + 1L]] <- built$spec
    col_names <- c(col_names, built$col_names)
    assign_vec <- c(assign_vec, rep(ti, built$n_cols))
    col_off <- col_off + built$n_cols
  }

  list(
    blocks = blocks,
    block_specs = block_specs,
    col_names = col_names,
    assign = assign_vec,
    n_cols = col_off,
    n_terms = n_terms,
    has_intercept = has_int,
    intercept_col = if (has_int) {
      0L
    } else {
      -1L
    },
    contrasts_used = contrasts_used
  )
}
