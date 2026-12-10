# ---- plain R functions --------------------------------------------------------
#
# An intensity, payment or weight given as a plain R function is treated like
# an sm_r() function when it can be translated:
# split by the inputs its parts read, and a part that reads more than one kind
# of input compiled at the solve. A part that cannot run compiled stays in R
# with the reason for the fallback. exp() of a sum
# is not split here, unlike in sm_r(): a factor of such a product can overflow
# where the function itself does not, and the user has not asked for it.
# options(smkov.auto_r = FALSE) keeps plain functions as they are.
auto_r_enabled <- function() {
  v <- getOption("smkov.auto_r", TRUE)
  if (!is.logical(v) || length(v) != 1L || is.na(v)) {
    sm_abort("options(smkov.auto_r = ) must be TRUE or FALSE.")
  }
  v
}

# Detect `function(x) c * x`, `function(x) x * c`, or `function(x) -x` where
# `c` is a finite double literal (including unary `-c`) and `*`/`-` resolve to
# base R. Splitting it into `sm_product(c, function(x) x)` lets the identity
# leaf reuse the underlying column or derived-field table directly instead of
# allocating and copying a full table for every scaled use.
scale_identity_spec <- function(fn, args, label) {
  if (length(args) != 1L || !identical(formals(fn)[[1L]], quote(expr = ))) {
    return(NULL)
  }
  arg <- as.name(args)
  b <- body(fn)
  while (is.call(b) && identical(b[[1L]], as.name("(")) && length(b) == 2L) {
    b <- b[[2L]]
  }
  if (!is.call(b) || !is.symbol(b[[1L]])) {
    return(NULL)
  }
  op <- as.character(b[[1L]])
  env <- environment(fn)
  num_lit <- function(e) {
    while (is.call(e) && identical(e[[1L]], as.name("(")) && length(e) == 2L) {
      e <- e[[2L]]
    }
    if (is.double(e) && length(e) == 1L && is.finite(e)) {
      return(e)
    }
    if (
      is.call(e) &&
        length(e) == 2L &&
        identical(e[[1L]], as.name("-")) &&
        is.double(e[[2L]]) &&
        length(e[[2L]]) == 1L &&
        is.finite(e[[2L]]) &&
        identical(get0("-", envir = env, mode = "function"), base::"-")
    ) {
      return(-e[[2L]])
    }
    NULL
  }
  scale <- NULL
  if (op == "-" && length(b) == 2L && identical(b[[2L]], arg)) {
    if (!identical(get0("-", envir = env, mode = "function"), base::"-")) {
      return(NULL)
    }
    scale <- -1
  } else if (op == "*" && length(b) == 3L) {
    if (!identical(get0("*", envir = env, mode = "function"), base::"*")) {
      return(NULL)
    }
    if (identical(b[[2L]], arg)) {
      scale <- num_lit(b[[3L]])
    } else if (identical(b[[3L]], arg)) {
      scale <- num_lit(b[[2L]])
    }
  }
  if (is.null(scale)) {
    return(NULL)
  }
  id_fn <- fn
  body(id_fn) <- arg
  id_leaf <- new_leaf(fn = id_fn, label = label)
  id_leaf$axis_ir <- list(identity = args, key = paste0("input ", args))
  id_leaf$pure <- TRUE
  structure(
    list(terms = list(list(new_leaf(value = scale, label = label), id_leaf))),
    class = "sm_spec"
  )
}

# The spec of the plain function `fn`, or NULL when it stays as it is.
# `field_keys` gives the inputs of the derived fields among its arguments
# (r_field_keys()), known once the model is bound (ir_split_fields()).
r_auto <- function(fn, label, table_only = FALSE, field_keys = NULL) {
  # One kind of input needs only a table, so eligible arithmetic can use
  # the evaluator already built into the package.
  args <- names(formals(fn))
  kinds <- nchar(r_names_key(args, field_keys))
  if (kinds == 0L) {
    return(NULL)
  }
  axis_tables <- ir_axis_enabled()
  if (kinds == 1L) {
    if (!axis_tables) {
      return(NULL)
    }
    scaled <- scale_identity_spec(fn, args, label)
    if (!is.null(scaled)) {
      return(scaled)
    }
  }
  translated <- r_auto_cached(
    fn,
    axis = kinds == 1L,
    axis_tables = axis_tables,
    field_keys = field_keys
  )
  spec <- translated$spec
  if (is.null(spec)) {
    if (
      is.null(translated$trace_failure) &&
        is.null(translated$unused) &&
        is.null(translated$axis_ir) &&
        is.null(translated$rc)
    ) {
      return(NULL)
    }
    leaf <- new_leaf(fn = fn, label = label, rc = translated$rc)
    leaf$trace_failure <- translated$trace_failure
    leaf$unused <- translated$unused
    leaf$axis_ir <- translated$axis_ir
    if (!is.null(translated$rc)) {
      leaf$auto <- TRUE
    }
    return(spec_of_leaf(leaf))
  }
  spec$terms <- lapply(spec$terms, function(term) {
    lapply(term, function(leaf) {
      leaf$label <- label
      if (table_only && axis_tables && !is.null(leaf$rc)) {
        leaf$axis_ir <- r_auto_cached(leaf$fn, axis = TRUE, axis_tables = TRUE)$axis_ir
      }
      leaf
    })
  })
  spec
}

# Translations of plain functions seen in this session, by their code
# (arguments and body): .sm_env$auto_r holds the most recent 256. A weight
# written in the call of solve_model(), or a model built anew for every
# portfolio, is a new function at every solve with the same code, and
# translating it again each time can cost more than the solve.
#
# A translation holds code and no numbers: the numbers a function takes from
# its environment are read at each solve (r_bind()). What a translation does
# take from the environment is recorded in `needs` and checked again
# (r_auto_fits()) before it is used for a function in another environment:
# that the functions the body calls are base R's, and that the names it reads
# as numbers are numbers of the shape the code uses them in. If not, the
# function is translated on its own, as if it had never been seen.
r_auto_cached <- function(fn, axis = FALSE, axis_tables = FALSE, field_keys = NULL) {
  reg <- .sm_env$auto_r
  fm <- formals(fn)
  b <- body(fn)
  env <- environment(fn)
  stale <- integer()
  for (i in seq_along(reg)) {
    hit <- reg[[i]]
    if (
      !identical(hit$body, b) ||
        !identical(hit$formals, fm) ||
        !identical(hit$axis, axis) ||
        !identical(hit$axis_tables, axis_tables) ||
        !identical(hit$field_keys, field_keys)
    ) {
      next
    }
    if (identical(hit$env, env)) {
      # The same code in the same environment is the same function. A
      # function that could not be translated is remembered here too, so it
      # is not tried again at every solve.
      if (is.null(hit$spec) || r_auto_fits(hit$needs, env)) {
        if (is.null(hit$axis_ir) || ir_axis_fits(hit$axis_ir$bindings, env, hit$axis_ir$consts)) {
          return(hit)
        }
      }
      stale <- c(stale, i) # the environment has changed under the translation
    } else if (
      axis && !is.null(hit$axis_ir) && ir_axis_fits(hit$axis_ir$bindings, env, hit$axis_ir$consts)
    ) {
      return(list(axis_ir = hit$axis_ir, unused = hit$unused))
    } else if (!is.null(hit$spec) && r_auto_fits(hit$needs, env)) {
      return(list(spec = r_auto_instance(hit$spec, env)))
    }
  }
  # Not seen, or seen only where its translation does not hold here (the
  # reason a function cannot be translated can lie in its environment, so a
  # failure is remembered for that environment only).
  out <- if (axis) {
    r_auto_axis(fn, field_keys = field_keys)
  } else {
    r_auto_translate(fn, axis_tables = axis_tables, field_keys = field_keys)
  }
  keep <- utils::tail(setdiff(seq_along(reg), stale), 255L)
  .sm_env$auto_r <- c(
    reg[keep],
    list(c(
      list(
        body = b,
        formals = fm,
        env = env,
        axis = axis,
        axis_tables = axis_tables,
        field_keys = field_keys
      ),
      out
    ))
  )
  out
}

# A remembered translation for the same code in another environment: every
# part reads that environment, and the parts are leaves of their own (two
# functions with the same code and different numbers must not share values).
r_auto_instance <- function(spec, env) {
  spec$terms <- lapply(spec$terms, function(term) {
    lapply(term, function(leaf) {
      leaf$uid <- new_identity()
      if (!is.null(leaf$fn)) {
        environment(leaf$fn) <- env
      }
      leaf
    })
  })
  spec
}

# Does a translation made in one environment hold in `env`? `needs` is
# list(calls, consts): the names the body calls, and for each name read as a
# number whether it is used whole and the highest element used.
r_auto_fits <- function(needs, env) {
  for (nm in needs$calls) {
    if (!calls_expected_function(nm, env)) {
      return(FALSE)
    }
  }
  r_consts_fit(needs$consts, env) && r_static_fits(needs, env)
}

r_static_fits <- function(obj, env, params = NULL) {
  if (is.null(obj)) {
    return(TRUE)
  }
  for (nm in names(obj$static_ext)) {
    v <- tryCatch(r_const_value(nm, env), error = function(e) NULL)
    if (is.null(v) || !identical(as.double(v), as.double(obj$static_ext[[nm]]), num.eq = FALSE)) {
      return(FALSE)
    }
  }
  for (nm in names(obj$static_params)) {
    if (is.null(params) || !nm %in% names(params)) {
      return(FALSE)
    }
    v <- params[[nm]]
    if (
      !(is.numeric(v) || is.logical(v)) ||
        !identical(as.double(v), as.double(obj$static_params[[nm]]), num.eq = FALSE)
    ) {
      return(FALSE)
    }
  }
  TRUE
}

r_consts_fit <- function(consts, env) {
  for (nm in names(consts)) {
    if (startsWith(nm, "__sm_tbl_")) {
      next
    }
    cst <- consts[[nm]]
    v <- tryCatch(r_const_value(nm, env, allow_array = isTRUE(cst$table)), error = function(e) NULL)
    if (
      is.null(v) ||
        (cst$plain && length(v) != 1L) ||
        cst$index > length(v) ||
        (!is.null(cst$length) && cst$length != length(v))
    ) {
      return(FALSE)
    }
  }
  TRUE
}

# Only plain numeric or logical inputs can use this proof. Named operations
# may dispatch to methods on objects, and a derived field's type is unknown
# before evaluation.
r_unused_fits <- function(unused, fn, args, data, params) {
  if (!auto_r_enabled() || !r_auto_fits(unused$needs, environment(fn))) {
    return(FALSE)
  }
  inputs <- setdiff(args, c("t", "d", unused$args))
  all(vapply(
    inputs,
    function(nm) {
      v <- data[[nm]] %||% params[[nm]]
      !is.object(v) && (is.numeric(v) || is.logical(v))
    },
    TRUE
  ))
}

# The names an expression calls.
r_calls <- function(e) {
  if (!is.call(e)) {
    return(character())
  }
  head <- if (is.symbol(e[[1L]])) {
    as.character(e[[1L]])
  } else {
    r_calls(e[[1L]])
  }
  unique(c(head, unlist(lapply(as.list(e)[-1L], r_calls), use.names = FALSE)))
}

# One-axis plain function: plan its IR table (handling unused arguments when
# the syntax proves they cannot be read indirectly), fall back to full IR
# tracing for table/interpolation functions (`approx`, `approxfun`,
# `findInterval`, `sm_lookup`, `sm_interp`, helpers), or record an unsupported
# base math reason.
r_auto_axis <- function(fn, field_keys = NULL) {
  args <- names(formals(fn))
  unused <- args[!args %in% all.vars(body(fn))]
  if (length(unused)) {
    rc <- tryCatch(r_translate(fn), error = function(e) NULL)
    if (!is.null(rc)) {
      reduced <- fn
      formals(reduced) <- formals(fn)[setdiff(args, unused)]
      plan <- ir_axis_plan(reduced)
      if (!is.null(plan)) {
        return(list(
          axis_ir = plan,
          unused = list(args = unused, needs = list(calls = r_calls(body(fn)), consts = rc$consts))
        ))
      }
    }
  }
  plan <- ir_axis_plan(fn)
  if (!is.null(plan)) {
    return(list(axis_ir = plan, trace_failure = NULL))
  }
  math_reason <- report_axis_math_reason(fn)
  if (!is.null(math_reason)) {
    return(list(axis_ir = NULL, trace_failure = math_reason))
  }
  if (
    !isTRUE(attr(fn, "sm_fitted_model", exact = TRUE)) &&
      (is.null(field_keys) || !any(args %in% names(field_keys)))
  ) {
    traced <- r_auto_traced(fn)
    if (!is.null(traced$spec)) {
      return(traced)
    }
  }
  list(axis_ir = NULL, trace_failure = NULL)
}

# A spec and what its translation took from the function's environment,
# a diagnostic for a failed trace, or NULL if there is nothing to compile.
r_auto_translate <- function(fn, axis_tables = FALSE, field_keys = NULL) {
  args <- names(formals(fn))
  unused <- args[!args %in% all.vars(body(fn))]
  if (length(unused)) {
    # Only syntax consisting of supported operations proves that it cannot
    # inspect the argument promises indirectly. Keep the declared names for
    # validation even if they cannot affect the result's axes.
    rc <- tryCatch(r_translate(fn), error = function(e) NULL)
    if (is.null(rc)) {
      return(NULL)
    }
    used_args <- setdiff(args, unused)
    reduced <- fn
    formals(reduced) <- formals(fn)[used_args]
    axis <- if (axis_tables) {
      ir_axis_plan(reduced)
    }
    rc_red <- if (length(used_args) > 0L) {
      r <- tryCatch(r_translate(reduced), error = function(e) NULL)
      if (!is.null(r)) {
        r$unused <- unused
      }
      r
    }
    return(list(
      unused = list(args = unused, needs = list(calls = r_calls(body(fn)), consts = rc$consts)),
      axis_ir = axis,
      rc = if (is.null(axis) || length(used_args) >= 3L) {
        rc_red
      }
    ))
  }
  spec <- tryCatch(
    {
      r_check_formals(fn)
      r_spec(fn, split_exp = FALSE, field_keys = field_keys, direct_ir = TRUE)
    },
    error = function(e) NULL
  )
  if (is.null(spec)) {
    return(r_auto_traced(fn))
  }
  # (recorded before the translations of one-input parts are dropped below)
  consts <- list()
  for (leaf in spec_leaves(spec)) {
    for (nm in names(leaf$rc$consts)) {
      cst <- leaf$rc$consts[[nm]]
      old <- consts[[nm]] %||% list(plain = FALSE, index = 0L)
      consts[[nm]] <- list(plain = old$plain || cst$plain, index = max(old$index, cst$index))
    }
  }
  needs <- list(calls = r_calls(body(fn)), consts = consts)
  # A part that reads one kind of input (time, duration, or covariates and
  # parameters) is a vector R evaluates once per solve: it needs no translation,
  # and binding one at every solve would only add to the fixed cost of a call.
  spec$terms <- lapply(spec$terms, function(term) {
    lapply(term, function(leaf) {
      if (!is.null(leaf$rc)) {
        if (nchar(r_key(body(leaf$fn), names(formals(leaf$fn)))) < 2L) {
          leaf$rc <- NULL
          if (axis_tables) {
            leaf$axis_ir <- ir_axis_plan(leaf$fn)
          }
        } else {
          leaf$auto <- TRUE
        }
      }
      leaf
    })
  })
  # Worth it only if a part is compiled or the parts read different kinds of
  # input (so each is evaluated on a smaller grid). Otherwise the function
  # stays as it is: more parts would only mean more factors per step.
  leaves <- spec_leaves(spec)
  parts <- Filter(function(l) !is.null(l$fn), leaves)
  compiled <- any(vapply(parts, function(l) !is.null(l$rc), logical(1)))
  kinds <- unique(vapply(
    parts,
    function(l) r_key(body(l$fn), names(formals(l$fn)), field_keys),
    ""
  ))
  if (!compiled && length(kinds) < 2L) {
    return(NULL)
  }
  list(spec = spec, needs = needs)
}

# A plain function the syntax-tree translation cannot take (a helper of the
# user's, as.numeric(), matrices, loops): traced into the IR instead
# (R/trace.R) and lowered to compiled expressions, when it reads more than
# one kind of input. The compiled path checks it against the function at
# every solve (r_check()) and runs the function in R if they differ, as
# for any translated function. Vector parameters are traced at the solve,
# once their lengths are known.
r_auto_traced <- function(fn) {
  args <- names(formals(fn)) %||% character()
  if ("..." %in% args) {
    return(NULL)
  }
  kinds <- trace_arg_kinds(args)
  out <- r_try_trace(fn, kinds)
  rc <- out$rc
  if (is.null(rc)) {
    return(out)
  }
  leaf <- new_leaf(fn = fn, label = "R function", rc = rc)
  leaf$auto <- TRUE
  leaf$traced <- TRUE
  list(
    spec = structure(list(terms = list(list(leaf))), class = "sm_spec"),
    needs = list(calls = r_calls(body(fn)), consts = rc$consts, static_ext = rc$static_ext)
  )
}

r_try_trace <- function(fn, kinds, lower = ir_lower, param_values = NULL) {
  tr <- tryCatch(trace_function(fn, kinds, param_values = param_values), error = trace_error)
  rc <- tryCatch(lower(tr, fn), error = trace_error)
  if (is.null(rc) || identical(rc$ok, FALSE)) {
    return(list(trace_failure = report_trace_reason(rc %||% tr, fn)))
  }
  if (length(tr$static_ext)) {
    rc$static_ext <- tr$static_ext
  }
  if (length(tr$static_params)) {
    rc$static_params <- tr$static_params
  }
  list(rc = rc)
}
