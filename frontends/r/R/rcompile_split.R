# Splitting R functions by axes (inlining local variables and factoring sums/products).

r_check_formals <- function(fn) {
  fm <- formals(fn); args <- names(fm) %||% character()
  if ("..." %in% args) r_fail("`...` is not allowed; name every input as an argument.")
  given <- !vapply(fm, function(x) identical(x, quote(expr = )), logical(1))
  if (any(given)) r_fail("argument '", args[given][1L], "' has a default value; inputs come from `t`, `d`, `data` and `params`, so remove the default.")
}

r_check_dag_limit <- function(e) {
  if (!.sm_r_ast_fits(e)) stop(errorCondition("the inlined expression is too large to expand.", class = "sm_r_dag_limit"))
}

r_to_stmts <- function(x, st) {
  if (r_is_call(x, "{")) { r_check_base("{", st); as.list(x)[-1L] } else list(x)
}

r_collect_dead <- function(st, sub_bind, base_names, keep_names) {
  for (nm in setdiff(setdiff(names(sub_bind), base_names), keep_names)) st$dead <- c(st$dead, list(sub_bind[[nm]]))
}

r_inline <- function(fn) {
  st <- new.env(parent = emptyenv())
  st$env <- environment(fn); st$dead <- list()
  stmts <- r_to_stmts(body(fn), st)
  if (!length(stmts)) r_fail("the function body is empty.")
  res <- r_inline_block(stmts, list(), st, top = TRUE)
  r_collect_dead(st, res$bind, character(), res$used)
  out <- res$value
  if (length(st$dead)) attr(out, "dead_exprs") <- st$dead
  out
}

r_inline_assign <- function(s, bind, used, st) {
  r_check_base(as.character(s[[1L]]), st)
  if (length(s) != 3L || !is.symbol(s[[2L]])) r_fail("only assignments to a plain name can be compiled; found ", r_show(s), ".")
  nm <- as.character(s[[2L]]); rhs <- s[[3L]]
  if (r_is_call(rhs, "<-") || r_is_call(rhs, "=")) {
    sub <- r_inline_assign(rhs, bind, used, st)
    bind <- sub$bind; used <- sub$used; value <- sub$value
  } else {
    sub <- r_subst(rhs, bind, st)
    value <- sub$expr; used <- union(used, sub$used)
  }
  r_check_dag_limit(value)
  if (!is.null(bind[[nm]]) && !nm %in% used) st$dead <- c(st$dead, list(bind[[nm]]))
  bind[[nm]] <- value
  list(bind = bind, used = setdiff(used, nm), value = value)
}

r_inline_block <- function(stmts, bind, st, top = FALSE) {
  if (!length(stmts)) r_fail("the function body is empty.")
  used <- character(); result <- NULL
  for (i in seq_along(stmts)) {
    s <- stmts[[i]]; last <- i == length(stmts)
    if (r_is_call(s, "return")) {
      if (!last || !top) r_fail("return() can only be the last expression.")
      if (length(s) != 2L) r_fail("return() needs exactly one value.")
      r_check_base("return", st)
      s <- s[[2L]]
    }
    if (r_is_call(s, "<-") || r_is_call(s, "=")) {
      a <- r_inline_assign(s, bind, used, st)
      bind <- a$bind; used <- a$used
      if (last) result <- a$value
    } else if (r_is_call(s, "{") && !last) {
      r_check_base("{", st)
      sub <- r_inline_block(as.list(s)[-1L], bind, st, top = FALSE)
      bind <- sub$bind; used <- union(used, sub$used)
    } else if (r_is_call(s, "if") && !last && length(s) == 4L) {
      r_check_base("if", st)
      csub <- r_subst(s[[2L]], bind, st); used <- union(used, csub$used)
      bt <- r_inline_block(r_to_stmts(s[[3L]], st), bind, st, top = FALSE)
      be <- r_inline_block(r_to_stmts(s[[4L]], st), bind, st, top = FALSE)
      used <- union(used, union(bt$used, be$used))
      common <- intersect(names(bt$bind), names(be$bind))
      changed <- common[!common %in% names(bind) | !vapply(common, function(nm) identical(bt$bind[[nm]], bind[[nm]]) && identical(be$bind[[nm]], bind[[nm]]), TRUE)]
      r_collect_dead(st, bt$bind, names(bind), union(common, bt$used))
      r_collect_dead(st, be$bind, names(bind), union(common, be$used))
      if (!length(changed)) r_fail("only assignments (x <- ...) can come before the last expression; found ", r_show(s), ".")
      for (nm in changed) {
        bind[[nm]] <- call("if", csub$expr, bt$bind[[nm]], be$bind[[nm]])
        r_check_dag_limit(bind[[nm]])
      }
    } else if (!last) {
      r_fail("only assignments (x <- ...) can come before the last expression; found ", r_show(s), ".")
    } else {
      sub <- r_subst(s, bind, st)
      result <- sub$expr; used <- union(used, sub$used)
      r_check_dag_limit(result)
    }
  }
  list(value = result, bind = bind, used = used)
}

r_subst <- function(e, bind, st = NULL) {
  if (is.symbol(e)) {
    nm <- as.character(e)
    return(if (nzchar(nm) && !is.null(bind[[nm]])) list(expr = bind[[nm]], used = nm) else list(expr = e, used = character()))
  }
  if (!is.null(st) && r_is_call(e, "{")) {
    r_check_base("{", st); stmts <- as.list(e)[-1L]
    if (length(stmts) >= 1L) {
      sub <- r_inline_block(stmts, bind, st, top = FALSE)
      r_collect_dead(st, sub$bind, names(bind), sub$used)
      return(list(expr = sub$value, used = intersect(sub$used, names(bind))))
    }
  }
  used <- character()
  if (is.call(e) && length(e) > 1L) {
    for (i in 2:length(e)) {
      if (is.null(e[[i]]) || (is.symbol(e[[i]]) && !nzchar(as.character(e[[i]])))) next
      sub <- r_subst(e[[i]], bind, st); used <- union(used, sub$used)
      if (!identical(sub$expr, e[[i]])) e[[i]] <- sub$expr
    }
  }
  list(expr = e, used = used)
}

r_check_split_ops <- function(e, env, split_exp = TRUE) {
  st <- list(env = env)
  strip_chk <- function(x) {
    while (r_is_call(x, "(") && length(x) == 2L) { r_check_base("(", st); x <- x[[2L]] }
    x
  }
  check_sum <- function(x) {
    x <- strip_chk(x)
    if (is.call(x) && is.symbol(x[[1L]]) && as.character(x[[1L]]) %in% c("+", "-") && length(x) %in% 2:3) {
      r_check_base(as.character(x[[1L]]), st)
      check_sum(x[[2L]]); if (length(x) == 3L) check_sum(x[[3L]])
      return(invisible())
    }
    check_prod(x)
  }
  check_prod <- function(x) {
    x <- strip_chk(x)
    if (!is.call(x) || !is.symbol(x[[1L]])) return(invisible())
    op <- as.character(x[[1L]]); k <- length(x)
    if ((k == 3L && op %in% c("*", "/")) || (k == 2L && op %in% c("+", "-"))) {
      r_check_base(op, st)
      check_prod(x[[2L]]); if (k == 3L) check_prod(x[[3L]])
    } else if (split_exp && op == "exp" && k == 2L && is.null(names(x))) {
      r_check_base("exp", st); check_sum(x[[2L]])
    }
  }
  check_sum(e)
}

r_strip <- function(e) { while (r_is_call(e, "(") && length(e) == 2L) e <- e[[2L]]; e }

r_key <- function(e, args, field_keys = NULL) r_names_key(intersect(all.vars(e), args), field_keys)

r_names_key <- function(nm, field_keys = NULL) {
  fields <- nm[nm %in% names(field_keys)]
  own <- setdiff(nm, fields)
  read <- c(own[own %in% c("t", "d")], if (any(!own %in% c("t", "d"))) "x",
            if (length(fields)) unlist(strsplit(field_keys[fields], "", fixed = TRUE), use.names = FALSE))
  paste(c("t", "d", "x")[c("t", "d", "x") %in% read], collapse = "")
}

r_field_keys <- function(fields) {
  if (!all(vapply(fields, is.function, TRUE))) return(NULL)
  keys <- character()
  key_of <- function(nm) {
    if (is.na(keys[nm])) {
      args <- names(formals(fields[[nm]])) %||% character()
      for (a in intersect(args, names(fields))) key_of(a)
      keys[nm] <<- r_names_key(args, keys)
    }
    keys[[nm]]
  }
  for (nm in names(fields)) key_of(nm)
  keys
}

r_sum_parts <- function(e) {
  e <- r_strip(e)
  if (r_is_call(e, "+") && length(e) == 3L) return(c(r_sum_parts(e[[2L]]), r_sum_parts(e[[3L]])))
  if (r_is_call(e, "+") && length(e) == 2L) return(r_sum_parts(e[[2L]]))
  if (r_is_call(e, "-") && length(e) == 3L) return(c(r_sum_parts(e[[2L]]), lapply(r_sum_parts(e[[3L]]), function(x) call("-", x))))
  if (r_is_call(e, "-") && length(e) == 2L) return(lapply(r_sum_parts(e[[2L]]), function(x) call("-", x)))
  list(e)
}

r_prod_parts <- function(e, args, split_exp = TRUE, field_keys = NULL) {
  e <- r_strip(e)
  parts <- function(x) r_prod_parts(x, args, split_exp, field_keys)
  if (r_is_call(e, "*") && length(e) == 3L) return(c(parts(e[[2L]]), parts(e[[3L]])))
  if (r_is_call(e, "/") && length(e) == 3L) return(c(parts(e[[2L]]), lapply(parts(e[[3L]]), function(x) call("/", 1, x))))
  if (r_is_call(e, "-") && length(e) == 2L) return(c(list(-1), parts(e[[2L]])))
  if (r_is_call(e, "+") && length(e) == 2L) return(parts(e[[2L]]))
  if (split_exp && r_is_call(e, "exp") && length(e) == 2L && is.null(names(e))) {
    groups <- r_group(r_sum_parts(e[[2L]]), args, field_keys)
    if (length(groups) > 1L) return(lapply(groups, function(g) call("exp", Reduce(function(a, b) call("+", a, b), g))))
  }
  list(e)
}

r_group <- function(parts, args, field_keys = NULL) {
  keys <- vapply(parts, r_key, "", args = args, field_keys = field_keys)
  lapply(unique(keys), function(k) parts[keys == k])
}

r_split <- function(e, args, split_exp = TRUE, field_keys = NULL) {
  prod_of <- function(g) Reduce(function(a, b) call("*", a, b), g)
  lapply(r_group(r_sum_parts(e), args, field_keys), function(g) {
    if (length(g) > 1L) return(list(Reduce(function(a, b) call("+", a, b), g)))
    lapply(r_group(r_prod_parts(g[[1L]], args, split_exp, field_keys), args, field_keys), prod_of)
  })
}

r_leaf_ir <- function(part, e, part_args) {
  if (length(part_args) < 2L || nchar(r_key(e, part_args)) < 2L) return(NULL)
  calls <- r_calls(e); env <- environment(part)
  if (any(c("if", "[", "[[", "sm_lookup", "sm_interp") %in% calls) ||
      !all(calls %in% .r_supported) ||
      !all(vapply(calls, calls_expected_function, TRUE, env = env))) return(NULL)
  r_try_trace(part, trace_arg_kinds(part_args), lower = ir_lower_cached)$rc
}

r_leaf <- function(e, fn, direct_ir = FALSE) {
  if (is.numeric(e) && length(e) == 1L && !is.na(e)) return(new_leaf(value = as.numeric(e), label = "sm_r() function"))
  args <- names(formals(fn)) %||% character()
  part_args <- args[args %in% all.vars(e)]
  part <- function() NULL
  formals(part) <- formals(fn)[part_args]; body(part) <- e; environment(part) <- environment(fn)
  rc <- if (direct_ir) r_leaf_ir(part, e, part_args)
  traced <- !is.null(rc)
  if (is.null(rc)) rc <- r_translate(part)
  if (!length(all.vars(e))) {
    v <- eval(e, environment(fn))
    if (is.numeric(v) && length(v) == 1L && is.finite(v)) return(new_leaf(value = as.numeric(v), label = "sm_r() function"))
  }
  leaf <- new_leaf(fn = part, label = "sm_r() function", rc = rc)
  leaf$pure <- TRUE
  if (traced) leaf$traced <- TRUE
  leaf
}
