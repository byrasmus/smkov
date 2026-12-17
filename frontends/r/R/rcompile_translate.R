# AST lowering of inlined base R expressions directly into smkov::ir::Graph.

r_fail <- function(...) sm_abort("sm_r(): ", ...)

.r_math1 <- c("exp", "sm_exp", "log1p", "expm1", "log2", "log10", "sqrt", "abs", "sin", "cos", "tanh", "floor", "ceiling", "trunc")
.r_arith <- c("+", "-", "*", "/", "^", "%%", "%/%")
.r_compare <- c("<", ">", "<=", ">=", "==", "!=")
.r_logic <- c("&", "&&", "|", "||")
.r_supported <- c(.r_arith, .r_compare, .r_logic, "!", "(", "{", "ifelse", "if", "pmin", "pmax", "log", .r_math1,
                  "as.numeric", "as.double", "as.logical", "[", "[[", "return", "<-", "=")

r_translate <- function(fn) {
  r_check_formals(fn)
  args <- names(formals(fn)) %||% character()
  e <- r_inline(fn)
  dead <- attr(e, "dead_exprs", exact = TRUE)
  if (!is.null(dead)) attr(e, "dead_exprs") <- NULL
  st <- new.env(parent = emptyenv())
  st$env <- environment(fn); st$args <- args; st$g <- ir_graph()
  st$used <- list(); st$consts <- list(); st$ext_lengths <- stats::setNames(integer(), character())
  result <- r_ir_node(e, st)
  if (!is.null(dead)) for (de in dead) { chk <- fn; body(chk) <- de; r_translate(chk) }
  g_data <- ir_graph_data(st$g); out_id <- as.integer(result$id)
  list(
    code = "", args = args, used = st$used, consts = st$consts,
    uses_t = "t" %in% args, uses_d = "d" %in% args,
    ir_key = ir_program_key(list(g = st$g, out = out_id, ext_lengths = st$ext_lengths)),
    ir_graph = g_data, ir_out = out_id, gpu_ir = list(graph = g_data, out = out_id)
  )
}

r_is_call <- function(e, name) is.call(e) && identical(e[[1L]], as.name(name))

r_show <- function(e) {
  s <- paste(deparse(e, width.cutoff = 60L), collapse = " ")
  if (nchar(s) > 60L) s <- paste0(substr(s, 1L, 57L), "...")
  paste0("`", s, "`")
}

r_val <- function(id, kind = "num", vary = FALSE, refs = character()) list(id = id, kind = kind, vary = vary, refs = refs)
r_refs <- function(...) unique(unlist(lapply(list(...), `[[`, "refs"), use.names = FALSE))
r_as_num <- function(x) { x$kind <- "num"; x }

r_as_bool <- function(x, st) {
  if (x$kind == "bool") return(x)
  r_val(ir_node(st$g, "!=", c(x$id, ir_node(st$g, "const", val = 0.0))), "bool", x$vary, x$refs)
}

r_literal <- function(x, st) {
  if (length(x) != 1L || is.na(x)) r_fail("NA cannot be compiled; it gives no value to compute with.")
  if (is.logical(x)) return(r_val(ir_node(st$g, "const", val = if (x) 1.0 else 0.0), "bool"))
  r_val(ir_node(st$g, "const", val = as.numeric(x)), "num")
}

r_symbol <- function(name, st, index = NULL) {
  if (!is.na(match(name, st$args))) {
    if (name %in% c("t", "d")) {
      if (!is.null(index)) r_fail("`", name, "` is one value at each point and cannot be indexed.")
      return(r_val(ir_node(st$g, "leaf", name = name), "num", TRUE))
    }
    u <- st$used[[name]] %||% list(plain = FALSE, index = 0L, cond = FALSE)
    if (is.null(index)) { u$plain <- TRUE; leaf_name <- name } else { u$index <- max(u$index, index); leaf_name <- sprintf("%s[%d]", name, index) }
    st$used[[name]] <- u
    return(r_val(ir_node(st$g, "leaf", name = leaf_name), "num", FALSE, name))
  }
  if (name %in% c("t", "d")) r_fail("the body uses `", name, "`, which is not an argument; add `", name, "` to the arguments, which also declares that the function depends on it.")
  v <- r_const_value(name, st$env)
  cst <- st$consts[[name]] %||% list(cpp = paste0("r_c", length(st$consts) + 1L), plain = FALSE, index = 0L)
  if (is.null(index)) {
    if (length(v) != 1L) r_fail("'", name, "' from the function's environment has ", length(v), " values; use one element, such as ", name, "[1].")
    cst$plain <- TRUE; st$ext_lengths[name] <- 1L; ext_name <- paste0(name, "[1]")
  } else {
    if (index > length(v)) r_fail("'", name, "[", index, "]' reads past the end of '", name, "' (", length(v), " values).")
    cst$index <- max(cst$index, index)
    prev_len <- if (name %in% names(st$ext_lengths)) st$ext_lengths[[name]] else 0L
    st$ext_lengths[name] <- as.integer(max(prev_len, length(v)))
    ext_name <- sprintf("%s[%d]", name, index)
  }
  st$consts[[name]] <- cst
  r_val(ir_node(st$g, "ext", name = ext_name), "num", FALSE)
}

r_const_value <- function(name, env, allow_array = FALSE) {
  if (!exists(name, envir = env, inherits = TRUE)) {
    r_fail("'", name, "' is neither an argument of the function nor defined in its environment; add it as an argument (a data column or a `params` entry).")
  }
  v <- get(name, envir = env, inherits = TRUE)
  if (is.function(v)) r_fail("'", name, "' is a function; only calls of it can be compiled.")
  if (!(is.numeric(v) || is.logical(v)) || is.object(v) || (!allow_array && !is.null(dim(v))) || !length(v)) {
    r_fail("'", name, "' from the function's environment must be a number or a numeric vector; pass other values as data columns or `params`.")
  }
  if (anyNA(v)) r_fail("'", name, "' from the function's environment contains NA or NaN.")
  as.numeric(v)
}

r_check_base <- function(name, st) {
  if (!name %in% .r_supported) {
    hint <- if (name %in% c("min", "max", "sum", "prod", "mean", "range")) paste0(" ", name, "() combines all values into one; use pmin()/pmax() for values at one point.") else ""
    r_fail("`", name, "()` cannot be compiled.", hint, " Supported: ", paste(setdiff(.r_supported, c("{", "(", "<-", "=", "[[", "return")), collapse = " "), ".")
  }
  if (!calls_expected_function(name, st$env)) {
    r_fail("`", name, "` does not refer to base R's function where the function is defined; only base R functions can be compiled.")
  }
}

r_number <- function(e) {
  e <- r_strip(e)
  if (is.numeric(e) && length(e) == 1L && !is.na(e)) return(as.numeric(e))
  if (!is.call(e) || !is.symbol(e[[1L]])) return(NULL)
  op <- as.character(e[[1L]])
  if (length(e) == 2L && op %in% c("+", "-")) {
    v <- r_number(e[[2L]])
    return(if (is.null(v)) NULL else if (op == "-") -v else v)
  }
  if (length(e) == 3L && op %in% c("+", "-", "*")) {
    a <- r_number(e[[2L]]); b <- r_number(e[[3L]])
    if (!is.null(a) && !is.null(b)) return(switch(op, "+" = a + b, "-" = a - b, "*" = a * b))
  }
  NULL
}

r_index <- function(e) {
  i <- r_number(e)
  if (is.null(i) || i < 1 || i != round(i) || i > .Machine$integer.max) {
    r_fail("an index must be a fixed whole number from 1, such as w[3]; found ", r_show(e), ".")
  }
  as.integer(i)
}

r_ir_node <- function(e, st) {
  if (is.symbol(e)) return(r_symbol(as.character(e), st))
  if (is.atomic(e)) {
    if (!(is.numeric(e) || is.logical(e)) || is.complex(e)) r_fail("only numbers and TRUE/FALSE can be compiled; found ", r_show(e), ".")
    return(r_literal(e, st))
  }
  if (!is.call(e) || !is.symbol(e[[1L]])) r_fail(r_show(e), " cannot be compiled; call base R functions by their name.")
  f <- as.character(e[[1L]]); r_check_base(f, st)
  a <- as.list(e)[-1L]; nm <- names(a) %||% rep("", length(a))
  unnamed <- function(n) if (length(a) != n || any(nzchar(nm))) r_fail(r_show(e), ": `", f, "` takes ", n, " unnamed argument(s) here.")
  if (f %in% .r_arith) return(r_ir_arith(f, a, st, unnamed))
  if (f %in% c(.r_compare, .r_logic)) {
    unnamed(2L)
    cast <- if (f %in% .r_compare) r_as_num else function(v) r_as_bool(v, st)
    x <- cast(r_ir_node(a[[1L]], st)); y <- cast(r_ir_node(a[[2L]], st))
    op <- if (f %in% c("&", "&&")) "&" else if (f %in% c("|", "||")) "|" else f
    return(r_val(ir_node(st$g, op, c(x$id, y$id)), "bool", x$vary || y$vary, r_refs(x, y)))
  }
  if (f == "!") { unnamed(1L); x <- r_as_bool(r_ir_node(a[[1L]], st), st); return(r_val(ir_node(st$g, "not", x$id), "bool", x$vary, x$refs)) }
  if (f == "(") { unnamed(1L); return(r_ir_node(a[[1L]], st)) }
  if (f == "{") {
    if (length(a) != 1L) r_fail(r_show(e), ": a `{` block inside an expression must hold one expression; put assignments at the top of the function.")
    return(r_ir_node(a[[1L]], st))
  }
  if (f %in% c("[", "[[")) {
    if (length(a) != 2L || any(nzchar(nm)) || !is.symbol(a[[1L]])) r_fail(r_show(e), ": only one element of a named vector can be taken, such as w[3].")
    return(r_symbol(as.character(a[[1L]]), st, index = r_index(a[[2L]])))
  }
  if (f %in% c("ifelse", "if")) {
    if (f == "ifelse") {
      mc <- match.call(base::ifelse, e)
      if (is.null(mc$test) || is.null(mc$yes) || is.null(mc$no)) r_fail(r_show(e), ": ifelse() needs `test`, `yes` and `no`.")
      t_e <- mc$test; y_e <- mc$yes; n_e <- mc$no
    } else {
      if (length(a) != 3L) r_fail(r_show(e), ": if needs an else branch to give a value.")
      t_e <- a[[1L]]; y_e <- a[[2L]]; n_e <- a[[3L]]
    }
    cond <- r_as_bool(r_ir_node(t_e, st), st)
    if (f == "if") {
      if (cond$vary) r_fail(r_show(e), ": if () cannot test values that depend on `t` or `d`; use ifelse().")
      for (ref in cond$refs) st$used[[ref]]$cond <- TRUE
    }
    yes <- r_as_num(r_ir_node(y_e, st)); no <- r_as_num(r_ir_node(n_e, st))
    return(r_val(ir_node(st$g, "ifelse", c(cond$id, yes$id, no$id)), "num", (f == "ifelse" && cond$vary) || yes$vary || no$vary, r_refs(cond, yes, no)))
  }
  if (f %in% c("pmin", "pmax")) {
    if (!length(a) || any(nzchar(nm))) r_fail(r_show(e), ": ", f, "() takes unnamed arguments only (na.rm cannot be compiled).")
    vals <- lapply(a, function(x) r_as_num(r_ir_node(x, st)))
    if (length(vals) == 1L) return(vals[[1L]])
    return(r_val(ir_node(st$g, f, vapply(vals, `[[`, integer(1), "id")), "num",
                 any(vapply(vals, `[[`, logical(1), "vary")), unique(unlist(lapply(vals, `[[`, "refs"), use.names = FALSE))))
  }
  if (f == "log") {
    if (!length(a) || length(a) > 2L || !all(nm %in% c("", "x", "base"))) r_fail(r_show(e), ": log() takes `x` and, optionally, `base`.")
    xi <- if ("x" %in% nm) which(nm == "x") else which(!nzchar(nm))[1L]
    x <- r_as_num(r_ir_node(a[[xi]], st)); lx <- ir_node(st$g, "log", x$id)
    if (length(a) == 1L) return(r_val(lx, "num", x$vary, x$refs))
    y <- r_as_num(r_ir_node(a[[setdiff(seq_along(a), xi)]], st))
    return(r_val(ir_node(st$g, "/", c(lx, ir_node(st$g, "log", y$id))), "num", x$vary || y$vary, r_refs(x, y)))
  }
  if (f %in% .r_math1) {
    unnamed(1L); x <- r_as_num(r_ir_node(a[[1L]], st))
    if (f %in% c("log2", "log10")) {
      lb <- ir_node(st$g, "log", ir_node(st$g, "const", val = if (f == "log2") 2.0 else 10.0))
      return(r_val(ir_node(st$g, "/", c(ir_node(st$g, "log", x$id), lb)), "num", x$vary, x$refs))
    }
    return(r_val(ir_node(st$g, if (f == "sm_exp") "exp" else f, x$id), "num", x$vary, x$refs))
  }
  if (f %in% c("as.numeric", "as.double")) { unnamed(1L); return(r_as_num(r_ir_node(a[[1L]], st))) }
  if (f == "as.logical") { unnamed(1L); return(r_as_bool(r_ir_node(a[[1L]], st), st)) }
  if (f == "return") r_fail("return() can only be the last expression.")
  r_fail(r_show(e), ": assignments can only stand at the top of the function.")
}

r_ir_arith <- function(f, a, st, unnamed) {
  if (f %in% c("+", "-") && length(a) == 1L) {
    unnamed(1L)
    if (f == "-" && is.numeric(a[[1L]]) && length(a[[1L]]) == 1L && !is.na(a[[1L]])) {
      return(r_val(ir_node(st$g, "const", val = -as.numeric(a[[1L]])), "num"))
    }
    x <- r_as_num(r_ir_node(a[[1L]], st))
    return(if (f == "+") x else r_val(ir_node(st$g, "neg", x$id), "num", x$vary, x$refs))
  }
  unnamed(2L)
  x <- r_as_num(r_ir_node(a[[1L]], st)); y <- r_as_num(r_ir_node(a[[2L]], st))
  r_val(ir_node(st$g, f, c(x$id, y$id)), "num", x$vary || y$vary, r_refs(x, y))
}
