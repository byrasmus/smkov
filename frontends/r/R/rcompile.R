#' Compile an R function through the expression IR
#'
#' `sm_r()` takes an intensity or payment written as an ordinary R function
#' and lowers it directly into the shared expression IR (`smkov::ir::Graph`),
#' which [solve_model()] compiles in-process (AVX2+FMA JIT or portable SIMD
#' bytecode on CPU, and inlined FP64 on OpenCL GPU) and calls from its parallel
#' kernel like an [sm_cpp()] function: no R code runs during the solve, also
#' for functions of time, duration and covariates at once, which R would
#' otherwise evaluate at every time step.
#'
#' The function declares its inputs through its argument names, as every
#' intensity and payment does: `t`, `d`, columns of the solve's `data` and
#' entries of its `params`. Derived fields cannot be arguments of an `sm_r()`
#' function; write their expression in the function instead.
#'
#' @section Splitting by inputs:
#' `sm_r()` splits the function where its value is a product or a sum of
#' parts that read different inputs, as [sm_product()] and [sm_sum()] would,
#' and `exp()` of such a sum into a product of `exp()` of its parts, as
#' [sm_loglinear()] does. In
#' `function(t, d, age) 0.002 * exp(0.08 * (age + t)) * (1 + exp(-d))` the
#' part of `t` and `age` is then evaluated once per individual and time step,
#' and the part of `d` once per duration, instead of the whole function at
#' every point. Parts that read one input only (`t`, `d`, or data columns and
#' parameters) are evaluated in R, where that is cheap; parts that read more
#' are compiled. Local variables are substituted where they are used, and
#' what is used more than once is computed once. The results are the
#' function's up to rounding in the last bits. As with [sm_loglinear()], a
#' part of an exponent far outside +-700 can overflow or underflow on its
#' own; write such a function as one `exp()` of a single input set, or with
#' [sm_cpp()].
#'
#' @section What can be translated:
#' The body is base R arithmetic on single values, written as for vectors:
#'
#' * numbers, `TRUE`, `FALSE`, and `+ - * / ^ %% %/%`;
#' * comparisons, `& && | || !`, `ifelse()`, `pmin()`, `pmax()`,
#'   `as.numeric()`, `as.double()` and `as.logical()`;
#' * `exp`, `sm_exp`, `log` (also with `base`), `log1p`, `expm1`, `log2`, `log10`,
#'   `sqrt`, `abs`, `sin`, `cos`, `tanh`, `floor`, `ceiling` and `trunc`;
#' * `if (cond) a else b` when `cond` depends on parameters and constants
#'   only (use `ifelse()` for conditions on `t`, `d` or data columns), both
#'   as a value and as a local assignment statement;
#' * local variables (`x <- ...`, chained `a <- b <- ...`, and nested `{ ... }`
#'   blocks) before the last expression, and `return()` as the last one;
#' * elements of vector parameters with a constant index, such as `w[3]` or
#'   `w[1 + 1]`.
#'
#' Every function the body calls must be base R's own: a function of the
#' same name defined elsewhere is not translated. Numbers the function finds
#' in its environment (such as `b0` in `b0 <- -9; function(t) exp(b0 + t)`)
#' are read when the model is solved, as R would read them, and passed to the
#' compiled code as values, so changing them compiles nothing new. Anything
#' else (other functions, reductions such as `sum()` or `max()`, strings,
#' `NA`, loops, a default value or `...` in the arguments) is an error when
#' `sm_r()` is called, with the reason.
#'
#' @section Safety:
#' Before a solve, each compiled part is compared with the same part
#' evaluated in R at a few points for some individuals, to 1e-12. If they
#' differ, or if the part cannot be compiled (for example without a C++
#' toolchain), the solve evaluates that part in R instead, which gives the
#' same numbers more slowly, and says so once per session. Values that are not finite stop
#' the solve with an error, as for [sm_cpp()].
#'
#' @section Compilation:
#' By default, `sm_r()` compiles in-process from the expression IR (cached in
#' memory for the session) and needs no external C++ toolchain. When
#' `options(smkov.ir_jit = "off")` or [sm_precompile()] is used, the engine
#' emits C++ from the IR on demand and compiles a disk-cached module with the
#' C++ toolchain (Rtools on Windows). An `sm_r()` function can be used wherever
#' an intensity or a payment can, also inside [sm_product()] and [sm_sum()],
#' but not inside [sm_loglinear()] (write `exp()` in the function).
#'
#' @section Plain R functions:
#' An intensity, payment or weight given as a plain R function is treated the
#' same way when it can be translated: it is split by inputs, and a part that
#' reads more than one kind of input is compiled. Two things differ from
#' `sm_r()`: `exp()` of a sum is left whole, and whatever cannot be
#' translated, bound to the solve's inputs or compiled is evaluated in R as
#' before. When automatic tracing finds a limitation, the first solve that
#' uses the function in R gives the reason and an alternative. Use `sm_r()`
#' to require the translation when declaring the function.
#'
#' The automatic tracer also handles `poly()` with `raw = TRUE` or fitted
#' `coefs`, linear and constant `approx()`, and `cut(..., labels = FALSE)`.
#' It preserves the dimensions of matrix and array parameters and supports
#' computed vector and matrix indices, such as `rates[i]` and
#' `rates[cbind(i, j)]`. Supported functions may be qualified with
#' `base::`, `stats::`, or `utils::`.
#'
#' To opt out, set `options(smkov.auto_r = FALSE)`. Set before the model,
#' the cashflows and the views are built, it keeps plain functions exactly as
#' they are. Set later, before a solve, it still means that nothing of a plain
#' function is compiled: the parts are evaluated in R.
#'
#' @param fn An R function of `t`, `d`, data columns and parameters.
#' @return An `sm_spec` usable as an intensity or payment.
#' @examples
#' onset <- sm_r(function(t, d, age) {
#'   level <- 0.0004 * exp(0.06 * (age + t - 20))
#'   level * ifelse(d < 2, 1 + 0.5 * exp(-d), 1.2)
#' })
#' annuity <- sm_r(function(d, salary, waiting) (d >= waiting) * 0.6 * salary)
#' @export
sm_r <- function(fn) {
  check_user_function(fn, "`fn` in sm_r()")
  r_check_formals(fn)
  tryCatch(
    r_spec(fn, split_exp = TRUE),
    sm_r_dag_limit = function(e) {
      out <- r_auto_traced(fn)
      if (is.null(out$spec)) {
        r_fail(conditionMessage(e))
      }
      out$spec
    },
    error = function(e) {
      calls <- r_calls(body(fn))
      has_traced_op <- any(
        calls %in% c("sm_lookup", "sm_interp", "findInterval", "approx", "cut", "poly")
      ) ||
        any(vapply(
          calls,
          function(nm) {
            h <- get0(nm, envir = environment(fn), mode = "function")
            is_approxfun_closure(h)
          },
          logical(1)
        ))
      if (has_traced_op) {
        out <- r_auto_traced(fn)
        if (!is.null(out$spec)) {
          out$spec$terms <- lapply(out$spec$terms, function(term) {
            lapply(term, function(leaf) {
              leaf$auto <- FALSE
              leaf
            })
          })
          return(out$spec)
        }
      }
      stop(e)
    }
  )
}

# The spec of `fn` split by inputs, every part with its translation;
# `field_keys` as for r_key().
r_spec <- function(fn, split_exp, field_keys = NULL, direct_ir = FALSE) {
  inlined <- r_inline(fn)
  dead <- attr(inlined, "dead_exprs", exact = TRUE)
  if (!is.null(dead)) {
    attr(inlined, "dead_exprs") <- NULL
    for (de in dead) {
      chk <- fn
      body(chk) <- de
      r_translate(chk)
    }
  }
  r_check_split_ops(inlined, environment(fn), split_exp)
  args <- names(formals(fn)) %||% character()
  unused <- setdiff(args, all.vars(inlined))
  terms <- r_split(inlined, args, split_exp, field_keys)
  leaves <- lapply(terms, function(term) {
    lapply(term, r_leaf, fn = fn, direct_ir = direct_ir)
  })
  if (length(unused)) {
    attached <- FALSE
    for (i in seq_along(leaves)) {
      for (j in seq_along(leaves[[i]])) {
        if (!is.null(leaves[[i]][[j]]$rc)) {
          leaves[[i]][[j]]$rc$unused <- union(leaves[[i]][[j]]$rc$unused, unused)
          attached <- TRUE
          break
        }
      }
      if (attached) {
        break
      }
    }
    if (!attached) {
      part <- function() NULL
      formals(part) <- formals(fn)[character()]
      body(part) <- inlined
      environment(part) <- environment(fn)
      rc <- r_translate(part)
      rc$unused <- unused
      leaf <- new_leaf(fn = part, label = "sm_r() function", rc = rc)
      leaf$pure <- TRUE
      leaves <- list(list(leaf))
    }
  }
  structure(list(terms = leaves), class = "sm_spec")
}
