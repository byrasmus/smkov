# Derived-field validation and function-argument helpers.

.reserved_names <- c("t", "d", "initial", "initial_duration")
.dims_all <- c("b", "n", "k")

check_derived <- function(derived, scope) {
  if (is.null(derived) || !length(derived)) {
    return(list())
  }
  if (!is.list(derived) || is.null(names(derived)) || any(!nzchar(names(derived)))) {
    sm_abort("`derived` (", scope, ") must be a named list of functions.")
  }
  duplicate <- anyDuplicated(names(derived))
  if (duplicate) {
    sm_abort("Duplicate derived field name '", names(derived)[duplicate], "'.")
  }
  for (nm in names(derived)) {
    if (nm %in% .reserved_names) {
      sm_abort("Derived field name '", nm, "' is reserved.")
    }
    if (make.names(nm) != nm) {
      sm_abort("Invalid derived field name '", nm, "'.")
    }
    fn <- check_user_function(derived[[nm]], paste0("Derived field '", nm, "'"))
    if ("..." %in% names(formals(fn))) {
      sm_abort("Derived field '", nm, "' must name its dependencies; `...` is not allowed.")
    }
  }
  derived
}

build_field_graph <- function(scopes, data_names, param_names) {
  defs <- list()
  for (scope in names(scopes)) {
    for (nm in names(scopes[[scope]])) {
      if (!is.null(defs[[nm]])) {
        sm_abort("Duplicate derived field name '", nm, "'.")
      }
      if (nm %in% data_names) {
        sm_abort("Derived field '", nm, "' collides with a data column.")
      }
      if (nm %in% param_names) {
        sm_abort("Derived field '", nm, "' collides with a parameter.")
      }
      defs[[nm]] <- scopes[[scope]][[nm]]
    }
  }
  known <- c("t", "d", data_names, param_names, names(defs))
  state <- new.env(parent = emptyenv())
  visit <- function(nm, stack) {
    if (nm %in% stack) {
      sm_abort("Cycle in derived fields involving '", nm, "'.")
    }
    if (isTRUE(state[[nm]])) {
      return(invisible())
    }
    fm <- formals(defs[[nm]])
    for (arg in names(fm)) {
      if (arg %in% names(defs)) {
        visit(arg, c(stack, nm))
      } else if (!arg %in% known && identical(fm[[arg]], quote(expr = ))) {
        sm_abort("Derived field '", nm, "' has missing dependency '", arg, "'.")
      }
    }
    assign(nm, TRUE, envir = state)
  }
  for (nm in names(defs)) {
    visit(nm, character(0))
  }
  defs
}

fn_args <- function(fn) {
  fm <- formals(fn)
  nm <- names(fm)
  dots <- nm == "..."
  list(
    names = if (any(dots)) unique(nm[!dots]) else nm,
    dots = any(dots),
    formals = fm
  )
}

arg_required <- function(a, nm) identical(a$formals[[nm]], quote(expr = ))

unknown_function_argument <- function(label, nm) {
  sm_abort(
    label,
    ": unknown argument '",
    nm,
    "'. Arguments must be `t`, `d`, a data column, a `params` entry or a derived field."
  )
}
