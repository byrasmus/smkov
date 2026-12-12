#' Declare a multi-state topology
#'
#' The state space is the skeleton of a model: the names of the states and
#' which moves between them are possible. [build_model()] attaches a rate to
#' every move, and [cashflows()] attaches payments to states and moves.
#'
#' @param states Character vector of unique state names.
#' @param transitions Allowed transitions, as strings such as
#'   `"healthy -> dead"`, a list of `c(from, to)` pairs, or a two-column
#'   matrix or data frame. Each endpoint must name a state and may not be `NA`.
#' @return An object of class `sm_state_space`.
#' @seealso [ss_exits()], [ss_reachable_from()], [build_model()]
#' @examples
#' ss <- state_space(
#'   c("healthy", "disabled", "dead"),
#'   c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
#' )
#' ss
#' ss_absorbing(ss)
#' @export
state_space <- function(states, transitions) {
  if (!is.character(states) || length(states) == 0L || anyNA(states) || any(!nzchar(states))) {
    sm_abort("`states` must be a non-empty character vector of state names.")
  }
  if (any(grepl("->", states, fixed = TRUE))) {
    sm_abort("State names must not contain '->'.")
  }
  # Transition strings are trimmed (split_arrow()), so a padded name could
  # never be referenced.
  padded <- states != trimws(states, whitespace = "[ \\t\\r\\n]")
  if (any(padded)) {
    sm_abort(
      "State name '",
      states[padded][[1L]],
      "' starts or ends with whitespace. Remove the surrounding spaces."
    )
  }
  tr <- parse_transitions(transitions)
  if (anyNA(tr)) {
    sm_abort("`transitions` contains an NA endpoint. Use a state name for each endpoint.")
  }
  # checked and ordered by the engine (smkov::model::make_state_space())
  checked <- .sm_state_space(states, as.character(tr[, 1L]), as.character(tr[, 2L]))
  tr <- cbind(from = states[checked$from], to = states[checked$to])
  structure(
    list(
      states = states,
      transitions = tr,
      keys = transition_key(tr[, 1L], tr[, 2L]),
      id = new_identity()
    ),
    class = "sm_state_space"
  )
}

.sm_env <- new.env(parent = emptyenv())

# The value of `expr`, or NULL when an optional fast path fails. The caller then takes
# the general path with the same numbers. The last error of each `path` is kept, so that
# the tests can require that there are none.
try_fast_path <- function(path, expr) {
  tryCatch(expr, error = function(e) {
    note_fast_path(path, conditionMessage(e))
    NULL
  })
}

note_fast_path <- function(path, reason) {
  failures <- .sm_env$fast_path_failures %||% character(0)
  failures[[path]] <- reason
  .sm_env$fast_path_failures <- failures
}
.sm_env$counter <- 0L

# Unique identifiers without touching the user's random number stream.
new_identity <- function() {
  .sm_env$counter <- .sm_env$counter + 1L
  .sm_env$counter
}

#' @export
print.sm_state_space <- function(x, ...) {
  cat(
    "<sm_state_space> ",
    length(x$states),
    " states, ",
    nrow(x$transitions),
    " transitions\n",
    sep = ""
  )
  cat("  states: ", paste(x$states, collapse = ", "), "\n", sep = "")
  if (nrow(x$transitions)) {
    cat(paste0("  ", x$keys, collapse = "\n"), "\n", sep = "")
  }
  invisible(x)
}

check_ss <- function(ss) {
  if (!inherits(ss, "sm_state_space")) {
    sm_abort("Expected an `sm_state_space` (see state_space()).")
  }
  invisible(ss)
}

check_state <- function(ss, state) {
  check_name(state, "A state")
  if (!state %in% ss$states) {
    sm_abort(
      "Unknown state '",
      state,
      "'. The states are: ",
      paste(ss$states, collapse = ", "),
      "."
    )
  }
  invisible(state)
}

#' Query a state space
#'
#' Accessors for the topology stored in an `sm_state_space`.
#'
#' @param ss An `sm_state_space` from [state_space()].
#' @param state A state name.
#' @param from,to State names without `NA`.
#' @return
#' * `ss_states()`: character vector of states in declared order.
#' * `ss_transitions()`: two-column character matrix (`from`, `to`).
#' * `ss_absorbing()`, `ss_transient()`: states without / with exits.
#' * `ss_exits()`: transition strings leaving `state`, ordered by target.
#' * `ss_targets()`, `ss_sources()`: neighbouring states in state order.
#' * `ss_has_transition()`: logical. A state that the model does not have is an error.
#' * `ss_state_index()`: one-based position of `state`.
#' * `ss_reachable_from()`: `state` followed by every state reachable from
#'   it, in declared order.
#' @examples
#' ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c", "b -> a"))
#' ss_exits(ss, "b")
#' ss_reachable_from(ss, "b")
#' @name state_space_queries
NULL

#' @rdname state_space_queries
#' @export
ss_states <- function(ss) check_ss(ss)$states

#' @rdname state_space_queries
#' @export
ss_transitions <- function(ss) check_ss(ss)$transitions

#' @rdname state_space_queries
#' @export
ss_absorbing <- function(ss) {
  check_ss(ss)
  setdiff(ss$states, ss$transitions[, 1L])
}

#' @rdname state_space_queries
#' @export
ss_transient <- function(ss) {
  check_ss(ss)
  intersect(ss$states, ss$transitions[, 1L])
}

#' @rdname state_space_queries
#' @export
ss_targets <- function(ss, state) {
  check_ss(ss)
  check_state(ss, state)
  tg <- ss$transitions[ss$transitions[, 1L] == state, 2L]
  ss$states[ss$states %in% tg]
}

#' @rdname state_space_queries
#' @export
ss_sources <- function(ss, state) {
  check_ss(ss)
  check_state(ss, state)
  sr <- ss$transitions[ss$transitions[, 2L] == state, 1L]
  ss$states[ss$states %in% sr]
}

#' @rdname state_space_queries
#' @export
ss_exits <- function(ss, state) transition_key(state, ss_targets(ss, state))

#' @rdname state_space_queries
#' @export
ss_has_transition <- function(ss, from, to) {
  check_ss(ss)
  if (anyNA(from)) {
    sm_abort("`from` contains NA. Use a state name.")
  }
  if (anyNA(to)) {
    sm_abort("`to` contains NA. Use a state name.")
  }
  unknown <- setdiff(c(from, to), ss$states)
  if (length(unknown)) {
    sm_abort("Unknown state: ", paste(unknown, collapse = ", "), ".")
  }
  transition_key(from, to) %in% ss$keys
}

#' @rdname state_space_queries
#' @export
ss_state_index <- function(ss, state) {
  check_ss(ss)
  check_state(ss, state)
  match(state, ss$states)
}

#' @rdname state_space_queries
#' @export
ss_reachable_from <- function(ss, state) {
  check_ss(ss)
  check_state(ss, state)
  seen <- .sm_reachable(
    length(ss$states),
    match(ss$transitions[, 1L], ss$states) - 1L,
    match(ss$transitions[, 2L], ss$states) - 1L,
    match(state, ss$states) - 1L
  )
  c(state, ss$states[seen & ss$states != state])
}

#' Save and load a state space as JSON
#'
#' The file is a JSON object with an array `states` of state names and an
#' array `transitions` of `[from, to]` pairs. `ss_from_json()` reads exactly
#' this layout and reports a file that deviates from it.
#' `smkov.read_state_space()` reads this topology in Python as a JACT state space.
#'
#' @param ss An `sm_state_space`.
#' @param path File path.
#' @return `ss_to_json()` returns `path` invisibly; `ss_from_json()` returns an
#'   `sm_state_space`.
#' @examples
#' if (requireNamespace("jsonlite", quietly = TRUE)) {
#'   ss <- state_space(c("alive", "dead"), "alive -> dead")
#'   f <- tempfile(fileext = ".json")
#'   ss_to_json(ss, f)
#'   ss_from_json(f)
#' }
#' @export
ss_to_json <- function(ss, path) {
  check_ss(ss)
  check_json_path(path)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    sm_abort("Package 'jsonlite' is required.")
  }
  payload <- list(
    states = ss$states,
    transitions = lapply(seq_len(nrow(ss$transitions)), function(i) unname(ss$transitions[i, ]))
  )
  jsonlite::write_json(payload, path, auto_unbox = FALSE, pretty = TRUE)
  invisible(path)
}

#' @rdname ss_to_json
#' @export
ss_from_json <- function(path) {
  check_json_path(path)
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    sm_abort("Package 'jsonlite' is required.")
  }
  if (!file.exists(path)) {
    sm_abort("'", path, "' does not exist.")
  }
  x <- tryCatch(
    jsonlite::read_json(path, simplifyVector = FALSE),
    error = function(e) {
      sm_abort("'", path, "' is not valid JSON: ", conditionMessage(e))
    }
  )
  # The exact layout ss_to_json() writes. Simplifying it instead would drop a
  # null state, flatten nested arrays and read object endpoints by position.
  layout <- "; write it with ss_to_json()."
  if (!is.list(x) || is.null(names(x)) || !all(c("states", "transitions") %in% names(x))) {
    sm_abort("'", path, "' must be a JSON object with `states` and `transitions`", layout)
  }
  if (!is_json_strings(x$states)) {
    sm_abort("`states` in '", path, "' must be an array of strings", layout)
  }
  pair <- function(e) is_json_strings(e) && length(e) == 2L
  if (
    !is.list(x$transitions) ||
      !is.null(names(x$transitions)) ||
      !all(vapply(x$transitions, pair, logical(1)))
  ) {
    sm_abort(
      "`transitions` in '",
      path,
      "' must be an array of [from, to] pairs of state names",
      layout
    )
  }
  state_space(unlist(x$states), lapply(x$transitions, unlist))
}

check_json_path <- function(path) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    sm_abort("`path` must be a single file path.")
  }
  invisible()
}

# An unnamed JSON array (as read without simplification) of non-null strings.
is_json_strings <- function(x) {
  is.list(x) &&
    is.null(names(x)) &&
    all(vapply(x, function(v) is.character(v) && length(v) == 1L && !is.na(v), logical(1)))
}
