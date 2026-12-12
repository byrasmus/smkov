#' Declare cashflows on a state space
#'
#' A cashflow declaration is a set of named components. It is declared from
#' a state space (not a model) so the same payments can be valued under
#' different intensity models.
#'
#' Component kinds:
#'
#' * [cf_state_rate()]: a payment rate while occupying a state.
#' * [cf_transition_lump()]: a lump sum when a transition occurs.
#' * [cf_scheduled_event()]: a payment at one deterministic time per
#'   individual, conditional on the state occupied just before that time.
#' * [cf_duration_event()]: a one-time payment when the duration in a state
#'   reaches a target.
#'
#' Payment functions follow the same conventions as intensities (see
#' [smkov-package]). Use [cf_scaled()] to share one duration-dependent
#' payment "core" between several components that differ only by a weight;
#' the core is then integrated once per step.
#'
#' @param ss An `sm_state_space`.
#' @param ... Named components.
#' @param derived Named list of derived fields used by the payments.
#' @param cores Named list of payment functions referenced by [cf_scaled()].
#' @return An object of class `sm_cashflows`.
#' @examples
#' ss <- state_space(c("healthy", "disabled", "dead"),
#'                   c("healthy -> disabled", "healthy -> dead", "disabled -> dead"))
#' cf <- cashflows(ss,
#'   premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
#'   annuity = cf_state_rate(
#'     disabled = cf_scaled("eligible", weight = function(salary) 0.6 * salary)
#'   ),
#'   death   = cf_transition_lump("healthy -> dead" = 100000, "disabled -> dead" = 100000),
#'   cores   = list(eligible = function(d) as.numeric(d >= 0.25))
#' )
#' cf
#' @export
cashflows <- function(ss, ..., derived = NULL, cores = NULL) {
  check_ss(ss)
  comps <- list(...)
  if (!length(comps)) {
    sm_abort("cashflows() needs at least one component.")
  }
  if (is.null(names(comps)) || any(!nzchar(names(comps)))) {
    sm_abort("Every component must be named.")
  }
  duplicate <- anyDuplicated(names(comps))
  if (duplicate) {
    sm_abort("Duplicate component name '", names(comps)[duplicate], "'.")
  }
  cores <- cores %||% list()
  if (length(cores) && (is.null(names(cores)) || any(!nzchar(names(cores))))) {
    sm_abort("`cores` must be a named list of payment functions.")
  }
  duplicate <- anyDuplicated(names(cores))
  if (duplicate) {
    sm_abort("Duplicate payment core '", names(cores)[duplicate], "'. Use unique core names.")
  }
  core_specs <- lapply(names(cores), function(nm) {
    as_spec(cores[[nm]], paste0("Payment core '", nm, "'"))
  })
  names(core_specs) <- names(cores)
  for (nm in names(comps)) {
    comp <- comps[[nm]]
    if (!inherits(comp, "sm_cf_component")) {
      sm_abort(
        "Component '",
        nm,
        "' must be created with cf_state_rate(), cf_transition_lump(), ",
        "cf_scheduled_event() or cf_duration_event()."
      )
    }
    keys <- names(comp$payments)
    if (comp$kind == "transition_lump") {
      for (k in keys) {
        if (!k %in% ss$keys) {
          sm_abort("Component '", nm, "': '", k, "' is not a declared transition.")
        }
      }
    } else {
      for (k in keys) {
        check_state(ss, k)
      }
    }
    if (comp$kind == "duration_event" && !setequal(keys, names(comp$at))) {
      sm_abort("Component '", nm, "': `at` and payments must name the same states.")
    }
    for (k in keys) {
      p <- comp$payments[[k]]
      if (inherits(p, "sm_scaled") && !p$core %in% names(core_specs)) {
        sm_abort("Component '", nm, "' references unknown payment core '", p$core, "'.")
      }
    }
  }
  structure(
    list(
      state_space = ss,
      components = comps,
      derived = check_derived(derived, "cashflows"),
      cores = core_specs
    ),
    class = "sm_cashflows"
  )
}

#' @export
print.sm_cashflows <- function(x, ...) {
  cat("<sm_cashflows> ", length(x$components), " component(s)\n", sep = "")
  for (nm in names(x$components)) {
    cat(
      "  ",
      nm,
      ": ",
      x$components[[nm]]$kind,
      " [",
      paste(names(x$components[[nm]]$payments), collapse = ", "),
      "]\n",
      sep = ""
    )
  }
  invisible(x)
}

normalise_payments <- function(payments, what, keys_are_transitions = FALSE) {
  if (!length(payments)) {
    sm_abort(what, " needs at least one payment.")
  }
  if (is.null(names(payments)) || any(!nzchar(names(payments)))) {
    sm_abort(
      what,
      ": payments must be named by ",
      if (keys_are_transitions) {
        "transition"
      } else {
        "state"
      },
      "."
    )
  }
  nms <- names(payments)
  if (keys_are_transitions) {
    nms <- vapply(
      nms,
      function(x) {
        p <- split_arrow(x)
        transition_key(p[1L], p[2L])
      },
      ""
    )
  }
  duplicate <- anyDuplicated(nms)
  if (duplicate) {
    sm_abort(what, ": duplicate payment key '", nms[duplicate], "'.")
  }
  out <- lapply(seq_along(payments), function(i) {
    p <- payments[[i]]
    if (inherits(p, "sm_scaled")) {
      return(p)
    }
    as_spec(p, paste0(what, " payment '", nms[i], "'"))
  })
  names(out) <- nms
  out
}

#' Cashflow components
#'
#' @param ... Payments named by state (or by `"from -> to"` transition for
#'   `cf_transition_lump()`). Each payment is a function, a number, a
#'   combinator such as [sm_product()], or a [cf_scaled()] reference.
#' @param when A function of individual inputs (data columns, parameters,
#'   input-only derived fields) returning one event time per individual, or
#'   a single number. A time within rounding distance of a grid point counts
#'   as that point; any other time pays in the step that contains it. Nothing
#'   is paid for negative times or for times from the horizon onwards.
#' @param at Named list of target durations per state, each a number or a
#'   function of individual inputs. A negative target pays nothing, and
#'   neither does initial mass that starts in the state beyond its target.
#'   A target at or beyond the horizon pays nothing, even when mass with a
#'   starting duration would reach it earlier: use a longer horizon.
#' @return An `sm_cf_component` for [cashflows()].
#' @details
#' `cf_state_rate()` integrates the payment rate over the time spent in the
#' state. `cf_transition_lump()` pays at each transition. Scheduled and
#' duration events use the state occupied at the start of the solver step and
#' evaluate payments at the step's left end point.
#' @examples
#' cf_state_rate(healthy = function(salary) -0.05 * salary)
#' cf_transition_lump("healthy -> dead" = 1e5)
#' cf_scheduled_event(when = function(age) pmax(65 - age, 0), healthy = 5000)
#' cf_duration_event(at = list(disabled = 0.25), disabled = 1000)
#' @name cashflow_components
NULL

#' @rdname cashflow_components
#' @export
cf_state_rate <- function(...) {
  structure(
    list(kind = "state_rate", payments = normalise_payments(list(...), "cf_state_rate()")),
    class = "sm_cf_component"
  )
}

#' @rdname cashflow_components
#' @export
cf_transition_lump <- function(...) {
  structure(
    list(
      kind = "transition_lump",
      payments = normalise_payments(list(...), "cf_transition_lump()", TRUE)
    ),
    class = "sm_cf_component"
  )
}

#' @rdname cashflow_components
#' @export
cf_scheduled_event <- function(when, ...) {
  if (is.function(when)) {
    check_user_function(when, "`when`")
  } else if (!is_scalar_number(when)) {
    sm_abort("`when` must be a function or a single number.")
  }
  structure(
    list(
      kind = "scheduled_event",
      when = when,
      when_id = new_identity(),
      payments = normalise_payments(list(...), "cf_scheduled_event()")
    ),
    class = "sm_cf_component"
  )
}

#' @rdname cashflow_components
#' @export
cf_duration_event <- function(at, ...) {
  if (!is.list(at) || is.null(names(at))) {
    sm_abort("`at` must be a named list of target durations.")
  }
  if (anyDuplicated(names(at)) > 0L) {
    sm_abort(
      "`at` gives '",
      names(at)[anyDuplicated(names(at))],
      "' more than one target duration."
    )
  }
  at_ids <- list()
  for (nm in names(at)) {
    a <- at[[nm]]
    if (is.function(a)) {
      check_user_function(a, "A duration target")
      at_ids[[nm]] <- paste0("f", new_identity())
    } else if (is_scalar_number(a)) {
      at_ids[[nm]] <- sprintf("v%.17g", a)
    } else {
      sm_abort("Duration target for '", nm, "' must be a number or a function.")
    }
  }
  structure(
    list(
      kind = "duration_event",
      at = at,
      at_ids = at_ids,
      payments = normalise_payments(list(...), "cf_duration_event()")
    ),
    class = "sm_cf_component"
  )
}

#' Reference a shared payment core
#'
#' `cf_scaled("core", weight)` pays `weight * core` where `core` is a payment
#' function registered in `cashflows(cores = )`. All uses of the same core in
#' the same context (same state, transition or event) share one integrated
#' contribution per step, which is then multiplied by each weight.
#'
#' @param core Name of a core declared in [cashflows()].
#' @param weight `1`, a number, or a function of `t` and individual inputs
#'   (but not `d`) returning one value per individual.
#' @return An `sm_scaled` reference.
#' @examples
#' cf_scaled("eligible", weight = function(salary) 0.6 * salary)
#' @export
cf_scaled <- function(core, weight = 1) {
  check_name(core, "`core`")
  if (is.function(weight)) {
    check_user_function(weight, "`weight`")
  } else if (!is_scalar_number(weight)) {
    sm_abort("`weight` must be a function or a single number.")
  }
  structure(list(core = core, weight = weight), class = "sm_scaled")
}

#' Discount factors for a view weight
#'
#' `sm_discount()` returns a function of `t` that gives the discount factor
#' `v(t)` from time `0`. Use it as a view's `weight`: the solver multiplies
#' each step's payments by `v` at the step's midpoint (events at their
#' time), so `view_pv(0.03)`, short for
#' `view_total(weight = sm_discount(0.03), cumulate = TRUE)`, is the present
#' value at time `0`. Several views with different discount
#' bases (or none) are all computed in the same solve.
#'
#' * `rate` with one number: a constant annual effective rate,
#'   `v(t) = (1 + rate)^(-t)`.
#' * `force`: a constant force of interest, `v(t) = exp(-force * t)`.
#' * `rate` with several numbers: a spot-rate curve with annual
#'   compounding, `v(t) = (1 + r(t))^(-t)`, where `r(t)` interpolates
#'   linearly between the rates at `maturity` and is held flat before the
#'   first and after the last maturity.
#'
#' The function depends on time only, so the solver computes it once per
#' time step for the whole portfolio. Its numbers are written into its code,
#' so the solver compiles it like any function of literals. A curve with more
#' than about ten maturities is larger than the solver's compiled table
#' programs. It is then evaluated in R on the time grid, once per solve, and
#' [sm_report()] lists it with code `N02`. That costs little, because the
#' function depends on time only.
#'
#' @param rate An annual effective rate, or the spot rates of a curve.
#' @param force A constant force of interest (instead of `rate`).
#' @param maturity The maturities of the curve's rates, in the model's time
#'   unit, increasing and positive. By default `1, 2, ...`, as for a curve
#'   published with one rate per year.
#' @return A function `function(t)` returning discount factors.
#' @examples
#' v <- sm_discount(0.03)
#' v(c(0, 1, 10))                                  # 1, 1/1.03, 1/1.03^10
#' sm_discount(force = 0.03)(1) - exp(-0.03)       # 0
#' curve <- sm_discount(c(0.020, 0.025, 0.030))    # rates for 1, 2 and 3 years
#' curve(c(0.5, 2, 2.5, 10))
#' view_total(weight = curve, cumulate = TRUE)
#' @export
sm_discount <- function(rate = NULL, force = NULL, maturity = NULL) {
  if (is.null(rate) == is.null(force)) {
    sm_abort("sm_discount() needs exactly one of `rate` and `force`.")
  }
  if (!is.null(force)) {
    if (!is_scalar_number(force)) {
      sm_abort("`force` must be a single finite number.")
    }
    if (!is.null(maturity)) {
      sm_abort("`maturity` belongs to a curve of `rate`s, not to `force`.")
    }
    return(discount_function(force))
  }
  if (!is.numeric(rate) || !length(rate) || !all(is.finite(rate))) {
    sm_abort("`rate` must be finite numbers.")
  }
  if (any(rate <= -1)) {
    sm_abort("`rate` must be greater than -1.")
  }
  maturity <- maturity %||% seq_along(rate)
  if (!is.numeric(maturity) || length(maturity) != length(rate) || !all(is.finite(maturity))) {
    sm_abort("`maturity` must be finite numbers, one per rate.")
  }
  if (maturity[1L] <= 0 || (length(maturity) > 1L && any(diff(maturity) <= 0))) {
    sm_abort("`maturity` must be positive and increasing.")
  }
  # one rate is a flat curve
  if (length(rate) == 1L) {
    return(discount_function(log1p(as.numeric(rate))))
  }
  curve_function(as.numeric(maturity), as.numeric(rate))
}

# The returned functions have their numbers written into their code and base
# R as their environment. Read from an environment, the numbers could change
# after the solver has planned the function, so a function that reads them
# is evaluated in R; with the numbers in the code, the solver plans and
# compiles it like any function of literals (tier A in sm_report()). Two
# discount functions with the same numbers are also the same code, and every
# call they make is base R's.
discount_function <- function(force) {
  # a double literal: the solver's table programs take no integer arithmetic
  as_time_function(call("exp", call("*", -as.numeric(force), quote(t))))
}

# The linear interpolation of the rates, flat outside the maturities, as
# r_1 + sum_k slope_k * (pmin(pmax(t, m_k), m_{k+1}) - m_k): arithmetic the
# solver compiles, where approx() would be evaluated in R. A flat segment
# adds nothing and is left out.
curve_function <- function(maturity, rate) {
  r <- rate[1L]
  for (k in seq_len(length(rate) - 1L)) {
    slope <- (rate[k + 1L] - rate[k]) / (maturity[k + 1L] - maturity[k])
    if (slope == 0) {
      next
    }
    piece <- call(
      "-",
      call("pmin", call("pmax", quote(t), maturity[k]), maturity[k + 1L]),
      maturity[k]
    )
    r <- call("+", r, call("*", slope, piece))
  }
  as_time_function(call("exp", call("*", call("-", quote(t)), call("log1p", r))))
}

as_time_function <- function(body) {
  f <- function(t) NULL
  body(f) <- body
  environment(f) <- baseenv()
  f
}

#' Probability outputs
#'
#' Choose what [solve_model()] records at each recording time (including
#' `t = 0`). Arrays have time as the first dimension, then individual, then
#' state (and duration cell for densities). With `as_df = TRUE` in `outputs`
#' the same values come back as a data frame.
#'
#' * `prob_state()`: state occupancy (continuous density summed over duration
#'   plus point mass). The default and the compact actuarial output.
#' * `prob_density_marginal()`: continuous part only, summed over duration.
#' * `prob_density()`: the continuous duration density per state on the
#'   regular grid (large).
#' * `prob_point_mass()`: point masses per state that carries one.
#' * `prob_components()`: `list(density = <marginal>, point_mass = <list>)`.
#' * `prob_tail()`: compressed tail `list(mass, duration)`; see
#'   `duration_limits(probability = )` in [duration_limits()].
#' * `prob_full()`: density, point masses and (under compression) the tail.
#'
#' @section Data frames:
#' With `as_df = TRUE`, `result$outputs` holds a data frame:
#' * `prob_state()` and `prob_density_marginal()`: `id`, `time`, `state` and
#'   `probability`, the values of [as.data.frame.sm_result()].
#' * `prob_components()`: `id`, `time`, `state`, `density` and `point_mass`.
#' * `prob_density()`, `prob_point_mass()`, `prob_tail()` and `prob_full()`:
#'   `id`, `time`, `duration`, `state` and `probability`.
#'
#' `time`, `duration`, `state` and `id` select rows before the table is made, so
#' a table of a few times, durations, states or individuals stays small (the
#' arrays are still recorded in full). `time` and `duration` are compared in
#' steps of `1 / steps_per_unit`, so `0.1 * 3` selects the same rows as `0.3`.
#' Each `time` must be a recording time, each `state` a reachable state of the
#' solve, and each `id` an individual identifier (or 1-based position when the
#' solve has no `id`). A `duration` without probability gives no rows.
#'
#' A `duration` is the time since the state was entered: `k / steps_per_unit`
#' for density cell `k` (counted from 0), the starting duration plus `time` for
#' a point mass, and the duration limit for the tail, which holds the density
#' beyond the cells. Without a limit, at a horizon equal to the number of cells,
#' the last cell also holds the density that has reached the horizon.
#'
#' `prob_full()` puts the parts together: density, tail and point mass at the
#' same duration are added (a duration limit on the grid is also the last
#' cell's duration), so the rows of a `time`, `id` and `state` have distinct
#' durations and add up to the `prob_state()` value. In
#' the tables with a `duration`, rows with probability zero are left out, as are
#' the times after an individual's horizon; the other tables keep those times as
#' `NA`.
#'
#' With `aggregate = TRUE` there is no `id` (and `id` cannot be selected).
#' `prob_point_mass()` and `prob_full()` then need the individuals of a state to
#' start at the same duration. `result$probability` keeps the arrays. In the
#' `probability` argument `as_df` does nothing, and `time`, `duration`, `state`
#' and `id` are not allowed.
#'
#' With a scalar `horizon`, a custom `function(state)` receives a list with
#' one element per reachable state holding `density` (individual x cell
#' matrix), `point_mass` (`NULL` or a list with `value` and `d0`) and `tail`
#' (`NULL` or a list with `mass` and `duration`). Return a numeric or logical
#' vector or array, or a list of these. Keep the same shape and list names
#' at every recording. For multiple batches, the leading dimension of each
#' returned vector or array is concatenated across batches. The result uses
#' double-precision arrays.
#'
#' @param as_df If `TRUE`, `result$outputs` holds the output as a data frame
#'   (see Data frames).
#' @param time With `as_df = TRUE`, the recording times to give rows for;
#'   `NULL` for all.
#' @param duration With `as_df = TRUE`, the durations to give rows for; `NULL`
#'   for all.
#' @param state With `as_df = TRUE`, the state names to give rows for; `NULL`
#'   for all.
#' @param id With `as_df = TRUE`, the individual identifiers (or 1-based
#'   positions when the solve has no `id`) to give rows for; `NULL` for all.
#' @return An `sm_prob` output specification.
#' @examples
#' prob_state()
#'
#' old <- options(smkov.kernel = "generic")  # no compiling (see ?solve_model)
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
#' res <- solve_model(m, "alive", horizon = 2, steps_per_unit = 2, record_interval = 1,
#'   threads = 1, outputs = list(full = prob_full(as_df = TRUE)))
#' res$outputs$full
#'
#' # only time 2, state "dead", and the durations 0 and 1
#' res <- solve_model(m, "alive", horizon = 2, steps_per_unit = 2, record_interval = 1,
#'   threads = 1,
#'   outputs = list(full = prob_full(as_df = TRUE, time = 2, duration = c(0, 1), state = "dead")))
#' res$outputs$full
#' options(old)
#' @name probability_outputs
NULL

new_prob <- function(type, as_df = FALSE, time = NULL, duration = NULL, state = NULL, id = NULL) {
  check_flag(as_df, "`as_df`")
  check_selection(time, "`time`", as_df)
  check_selection(duration, "`duration`", as_df)
  check_state_selection(state, as_df)
  check_id_selection(id, as_df)
  structure(
    list(type = type, as_df = as_df, time = time, duration = duration, state = state, id = id),
    class = "sm_prob"
  )
}

probability_record <- function(type, limit) {
  .sm_record_mask(engine_const("probability_output")[as.character(type)], limit)
}

#' @rdname probability_outputs
#' @export
prob_state <- function(as_df = FALSE, time = NULL, state = NULL, id = NULL) {
  new_prob("state", as_df, time = time, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_density_marginal <- function(as_df = FALSE, time = NULL, state = NULL, id = NULL) {
  new_prob("density_marginal", as_df, time = time, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_density <- function(as_df = FALSE, time = NULL, duration = NULL, state = NULL, id = NULL) {
  new_prob("density", as_df, time = time, duration = duration, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_point_mass <- function(as_df = FALSE, time = NULL, duration = NULL, state = NULL, id = NULL) {
  new_prob("point_mass", as_df, time = time, duration = duration, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_components <- function(as_df = FALSE, time = NULL, state = NULL, id = NULL) {
  new_prob("components", as_df, time = time, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_tail <- function(as_df = FALSE, time = NULL, duration = NULL, state = NULL, id = NULL) {
  new_prob("tail", as_df, time = time, duration = duration, state = state, id = id)
}

#' @rdname probability_outputs
#' @export
prob_full <- function(as_df = FALSE, time = NULL, duration = NULL, state = NULL, id = NULL) {
  new_prob("full", as_df, time = time, duration = duration, state = state, id = id)
}
