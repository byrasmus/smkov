library(smkov)

states <- state_space(
  c("healthy", "disabled", "dead"),
  c(
    "healthy -> disabled",
    "healthy -> dead",
    "disabled -> healthy",
    "disabled -> dead"
  )
)

model <- build_model(
  states,
  transitions = list(
    "healthy -> disabled" = function(t, age) 0.0004 * exp(0.06 * (age + t - 20)),
    "healthy -> dead" = function(t, age) 0.00005 * exp(0.09 * (age + t - 20)),
    "disabled -> healthy" = function(d) 0.8 * exp(-0.7 * d) + 0.05,
    "disabled -> dead" = sm_product(
      function(t, age) 0.0002 * exp(0.08 * (age + t - 20)),
      function(d) 1 + 0.5 * exp(-d)
    )
  )
)

flows <- cashflows(
  states,
  premium = cf_state_rate(healthy = function(salary) -0.05 * salary),
  benefit = cf_state_rate(disabled = function(d, salary) 0.6 * salary * (d >= 0.25)),
  death = cf_transition_lump("healthy -> dead" = function(salary) 2 * salary)
)

portfolio <- data.frame(age = c(30, 45, 60), salary = c(4e5, 5e5, 6e5))
aggregate <- "--aggregate" %in% commandArgs(trailingOnly = TRUE)

res <- solve_model(
  model,
  initial = "healthy",
  horizon = 30,
  steps_per_unit = 12,
  data = portfolio,
  record_interval = 1,
  cashflows = flows,
  aggregate = aggregate,
  weights = if (aggregate) {
    c(2, 1, 3)
  },
  outputs = list(
    occupancy = prob_state(),
    yearly = view_raw(),
    pv = view_pv(0.02)
  )
)

# Compare year-30 occupancy, cashflow in the final year, and present value.
occupancy <- res$outputs$occupancy
last_occupancy <- matrix(
  occupancy[dim(occupancy)[1], , ],
  ncol = length(res$states),
  dimnames = list(NULL, res$states)
)
last_cashflows <- lapply(res$outputs$yearly, function(component) component[nrow(component), ])
print(data.frame(
  last_occupancy,
  yearly_cashflow = unname(Reduce("+", last_cashflows)),
  present_value = unname(res$outputs$pv)
))
