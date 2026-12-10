# Fitted GLMs as transition rates: one fitted with stats::glm(), one with
# sm_glm(). Both are turned into ordinary rate functions with glm_to_r().
library(smkov)

# Simulated transition data: events and years at risk.
set.seed(2027)
n <- 4000
healthy <- data.frame(
  attained_age = runif(n, 30, 75),
  exposure = runif(n, 0.2, 1)
)
healthy$events <- rpois(n, healthy$exposure * exp(-5.6 + 0.045 * (healthy$attained_age - 30)))
disabled <- data.frame(
  attained_age = runif(n, 30, 85),
  duration = runif(n, 0, 8),
  exposure = runif(n, 0.2, 1)
)
disabled$events <- with(
  disabled,
  rpois(n, exposure * exp(-4 + 0.035 * (attained_age - 50) + 0.9 * exp(-duration)))
)

onset_fit <- glm(
  events ~ attained_age + offset(log(exposure)),
  family = poisson(),
  data = healthy
)
mortality_fit <- sm_glm(
  events ~ attained_age + exp(-duration) + offset(log(exposure)),
  family = poisson(),
  data = disabled,
  keep_fitted = TRUE
)
stopifnot(length(mortality_fit$fitted.values) == nrow(disabled))

# The model needs rates per year: fix exposure at one and say where the other
# predictors come from. `age` is the age at the start of the projection.
onset <- glm_to_r(onset_fit, map = list(attained_age = ~ age + t), constants = list(exposure = 1))
mortality <- glm_to_r(
  mortality_fit,
  d = "duration",
  map = list(attained_age = ~ age + t),
  constants = list(exposure = 1)
)

states <- state_space(
  c("healthy", "disabled", "dead"),
  c("healthy -> disabled", "healthy -> dead", "disabled -> dead")
)
model <- build_model(
  states,
  transitions = list(
    "healthy -> disabled" = onset,
    "healthy -> dead" = function(t, age) 0.0005 + exp(-10 + 0.09 * (age + t)),
    "disabled -> dead" = mortality
  )
)
people <- data.frame(age = c(35, 50, 65))
res <- solve_model(
  model,
  initial = "healthy",
  horizon = 20,
  steps_per_unit = 12,
  data = people,
  record_interval = 5,
  cashflows = cashflows(states, annuity = cf_state_rate(disabled = 100000)),
  outputs = list(occupancy = prob_state(), pv = view_pv(0.02))
)

# State occupancy after 20 years and the present value of the annuity.
print(data.frame(people, res$outputs$occupancy[length(res$times), , ], pv = res$outputs$pv))
