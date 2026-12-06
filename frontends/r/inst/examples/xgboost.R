# A saved XGBoost model as a transition rate. The bundled file is a small Cox
# model in one feature, `age`; sm_read_rate() reads it without the xgboost package.
library(smkov)

# With your own booster, fitted with the xgboost package, save it as JSON:
#   fit <- xgboost::xgb.train(
#     params = list(objective = "survival:cox", max_depth = 3),
#     data = xgboost::xgb.DMatrix(features, label = signed_time),
#     nrounds = 100
#   )
#   sm_export_rate(fit, "mortality.json")
# Feature names must match data columns, `t` or `d`.
file <- system.file("examples", "xgboost-cox.json", package = "smkov")

# A Cox booster predicts hazard ratios, so it needs the baseline hazard.
mortality <- sm_read_rate(file, baseline = 0.02)
states <- state_space(c("alive", "dead"), "alive -> dead")
model <- build_model(states, transitions = list("alive -> dead" = mortality))
people <- data.frame(age = c(45, 60, 65))
res <- solve_model(
  model,
  initial = "alive",
  horizon = 10,
  steps_per_unit = 12,
  data = people,
  record_interval = 5,
  cashflows = cashflows(states, death = cf_transition_lump("alive -> dead" = 100000)),
  outputs = list(occupancy = prob_state(), pv = view_pv(0.02))
)
print(data.frame(people, alive = res$outputs$occupancy[3, , "alive"], pv = res$outputs$pv))
