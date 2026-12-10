# The report on how a solve evaluated its functions (R/report.R).

report_ss <- function() state_space(c("alive", "dead"), "alive -> dead")
report_data <- data.frame(age = c(40, 50, 60))
local_report <- function(env = parent.frame()) {
  withr::local_options(smkov.report = TRUE, smkov.allow_fallback = TRUE, .local_envir = env)
}
