# Fit an annual mortality rate in R or project a rate fitted in Python or R.
library(smkov)

train_rate <- function(family, observations, output) {
  data <- read.csv(observations)
  data$age_score <- (data$age - 55) / 15
  train <- data[data$split == "train", ]
  held_out <- data[data$split == "validation", ]
  dir.create(output, recursive = TRUE, showWarnings = FALSE)
  file <- file.path(output, "mortality.smrate")
  if (family == "glm") {
    fit <- sm_glm(
      deaths ~ age_score + offset(log(exposure)),
      poisson(),
      train,
      threads = 1,
      device = "cpu"
    )
    unit_exposure <- transform(held_out, exposure = 1)
    rate <- predict(fit, unit_exposure, type = "response")
    sm_export_rate(fit, file, constants = list(exposure = 1))
  } else {
    set.seed(42)
    train$log_rate <- log(train$deaths / train$exposure)
    fit <- nnet::nnet(
      log_rate ~ age_score,
      data = train,
      size = 3,
      linout = TRUE,
      decay = 0.001,
      trace = FALSE,
      maxit = 500
    )
    rate <- exp(predict(fit, held_out))
    sm_export_rate(fit, file, log_rate = TRUE)
  }
  # Capture predictions from the fitted training object before loading its exported model.
  observed <- held_out$deaths / held_out$exposure
  stopifnot(all(abs(rate / observed - 1) <= 0.15))
  lines <- c("age_score,rate", sprintf("%.17g,%.17g", held_out$age_score, rate))
  writeLines(lines, file.path(output, "reference.csv"))
}

project_rate <- function(file, reference, device = "cpu") {
  inputs <- read.csv(reference)
  rate <- sm_read_rate(file)
  stopifnot(all(abs(rate(age_score = inputs$age_score) / inputs$rate - 1) < 1e-12))
  space <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(space, transitions = list("alive -> dead" = rate))
  previous <- options(
    smkov.gpu_fallback = FALSE,
    smkov.kernel = "generic",
    smkov.cpp_cache = file.path(tempdir(), "smkov-exchange-cache")
  )
  on.exit(options(previous))
  result <- solve_model(
    model,
    "alive",
    2,
    4,
    data = inputs["age_score"],
    record_interval = 0.25,
    device = device,
    threads = 1
  )
  time <- seq(0, 2, by = 0.25)
  log_alive <- -outer(time, inputs$rate)
  stopifnot(
    identical(unname(result$times), time),
    all(abs(result$probability[,, "alive"] - exp(log_alive)) <= 1e-12),
    all(abs(result$probability[,, "dead"] + expm1(log_alive)) <= 1e-12)
  )
  cat("age_score,alive_at_2,dead_at_2\n")
  cat(
    sprintf(
      "%.17g,%.17g,%.17g",
      inputs$age_score,
      result$probability[9, , "alive"],
      result$probability[9, , "dead"]
    ),
    sep = "\n"
  )
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) == 4L && args[1] == "train" && args[2] %in% c("glm", "nnet")) {
    train_rate(args[2], args[3], args[4])
  } else if (length(args) %in% c(3L, 4L) && args[1] == "project") {
    device <- if (length(args) == 4L) match.arg(args[4], c("cpu", "gpu")) else "cpu"
    project_rate(args[2], args[3], device)
  } else {
    stop(
      "Use train {glm|nnet} observations.csv output-dir, ",
      "or project model.smrate reference.csv [cpu|gpu]."
    )
  }
}
