expect_integrated_hazard <- function(cases, kernel, device = "cpu", reported_device = device) {
  withr::local_seed(7281)
  local_kernel(kernel)
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  model <- build_model(ss, list("alive -> dead" = function(rate, d) rate * (1 + d / 4)))
  payments <- cashflows(
    ss,
    claim = cf_transition_lump("alive -> dead" = function(amount) amount),
    review = cf_scheduled_event(when = function(due) due, alive = 1)
  )
  views <- list(stream = view_raw(), terminal = view_raw(cumulate = TRUE))

  for (case in seq_len(nrow(cases))) {
    people <- cases$people[case]
    every <- cases$every[case]
    # Repeat policies in a shuffled order across batch boundaries.
    rows <- rep_len(1:5, people)[sample.int(people)]
    horizon <- c(1, 9, 4, 8, 2)[rows] / 4
    rate <- c(0, 1e-14, 0.125, 32, 1)[rows]
    start <- c(0, 0.5, 1.25, 2, 0.125)[rows]
    amount <- c(7, 11, -5, 3, 13)[rows]
    due <- c(-0.125, 0, 1, 1.75, 0.375)[rows]
    weight <- (seq_len(people) %% 7L) / 2
    times <- (0:ceiling(max(horizon) * 4 / every)) * every / 4
    visible <- outer(times, horizon, `<=`)

    # Integrate the linear hazard exactly, including each partial last interval.
    hazard <- function(time) {
      time * sweep(sweep(time / 8, 2L, 1 + start / 4, `+`), 2L, rate, `*`)
    }
    cumulative <- hazard(outer(times, rep(1, people)))
    probability <- array(c(exp(-cumulative), -expm1(-cumulative)), c(length(times), people, 2L))
    left <- outer(head(times, -1L), horizon, pmin)
    right <- outer(tail(times, -1L), horizon, pmin)
    bin_hazard <- (right - left) *
      sweep(
        sweep((right + left) / 8, 2L, 1 + start / 4, `+`),
        2L,
        rate,
        `*`
      )
    claim <- sweep(exp(-hazard(left)) * -expm1(-bin_hazard), 2L, amount, `*`)
    event_time <- floor(4 * due) / 4
    event_pays <- outer(head(times, -1L), event_time, `<=`) & sweep(right, 2L, event_time, `>`)
    review <- event_pays * rep(exp(-hazard(matrix(event_time, nrow = 1L))), each = nrow(left))

    for (aggregate in c(FALSE, TRUE)) {
      result <- solve_model(
        model,
        "alive",
        horizon,
        4L,
        data = data.frame(rate, amount, due),
        initial_duration = start,
        cashflows = payments,
        views = views,
        record_interval = every / 4,
        batch_size = 3L,
        threads = if (aggregate) 2L else 1L,
        device = device,
        aggregate = aggregate,
        weights = if (aggregate) weight
      )
      expect_identical(attr(result, "device"), reported_device)
      if (device == "cpu") {
        expect_identical(attr(result, "kernel"), kernel)
      }
      expect_identical(result$states, c("alive", "dead"))
      expect_equal(result$times, times, tolerance = 0)
      expected <- probability
      expected[!array(rep(visible, 2L), dim(expected))] <- NA_real_
      stream <- list(claim = claim, review = review)
      if (aggregate) {
        expected[is.na(expected)] <- 0
        weighted <- sweep(expected, 2L, weight, `*`)
        expected <- array(apply(weighted, c(1L, 3L), sum), c(length(times), 1L, 2L))
        stream <- lapply(stream, function(x) x %*% weight)
      }
      info <- sprintf(
        "seed 7281, %d people, record every %d, aggregate %s",
        people,
        every,
        aggregate
      )
      expect_identical(unname(is.na(result$probability)), is.na(expected), info = info)
      expect_tree_equal(
        result$probability[!is.na(expected)],
        expected[!is.na(expected)],
        tol = 2e-13,
        abs_tol = 1e-27,
        path = paste(info, "probability")
      )
      expect_tree_equal(result$cashflows$stream, stream, tol = 2e-13, abs_tol = 1e-27, path = info)
      expect_tree_equal(
        result$cashflows$terminal,
        lapply(stream, colSums),
        tol = 2e-13,
        abs_tol = 1e-27,
        path = paste(info, "terminal")
      )
    }
  }
}

test_that("mixed-horizon policies and aggregates agree with an integrated hazard", {
  cases <- data.frame(people = c(1L, 3L, 5L, 19L), every = c(1L, 4L, 2L, 4L))
  expect_integrated_hazard(cases, "generic")
})

test_that("compiled mixed-horizon policies and aggregates agree with an integrated hazard", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  local_test_cache()
  expect_integrated_hazard(data.frame(people = 19L, every = 4L), "compiled")
})

test_that("OpenCL mixed-horizon policies and aggregates agree with an integrated hazard", {
  skip_if_not(has_fp64_test_gpu(), "no usable float64 OpenCL GPU")
  withr::local_options(smkov.gpu_fallback = FALSE)
  expect_integrated_hazard(
    data.frame(people = 19L, every = 4L),
    "generic",
    device = "gpu:1d",
    reported_device = "gpu-1d"
  )
})
