test_that("a saved Cox booster gives XGBoost predictions on the hazard-ratio scale", {
  skip_if_not_installed("jsonlite")
  file <- system.file("examples", "xgboost-cox.json", package = "smkov")
  expect_error(sm_xgboost(file), "Supply its baseline hazard")
  hazard <- sm_xgboost(file, features = "entry_age", baseline = 0.02)
  ss <- state_space(c("healthy", "dead"), "healthy -> dead")
  model <- build_model(ss, transitions = list("healthy -> dead" = hazard))
  forecast <- solve_model(
    unserialize(serialize(model, NULL)),
    "healthy",
    2,
    4,
    data = data.frame(entry_age = c(45, 60, 65, NA)),
    record_interval = 2
  )$probability[2, , "healthy"]
  # XGBoost 3.1.3 predict() evaluates expf(float32_margin) (~1e-7 rounding),
  # whereas smkov accumulates the margin in float32 and evaluates exp() in
  # IEEE-754 double across runtime CPU, specialized C++, and OpenCL FP64.
  xgb_expected <- c(0.4068605601787567, 0.6451597809791565, 2.3960206508636475, 2.3960206508636475)
  expect_equal(unname(forecast), exp(-2 * 0.02 * xgb_expected), tolerance = 1e-8)

  # Exact 1e-12 check against the documented float32-margin + double-exp rule
  # by walking the JSON trees directly and accumulating single-precision leaves.
  j <- jsonlite::fromJSON(file, simplifyVector = FALSE)
  trees <- j$learner$gradient_booster$model$trees
  f32 <- function(x) {
    raw_b <- writeBin(as.numeric(x), raw(), size = 4L)
    readBin(raw_b, "numeric", n = length(x), size = 4L)
  }
  base_s <- as.numeric(gsub("\\[|\\]", "", as.character(j$learner$learner_model_param$base_score)))
  walk_cox <- function(age_val) {
    m <- f32(log(f32(base_s)))
    xf <- if (is.na(age_val)) NA_real_ else f32(age_val)
    for (tr in trees) {
      node <- 0L
      repeat {
        lc <- tr$left_children[[node + 1L]]
        rc <- tr$right_children[[node + 1L]]
        val <- f32(tr$split_conditions[[node + 1L]])
        if (lc < 0L) {
          m <- f32(m + val)
          break
        }
        go_left <- if (is.na(xf)) isTRUE(tr$default_left[[node + 1L]]) else (xf < val)
        node <- if (go_left) lc else rc
      }
    }
    exp(as.double(m))
  }
  exact_ratios <- vapply(c(45, 60, 65, NA), walk_cox, 0)
  expect_equal(unname(forecast), exp(-2 * 0.02 * exact_ratios), tolerance = 1e-12)
  expect_error(
    solve_model(model, "healthy", 1, 4, data = data.frame(age = 45)),
    "entry_age.*not a data column"
  )
})

xgb_test_tree <- function(left, right, feature, value, missing) {
  n <- length(left)
  list(
    tree_param = list(num_nodes = as.character(n), num_deleted = "0", size_leaf_vector = "1"),
    left_children = as.list(left),
    right_children = as.list(right),
    split_indices = as.list(feature),
    split_conditions = as.list(value),
    default_left = as.list(missing),
    split_type = as.list(rep(0L, n))
  )
}

xgb_test_model <- function() {
  tree <- xgb_test_tree(
    c(1, 3, -1, 5, -1, 7, -1, -1, -1),
    c(2, 4, -1, 6, -1, 8, -1, -1, -1),
    c(0, 1, 0, 2, 0, 3, 0, 0, 0),
    c(50, 0.5, 0.25, 60, 0.75, 0.75, 0.5, 0.125, 0.375),
    c(FALSE, FALSE, FALSE, TRUE, FALSE, FALSE, FALSE, FALSE, FALSE)
  )
  redundant <- xgb_test_tree(
    c(1, -1, -1),
    c(2, -1, -1),
    c(4, 0, 0),
    c(1, 0.125, 0.125),
    c(TRUE, FALSE, FALSE)
  )
  booster <- list(
    name = "gbtree",
    model = list(
      gbtree_model_param = list(num_trees = "3"),
      tree_info = list(0, 0, 0),
      trees = list(tree, tree, redundant)
    )
  )
  list(
    learner = list(
      feature_names = as.list(c("salary", "t", "age", "d", "unused")),
      learner_model_param = list(
        num_class = "0",
        num_target = "1",
        num_feature = "5",
        base_score = "0.25"
      ),
      objective = list(name = "reg:squarederror"),
      gradient_booster = booster
    )
  )
}

test_that("covariate paths are fixed by structure and reused within a solve", {
  skip_if_not_installed("jsonlite")
  withr::local_options(smkov.auto_r = FALSE)
  file <- withr::local_tempfile(fileext = ".json")
  jsonlite::write_json(xgb_test_model(), file, auto_unbox = TRUE)
  spec <- sm_xgboost(file)
  native <- spec$terms[[1L]][[1L]]$native
  expect_identical(native, sm_xgboost(file)$terms[[1L]][[1L]]$native)
  expect_identical(native$data, c("salary", "age"))
  expect_identical(native$n_jumps, 2L)
  # Six-value header, three roots, two jump starts and nine distinct six-value nodes.
  expect_length(native$values$.forest, 6 + 3 + 2 + 9 * 6)

  ss <- state_space(c("active", "disabled"), c("active -> disabled", "disabled -> active"))
  model <- function(hazard) {
    build_model(ss, transitions = list("active -> disabled" = 0.2, "disabled -> active" = hazard))
  }
  manual <- function(t, d, salary, age) {
    high_salary <- is.na(salary) | salary >= 50
    high_age <- !is.na(age) & age >= 60
    by_age <- high_age * 0.5 + (!high_age) * ifelse(d < 0.75, 0.125, 0.375)
    leaf <- high_salary * 0.25 + (!high_salary) * ((t >= 0.5) * 0.75 + (t < 0.5) * by_age)
    0.25 + 2 * leaf + 0.125
  }
  data <- data.frame(salary = c(40, 40, 50, NA, 40), age = c(52, 60, 50, 72, NA))
  run <- function(m, data, batch_size = 2000L) {
    solve_model(m, "disabled", 2, 4, data = data, initial_duration = 0.5, batch_size = batch_size)
  }
  expect_equal(run(model(spec), data)$probability, run(model(manual), data)$probability)
  data$salary <- rev(data$salary)
  expect_equal(
    run(model(spec), data, batch_size = 2L)$probability,
    run(model(manual), data)$probability
  )
})

test_that("compiled boosters preserve split boundaries and distinguish changed trees", {
  skip_if_not_installed("jsonlite")
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("g++")) ||
      nzchar(Sys.which("clang++")) ||
      nzchar(Sys.getenv("RTOOLS44_HOME")) ||
      nzchar(Sys.getenv("RTOOLS45_HOME")),
    "no C++ toolchain"
  )
  local_test_cache()
  file <- withr::local_tempfile(fileext = ".json")
  booster <- xgb_test_model()
  ss <- state_space(c("active", "disabled"), c("active -> disabled", "disabled -> active"))
  data <- data.frame(salary = c(40, 45, 50, NA), age = c(52, NA, 59, 70))
  run <- function(model, kernel) {
    withr::with_options(list(smkov.kernel = kernel), {
      solve_model(
        model,
        "disabled",
        2,
        4,
        data = data,
        initial_duration = 0.625,
        duration_limits = duration_limits(intensity = 1.25, probability = 1),
        probability = prob_full(),
        batch_size = 2L
      )
    })
  }
  for (cut in c(0.75, 1.25)) {
    for (i in 1:2) {
      booster$learner$gradient_booster$model$trees[[i]]$split_conditions[[6L]] <- cut
    }
    jsonlite::write_json(booster, file, auto_unbox = TRUE)
    hazard <- sm_xgboost(file)
    model <- build_model(
      ss,
      transitions = list("active -> disabled" = 0.2, "disabled -> active" = hazard)
    )
    generic <- run(model, "generic")
    fused <- run(model, "fused")
    expect_identical(attr(fused, "kernel"), "fused")
    expect_equal(fused$probability, generic$probability, tolerance = 1e-14)
    native <- hazard$terms[[1L]][[1L]]$native
    sources <- smkov:::.sm_env$native_src$keys
    expect_true(any(grepl(native$xgb_code, sources, fixed = TRUE)))
    if (cut == 0.75) {
      before <- fused$probability
    } else {
      expect_false(identical(fused$probability, before))
    }
  }
})

test_that("invalid or unsupported booster JSON is rejected during import", {
  skip_if_not_installed("jsonlite")
  file <- withr::local_tempfile(fileext = ".json")
  write <- function(model) jsonlite::write_json(model, file, auto_unbox = TRUE)
  write(list(list(nodeid = 0L, leaf = 0.1)))
  expect_error(sm_xgboost(file), "expected a saved model")
  model <- xgb_test_model()
  write(model)
  expect_error(sm_xgboost(file, features = "salary"), "5 input name")
  model$learner$gradient_booster$model$trees[[1L]]$split_type[[1L]] <- 1
  write(model)
  expect_error(sm_xgboost(file), "tree 0: categorical splits")
  model$learner$gradient_booster$model$trees[[1L]]$split_type[[1L]] <- 0
  model$learner$gradient_booster$model$trees[[1L]]$left_children[[1L]] <- 0
  write(model)
  expect_error(sm_xgboost(file), "cycle or shared child")
})

test_that("sequential same-shape XGBoost models do not reuse a stale compact cache", {
  skip_if_not_installed("jsonlite")
  file <- withr::local_tempfile(fileext = ".json")
  ss <- state_space(c("alive", "dead"), "alive -> dead")
  data <- data.frame(age = c(40, 50, NA_real_))
  for (leaves in list(c(0.125, 0.375), c(0.625, 1.125), c(0.25, 0.875))) {
    tree <- list(
      tree_param = list(num_nodes = "3", num_deleted = "0", size_leaf_vector = "1"),
      left_children = c(1L, -1L, -1L),
      right_children = c(2L, -1L, -1L),
      split_indices = c(0L, 0L, 0L),
      split_conditions = c(50, leaves[1L], leaves[2L]),
      default_left = c(1L, 0L, 0L),
      split_type = c(0L, 0L, 0L)
    )
    booster <- list(
      learner = list(
        feature_names = list("age"),
        learner_model_param = list(
          num_class = "0",
          num_target = "1",
          num_feature = "1",
          base_score = "0.125"
        ),
        objective = list(name = "reg:squarederror"),
        gradient_booster = list(
          name = "gbtree",
          model = list(
            gbtree_model_param = list(num_trees = "1"),
            tree_info = list(0L),
            trees = list(tree)
          )
        )
      )
    )
    jsonlite::write_json(booster, file, auto_unbox = TRUE)
    hazard <- sm_xgboost(file, baseline = 0.5)
    model <- build_model(ss, transitions = list("alive -> dead" = hazard))
    res <- withr::with_options(list(smkov.kernel = "generic"), {
      solve_model(
        model,
        "alive",
        1,
        1,
        data = data,
        probability = prob_state(),
        threads = 1L
      )
    })
    expected <- exp(-0.5 * (0.125 + c(leaves[1L], leaves[2L], leaves[1L])))
    got <- as.numeric(res$probability[2L, , "alive"])
    expect_equal(got, expected, tolerance = 1e-12)
    rm(res, model, hazard)
    gc(FALSE)
  }
})
