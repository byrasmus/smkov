test_that("a structure compiles once its solves have taken half a second", {
  skip_on_cran()
  skip_if_not(has_toolchain(), "no C++ toolchain")
  withr::local_options(
    smkov.kernel = "auto",
    smkov.device = "cpu",
    smkov.hints = FALSE,
    smkov.builtin_kernels = FALSE,
    smkov.cpp_cache = withr::local_tempdir()
  )
  e <- sm_env()
  old <- list(fused = e$fused, probed = e$kernel_probed)
  e$fused <- NULL
  e$kernel_probed <- NULL
  withr::defer({
    e$fused <- old$fused
    e$kernel_probed <- old$probed
  })
  ss <- state_space(c("a", "b", "c"), c("a -> b", "b -> c"))
  # a rate of its own, so that no other test has compiled this structure
  m <- build_model(ss, transitions = list("a -> b" = 0.0317, "b -> c" = function(d) 0.2 + d))
  run <- function() solve_model(m, "a", 1, 12, data = data.frame(id = 1:3))
  run()
  row <- function() {
    k <- sm_kernels()
    k[k$structure %in% names(smkov:::.sm_kernel_seconds()), , drop = FALSE]
  }
  first <- row()
  expect_identical(first$state[nrow(first)], "waiting")
  expect_gt(first$seconds[nrow(first)], 0)
  expect_lt(first$seconds[nrow(first)], 0.5)
  key <- first$structure[nrow(first)]
  # the solves of a long session add up to the engine's threshold
  expect_false(smkov:::.sm_kernel_due(key))
  expect_true(smkov:::.sm_kernel_solve_time(key, 0.5))
  run()
  sm_kernels(wait = TRUE, timeout = 300)
  k <- sm_kernels()
  expect_identical(k$state[k$structure == key], "ready")
})
