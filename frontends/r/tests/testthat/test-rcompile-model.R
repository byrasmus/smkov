# The disability model of helper-disability.R, solved by the slow oracle in
# helper-oracle.R and by the package: evaluated in R, translated by sm_r(),
# translated automatically, in the compiled kernel, with duration limits and
# as hand-written sm_cpp() functions. Absolute and relative tolerance 1e-11
# per element against the oracle (operation order and the package's own
# exp/expm1); 1e-12 between the package's paths, which differ only where
# products and sums are regrouped by inputs and exp(a + b) becomes
# exp(a) * exp(b).
#
# Then the spellings of helper-spellings.R: the same quantity written with
# ifelse(), indicators, powers of indicators, exp/log forms, pmin/pmax and
# negations must compile to the values R gives.

expect_same_paths <- function(actual, expected, tol = 1e-12) {
  expect_tree_equal(actual$probability, expected$probability, tol = tol, path = "probability")
  expect_tree_equal(actual$cashflows, expected$cashflows, tol = tol, path = "cashflows")
}

disability_reference <- local({
  cached <- NULL
  function() {
    if (is.null(cached)) {
      cached <<- withr::with_options(list(smkov.auto_r = FALSE), disability_case(oracle = TRUE))
    }
    cached
  }
})

# ---- the disability model ------------------------------------------------------

test_that("the disability model evaluated in R matches the oracle", {
  case <- disability_reference()
  expect_identical(attr(case$res, "kernel"), "generic")
  expect_matches_oracle(case)
  # every individual's mass stays 1 over the horizon
  expect_equal(
    apply(case$res$probability, c(1L, 2L), sum),
    matrix(1, 4L, 6L),
    tolerance = 1e-12,
    ignore_attr = TRUE
  )
})

test_that("sm_r() compiles every function of the disability model to the oracle's values", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  reference <- disability_reference()
  no_r_fallback()
  compiled <- disability_case(spec = sm_r)
  expect_same_paths(compiled$res, reference$res)
  expect_matches_oracle(list(res = compiled$res, orc = reference$orc))
  # the plain functions, translated automatically, give the same numbers
  automatic <- withr::with_options(list(smkov.auto_r = TRUE), disability_case())
  expect_same_paths(automatic$res, reference$res)
})

test_that("the compiled kernel solves the sm_r() disability model as R does", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  local_compiled()
  reference <- disability_reference()
  no_r_fallback()
  fused <- disability_case(spec = sm_r)
  expect_identical(attr(fused$res, "kernel"), "compiled")
  expect_same_paths(fused$res, reference$res)
})

test_that("duration limits on the compiled disability model match the oracle", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  no_r_fallback()
  case <- disability_case(spec = sm_r, oracle = TRUE, intensity_limit = 1.4, payment_limit = 1.7)
  expect_matches_oracle(case)
})

# The C++ twins compile about 40 small modules (about a minute in an empty
# cache), so they run in the slow layer.
test_that("hand-written sm_cpp() functions give the disability model's R values", {
  skip_on_cran()
  skip_if_not(slow_tests())
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  reference <- disability_reference()
  hand <- disability_case(spec = cpp_twin)
  expect_same_paths(hand$res, reference$res)
  fused <- with_compiled(disability_case(spec = cpp_twin))
  expect_identical(attr(fused$res, "kernel"), "compiled")
  expect_same_paths(fused$res, reference$res)
})

test_that("the scenario portfolio has no two equal individuals", {
  expect_identical(anyDuplicated(disability_index_portfolio(5000)), 0L)
  expect_error(disability_index_portfolio(5001), "at most 5000")
})

test_that("the ten views of the disability scenario agree with each other", {
  withr::local_options(smkov.auto_r = FALSE)
  r <- disability_scenario(identity, horizon = 3, spu = 6, threads = 2)$run(disability_data)
  views <- r$cashflows
  expect_named(views, names(disability_views()))
  add <- function(leaves) Reduce(`+`, leaves)
  # streamed: every split of the same payments adds up to the same numbers
  expect_tree_equal(add(views$by_state), add(views$raw), tol = 1e-12, path = "by_state")
  expect_tree_equal(
    views$ill_benefits,
    add(views$raw[paste0("annuity_", disability_levels)]),
    tol = 1e-12,
    path = "ill_benefits"
  )
  # terminal with the same curve: the kinds add up to the total
  expect_tree_equal(add(views$by_kind_pv), views$pv, tol = 1e-12, path = "by_kind_pv")
  # premiums are negative, and discounting at a positive force shrinks them
  expect_true(all(views$premium_discounted <= 0))
  expect_true(all(abs(views$premium_discounted) <= abs(views$raw$premium)))
  expect_true(all(views$death_claims_pv > 0) && all(views$reactivation_pv > 0))
  expect_stored(r, "rcompile-model", "ten_views")
})

# ---- spellings of the same quantity -------------------------------------------

test_that("every spelling in a group has the value of the group's first spelling in R", {
  grid <- expand.grid(t = c(0.25, 1.75, 2.9), d = c(1, 3, 7, 15, 27) / 12, row = 1:6)
  env <- c(
    as.list(grid[c("t", "d")]),
    lapply(disability_data[grid$row, ], identity),
    disability_params
  )
  for (group in names(spelling_groups)) {
    first <- eval(spelling_groups[[group]][[1L]], env, baseenv())
    for (i in seq_along(spelling_groups[[group]])) {
      value <- eval(spelling_groups[[group]][[i]], env, baseenv())
      expect_equal(value, first, tolerance = 1e-14, info = paste0(group, "[", i, "]"))
    }
  }
})

test_that("every spelling compiles to the value R gives", {
  skip_on_cran()
  skip_if_not(has_compiler(), "no C++ toolchain")
  local_test_cache()
  ss <- state_space(c("active", "dead"), "active -> dead")
  model <- build_model(ss, transitions = list("active -> dead" = 0.05))
  run <- function(spec) {
    comps <- lapply(names(spelling_groups), function(group) {
      cf_state_rate(active = spec(spelling_group_function(group)))
    })
    names(comps) <- names(spelling_groups)
    solve_model(
      model,
      "active",
      horizon = 3,
      steps_per_unit = 6,
      data = disability_data,
      params = disability_params,
      probability = NULL,
      cashflows = do.call(cashflows, c(list(ss), comps)),
      views = list(streamed = view_raw()),
      record_interval = 1
    )$cashflows$streamed
  }
  reference <- withr::with_options(list(smkov.auto_r = FALSE), run(identity))
  # no spelling may be evaluated in R, so every one is compiled
  no_r_fallback(keys = c("N02", "N04", "N05", "N12", "N15", "N16"))
  compiled <- run(sm_r)
  for (group in names(spelling_groups)) {
    expect_tree_equal(compiled[[group]], reference[[group]], tol = 1e-12, path = group)
  }
})
