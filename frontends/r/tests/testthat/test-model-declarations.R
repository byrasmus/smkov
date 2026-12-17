test_that("constants that the solver cannot use are rejected when declared", {
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c"))
  # The solver clamps a negative intensity to zero, which would silently
  # remove the transition.
  expect_error(
    build_model(ss, transitions = list("a -> b" = -0.1, "a -> c" = 1)),
    "'a -> b' is the constant -0.1; an intensity must be non-negative"
  )
  expect_error(
    build_model(ss, transitions = list("a -> b" = Inf, "a -> c" = 1)),
    "'a -> b' is the constant Inf"
  )
  expect_error(
    build_model(ss, transitions = list("a -> b" = sm_product(-Inf, function(d) d), "a -> c" = 1)),
    "is the constant -Inf"
  )
  expect_error(cashflows(ss, pay = cf_state_rate(a = Inf)), "payment 'a' is the constant Inf")
  # Negative payments (premiums) and a zero intensity remain valid.
  expect_s3_class(build_model(ss, transitions = list("a -> b" = 0, "a -> c" = 1)), "sm_model")
  expect_s3_class(cashflows(ss, premium = cf_state_rate(a = -1)), "sm_cashflows")
})

test_that("a multi-output intensity gives exactly one output per transition", {
  old <- options()
  on.exit(options(old), add = TRUE)
  ss <- state_space(c("a", "b", "c"), c("a -> b", "a -> c", "b -> c"))
  # Columns follow ss_targets(); a surplus column means the order was misread.
  three <- function(t) cbind(0.1 + 0 * t, 0.2 + 0 * t, 0.3 + 0 * t)
  by_exit <- build_model(ss, exits = list(a = three), transitions = list("b -> c" = 0.3))
  expect_error(solve_model(by_exit, "a", 1, 2, threads = 1), "returned 3 outputs; need 2")
  grouped <- build_model(
    ss,
    groups = intensity_group(function(t) list(0.1 + 0 * t, 0.2, 0.3), c("a -> b", "a -> c")),
    transitions = list("b -> c" = 0.3)
  )
  expect_error(solve_model(grouped, "a", 1, 2, threads = 1), "returned 3 outputs; need 2")
  two <- build_model(
    ss,
    exits = list(a = function(t) cbind(0.1 + 0 * t, 0.2 + 0 * t)),
    transitions = list("b -> c" = 0.3)
  )
  # Survival in `a` is exp(-0.3 t) when both exits are used.
  got <- solve_model(two, "a", 1, 2, threads = 1)$probability[3L, 1L, "a"]
  expect_equal(got, exp(-0.3), tolerance = 1e-12)
})
