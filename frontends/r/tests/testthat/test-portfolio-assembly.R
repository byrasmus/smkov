test_that("portfolio assembly masks post-horizon entries and checks finiteness", {
  ss <- state_space(c("a", "b"), "a -> b")
  m <- build_model(ss, transitions = list("a -> b" = function(t, age) 0.01 * (age + t)))
  cf <- cashflows(ss, pay = cf_state_rate(a = 10))
  res <- solve_model(
    m,
    initial = c("a", "a"),
    horizon = c(1, 3),
    steps_per_unit = 4,
    data = data.frame(age = c(40, 50)),
    record_interval = 1,
    cashflows = cf,
    views = list(raw = view_raw(), tot = view_total(cumulate = TRUE))
  )
  expect_true(all(is.na(res$probability[3:4, 1L, ])))
  expect_true(all(is.finite(res$probability[1:2, 1L, ])))
  expect_true(all(is.finite(res$probability[, 2L, ])))
  expect_equal(res$cashflows$raw$pay[2:3, 1L], c(0, 0), ignore_attr = TRUE)
  expect_true(all(is.finite(res$cashflows$tot)))
})
