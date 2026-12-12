# Stored expected results of single solves, one file per test file in
# expected/. An entry holds the state order, the probabilities and the cashflows.
# They were computed outside the package and are compared element by element.
expect_stored <- function(
  result,
  file,
  name,
  parts = c("probability", "cashflows"),
  tol = 1e-12
) {
  stored <- readRDS(testthat::test_path("expected", paste0(file, ".rds")))[[name]]
  label <- paste0(file, "/", name)
  testthat::expect_false(is.null(stored), info = label)
  if (!is.null(stored$states) && !is.null(result$states)) {
    testthat::expect_identical(result$states, stored$states, info = label)
  }
  # A stored entry without any of the parts would compare nothing.
  testthat::expect_true(any(parts %in% names(stored)), info = label)
  for (part in parts) {
    if (!is.null(stored[[part]])) {
      expect_tree_equal(result[[part]], stored[[part]], tol = tol, path = paste0(label, "$", part))
    }
  }
}
