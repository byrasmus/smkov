library(testthat)
library(smkov)

# testthat gives R's Ncpus option precedence over TESTTHAT_CPUS.
configured_workers <- Sys.getenv("TESTTHAT_CPUS")
if (nzchar(configured_workers)) {
  workers <- suppressWarnings(as.integer(configured_workers))
  if (is.na(workers) || workers < 1L) {
    stop("TESTTHAT_CPUS must be a positive integer.", call. = FALSE)
  }
  options(Ncpus = workers)
}

test_check("smkov")
