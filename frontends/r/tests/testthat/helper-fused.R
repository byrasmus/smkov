has_toolchain <- function() {
  nzchar(Sys.which("g++")) ||
    nzchar(Sys.which("clang++")) ||
    nzchar(Sys.getenv("RTOOLS44_HOME")) ||
    nzchar(Sys.getenv("RTOOLS45_HOME"))
}

# the package's session state (an environment, so it can be changed in place)
sm_env <- function() smkov:::.sm_env

worst_diff <- function(a, e) {
  if (is.list(e)) {
    if (length(a) != length(e) || !identical(names(a), names(e))) {
      return(Inf)
    }
    return(max(0, vapply(seq_along(e), function(i) worst_diff(a[[i]], e[[i]]), 0)))
  }
  a <- as.numeric(a)
  e <- as.numeric(e)
  if (length(a) != length(e)) {
    return(Inf)
  }
  if (!length(e)) {
    return(0)
  }
  max(abs(a - e)) / max(1e-300, max(abs(e)))
}
