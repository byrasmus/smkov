#include <Rcpp.h>

#include <array>

// Bound the number of nodes expanded by the R inliner. A call contributes its
// own node and its present arguments, and skips the function position.
// [[Rcpp::export(.sm_r_ast_fits, rng = false)]]
bool sm_r_ast_fits(SEXP expression) {
  constexpr int kMaxInlineNodes = 2048;
  constexpr unsigned kInterruptInterval = 8192;
  std::array<SEXP, kMaxInlineNodes> siblings;
  int depth = 0;
  int visited = 0;
  unsigned argument_count = 0;
  SEXP current = expression;
  for (;;) {
    if (++visited > kMaxInlineNodes)
      return false;
    if (TYPEOF(current) == LANGSXP)
      siblings[depth++] = CDR(current);  // depth is bounded by the visited calls
    current = R_NilValue;
    while (depth > 0 && current == R_NilValue) {
      SEXP& next = siblings[depth - 1];
      if (next == R_NilValue) {
        --depth;
      } else {
        if (++argument_count % kInterruptInterval == 0)
          Rcpp::checkUserInterrupt();
        current = CAR(next);
        next = CDR(next);
        if (current == R_MissingArg)
          current = R_NilValue;
      }
    }
    if (current == R_NilValue)
      return true;
  }
}
