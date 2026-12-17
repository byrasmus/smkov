// Vectorised elementary functions and runtime helpers for R.

#include <Rcpp.h>
#include <smkov/ir/lane_ops.h>
#include <smkov/module/compiler_diagnostics.h>

#include <cstdio>
#include <string>

namespace table = smkov::table;

// out[i] = f(x[i]) with the package's elementary functions
// (smkov::table::MathFunction ids); attributes are kept.
// [[Rcpp::export(.sm_math)]]
SEXP sm_math(SEXP x, int id) {
  if (TYPEOF(x) != REALSXP)
    Rcpp::stop("internal: sm_math() needs a double vector");
  if (id < table::MATH_EXP || id > table::MATH_TANH)
    Rcpp::stop("internal: unknown math function");
  const R_xlen_t n = XLENGTH(x);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, n));
  DUPLICATE_ATTRIB(out, x);
  if (n > 0)
    table::vector_math(REAL(x), REAL(out), n, id);
  UNPROTECT(1);
  return out;
}

// The address of an R object as text, to recognise the same object at
// several places of a model (R/ir.R). Valid while the object is.
// [[Rcpp::export(.sm_address, rng = false)]]
std::string sm_address(SEXP x) {
  char buf[2 * sizeof(void*) + 8];
  std::snprintf(buf, sizeof buf, "%p", static_cast<void*>(x));
  return buf;
}

// [[Rcpp::export(.sm_ptr_valid, rng = false)]]
bool sm_ptr_valid(SEXP ptr) {
  return TYPEOF(ptr) == EXTPTRSXP && R_ExternalPtrAddrFn(ptr) != nullptr;
}

// Compiler flags for sm_cpp() modules that this CPU can run.
// Probed against the active C++ compiler in R (cpp_compile_flags()) before use.
// [[Rcpp::export(.sm_cpu_flags)]]
std::string sm_cpu_flags() {
  return smkov::runtime::cpu_isa_flags();
}
