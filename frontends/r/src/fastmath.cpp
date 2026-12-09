// Vectorised elementary functions and IR tables for R (smkov/tabulate.h).

#include <Rcpp.h>
#include <Rversion.h>
#include <smkov/cpu/kernel.h>
#include <smkov/module/compiler_diagnostics.h>
#include <smkov/table/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "r_errors.h"
#include "r_table_probe.h"

namespace table = smkov::table;

namespace {

// The number of formal arguments of a closure.
std::size_t formal_count(SEXP fn) {
  // R 4.5 introduced the public accessor for the closure's formal arguments.
#if R_VERSION >= R_Version(4, 5, 0)
  return static_cast<std::size_t>(Rf_xlength(R_ClosureFormals(fn)));
#else
  return static_cast<std::size_t>(Rf_xlength(FORMALS(fn)));
#endif
}

// Evaluate the program over a table of rows x cols; NULL or FALSE as
// sm_ir_table(). The reference is probed in each block of `block_rows` rows.
SEXP ir_table_run(const Rcpp::IntegerMatrix& code, const Rcpp::NumericVector& literals,
                  const Rcpp::List& inputs, const std::vector<int>& axes, int rows, int cols,
                  int block_rows, SEXP reference, bool count, int threads = 1) {
  const int nodes = code.nrow();
  if (code.ncol() != 3 || literals.size() != nodes || TYPEOF(reference) != CLOSXP ||
      static_cast<R_xlen_t>(axes.size()) != inputs.size() || rows < 1 || cols < 1 ||
      block_rows < 1) {
    Rcpp::stop("internal: invalid table IR");
  }
  const std::size_t size = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (size > static_cast<std::size_t>(R_XLEN_T_MAX))
    return R_NilValue;
  std::vector<table::IrInput> in(inputs.size());
  std::vector<char> logical(in.size(), 0);
  std::vector<std::vector<double>> logical_bufs;
  logical_bufs.reserve(static_cast<std::size_t>(inputs.size()));
  for (R_xlen_t j = 0; j < inputs.size(); ++j) {
    SEXP v = inputs[j];
    const bool is_real = TYPEOF(v) == REALSXP;
    const bool is_logical = TYPEOF(v) == LGLSXP;
    if ((!is_real && !is_logical) || Rf_isObject(v) || Rf_getAttrib(v, R_DimSymbol) != R_NilValue)
      return R_NilValue;
    const std::size_t len = static_cast<std::size_t>(XLENGTH(v));
    if (is_logical) {
      logical[j] = 1;
      logical_bufs.emplace_back(len);
      double* dst = logical_bufs.back().data();
      const int* src = LOGICAL(v);
      for (std::size_t k = 0; k < len; ++k) {
        dst[k] = src[k] == NA_LOGICAL ? NA_REAL : static_cast<double>(src[k]);
      }
      in[j].v = dst;
    } else {
      in[j].v = REAL(v);
    }
    in[j].len = len;
    in[j].axes = axes[j];
  }
  const int* op = code.begin();
  Rcpp::NumericVector out;
  Rcpp::NumericVector visits(count ? nodes : 0);
  Rcpp::NumericVector padding(count ? nodes : 0);
  SM_R_ERRORS_OR(
      "Out of memory: smkov could not allocate a rate table. Reduce the number of individuals, "
      "`batch_size` or `horizon` * `steps_per_unit`.",
      const table::IrTable program(op, op + nodes, op + 2 * nodes, nodes, literals.begin(),
                                   in.data(), static_cast<int>(in.size()), rows, cols);
      if (!program.inputs_ok()) return R_NilValue;
      out = Rcpp::NumericVector(Rcpp::no_init(static_cast<R_xlen_t>(program.length())));
      const bool computed =
          count ? program.run<true>(out.begin(), visits.begin(), padding.begin(), 1)
                : program.run<false>(out.begin(), nullptr, nullptr, threads < 1 ? 1 : threads);
      if (!computed) return R_NilValue;)
  // the function takes the first inputs; an error in it is the user's
  const std::size_t n_args = formal_count(reference);
  const auto evaluate = [](SEXP call) -> SEXP { return Rcpp::Rcpp_fast_eval(call, R_GlobalEnv); };
  const bool ok = table::check_table_blocks(
      rows, cols, block_rows, [&](std::size_t offset, const int* points, int samples) {
        return smkov_r::table_agrees(reference, in, logical, n_args, static_cast<std::size_t>(cols),
                                     out.begin(), static_cast<std::size_t>(out.size()), offset,
                                     points, samples, evaluate);
      });
  if (!ok) {
    return Rf_ScalarLogical(0);
  }
  if (count) {
    return Rcpp::List::create(Rcpp::Named("value") = out, Rcpp::Named("visits") = visits,
                              Rcpp::Named("padding") = padding);
  }
  return out;
}

}  // namespace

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

// An axis table's IR (smkov::table::IrTable), one row per node: operation,
// first and second operand. Each input has one value or `size`. NULL when
// the table cannot be computed here (inputs of another type or length, a
// missing value in the result), FALSE when it differs from the R function
// `reference` at the probe points. With `count`, list(value, visits,
// padding).
// [[Rcpp::export(.sm_ir_table)]]
SEXP sm_ir_table(Rcpp::IntegerMatrix code, Rcpp::NumericVector literals, Rcpp::List inputs,
                 int size, SEXP reference, bool count) {
  std::vector<int> axes(inputs.size());
  for (R_xlen_t j = 0; j < inputs.size(); ++j) {
    axes[j] = Rf_xlength(inputs[j]) == 1 ? table::IR_UNIFORM : table::IR_GRID;
  }
  return ir_table_run(code, literals, inputs, axes, 1, size, 1, reference, count);
}

// The same over a table of `rows` x `cols` (row-major), each input over its
// `axes` (smkov::table::IrAxes: 0 one value, 1 one per row, 2 one per
// column, 3 one per point), probed in each block of `block_rows` rows.
// [[Rcpp::export(.sm_ir_grid)]]
SEXP sm_ir_grid(Rcpp::IntegerMatrix code, Rcpp::NumericVector literals, Rcpp::List inputs,
                std::vector<int> axes, int rows, int cols, int block_rows, SEXP reference,
                bool count, int threads = 1) {
  return ir_table_run(code, literals, inputs, axes, rows, cols, block_rows, reference, count,
                      threads);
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

// The kernel interface version of the installed headers, which a package's
// precompiled kernels must have been compiled against (R/precompile.R).
// [[Rcpp::export(.sm_kernel_abi)]]
int sm_kernel_abi() {
  return SM_KERNEL_ABI;
}

// Compiler flags for sm_cpp() modules that this CPU can run.
// Probed against the active C++ compiler in R (cpp_compile_flags()) before use.
// [[Rcpp::export(.sm_cpu_flags)]]
std::string sm_cpu_flags() {
  return smkov::runtime::cpu_isa_flags();
}

// Which instruction set the package's own SIMD code paths use on this CPU.
// [[Rcpp::export(.sm_simd_info)]]
std::string sm_simd_info() {
  return smkov::runtime::simd_info();
}
