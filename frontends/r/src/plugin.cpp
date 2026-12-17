// Validation helpers for compiled intensities passed with sm_native() and
// sm_cpp(): pointer tag inspection and probing before a solve.

#include <Rcpp.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/split_check.h>
#include <smkov/table/table.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "r_errors.h"

using namespace Rcpp;

// [[Rcpp::export(.sm_plugin_abi)]]
int sm_plugin_abi() {
  return smkov::kPluginAbi;
}

// [[Rcpp::export(.sm_ptr_info)]]
SEXP sm_ptr_info(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP)
    return R_NilValue;
  SEXP tag = R_ExternalPtrTag(ptr);
  if (TYPEOF(tag) != INTSXP || XLENGTH(tag) != 4)
    return R_NilValue;
  if (INTEGER(tag)[0] != smkov::kPluginMagic)
    return R_NilValue;
  return tag;
}

// [[Rcpp::export(.sm_ptr_names)]]
SEXP sm_ptr_names(SEXP ptr) {
  if (TYPEOF(ptr) != EXTPTRSXP)
    return R_NilValue;
  SEXP nm = R_ExternalPtrProtected(ptr);
  return TYPEOF(nm) == STRSXP ? nm : R_NilValue;
}

namespace {

// A part of a split sm_cpp() function: a number, or list(ptr, x, nx, par) of a native one.
smkov::model::Function split_part(SEXP part) {
  if (Rf_isNumeric(part)) {
    return smkov::model::Function(Rcpp::as<double>(part));
  }
  const List native(part);
  const NumericVector x = native["x"];
  const NumericVector par = native["par"];
  const auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(native["ptr"]));
  return smkov::model::Function::native(fn, nullptr, x.begin(), x.size(), as<int>(native["nx"]),
                                        par.begin(), par.size());
}

}  // namespace

// Where a split sm_cpp() function differs from the code as written, or "" (see
// smkov::model::split_mismatch()). `labels` numbers the individuals of the blocks.
// [[Rcpp::export(.sm_split_mismatch, rng = false)]]
std::string sm_split_mismatch(SEXP whole, List terms, double horizon, double step,
                              IntegerVector labels) {
  SM_R_ERRORS({
    smkov::model::Function::Terms read;
    for (R_xlen_t i = 0; i < terms.size(); ++i) {
      const List term(terms[i]);
      auto& factors = read.emplace_back();
      for (R_xlen_t j = 0; j < term.size(); ++j) {
        factors.push_back(split_part(term[j]));
      }
    }
    const auto split = smkov::model::Function::sum_of_products(std::move(read));
    return smkov::model::split_mismatch(split_part(whole), split, static_cast<int>(labels.size()),
                                        horizon, step, labels.begin());
  })
  return {};
}

// Transpose validated numeric covariate columns into individual-major x and
// pack the binary parameter block with trailing NaN guard.
// [[Rcpp::export(.sm_native_pack_block, rng = false)]]
List sm_native_pack_block(List cols, int individuals, bool xgboost_mode, List par_groups,
                          int layout_code, SEXP bytecode_sexp) {
  const int nx = static_cast<int>(cols.size());
  NumericVector x(nx > 0 ? static_cast<R_xlen_t>(individuals) * nx : 1);
  int cov_err = 0;
  if (nx > 0) {
    std::vector<NumericVector> col_hold;
    col_hold.reserve(static_cast<std::size_t>(nx));
    std::vector<const double*> col_ptrs(static_cast<std::size_t>(nx));
    for (int j = 0; j < nx; ++j) {
      NumericVector cv = as<NumericVector>(cols[j]);
      if (cv.size() != individuals)
        stop("internal: covariate column length mismatch");
      col_hold.push_back(cv);
      col_ptrs[static_cast<std::size_t>(j)] = cv.begin();
    }
    cov_err = static_cast<int>(
        smkov::runtime::pack_covariates(col_ptrs.data(), nx, individuals, xgboost_mode, x.begin()));
  }

  const std::size_t ng = static_cast<std::size_t>(par_groups.size());
  std::vector<NumericVector> par_hold;
  par_hold.reserve(ng);
  std::vector<const double*> grp_ptrs(ng);
  std::vector<std::size_t> grp_lens(ng);
  std::size_t total_values = 0;
  for (std::size_t g = 0; g < ng; ++g) {
    NumericVector pv = as<NumericVector>(par_groups[static_cast<R_xlen_t>(g)]);
    par_hold.push_back(pv);
    grp_ptrs[g] = pv.begin();
    grp_lens[g] = static_cast<std::size_t>(pv.size());
    total_values += grp_lens[g];
  }

  NumericVector bc_hold;
  const double* bc_ptr = nullptr;
  std::size_t bc_len = 0;
  if (!Rf_isNull(bytecode_sexp)) {
    bc_hold = as<NumericVector>(bytecode_sexp);
    bc_ptr = bc_hold.begin();
    bc_len = static_cast<std::size_t>(bc_hold.size());
  }

  const auto layout = static_cast<smkov::runtime::ParLayout>(layout_code);
  const std::size_t par_len = smkov::runtime::par_block_size(layout, ng, total_values, bc_len);
  // pack_par_block writes every slot, including the trailing NaN guard.
  NumericVector par(no_init(static_cast<R_xlen_t>(par_len)));
  smkov::runtime::pack_par_block(layout, grp_ptrs.data(), grp_lens.data(), ng, bc_ptr, bc_len,
                                 par.begin());
  return List::create(_["x"] = x, _["par"] = par, _["cov_error"] = cov_err);
}

namespace {
void test_good(double t, const double* d, int n, const double*, const double*, double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = 0.05 + 0.0 * t + 0.0 * d[k];
}
void test_nan(double, const double*, int n, const double*, const double*, double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

// Test pointers for the validation tests (no compiler needed).
// [[Rcpp::export(.sm_test_pointer)]]
SEXP sm_test_pointer(int kind, int abi, int n_data, int n_params, bool tagged,
                     SEXP source = R_NilValue) {
  smkov::sm_row_fn fn = kind == 0 ? &test_good : &test_nan;
  if (!tagged)
    return R_MakeExternalPtrFn(smkov::sm_dl_func(fn), R_NilValue, R_NilValue);
  SEXP ptr = PROTECT(smkov::sm_row_pointer(fn, n_data, n_params));
  INTEGER(R_ExternalPtrTag(ptr))[1] = abi;
  if (TYPEOF(source) == STRSXP && XLENGTH(source) == 1 && STRING_ELT(source, 0) != NA_STRING) {
    Rf_setAttrib(ptr, Rf_install("sm_source"), source);
  }
  UNPROTECT(1);
  return ptr;
}

// [[Rcpp::export(.sm_simd_available)]]
bool sm_simd_available() {
  return SM_HAVE_SIMD != 0;
}
