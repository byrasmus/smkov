// Validation helpers for compiled intensities passed with sm_native() and
// sm_cpp(): pointer tag inspection and probing before a solve.

#include <Rcpp.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/split_check.h>
#include <smkov/table/tabulate.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "r_errors.h"
#include "r_grid_inputs.h"

using namespace Rcpp;

// [[Rcpp::export(.sm_plugin_abi)]]
int sm_plugin_abi() {
  return smkov::kPluginAbi;
}

// Arm an instrumented native module, or disarm it and drain its counts.
// [[Rcpp::export(.sm_ir_control)]]
NumericVector sm_ir_control(SEXP ptr, int n, bool begin) {
  using control_fn = int (*)(double*, int);
  const auto control = TYPEOF(ptr) == EXTPTRSXP
                           ? smkov::sm_from_dl_func<control_fn>(R_ExternalPtrAddrFn(ptr))
                           : nullptr;
  if (control == nullptr || n < 1)
    stop("internal: invalid IR counter control");
  // The module writes the visits first, then the padding for each operation.
  NumericVector out(begin ? 0 : static_cast<R_xlen_t>(n) * 2);
  if (control(begin ? nullptr : REAL(out), n) != 0)
    stop("internal: invalid IR counter scope");
  return out;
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

// Evaluate the row function at single points (t[i], d[i]) for individual
// rows[i] (0-based); x is individual-major with nx values per individual.
// [[Rcpp::export(.sm_native_probe)]]
NumericVector sm_native_probe(SEXP ptr, NumericVector t, NumericVector d, NumericVector x, int nx,
                              IntegerVector rows, NumericVector par) {
  const auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(ptr));
  const R_xlen_t n = t.size();
  if (d.size() != n || rows.size() != n) {
    stop("internal: probe input vector lengths differ");
  }
  NumericVector out(no_init(n));
  SM_R_ERRORS(smkov::runtime::probe_native_points(fn, t.begin(), d.begin(), x.begin(), nx,
                                                  rows.begin(), static_cast<std::size_t>(n),
                                                  par.begin(), out.begin());)
  return out;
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

// Check whether all rows of an individual-major covariate block are bit-equal.
// [[Rcpp::export(.sm_native_rows_identical, rng = false)]]
bool sm_native_rows_identical(NumericVector x, int nx, int individuals) {
  if (nx > 0 && individuals > 0 &&
      static_cast<std::size_t>(x.size()) <
          static_cast<std::size_t>(nx) * static_cast<std::size_t>(individuals)) {
    stop("internal: covariate block shorter than nx * individuals");
  }
  return smkov::runtime::covariates_all_identical(x.begin(), nx, individuals);
}

// Append the 0-based individual index as the trailing covariate column.
// [[Rcpp::export(.sm_native_append_row_index, rng = false)]]
NumericVector sm_native_append_row_index(NumericVector x, int nx, int individuals) {
  if (nx < 0 || individuals < 0) {
    stop("internal: negative staged covariate dimensions");
  }
  if (nx > 0 && individuals > 0 &&
      static_cast<std::size_t>(x.size()) <
          static_cast<std::size_t>(nx) * static_cast<std::size_t>(individuals)) {
    stop("internal: covariate block shorter than nx * individuals");
  }
  NumericVector out(no_init(static_cast<R_xlen_t>(individuals) * static_cast<R_xlen_t>(nx + 1)));
  SM_R_ERRORS(smkov::runtime::append_row_index_covariate(x.begin(), nx, individuals, out.begin());)
  return out;
}

// Extract parameter offsets and payload length from a packed parameter block.
// [[Rcpp::export(.sm_native_par_gpu_meta, rng = false)]]
List sm_native_par_gpu_meta(NumericVector par, int layout_code, int n_params) {
  const auto layout = static_cast<smkov::runtime::ParLayout>(layout_code);
  const std::size_t par_len = static_cast<std::size_t>(par.size());
  std::vector<int> offsets;
  std::vector<int> lengths;
  const std::size_t np = static_cast<std::size_t>(n_params > 0 ? n_params : 0);
  SM_R_ERRORS(offsets = smkov::runtime::extract_par_offsets(layout, par.begin(), par_len, np);
              lengths = smkov::runtime::extract_par_lengths(layout, par.begin(), par_len, np);)
  return List::create(_["offsets"] = wrap(offsets), _["lengths"] = wrap(lengths),
                      _["par_len"] = static_cast<int>(smkov::runtime::par_payload_length(par_len)),
                      _["head_base"] = smkov::runtime::par_header_base(layout));
}

// Staged-IR working-set and prefix-work budget decision (0 reject, 1 base, 2 extended).
// [[Rcpp::export(.sm_staged_budget, rng = false)]]
int sm_staged_budget(int individuals, int n_times, NumericVector duration_index,
                     bool has_duration_stage, NumericVector base_counts, bool allow_extended,
                     NumericVector ext_counts) {
  return smkov::runtime::decide_staged_budget(
      individuals, n_times, duration_index.begin(), static_cast<int>(duration_index.size()),
      has_duration_stage, base_counts.begin(), static_cast<std::size_t>(base_counts.size()),
      allow_extended, ext_counts.begin(), static_cast<std::size_t>(ext_counts.size()));
}

// Verify numerical parity between unstaged and staged row functions on the
// 3x3x3 corner/midpoint grid without R-side grid allocations.
// [[Rcpp::export(.sm_staged_parity, rng = false)]]
bool sm_staged_parity(SEXP whole_ptr, NumericVector whole_x, int whole_nx, NumericVector whole_par,
                      SEXP staged_ptr, NumericVector staged_x, int staged_nx,
                      NumericVector staged_par, NumericVector time, NumericVector duration,
                      NumericVector duration_index, int individuals) {
  const auto whole_fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(whole_ptr));
  const auto staged_fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(staged_ptr));
  if (duration.size() != duration_index.size()) {
    stop("internal: staged duration arrays differ in length");
  }
  return smkov::runtime::probe_staged_parity(
      whole_fn, whole_x.begin(), whole_nx, whole_par.begin(), staged_fn, staged_x.begin(),
      staged_nx, staged_par.begin(), time.begin(), static_cast<int>(time.size()), duration.begin(),
      duration_index.begin(), static_cast<int>(duration.size()), individuals);
}

// Run the pre-solve safety probe schedule directly in C++ without allocating R
// probe vectors. Returns NULL when all probe points are finite, else a list
// with (row, t, d, value) of the first non-finite evaluation (1-based row).
// [[Rcpp::export(.sm_native_probe_schedule, rng = false)]]
SEXP sm_native_probe_schedule(SEXP ptr, int individuals, double t_first, double t_min, double t_max,
                              double d_first, double d_min, double d_max, bool check_endpoints,
                              NumericVector x, int nx, NumericVector par) {
  const auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(ptr));
  if (fn == nullptr)
    stop("invalid function pointer");
  const smkov::runtime::ProbeResult res =
      smkov::runtime::probe_native_schedule(fn, individuals, t_first, t_min, t_max, d_first, d_min,
                                            d_max, check_endpoints, x.begin(), nx, par.begin());
  if (res.ok)
    return R_NilValue;
  return List::create(_["row"] = res.row + 1, _["t"] = res.t, _["d"] = res.d,
                      _["value"] = res.value);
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

// Tabulate a compiled row function on the grid (individual b, time step n,
// duration cell k) with sizes nb x nn x nk (smkov::table::tabulate_rows);
// t and d are strided coordinate lists list(v, sb, sn, sk). The result is
// laid out duration fastest, then time, then individual.
// [[Rcpp::export(.sm_native_table)]]
NumericVector sm_native_table(SEXP ptr, SEXP points, List tco, List dco, NumericVector x, int nx,
                              NumericVector par, int nb, int nn, int nk, int threads, SEXP k_map) {
  const auto fn = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(ptr));
  smkov::sm_points_fn pts = nullptr;
  if (TYPEOF(points) == EXTPTRSXP) {
    pts = smkov::sm_from_dl_func<smkov::sm_points_fn>(R_ExternalPtrAddrFn(points));
  }
  smkov::sm_row_fn x_batch = nullptr;
  SEXP xb_tag = R_ExternalPtrTag(ptr);
  if (TYPEOF(xb_tag) == EXTPTRSXP) {
    x_batch = smkov::sm_from_dl_func<smkov::sm_row_fn>(R_ExternalPtrAddrFn(xb_tag));
  }
  if (fn == nullptr)
    stop("invalid function pointer");
  if (nb < 1 || nn < 1 || nk < 1 || nx < 0)
    stop("internal: invalid table dimensions");
  // with k_map (zero-based, one per output cell), the nk durations are the
  // distinct ones of a longer row (smkov::table::tabulate_rows())
  const bool mapped = TYPEOF(k_map) == INTSXP;
  const int nk_out = mapped ? static_cast<int>(XLENGTH(k_map)) : nk;
  const double cells = static_cast<double>(nb) * nn * nk_out;
  if (cells > smkov::table::kMaxTableCells)
    stop("A table of %.0f values is too large; use a smaller `batch_size`.", cells);
  const smkov_r::TableCoordinate t(tco);
  const smkov_r::TableCoordinate d(dco);
  NumericVector out(no_init(static_cast<R_xlen_t>(cells)));
  SM_R_ERRORS(smkov::table::tabulate_rows(
                  fn, pts, t.view(), d.view(), x.begin(), static_cast<std::size_t>(x.size()), nx,
                  par.begin(), static_cast<std::size_t>(par.size()), nb, nn, nk, threads,
                  out.begin(), mapped ? INTEGER(k_map) : nullptr, nk_out, x_batch);)
  return out;
}

// [[Rcpp::export(.sm_simd_available)]]
bool sm_simd_available() {
  return SM_HAVE_SIMD != 0;
}
