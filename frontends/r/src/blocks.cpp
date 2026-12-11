// Small helpers for the evaluation of R functions (R/evaluate.R): building the
// argument vectors of a block, collecting block results at memory-copy speed,
// and the kernel factor lists made from the values.

#include <Rcpp.h>
#include <smkov/model/plan.h>
#include <smkov/table/tabulate.h>

#include <array>
#include <cmath>
#include <cstring>

#include "r_errors.h"

using namespace Rcpp;

// v[i0..i1] (one-based, inclusive) with every element repeated `each` times.
// [[Rcpp::export(.sm_rep_each)]]
NumericVector sm_rep_each(NumericVector v, int i0, int i1, int each) {
  if (i0 < 1 || i1 < i0 || i1 > v.size() || each < 1)
    stop("internal: invalid block range");
  const R_xlen_t m = static_cast<R_xlen_t>(i1) - i0 + 1;
  std::size_t out_len = 0;
  SM_R_ERRORS(out_len = smkov::detail::checked_size_product(
                  static_cast<std::size_t>(m), static_cast<std::size_t>(each),
                  static_cast<std::size_t>(R_XLEN_T_MAX), "internal: repeated block overflows");)
  NumericVector out(no_init(static_cast<R_xlen_t>(out_len)));
  const double* src = v.begin() + (i0 - 1);
  double* dst = out.begin();
  for (R_xlen_t i = 0; i < m; ++i) {
    const double x = src[i];
    for (int j = 0; j < each; ++j)
      dst[j] = x;
    dst += each;
  }
  return out;
}

// v repeated `times` times.
// [[Rcpp::export(.sm_rep_times)]]
NumericVector sm_rep_times(NumericVector v, int times) {
  if (times < 1)
    stop("internal: invalid repeat count");
  const R_xlen_t n = v.size();
  std::size_t out_len = 0;
  SM_R_ERRORS(out_len = smkov::detail::checked_size_product(
                  static_cast<std::size_t>(n), static_cast<std::size_t>(times),
                  static_cast<std::size_t>(R_XLEN_T_MAX), "internal: repeated vector overflows");)
  NumericVector out(no_init(static_cast<R_xlen_t>(out_len)));
  double* dst = out.begin();
  for (int i = 0; i < times; ++i) {
    if (n > 0)
      std::memcpy(dst, v.begin(), sizeof(double) * n);
    dst += n;
  }
  return out;
}

// A numeric vector of length n whose contents are not initialised; every
// element must be written with .sm_block_store() before it is read.
// [[Rcpp::export(.sm_numeric_uninit)]]
NumericVector sm_numeric_uninit(double n) {
  if (!(n >= 0) || n > 4e15)
    stop("internal: invalid vector length");
  return NumericVector(no_init(static_cast<R_xlen_t>(n)));
}

// Copy `blk` into out[offset .. offset + length(blk)) IN PLACE (offset is
// zero-based). `out` must come from .sm_numeric_uninit() and must not have
// been shared; the caller is its only owner.
// [[Rcpp::export(.sm_block_store)]]
void sm_block_store(SEXP out, NumericVector blk, double offset) {
  if (TYPEOF(out) != REALSXP)
    stop("internal: block target must be numeric");
  const R_xlen_t n = XLENGTH(out);
  const R_xlen_t m = blk.size();
  if (!(offset >= 0) || offset + static_cast<double>(m) > static_cast<double>(n)) {
    stop("internal: block does not fit its target");
  }
  if (m > 0)
    std::memcpy(REAL(out) + static_cast<R_xlen_t>(offset), blk.begin(), sizeof(double) * m);
}

// Scatter active-cell predictions for `n_ind` consecutive individuals starting
// at 0-based individual `b_start` into a zero-initialized (B x N x Wt) buffer
// `out` (k fastest, then n, then b). `src_idx` and `dst_idx` are 0-based
// within-individual mappings of equal length `n_map`: for each individual m in
// 0..n_ind-1 and entry j in 0..n_map-1,
// Build active (n, k) evaluation map via core smkov::table::build_active_map().
// [[Rcpp::export(.sm_build_active_map, rng = false)]]
List sm_build_active_map(NumericVector t_vals, NumericVector d_vals, bool triangular,
                         int regular_cells, bool has_tail) {
  smkov::table::ActiveMap amap;
  SM_R_ERRORS(amap = smkov::table::build_active_map(t_vals.begin(), static_cast<int>(t_vals.size()),
                                                    d_vals.begin(), static_cast<int>(d_vals.size()),
                                                    triangular, regular_cells, has_tail);)
  return List::create(_["t"] = wrap(amap.t), _["d"] = wrap(amap.d), _["n_active"] = amap.n_active,
                      _["src_idx"] = wrap(amap.src_idx), _["dst_idx"] = wrap(amap.dst_idx),
                      _["act_n"] = wrap(amap.act_n), _["act_k"] = wrap(amap.act_k),
                      _["act_dst"] = wrap(amap.act_dst));
}

// Gather derived numeric array onto active (b, n, k) rows in C++.
// [[Rcpp::export(.sm_gather_active_3d, rng = false)]]
NumericVector sm_gather_active_3d(NumericVector src, int axis_mask, int b0, int m, int time_steps,
                                  int duration_cells, IntegerVector act_n, IntegerVector act_k,
                                  IntegerVector act_dst, int n_active) {
  if (m < 0 || n_active < 0)
    stop("internal: gather extents must be non-negative");
  std::size_t out_len = 0;
  SM_R_ERRORS(out_len = smkov::detail::checked_size_product(
                  static_cast<std::size_t>(m), static_cast<std::size_t>(n_active),
                  static_cast<std::size_t>(R_XLEN_T_MAX), "internal: 3D gather buffer overflows");)
  NumericVector out(no_init(static_cast<R_xlen_t>(out_len)));
  SM_R_ERRORS(smkov::table::gather_active_3d(src.begin(), static_cast<std::size_t>(src.size()),
                                             axis_mask, b0 - 1, m, time_steps, duration_cells,
                                             act_n.begin(), act_k.begin(), act_dst.begin(),
                                             n_active, out.begin());)
  return out;
}

// Scatter block predictions `vals` into a 3D kernel buffer `out` via core
// smkov::table::scatter_active_3d().
// [[Rcpp::export(.sm_scatter_active_3d, rng = false)]]
void sm_scatter_active_3d(SEXP out, NumericVector vals, int b_start, int n_ind, int stride_b,
                          int n_active, IntegerVector src_idx, IntegerVector dst_idx) {
  if (TYPEOF(out) != REALSXP)
    stop("internal: 3D scatter target must be numeric");
  if (dst_idx.size() != src_idx.size())
    stop("internal: scatter index length mismatch");
  SM_R_ERRORS(smkov::table::scatter_active_3d(
                  REAL(out), static_cast<std::size_t>(XLENGTH(out)), vals.begin(),
                  static_cast<std::size_t>(vals.size()), b_start, n_ind, stride_b, n_active,
                  src_idx.begin(), dst_idx.begin(), static_cast<std::size_t>(src_idx.size()));)
}

// A kernel factor list(v, dyn, sb, sn, sk) from values laid out over `dims`
// (a subset of b, n, k in that order, the last fastest) with axis sizes
// `sizes` (named b, n, k): R/evaluate.R's factor_from_values(). A single
// value has every stride zero. `v` is a double vector (as.numeric() in R).
// This runs for every factor of every batch, hence not in R.
// [[Rcpp::export(.sm_factor, rng = false)]]
SEXP sm_factor(SEXP v, SEXP dims, SEXP sizes) {
  if (TYPEOF(v) != REALSXP)
    stop("internal: factor values must be double");
  std::array<long, 3> strides{};
  if (Rf_xlength(v) > 1 && !Rf_isNull(dims)) {
    const auto count = static_cast<std::size_t>(Rf_xlength(dims));
    if (TYPEOF(dims) != STRSXP || count > strides.size())
      stop("internal: factor axes must be a character vector of at most three axes");
    SEXP names = Rf_getAttrib(sizes, R_NamesSymbol);
    if (TYPEOF(names) != STRSXP || Rf_xlength(names) != Rf_xlength(sizes) ||
        (TYPEOF(sizes) != INTSXP && TYPEOF(sizes) != REALSXP)) {
      stop("internal: factor sizes must be a named numeric vector");
    }
    std::array<int, 3> axes{};
    std::array<std::size_t, 3> shape{};
    const bool integer_sizes = TYPEOF(sizes) == INTSXP;
    for (std::size_t i = 0; i < count; ++i) {
      const char* dm = CHAR(STRING_ELT(dims, i));
      const int axis = std::strcmp(dm, "b") == 0   ? 0
                       : std::strcmp(dm, "n") == 0 ? 1
                       : std::strcmp(dm, "k") == 0 ? 2
                                                   : -1;
      if (axis < 0)
        stop("internal: unknown factor axis '%s'", dm);
      R_xlen_t at = -1;
      for (R_xlen_t j = 0, n = Rf_xlength(sizes); j < n && at < 0; ++j) {
        if (std::strcmp(CHAR(STRING_ELT(names, j)), dm) == 0)
          at = j;
      }
      if (at < 0)
        stop("internal: no size for factor axis '%s'", dm);
      const double size = integer_sizes ? static_cast<double>(INTEGER(sizes)[at]) : REAL(sizes)[at];
      if (!(size >= 1 && size <= R_XLEN_T_MAX) || size != std::trunc(size)) {
        stop("internal: invalid factor size for axis '%s'", dm);
      }
      axes[i] = axis;
      shape[axis] = static_cast<std::size_t>(size);
    }
    SM_R_ERRORS(strides = smkov::plan::factor_strides(static_cast<std::size_t>(Rf_xlength(v)), axes,
                                                      count, shape);)
  }
  const char* fields[] = {"v", "dyn", "sb", "sn", "sk", ""};
  SEXP out = PROTECT(Rf_mkNamed(VECSXP, fields));
  SET_VECTOR_ELT(out, 0, v);
  SET_VECTOR_ELT(out, 1, Rf_ScalarInteger(-1));
  for (int a = 0; a < 3; ++a)
    SET_VECTOR_ELT(out, 2 + a, Rf_ScalarReal(static_cast<double>(strides[a])));
  UNPROTECT(1);
  return out;
}
