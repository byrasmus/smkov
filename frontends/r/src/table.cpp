// R binding of grouped 1D/2D interpolation tables (smkov/table.h):
// packing, pointer access, fast multi-column group matching, direct
// evaluation (predict.sm_table), and group-deduplicated tabulation.

#include <Rcpp.h>
#include <smkov/table/table.h>
#include <smkov/table/validation.h>

#include <cstddef>
#include <string>
#include <vector>

#include "../inst/include/smkov_plugin.h"
#include "r_errors.h"

using namespace Rcpp;
namespace tbl = smkov::interp_table;

// [[Rcpp::export(.sm_table_compare, rng = false)]]
List sm_table_compare(NumericVector actual, NumericVector reference) {
  if (actual.size() != reference.size())
    stop("Table and model predictions must have the same size.");
  smkov::table::Comparison out;
  SM_R_ERRORS(out = smkov::table::compare(actual.begin(), reference.begin(), actual.size());)
  return List::create(_["n"] = actual.size(), _["row"] = out.worst + 1,
                      _["max_abs_err"] = out.max_abs, _["max_rel_err"] = out.max_rel,
                      _["max_combined_err"] = out.max_combined, _["rmse"] = out.rmse);
}

// [[Rcpp::export(.sm_table_sample_grid, rng = false)]]
List sm_table_sample_grid(IntegerVector axis_sizes, int max_points) {
  if (max_points < 1)
    stop("internal: max_points must be positive.");
  std::vector<std::size_t> sizes(static_cast<std::size_t>(axis_sizes.size()));
  for (R_xlen_t i = 0; i < axis_sizes.size(); ++i) {
    if (axis_sizes[i] < 1)
      stop("internal: grid axis size must be positive.");
    sizes[static_cast<std::size_t>(i)] = static_cast<std::size_t>(axis_sizes[i]);
  }
  smkov::table::GridSample sample;
  SM_R_ERRORS(sample = smkov::table::sample_grid(sizes, static_cast<std::size_t>(max_points));)
  List cols(static_cast<R_xlen_t>(sample.axis_indices.size()));
  for (std::size_t a = 0; a < sample.axis_indices.size(); ++a) {
    IntegerVector v(no_init(static_cast<R_xlen_t>(sample.count)));
    for (std::size_t i = 0; i < sample.count; ++i)
      v[static_cast<R_xlen_t>(i)] = static_cast<int>(sample.axis_indices[a][i]) + 1;
    cols[static_cast<R_xlen_t>(a)] = v;
  }
  return cols;
}

// [[Rcpp::export(.sm_table_check_deterministic, rng = false)]]
int sm_table_check_deterministic(NumericVector first, NumericVector second, double rel_tol) {
  if (first.size() != second.size())
    stop("internal: determinism probe vectors must have the same length.");
  std::size_t bad = 0u;
  bool ok = true;
  SM_R_ERRORS(ok = smkov::table::check_deterministic(first.begin(), second.begin(),
                                                     static_cast<std::size_t>(first.size()),
                                                     rel_tol, &bad);)
  return ok ? 0 : static_cast<int>(bad) + 1;
}

// Validate, sort, and pack grouped rows directly from raw columns without
// per-group R loops or intermediate group lists.
// [[Rcpp::export(.sm_table_pack_rows, rng = false)]]
NumericVector sm_table_pack_rows(IntegerVector row_order, IntegerVector group_starts,
                                 IntegerVector group_ends, std::vector<std::string> group_labels,
                                 SEXP t_vals, SEXP d_vals, NumericVector vals, bool has_t,
                                 bool has_d, bool has_by, bool has_t_offset, std::string t_method,
                                 std::string d_method, std::string t_continuity,
                                 std::string d_continuity, std::string t_extrap,
                                 std::string d_extrap, bool has_missing_val, double missing_val) {
  tbl::TableSpec spec;
  spec.has_t = has_t;
  spec.has_d = has_d;
  spec.has_by = has_by;
  spec.has_t_offset = has_t_offset;
  SM_R_ERRORS(spec.t_method = tbl::parse_method(t_method);
              spec.d_method = tbl::parse_method(d_method);
              spec.t_continuity = tbl::parse_continuity(t_continuity);
              spec.d_continuity = tbl::parse_continuity(d_continuity);
              spec.t_extrap = tbl::parse_extrapolate(t_extrap);
              spec.d_extrap = tbl::parse_extrapolate(d_extrap);)
  spec.has_missing_val = has_missing_val;
  spec.missing_val = missing_val;

  const int n_rows = static_cast<int>(vals.size());
  const int n_groups = static_cast<int>(group_starts.size());
  if (group_ends.size() != n_groups) {
    stop("internal: group start and end counts differ");
  }
  NumericVector t_vec;
  NumericVector d_vec;
  const double* t_ptr = nullptr;
  const double* d_ptr = nullptr;
  if (has_t) {
    t_vec = as<NumericVector>(t_vals);
    if (t_vec.size() != n_rows) {
      stop("internal: table t column length mismatch");
    }
    t_ptr = t_vec.begin();
  }
  if (has_d) {
    d_vec = as<NumericVector>(d_vals);
    if (d_vec.size() != n_rows) {
      stop("internal: table d column length mismatch");
    }
    d_ptr = d_vec.begin();
  }
  std::vector<double> packed;
  SM_R_ERRORS(packed = tbl::pack_grouped_rows(spec, n_rows, row_order.begin(), group_starts.begin(),
                                              group_ends.begin(), n_groups, t_ptr, d_ptr,
                                              vals.begin(), group_labels);)
  return wrap(packed);
}

// Return built-in sm_row_fn and sm_points_fn external pointers for sm_table.
// [[Rcpp::export(.sm_table_pointers, rng = false)]]
List sm_table_pointers() {
  RObject row(R_MakeExternalPtrFn(smkov::sm_dl_func(&tbl::table_row), R_NilValue, R_NilValue));
  RObject points(
      R_MakeExternalPtrFn(smkov::sm_dl_func(&tbl::table_points), R_NilValue, R_NilValue));
  return List::create(_["ptr"] = row, _["points"] = points);
}

// Fast multi-column integer tuple lookup: maps each query row's 0-based column
// codes to a 0-based group id (-1 if unmatched).
// Groups of sm_table() rows by their 0-based `by` codes
// (smkov::interp_table::group_table_rows()), with 0-based row order and
// group starts, exclusive group ends and each group's codes.
// [[Rcpp::export(.sm_table_group_rows, rng = false)]]
List sm_table_group_rows(List code_cols, IntegerVector cardinalities, int n_rows) {
  const int n_cols = static_cast<int>(code_cols.size());
  if (cardinalities.size() != n_cols)
    stop("internal: mismatched table group column counts");
  std::vector<IntegerVector> keep(static_cast<std::size_t>(n_cols));
  std::vector<const int*> ptrs(static_cast<std::size_t>(n_cols));
  for (int c = 0; c < n_cols; ++c) {
    keep[static_cast<std::size_t>(c)] = as<IntegerVector>(code_cols[c]);
    if (keep[static_cast<std::size_t>(c)].size() != n_rows)
      stop("internal: table group code column length mismatch");
    ptrs[static_cast<std::size_t>(c)] = keep[static_cast<std::size_t>(c)].begin();
  }
  tbl::TableGroups groups;
  SM_R_ERRORS(groups = tbl::group_table_rows(ptrs.data(), n_cols, n_rows, cardinalities.begin());)
  List keys(n_cols);
  for (int c = 0; c < n_cols; ++c) {
    keys[c] = wrap(groups.key_cols[static_cast<std::size_t>(c)]);
  }
  return List::create(_["row_order"] = wrap(groups.row_order),
                      _["group_starts"] = wrap(groups.group_starts),
                      _["group_ends"] = wrap(groups.group_ends), _["key_cols"] = keys);
}

// [[Rcpp::export(.sm_table_match_groups, rng = false)]]
IntegerVector sm_table_match_groups(List query_cols, List key_cols, IntegerVector cardinalities,
                                    int n_rows, int n_groups) {
  const int n_cols = static_cast<int>(query_cols.size());
  if (key_cols.size() != n_cols || cardinalities.size() != n_cols)
    stop("internal: mismatched group matching column counts");
  IntegerVector out(no_init(n_rows));
  if (n_rows <= 0)
    return out;
  std::vector<IntegerVector> q_keep(static_cast<std::size_t>(n_cols));
  std::vector<IntegerVector> k_keep(static_cast<std::size_t>(n_cols));
  std::vector<const int*> q_ptrs(static_cast<std::size_t>(n_cols));
  std::vector<const int*> k_ptrs(static_cast<std::size_t>(n_cols));
  for (int c = 0; c < n_cols; ++c) {
    q_keep[static_cast<std::size_t>(c)] = as<IntegerVector>(query_cols[c]);
    k_keep[static_cast<std::size_t>(c)] = as<IntegerVector>(key_cols[c]);
    if (q_keep[static_cast<std::size_t>(c)].size() != n_rows)
      stop("internal: query column length mismatch");
    if (k_keep[static_cast<std::size_t>(c)].size() != n_groups)
      stop("internal: key column length mismatch");
    q_ptrs[static_cast<std::size_t>(c)] = q_keep[static_cast<std::size_t>(c)].begin();
    k_ptrs[static_cast<std::size_t>(c)] = k_keep[static_cast<std::size_t>(c)].begin();
  }
  SM_R_ERRORS(tbl::match_group_tuples(q_ptrs.data(), n_cols, n_rows, k_ptrs.data(), n_groups,
                                      cardinalities.begin(), out.begin());)
  return out;
}

// Direct evaluation for predict.sm_table(): evaluates n rows in C++ using the
// exact same packed buffer and interpolation engine as solve_model().
// [[Rcpp::export(.sm_table_eval, rng = false)]]
NumericVector sm_table_eval(NumericVector par, SEXP group_id, SEXP t_val, SEXP d_val, SEXP t_off,
                            int n_pts, int threads) {
  if (n_pts < 0)
    stop("internal: negative evaluation length");
  NumericVector out(no_init(n_pts));
  if (n_pts == 0)
    return out;
  const int* g_ptr = nullptr;
  const double* t_ptr = nullptr;
  const double* d_ptr = nullptr;
  const double* off_ptr = nullptr;
  IntegerVector g_vec;
  NumericVector t_vec;
  NumericVector d_vec;
  NumericVector off_vec;
  if (!Rf_isNull(group_id)) {
    g_vec = as<IntegerVector>(group_id);
    if (g_vec.size() != n_pts)
      stop("internal: group_id length mismatch");
    g_ptr = g_vec.begin();
  }
  if (!Rf_isNull(t_val)) {
    t_vec = as<NumericVector>(t_val);
    if (t_vec.size() != n_pts)
      stop("internal: t_val length mismatch");
    t_ptr = t_vec.begin();
  }
  if (!Rf_isNull(d_val)) {
    d_vec = as<NumericVector>(d_val);
    if (d_vec.size() != n_pts)
      stop("internal: d_val length mismatch");
    d_ptr = d_vec.begin();
  }
  if (!Rf_isNull(t_off)) {
    off_vec = as<NumericVector>(t_off);
    if (off_vec.size() != n_pts)
      stop("internal: t_off length mismatch");
    off_ptr = off_vec.begin();
  }
  SM_R_ERRORS(tbl::eval_direct(par.begin(), static_cast<std::size_t>(par.size()), g_ptr, t_ptr,
                               d_ptr, off_ptr, static_cast<std::size_t>(n_pts), threads,
                               out.begin());)
  return out;
}
