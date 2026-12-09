// R binding of cashflow view frames (smkov/view_frame.h): selects interval
// windows and individual subsets directly from column-major leaf arrays in C++
// without materializing intermediate R tables.

#include <Rcpp.h>
#include <smkov/model/view_frame.h>

#include <cstring>
#include <limits>
#include <vector>

#include "r_errors.h"

using namespace Rcpp;
namespace view_frame = smkov::view_frame;

namespace {

const double* recorded_leaf(SEXP x, std::size_t size) {
  if (TYPEOF(x) != REALSXP || static_cast<std::size_t>(XLENGTH(x)) != size)
    stop("internal: a recorded cashflow leaf has the wrong type or size");
  return REAL_RO(x);
}

std::vector<std::size_t> one_based_individuals(const IntegerVector& input) {
  std::vector<std::size_t> out;
  out.reserve(static_cast<std::size_t>(input.size()));
  for (int value : input) {
    if (value == NA_INTEGER || value < 1)
      stop("internal: cashflow frame individual indices are one-based");
    out.push_back(static_cast<std::size_t>(value) - 1);
  }
  return out;
}

bool opt_double(SEXP x, double& out) {
  if (Rf_isNull(x))
    return false;
  out = as<double>(x);
  return true;
}

}  // namespace

// Validate `from` and `to` bounds against recording `times` and return the
// one-based inclusive interval bounds [begin, end] (end < begin when empty).
// [[Rcpp::export(.sm_view_window, rng = false)]]
IntegerVector sm_view_window(NumericVector times, SEXP from, SEXP to, double steps_per_unit) {
  double from_val = 0.0;
  double to_val = 0.0;
  const bool has_from = opt_double(from, from_val);
  const bool has_to = opt_double(to, to_val);
  view_frame::IntervalWindow win;
  SM_R_ERRORS(win = view_frame::select_intervals(times.begin(),
                                                 static_cast<std::size_t>(times.size()), has_from,
                                                 from_val, has_to, to_val, steps_per_unit);)
  return IntegerVector::create(static_cast<int>(win.begin) + 1, static_cast<int>(win.end));
}

// Filtered wide view frame (for view_table() and view_*(as_df = TRUE)): writes
// selected keys and slices every leaf directly in C++.
// [[Rcpp::export(.sm_view_frame_slice, rng = false)]]
List sm_view_frame_slice(NumericVector times, int individuals, SEXP ids, bool with_id, List leaves,
                         bool streamed, SEXP from, SEXP to, IntegerVector individuals_sel,
                         double steps_per_unit) {
  if (individuals < 0)
    stop("internal: negative number of individuals");
  const bool named = !Rf_isNull(ids);
  if (named && (TYPEOF(ids) != STRSXP || XLENGTH(ids) != individuals))
    stop("internal: view frame ids must be one name per individual");
  const std::vector<std::size_t> sel = one_based_individuals(individuals_sel);
  const std::size_t total_b = static_cast<std::size_t>(individuals);
  const std::size_t n_b = sel.empty() ? total_b : sel.size();
  const std::size_t max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  CharacterVector leaf_names = leaves.names();
  const R_xlen_t n_leaves = leaves.size();

  if (!streamed) {
    const R_xlen_t n = static_cast<R_xlen_t>(n_b);
    const R_xlen_t n_cols = (with_id ? 1 : 0) + n_leaves;
    List out(n_cols);
    CharacterVector col_names(n_cols);
    R_xlen_t ci = 0;
    if (with_id) {
      SEXP id = PROTECT(Rf_allocVector(named ? STRSXP : INTSXP, n));
      if (named) {
        for (std::size_t ib = 0; ib < n_b; ++ib) {
          const std::size_t b = sel.empty() ? ib : sel[ib];
          SET_STRING_ELT(id, static_cast<R_xlen_t>(ib), STRING_ELT(ids, static_cast<R_xlen_t>(b)));
        }
      } else {
        int* id_out = INTEGER(id);
        for (std::size_t ib = 0; ib < n_b; ++ib) {
          const std::size_t b = sel.empty() ? ib : sel[ib];
          id_out[ib] = static_cast<int>(b) + 1;
        }
      }
      out[ci] = id;
      col_names[ci] = "id";
      ++ci;
      UNPROTECT(1);
    }
    for (R_xlen_t l = 0; l < n_leaves; ++l, ++ci) {
      const double* src = recorded_leaf(leaves[l], total_b);
      NumericVector dst(no_init(n));
      if (sel.empty()) {
        if (n_b > 0)
          std::memcpy(dst.begin(), src, n_b * sizeof(double));
      } else {
        SM_R_ERRORS(view_frame::copy_selected_cumulated_leaf(src, total_b, sel.data(), sel.size(),
                                                             dst.begin());)
      }
      out[ci] = dst;
      col_names[ci] = leaf_names[l];
    }
    out.attr("names") = col_names;
    return out;
  }

  double from_val = 0.0;
  double to_val = 0.0;
  const bool has_from = opt_double(from, from_val);
  const bool has_to = opt_double(to, to_val);
  const std::size_t time_count = static_cast<std::size_t>(times.size());
  if (time_count < 2)
    stop("internal: a streamed view frame needs at least two recording times");
  const std::size_t total_intervals = time_count - 1;
  view_frame::IntervalWindow win;
  std::size_t rows = 0;
  SM_R_ERRORS(win = view_frame::select_intervals(times.begin(), time_count, has_from, from_val,
                                                 has_to, to_val, steps_per_unit);
              rows = view_frame::selected_streamed_rows(win.count(), n_b, max_rows);)
  const R_xlen_t n = static_cast<R_xlen_t>(rows);
  const R_xlen_t n_keys = with_id ? 3 : 2;
  const R_xlen_t n_cols = n_keys + n_leaves;
  List out(n_cols);
  CharacterVector col_names(n_cols);

  NumericVector from_col(no_init(n));
  NumericVector to_col(no_init(n));
  RObject id_col;
  int* id_int = nullptr;
  if (with_id) {
    id_col = Rf_allocVector(named ? STRSXP : INTSXP, n);
    if (!named)
      id_int = INTEGER(id_col);
  }
  SM_R_ERRORS(view_frame::fill_selected_streamed_keys(
                  win, times.begin(), total_b, sel.data(), sel.size(),
                  [&](std::size_t row, std::size_t b) {
                    if (!with_id)
                      return;
                    if (named)
                      SET_STRING_ELT(id_col, static_cast<R_xlen_t>(row),
                                     STRING_ELT(ids, static_cast<R_xlen_t>(b)));
                    else
                      id_int[row] = static_cast<int>(b) + 1;
                  },
                  from_col.begin(), to_col.begin());)
  R_xlen_t ci = 0;
  if (with_id) {
    out[ci] = id_col;
    col_names[ci] = "id";
    ++ci;
  }
  out[ci] = from_col;
  col_names[ci] = "from";
  ++ci;
  out[ci] = to_col;
  col_names[ci] = "to";
  ++ci;
  for (R_xlen_t l = 0; l < n_leaves; ++l, ++ci) {
    const double* src = recorded_leaf(leaves[l], total_intervals * total_b);
    NumericVector dst(no_init(n));
    SM_R_ERRORS(view_frame::copy_selected_streamed_leaf(src, total_intervals, win, total_b,
                                                        sel.data(), sel.size(), dst.begin());)
    out[ci] = dst;
    col_names[ci] = leaf_names[l];
  }
  out.attr("names") = col_names;
  return out;
}

// Long cashflow table for as.data.frame(res, what = "cashflows", ...) in one
// C++ pass over the selected leaves, interval window, and individuals.
// [[Rcpp::export(.sm_cashflow_frame, rng = false)]]
List sm_cashflow_frame(NumericVector times, NumericVector horizons, int individuals, SEXP ids,
                       List leaves, CharacterVector leaf_views, CharacterVector leaf_components,
                       LogicalVector leaf_streamed, SEXP weights, bool portfolio, SEXP from,
                       SEXP to, IntegerVector individuals_sel, double steps_per_unit) {
  if (individuals < 0)
    stop("internal: negative number of individuals");
  const R_xlen_t n_leaves = leaves.size();
  if (leaf_views.size() != n_leaves || leaf_components.size() != n_leaves ||
      leaf_streamed.size() != n_leaves)
    stop("internal: cashflow leaf metadata length mismatch");
  const bool named = !Rf_isNull(ids);
  if (named && (TYPEOF(ids) != STRSXP || XLENGTH(ids) != individuals))
    stop("internal: cashflow frame ids must be one name per individual");

  view_frame::CashflowSelection sel;
  sel.times = times.begin();
  sel.time_count = static_cast<std::size_t>(times.size());
  sel.horizons = horizons.begin();
  sel.horizon_count = static_cast<std::size_t>(horizons.size());
  sel.individuals = static_cast<std::size_t>(individuals);
  sel.portfolio = portfolio;
  sel.has_from = opt_double(from, sel.from_val);
  sel.has_to = opt_double(to, sel.to_val);
  sel.steps_per_unit = steps_per_unit;
  sel.individuals_sel = one_based_individuals(individuals_sel);

  NumericVector w_hold;
  if (!Rf_isNull(weights)) {
    w_hold = as<NumericVector>(weights);
    sel.weights = w_hold.begin();
    sel.weight_count = static_cast<std::size_t>(w_hold.size());
  }

  const double scale =
      view_frame::detail::infer_scale(sel.times, sel.time_count, sel.steps_per_unit);
  SM_R_ERRORS(
      view_frame::detail::check_bounds(sel.has_from, sel.from_val, sel.has_to, sel.to_val, scale);
      view_frame::detail::check_individuals(sel.individuals_sel.data(), sel.individuals_sel.size(),
                                            sel.individuals);)
  view_frame::IntervalWindow win{0, 0};
  if (sel.time_count >= 2) {
    SM_R_ERRORS(win = view_frame::select_intervals(sel.times, sel.time_count, sel.has_from,
                                                   sel.from_val, sel.has_to, sel.to_val,
                                                   sel.steps_per_unit);)
  }

  const std::size_t max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::vector<const double*> ptrs(static_cast<std::size_t>(n_leaves), nullptr);
  std::size_t total_rows = 0;
  const std::size_t total_intervals = sel.time_count > 0 ? sel.time_count - 1 : 0;
  for (R_xlen_t l = 0; l < n_leaves; ++l) {
    const bool streamed = leaf_streamed[l] != 0;
    const std::size_t expected = streamed ? total_intervals * sel.individuals : sel.individuals;
    ptrs[static_cast<std::size_t>(l)] = recorded_leaf(leaves[l], expected);
    std::size_t add = 0;
    SM_R_ERRORS(add = view_frame::cashflow_leaf_rows(sel, streamed, win, scale, max_rows);)
    if (add > max_rows - total_rows)
      stop("A cashflow table has more rows than a column can hold; select fewer rows.");
    total_rows += add;
  }

  const R_xlen_t n = static_cast<R_xlen_t>(total_rows);
  CharacterVector view_col(n);
  CharacterVector comp_col(n);
  NumericVector from_col(no_init(n));
  NumericVector to_col(no_init(n));
  NumericVector val_col(no_init(n));
  RObject id_col;
  int* id_int = nullptr;
  if (!portfolio) {
    id_col = Rf_allocVector(named ? STRSXP : INTSXP, n);
    if (!named)
      id_int = INTEGER(id_col);
  }

  std::size_t offset = 0;
  for (R_xlen_t l = 0; l < n_leaves; ++l) {
    const bool streamed = leaf_streamed[l] != 0;
    SEXP v_str = STRING_ELT(leaf_views, l);
    SEXP c_str = STRING_ELT(leaf_components, l);
    SM_R_ERRORS(offset = view_frame::fill_cashflow_leaf(
                    sel, ptrs[static_cast<std::size_t>(l)], streamed, win, scale, offset,
                    from_col.begin(), to_col.begin(), val_col.begin(),
                    [&](std::size_t row, std::size_t b) {
                      const R_xlen_t r = static_cast<R_xlen_t>(row);
                      SET_STRING_ELT(view_col, r, v_str);
                      SET_STRING_ELT(comp_col, r, c_str);
                      if (!portfolio) {
                        if (named)
                          SET_STRING_ELT(id_col, r, STRING_ELT(ids, static_cast<R_xlen_t>(b)));
                        else
                          id_int[row] = static_cast<int>(b) + 1;
                      }
                    });)
  }

  if (portfolio) {
    return List::create(_["view"] = view_col, _["component"] = comp_col, _["from"] = from_col,
                        _["to"] = to_col, _["value"] = val_col);
  }
  return List::create(_["view"] = view_col, _["component"] = comp_col, _["from"] = from_col,
                      _["to"] = to_col, _["id"] = id_col, _["value"] = val_col);
}
