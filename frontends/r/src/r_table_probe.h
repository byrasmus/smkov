#ifndef SMKOV_R_TABLE_PROBE_H
#define SMKOV_R_TABLE_PROBE_H

#include <Rcpp.h>
#include <smkov/table/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace smkov_r {

// Table inputs converted from R logicals are passed back to R as logicals.
inline int logical_from_input(double value) {
  return std::isnan(value) ? NA_LOGICAL : value != 0.0;
}

// The table point of a probe: `point` counts from `offset`, in rows of `cols`.
inline std::size_t probe_point(std::size_t offset, int point) {
  return offset + static_cast<std::size_t>(point);
}

// One argument of the reference call: the value itself, or `count` samples.
inline SEXP probe_argument(const smkov::table::IrInput& input, bool logical, std::size_t cols,
                           std::size_t offset, const int* points, int count) {
  if (input.len == 1) {
    return logical ? Rf_ScalarLogical(logical_from_input(input.v[0])) : Rf_ScalarReal(input.v[0]);
  }
  const auto value = [&](int i) {
    return input.v[smkov::table::ir_input_index(input.axes, probe_point(offset, points[i]), cols)];
  };
  SEXP sample = Rf_allocVector(logical ? LGLSXP : REALSXP, count);
  if (logical) {
    int* out = LOGICAL(sample);
    for (int i = 0; i < count; ++i) {
      out[i] = logical_from_input(value(i));
    }
  } else {
    double* out = REAL(sample);
    for (int i = 0; i < count; ++i) {
      out[i] = value(i);
    }
  }
  return sample;
}

// Compare the table `out` with the R function `fn` at the sampled points of a
// block that starts at `offset`. The function takes the first `n_args` inputs.
// `evaluate` runs the call on the calling thread and returns nullptr when an
// error in the function counts as a disagreement.
template <class Evaluate>
bool table_agrees(SEXP fn, const std::vector<smkov::table::IrInput>& inputs,
                  const std::vector<char>& logical, std::size_t n_args, std::size_t cols,
                  const double* out, std::size_t out_len, std::size_t offset, const int* points,
                  int count, Evaluate evaluate) {
  n_args = std::min(n_args, inputs.size());
  Rcpp::Shield<SEXP> args(Rf_allocList(static_cast<int>(n_args)));
  Rcpp::Shield<SEXP> call(Rf_lcons(fn, args));
  SEXP arg = args;
  for (std::size_t j = 0; j < n_args; ++j, arg = CDR(arg)) {
    SETCAR(arg, probe_argument(inputs[j], logical[j] != 0, cols, offset, points, count));
  }
  SEXP result = evaluate(static_cast<SEXP>(call));
  if (result == nullptr) {
    return false;
  }
  Rcpp::Shield<SEXP> reference(result);
  const bool is_logical = TYPEOF(reference) == LGLSXP;
  const R_xlen_t size = Rf_xlength(reference);
  if ((!is_logical && TYPEOF(reference) != REALSXP) ||
      Rf_getAttrib(reference, R_DimSymbol) != R_NilValue || (size != 1 && size != count)) {
    return false;
  }
  for (int i = 0; i < count; ++i) {
    const int j = size == 1 ? 0 : i;
    const double expected = !is_logical ? REAL(reference)[j]
                            : LOGICAL(reference)[j] == NA_LOGICAL
                                ? NA_REAL
                                : static_cast<double>(LOGICAL(reference)[j]);
    const double actual = out[out_len == 1 ? 0 : probe_point(offset, points[i])];
    if (!smkov::table::probe_values_agree(expected, actual)) {
      return false;
    }
  }
  return true;
}

}  // namespace smkov_r

#endif  // SMKOV_R_TABLE_PROBE_H
