// R binding of the engine's planning (smkov/plan.h, smkov/model.h): the
// grid, probability records, reachability, the state space and the plan of
// a model by name. R/solve.R, R/model.R and R/state_space.R turn R objects
// into the names, integers and doubles these take; indices are zero-based
// here and one-based in R.

#include <Rcpp.h>
#include <smkov/cpu/aggregate.h>
#include <smkov/model/model.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "r_errors.h"

using namespace Rcpp;
namespace plan = smkov::plan;

namespace {

plan::Limit limit_from_r(SEXP x) {
  plan::Limit out;
  if (!Rf_isNull(x)) {
    out.set = true;
    out.value = as<double>(x);
  }
  return out;
}

SEXP limit_value(const plan::Limit& l) {
  return l.set ? wrap(l.value) : R_NilValue;
}

std::vector<int> indices(const IntegerVector& x) {
  return std::vector<int>(x.begin(), x.end());
}

std::vector<plan::InitialMassColumn<const double>> mass_columns(const List& masses) {
  std::vector<plan::InitialMassColumn<const double>> columns;
  columns.reserve(static_cast<std::size_t>(masses.size()));
  for (R_xlen_t state = 0; state < masses.size(); ++state) {
    const SEXP column = masses[state];
    if (TYPEOF(column) != REALSXP)
      stop("internal: initial masses must be doubles");
    columns.push_back({REAL(column), static_cast<std::size_t>(XLENGTH(column))});
  }
  return columns;
}

}  // namespace

// Normalise into binding-owned columns, borrowing the original mass vectors.
// [[Rcpp::export(.sm_normalise_masses, rng = false)]]
List sm_normalise_masses(List masses) {
  const auto inputs = mass_columns(masses);
  std::vector<plan::InitialMassColumn<double>> outputs;
  outputs.reserve(inputs.size());
  std::size_t individuals = 0;
  for (const auto& column : inputs)
    individuals = std::max(individuals, column.length);
  List result(masses.size());
  for (R_xlen_t state = 0; state < masses.size(); ++state) {
    NumericVector column(static_cast<R_xlen_t>(individuals));
    outputs.push_back({REAL(column), individuals});
    result[state] = column;
  }
  SM_R_ERRORS(plan::normalise_initial_masses(inputs, outputs, individuals);)
  return result;
}

// Validate and convert a positive `record_interval` into exact step count.
// [[Rcpp::export(.sm_resolve_record_every, rng = false)]]
int sm_resolve_record_every(int steps_per_unit, double record_interval) {
  int out = 1;
  SM_R_ERRORS(out = plan::resolve_record_every(steps_per_unit, record_interval);)
  return out;
}

// Validate scalar or per-individual horizons into integer step counts.
// [[Rcpp::export(.sm_resolve_horizons, rng = false)]]
IntegerVector sm_resolve_horizons(NumericVector horizons, int steps_per_unit, int n) {
  if (n < 1) {
    stop("internal: horizon resolution needs at least one individual");
  }
  std::vector<int> out;
  SM_R_ERRORS(out = plan::resolve_horizons(horizons.begin(),
                                           static_cast<std::size_t>(horizons.size()),
                                           steps_per_unit, static_cast<std::size_t>(n));)
  return wrap(out);
}

// The grid of a solve (smkov::plan::make_grid); limits are NULL or a number.
// [[Rcpp::export(.sm_grid, rng = false)]]
List sm_grid(int horizon, int steps_per_unit, int record_every, SEXP probability_limit,
             SEXP intensity_limit, SEXP payment_limit, int steps = 0,
             bool allow_partial_record = false, bool materialize = true) {
  plan::GridInput in;
  in.horizon = horizon;
  in.steps_per_unit = steps_per_unit;
  in.record_every = record_every;
  in.probability = limit_from_r(probability_limit);
  in.intensity = limit_from_r(intensity_limit);
  in.payment = limit_from_r(payment_limit);
  in.steps = steps;
  in.allow_partial_record = allow_partial_record;
  plan::Grid g;
  SM_R_ERRORS(g = materialize ? plan::make_grid(in) : plan::describe_grid(in);)
  return List::create(_["N"] = g.N, _["h"] = g.h, _["Kr"] = g.Kr, _["Wt"] = g.Wt,
                      _["has_tail"] = g.has_tail, _["P"] = limit_value(g.probability),
                      _["Lint"] = limit_value(g.intensity), _["Lpay"] = limit_value(g.payment),
                      _["t_left"] = wrap(g.t_left), _["t_mid"] = wrap(g.t_mid),
                      _["d_mid_haz"] = wrap(g.d_mid_haz), _["d_mid_pay"] = wrap(g.d_mid_pay),
                      _["d_left_pay"] = wrap(g.d_left_pay), _["d_inflow"] = g.d_inflow,
                      _["record_every"] = g.record_every);
}

// Recording intervals covering `n_steps` steps (smkov::plan::recording_intervals()).
// [[Rcpp::export(.sm_recording_intervals, rng = false)]]
int sm_recording_intervals(int n_steps, int record_every) {
  int intervals = 0;
  SM_R_ERRORS(intervals = plan::recording_intervals(n_steps, record_every);)
  return intervals;
}

// States reachable from `start` (zero-based), as a logical vector.
// [[Rcpp::export(.sm_reachable, rng = false)]]
LogicalVector sm_reachable(int S, IntegerVector from, IntegerVector to, IntegerVector start) {
  std::vector<char> seen;
  SM_R_ERRORS(seen = plan::reachable(S, indices(from), indices(to), indices(start));)
  return LogicalVector(seen.begin(), seen.end());
}

// list(states, transitions), zero-based (smkov::plan::reduce).
// [[Rcpp::export(.sm_reduce, rng = false)]]
List sm_reduce(int S, IntegerVector from, IntegerVector to, IntegerVector start) {
  plan::Reduction r;
  SM_R_ERRORS(r = plan::reduce(S, indices(from), indices(to), indices(start));)
  return List::create(_["states"] = wrap(r.states), _["transitions"] = wrap(r.transitions));
}

// [[Rcpp::export(.sm_indexed_initial_mass, rng = false)]]
NumericVector sm_indexed_initial_mass(IntegerVector positions, int state) {
  NumericVector mass(no_init(positions.size()));
  plan::write_indexed_initial_mass(INTEGER(positions), static_cast<std::size_t>(positions.size()),
                                   state, REAL(mass));
  return mass;
}

// A checked state space with transition endpoints in state order, one-based.
// [[Rcpp::export(.sm_state_space, rng = false)]]
List sm_state_space(std::vector<std::string> states, std::vector<std::string> from,
                    std::vector<std::string> to) {
  smkov::model::StateSpace ss;
  if (from.size() != to.size())
    stop("Transition endpoints must have the same length.");
  std::vector<smkov::model::Transition> transitions;
  transitions.reserve(from.size());
  for (std::size_t i = 0; i < from.size(); ++i)
    transitions.push_back({from[i], to[i]});
  SM_R_ERRORS(ss = smkov::model::make_state_space(states, transitions);)
  IntegerVector f(ss.from.size()), t(ss.to.size());
  for (std::size_t i = 0; i < ss.from.size(); ++i) {
    f[i] = ss.from[i] + 1;
    t[i] = ss.to[i] + 1;
  }
  return List::create(_["from"] = f, _["to"] = t);
}

// Sum an array along axis 2 (individuals, 1-based), or sum a numeric vector
// into a length-1 numeric vector, with optional weights and NA-as-zero handling.
// [[Rcpp::export(.sm_sum_individuals, rng = false)]]
SEXP sm_sum_individuals(SEXP x, SEXP weights = R_NilValue, bool na_as_zero = false) {
  if (TYPEOF(x) != REALSXP)
    stop("internal: expected a double vector or array");
  // Read-only: REAL() on an ALTREP wrapper (a labelled result array) would
  // first copy the whole array to make it writable.
  const double* x_ptr = REAL_RO(x);
  const double* w_ptr = nullptr;
  std::size_t w_len = 0;
  NumericVector w_hold;
  if (!Rf_isNull(weights)) {
    w_hold = as<NumericVector>(weights);
    w_ptr = w_hold.begin();
    w_len = static_cast<std::size_t>(w_hold.size());
  }
  SEXP dim_sexp = Rf_getAttrib(x, R_DimSymbol);
  if (Rf_isNull(dim_sexp)) {
    double acc = 0.0;
    SM_R_ERRORS(smkov::aggregate::sum_individuals_weighted_cm(x_ptr, 1,
                                                              static_cast<std::size_t>(XLENGTH(x)),
                                                              1, w_ptr, w_len, na_as_zero, &acc);)
    return NumericVector::create(acc);
  }
  IntegerVector dims(dim_sexp);
  if (dims.size() < 2)
    stop("internal: expected at least 2 dimensions");
  for (int i = 0; i < dims.size(); ++i) {
    if (dims[i] == NA_INTEGER || dims[i] < 0)
      stop("internal: array dimensions must be non-negative");
  }
  const std::size_t max_len = static_cast<std::size_t>(R_XLEN_T_MAX);
  const std::size_t d0 = static_cast<std::size_t>(dims[0]);
  const std::size_t B = static_cast<std::size_t>(dims[1]);
  std::size_t d_rest = 1;
  SM_R_ERRORS({
    for (int i = 2; i < dims.size(); ++i) {
      d_rest = smkov::detail::checked_size_product(d_rest, static_cast<std::size_t>(dims[i]),
                                                   max_len, "internal: array extent overflows");
    }
  })
  std::size_t out_len = 0;
  SM_R_ERRORS(out_len = smkov::detail::checked_size_product(d0, d_rest, max_len,
                                                            "internal: summed output overflows");)
  IntegerVector out_dims = clone(dims);
  out_dims[1] = 1;
  NumericVector out(static_cast<R_xlen_t>(out_len));
  SM_R_ERRORS(smkov::aggregate::sum_individuals_weighted_cm(x_ptr, d0, B, d_rest, w_ptr, w_len,
                                                            na_as_zero, out.begin());)
  out.attr("dim") = out_dims;
  SEXP dn_sexp = Rf_getAttrib(x, R_DimNamesSymbol);
  if (!Rf_isNull(dn_sexp)) {
    List dn = clone(List(dn_sexp));
    dn[1] = R_NilValue;
    out.attr("dimnames") = dn;
  }
  return out;
}

// Concatenate a list of column-major arrays of shape [d0, B_p, ...] along axis 2 (individuals).
// [[Rcpp::export(.sm_concat_individuals, rng = false)]]
SEXP sm_concat_individuals(List parts, int threads) {
  if (threads < 1)
    stop("internal: thread count must be positive");
  const std::size_t n_parts = static_cast<std::size_t>(parts.size());
  if (n_parts == 0)
    stop("internal: empty batch list");
  if (n_parts == 1)
    return parts[0];
  SEXP first = parts[0];
  SEXP dim_sexp = Rf_getAttrib(first, R_DimSymbol);
  if (Rf_isNull(dim_sexp))
    stop("internal: expected array with dim attribute");
  IntegerVector dims(dim_sexp);
  if (dims.size() < 2)
    stop("internal: expected at least 2 dimensions");
  for (int i = 0; i < dims.size(); ++i) {
    if (dims[i] == NA_INTEGER || dims[i] < 0)
      stop("internal: batch part dimensions must be non-negative");
  }
  const std::size_t max_len = static_cast<std::size_t>(R_XLEN_T_MAX);
  const std::size_t d0 = static_cast<std::size_t>(dims[0]);
  std::size_t d_rest = 1;
  SM_R_ERRORS({
    for (int i = 2; i < dims.size(); ++i) {
      d_rest = smkov::detail::checked_size_product(d_rest, static_cast<std::size_t>(dims[i]),
                                                   max_len, "internal: batch extent overflows");
    }
  })

  std::vector<const double*> ptrs(n_parts);
  std::vector<std::size_t> counts(n_parts);
  std::size_t total_B = 0;
  for (std::size_t p = 0; p < n_parts; ++p) {
    SEXP cur = parts[static_cast<R_xlen_t>(p)];
    if (TYPEOF(cur) != REALSXP)
      stop("internal: batch part must be numeric");
    SEXP cur_dim_sexp = Rf_getAttrib(cur, R_DimSymbol);
    if (Rf_isNull(cur_dim_sexp) || Rf_length(cur_dim_sexp) != dims.size())
      stop("internal: batch part rank mismatch");
    const int* cd = INTEGER(cur_dim_sexp);
    if (cd[0] == NA_INTEGER || cd[0] < 0 || cd[1] == NA_INTEGER || cd[1] < 0)
      stop("internal: batch part dimensions must be non-negative");
    if (static_cast<std::size_t>(cd[0]) != d0)
      stop("internal: batch part leading dimension mismatch");
    for (int i = 2; i < dims.size(); ++i) {
      if (cd[i] != dims[i])
        stop("internal: batch part trailing dimension mismatch");
    }
    // read-only: REAL() would materialise a copy of an ALTREP wrapper
    ptrs[p] = REAL_RO(cur);
    counts[p] = static_cast<std::size_t>(cd[1]);
    if (counts[p] > static_cast<std::size_t>(std::numeric_limits<int>::max()) - total_B)
      stop("internal: combined individual count exceeds integer limit");
    total_B += counts[p];
  }
  std::size_t out_len = 0;
  SM_R_ERRORS({
    const std::size_t lead = smkov::detail::checked_size_product(
        d0, total_B, max_len, "internal: concatenated output overflows");
    out_len = smkov::detail::checked_size_product(lead, d_rest, max_len,
                                                  "internal: concatenated output overflows");
  })
  IntegerVector out_dims = clone(dims);
  out_dims[1] = static_cast<int>(total_B);
  // Uninitialised: the parts cover every element, and zero-filling first would
  // take the page faults of the whole output on this thread alone.
  SEXP out = PROTECT(Rf_allocVector(REALSXP, static_cast<R_xlen_t>(out_len)));
  smkov::aggregate::concat_individuals_cm(ptrs.data(), counts.data(), n_parts, d0, d_rest,
                                          REAL(out), threads);
  Rf_setAttrib(out, R_DimSymbol, out_dims);
  UNPROTECT(1);
  return out;
}

// The key columns of a streamed view frame (smkov/view_frame.h) over the
// recording `times` (one more than the intervals): list(id, from, to). `id`
// is 1, 2, ... or, when `ids` holds one name per individual, those names.
// The value columns are the leaves themselves, so only the keys are written.
// [[Rcpp::export(.sm_view_frame_keys, rng = false)]]
List sm_view_frame_keys(NumericVector times, int individuals, SEXP ids) {
  namespace view_frame = smkov::view_frame;
  const R_xlen_t time_count = times.size();
  if (time_count < 2 || time_count - 1 > std::numeric_limits<int>::max())
    stop("internal: a streamed view frame needs at least two recording times");
  const bool named = !Rf_isNull(ids);
  if (named && (TYPEOF(ids) != STRSXP || XLENGTH(ids) != individuals))
    stop("internal: view frame ids must be one name per individual");
  const int intervals = static_cast<int>(time_count - 1);
  // A data frame's row names hold the row count as an int.
  const std::size_t max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::size_t rows = 0;
  SM_R_ERRORS(rows = view_frame::streamed_rows(intervals, individuals, max_rows);)
  const R_xlen_t n = static_cast<R_xlen_t>(rows);
  SEXP id = PROTECT(Rf_allocVector(named ? STRSXP : INTSXP, n));
  SEXP from = PROTECT(Rf_allocVector(REALSXP, n));
  SEXP to = PROTECT(Rf_allocVector(REALSXP, n));
  if (named) {
    view_frame::fill_streamed_keys(
        intervals, individuals, times.begin(),
        [&](std::size_t row, int b) {
          SET_STRING_ELT(id, static_cast<R_xlen_t>(row), STRING_ELT(ids, b));
        },
        REAL(from), REAL(to));
  } else {
    int* id_out = INTEGER(id);
    view_frame::fill_streamed_keys(
        intervals, individuals, times.begin(),
        [id_out](std::size_t row, int b) { id_out[row] = b + 1; }, REAL(from), REAL(to));
  }
  List out = List::create(_["id"] = id, _["from"] = from, _["to"] = to);
  UNPROTECT(3);
  return out;
}
