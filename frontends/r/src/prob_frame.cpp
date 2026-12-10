// R binding of probability frames (smkov/prob_frame.h): borrows the recorded
// arrays and writes data frame columns directly in C++, covering both
// duration-level tables (prob_density, prob_point_mass, prob_tail, prob_full)
// and state-level tables (prob_state, prob_density_marginal, prob_components,
// and as.data.frame.sm_result()).

#include <Rcpp.h>
#include <smkov/model/prob_frame.h>

#include <limits>
#include <vector>

#include "r_errors.h"

using namespace Rcpp;
namespace prob_frame = smkov::prob_frame;

namespace {

// The values of a recorded array, which must hold `size` doubles. Read-only:
// REAL() would first copy an ALTREP wrapper such as a labelled result array.
const double* recorded(SEXP x, std::size_t size) {
  if (TYPEOF(x) != REALSXP || static_cast<std::size_t>(XLENGTH(x)) != size)
    stop("internal: a recorded probability array has the wrong type or size");
  return REAL_RO(x);
}

std::vector<std::size_t> one_based_indices(const IntegerVector& input, const char* what) {
  std::vector<std::size_t> out;
  out.reserve(static_cast<std::size_t>(input.size()));
  for (int value : input) {
    if (value == NA_INTEGER || value < 1)
      stop("internal: probability frame %s indices are one-based", what);
    out.push_back(static_cast<std::size_t>(value) - 1);
  }
  return out;
}

}  // namespace

// list(rows, time): the one-based recordings at the times in `wanted` (every
// recording when it is empty), and every recording time as a table reports it.
// Pass `steps_per_unit <= 0` to infer the grid scale from `times`.
// [[Rcpp::export(.sm_prob_recordings, rng = false)]]
List sm_prob_recordings(NumericVector times, NumericVector wanted, double steps_per_unit) {
  const std::size_t n_times = static_cast<std::size_t>(times.size());
  const double scale = steps_per_unit > 0.0
                           ? steps_per_unit
                           : prob_frame::infer_steps_per_unit(times.begin(), n_times);
  std::vector<std::size_t> found;
  SM_R_ERRORS(found = prob_frame::recordings_at(times.begin(), n_times, wanted.begin(),
                                                static_cast<std::size_t>(wanted.size()), scale);)
  IntegerVector rows(static_cast<R_xlen_t>(found.size()));
  for (std::size_t i = 0; i < found.size(); ++i)
    rows[static_cast<R_xlen_t>(i)] = static_cast<int>(found[i]) + 1;
  NumericVector exact(times.size());
  for (R_xlen_t r = 0; r < times.size(); ++r)
    exact[r] = prob_frame::grid_time(times[r], scale);
  return List::create(_["rows"] = rows, _["time"] = exact);
}

// list(id, time, duration, state, probability) over the recording `times`.
// `density` (times x individuals x states x cells) and `tail` (times x
// individuals x states) may be NULL; `points` and `starts` hold one entry per
// state, NULL where the state has no point mass. `recordings`,
// `individuals_sel`, `states_sel` (all one-based) and `durations` select rows;
// an empty one selects all.
// [[Rcpp::export(.sm_prob_frame, rng = false)]]
List sm_prob_frame(NumericVector times, int individuals, CharacterVector states, SEXP ids,
                   bool with_id, double steps_per_unit, SEXP density, SEXP tail,
                   double tail_duration, List points, List starts, IntegerVector recordings,
                   NumericVector durations, IntegerVector individuals_sel,
                   IntegerVector states_sel) {
  prob_frame::Source source;
  source.times = static_cast<std::size_t>(times.size());
  if (individuals < 0)
    stop("internal: negative number of individuals");
  source.individuals = static_cast<std::size_t>(individuals);
  source.states = static_cast<std::size_t>(states.size());
  source.time = times.begin();
  source.steps_per_unit = steps_per_unit;
  source.tail_duration = tail_duration;
  const std::size_t max_len = static_cast<std::size_t>(R_XLEN_T_MAX);
  std::size_t time_ind = 0;
  std::size_t values = 0;
  SM_R_ERRORS({
    time_ind = smkov::detail::checked_size_product(source.times, source.individuals, max_len,
                                                   "internal: probability dimensions overflow");
    values = smkov::detail::checked_size_product(time_ind, source.states, max_len,
                                                 "internal: probability dimensions overflow");
  })
  if (!Rf_isNull(density)) {
    SEXP dims = Rf_getAttrib(density, R_DimSymbol);
    if (TYPEOF(dims) != INTSXP || Rf_length(dims) != 4)
      stop("internal: a density needs four dimensions");
    if (INTEGER(dims)[3] == NA_INTEGER || INTEGER(dims)[3] < 0)
      stop("internal: density cell count must be non-negative");
    source.cells = static_cast<std::size_t>(INTEGER(dims)[3]);
    std::size_t dens_values = 0;
    SM_R_ERRORS(dens_values = smkov::detail::checked_size_product(
                    values, source.cells, max_len, "internal: density dimensions overflow");)
    source.density = recorded(density, dens_values);
  }
  if (!Rf_isNull(tail))
    source.tail = recorded(tail, values);
  if (points.size() != 0) {
    if (points.size() != states.size() || starts.size() != states.size())
      stop("internal: point masses and starting durations must be given per state");
    source.point.assign(source.states, nullptr);
    source.start.assign(source.states, nullptr);
    source.start_count.assign(source.states, 0);
    for (R_xlen_t s = 0; s < points.size(); ++s) {
      SEXP point = points[s];
      if (Rf_isNull(point))
        continue;
      SEXP start = starts[s];
      const std::size_t count = static_cast<std::size_t>(Rf_xlength(start));
      source.point[s] = recorded(point, time_ind);
      source.start[s] = recorded(start, count);
      source.start_count[s] = count;
    }
  }
  source.recordings = one_based_indices(recordings, "recording");
  source.individuals_sel = one_based_indices(individuals_sel, "individual");
  source.states_sel = one_based_indices(states_sel, "state");
  source.durations.assign(durations.begin(), durations.end());
  const bool named = !Rf_isNull(ids);
  if (named && (TYPEOF(ids) != STRSXP || XLENGTH(ids) != individuals))
    stop("internal: probability frame ids must be one name per individual");

  const auto poll = [] { Rcpp::checkUserInterrupt(); };
  const std::size_t max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::size_t rows = 0;
  SM_R_ERRORS(rows = prob_frame::count_rows(source, max_rows, poll);)
  const R_xlen_t n = static_cast<R_xlen_t>(rows);
  NumericVector time(no_init(n));
  CharacterVector state(n);
  NumericVector duration(no_init(n));
  NumericVector probability(no_init(n));
  RObject id;
  if (with_id)
    id = Rf_allocVector(named ? STRSXP : INTSXP, n);
  R_xlen_t row = 0;
  SM_R_ERRORS(prob_frame::for_each_row(
                  source,
                  [&](std::size_t t, std::size_t b, std::size_t s, double d, double value) {
                    time[row] = source.time[t];
                    if (with_id) {
                      if (named)
                        SET_STRING_ELT(id, row, STRING_ELT(ids, static_cast<R_xlen_t>(b)));
                      else
                        INTEGER(id)[row] = static_cast<int>(b) + 1;
                    }
                    SET_STRING_ELT(state, row, STRING_ELT(states, static_cast<R_xlen_t>(s)));
                    duration[row] = d;
                    probability[row] = value;
                    ++row;
                  },
                  poll);)
  if (!with_id) {
    return List::create(_["time"] = time, _["duration"] = duration, _["state"] = state,
                        _["probability"] = probability);
  }
  return List::create(_["id"] = id, _["time"] = time, _["duration"] = duration, _["state"] = state,
                      _["probability"] = probability);
}

// State-level probability table (prob_state, prob_density_marginal,
// prob_components, and as.data.frame.sm_result()) directly in C++.
// [[Rcpp::export(.sm_state_frame, rng = false)]]
List sm_state_frame(NumericVector times, int individuals, CharacterVector states, SEXP ids,
                    bool with_id, SEXP values, List points, SEXP weights, bool portfolio,
                    IntegerVector recordings, IntegerVector individuals_sel,
                    IntegerVector states_sel, bool id_first) {
  if (individuals < 0)
    stop("internal: negative number of individuals");
  prob_frame::StateSource source;
  source.times = static_cast<std::size_t>(times.size());
  source.individuals = static_cast<std::size_t>(individuals);
  source.states = static_cast<std::size_t>(states.size());
  source.time = times.begin();
  const std::size_t max_len = static_cast<std::size_t>(R_XLEN_T_MAX);
  std::size_t time_ind = 0;
  std::size_t values_len = 0;
  SM_R_ERRORS({
    time_ind = smkov::detail::checked_size_product(source.times, source.individuals, max_len,
                                                   "internal: state frame dimensions overflow");
    values_len = smkov::detail::checked_size_product(time_ind, source.states, max_len,
                                                     "internal: state frame dimensions overflow");
  })
  source.values = recorded(values, values_len);
  const bool has_points = points.size() != 0;
  if (has_points) {
    if (points.size() != states.size())
      stop("internal: point masses must be given per state");
    source.point.assign(source.states, nullptr);
    for (R_xlen_t s = 0; s < points.size(); ++s) {
      SEXP pt = points[s];
      if (!Rf_isNull(pt))
        source.point[s] = recorded(pt, time_ind);
    }
  }
  NumericVector w_hold;
  if (!Rf_isNull(weights)) {
    w_hold = as<NumericVector>(weights);
    source.weights = w_hold.begin();
    source.weight_count = static_cast<std::size_t>(w_hold.size());
  }
  source.recordings = one_based_indices(recordings, "recording");
  source.individuals_sel = one_based_indices(individuals_sel, "individual");
  source.states_sel = one_based_indices(states_sel, "state");
  const bool named = !Rf_isNull(ids);
  if (named && (TYPEOF(ids) != STRSXP || XLENGTH(ids) != individuals))
    stop("internal: probability frame ids must be one name per individual");

  const std::size_t max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::size_t rows = 0;
  SM_R_ERRORS(rows = prob_frame::state_rows(source, portfolio, max_rows);)
  const R_xlen_t n = static_cast<R_xlen_t>(rows);
  NumericVector time(no_init(n));
  CharacterVector state(n);
  NumericVector value(no_init(n));
  if (portfolio) {
    SM_R_ERRORS(prob_frame::fill_portfolio_state_frame(
                    source,
                    [&](std::size_t r, std::size_t s) {
                      SET_STRING_ELT(state, static_cast<R_xlen_t>(r),
                                     STRING_ELT(states, static_cast<R_xlen_t>(s)));
                    },
                    time.begin(), value.begin());)
    return List::create(_["time"] = time, _["state"] = state, _["expected"] = value);
  }
  RObject id;
  int* id_int = nullptr;
  if (with_id) {
    id = Rf_allocVector(named ? STRSXP : INTSXP, n);
    if (!named)
      id_int = INTEGER(id);
  }
  NumericVector point_col;
  double* point_ptr = nullptr;
  if (has_points) {
    point_col = NumericVector(no_init(n));
    point_ptr = point_col.begin();
  }
  SM_R_ERRORS(prob_frame::fill_state_frame(
                  source,
                  [&](std::size_t r, std::size_t b) {
                    if (!with_id)
                      return;
                    if (named)
                      SET_STRING_ELT(id, static_cast<R_xlen_t>(r),
                                     STRING_ELT(ids, static_cast<R_xlen_t>(b)));
                    else
                      id_int[r] = static_cast<int>(b) + 1;
                  },
                  [&](std::size_t r, std::size_t s) {
                    SET_STRING_ELT(state, static_cast<R_xlen_t>(r),
                                   STRING_ELT(states, static_cast<R_xlen_t>(s)));
                  },
                  time.begin(), value.begin(), point_ptr);)
  if (has_points) {
    if (!with_id) {
      return List::create(_["time"] = time, _["state"] = state, _["density"] = value,
                          _["point_mass"] = point_col);
    }
    return List::create(_["id"] = id, _["time"] = time, _["state"] = state, _["density"] = value,
                        _["point_mass"] = point_col);
  }
  if (!with_id)
    return List::create(_["time"] = time, _["state"] = state, _["probability"] = value);
  if (id_first) {
    return List::create(_["id"] = id, _["time"] = time, _["state"] = state,
                        _["probability"] = value);
  }
  return List::create(_["time"] = time, _["id"] = id, _["state"] = state, _["probability"] = value);
}
