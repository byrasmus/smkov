#ifndef SMKOV_R_SOLVER_OUTPUTS_H
#define SMKOV_R_SOLVER_OUTPUTS_H

#include <Rcpp.h>
#include <smkov/cpu/solver.h>
#include <smkov/model/plan.h>
#include <smkov/table/tabulate.h>

#include <cstddef>
#include <vector>

namespace smkov_r {

// The shape of a recorded probability array: time x individual x state, and
// the regular duration cells of a density record.
inline void set_record_dim(SEXP values, int record, int times, int individuals, int states,
                           int cells) {
  const bool density = record == smkov::plan::RECORD_DENSITY;
  Rcpp::Shield<SEXP> dim(Rf_allocVector(INTSXP, density ? 4 : 3));
  INTEGER(dim)[0] = times;
  INTEGER(dim)[1] = individuals;
  INTEGER(dim)[2] = states;
  if (density) {
    INTEGER(dim)[3] = cells;
  }
  Rf_setAttrib(values, R_DimSymbol, dim);
}

// Name the times and states of a recorded array. Without time names the array
// stays unnamed.
inline void set_record_dimnames(SEXP values, int record, SEXP time_names, SEXP state_names) {
  if (Rf_isNull(time_names)) {
    return;
  }
  Rcpp::Shield<SEXP> names(Rf_allocVector(VECSXP, record == smkov::plan::RECORD_DENSITY ? 4 : 3));
  SET_VECTOR_ELT(names, 0, time_names);
  SET_VECTOR_ELT(names, 2, state_names);
  Rf_setAttrib(values, R_DimNamesSymbol, names);
}

// Let the solver record straight into R arrays: one element per record type,
// NULL for a type that is not recorded. The engine keeps an array above the
// cell limit itself, and copied_record() returns it.
inline Rcpp::List record_arrays(smkov::ModelSpec& spec) {
  namespace plan = smkov::plan;
  Rcpp::List out(static_cast<R_xlen_t>(plan::kRecordCount));
  const int all = (1 << plan::kRecordCount) - 1;
  if (!spec.whole || spec.rec_mask <= 0 || spec.rec_mask > all || spec.record_every < 1 ||
      spec.N < 1) {
    return out;
  }
  const double times = plan::recording_intervals(spec.N, spec.record_every) + 1.0;
  for (int record = 0; record < plan::kRecordCount; ++record) {
    if ((spec.rec_mask & (1 << record)) == 0) {
      continue;
    }
    const double cells = record == plan::RECORD_DENSITY ? spec.Kr : 1;
    const double size = times * spec.B * spec.S * cells;
    if (size > smkov::table::kMaxTableCells) {
      continue;
    }
    Rcpp::Shield<SEXP> values(Rf_allocVector(REALSXP, static_cast<R_xlen_t>(size)));
    set_record_dim(values, record, static_cast<int>(times), spec.B, spec.S, spec.Kr);
    SET_VECTOR_ELT(out, record, values);
    spec.rec_out[record] = REAL(values);
  }
  return out;
}

inline SEXP copied_record(smkov::Solver& solver, int record) {
  const std::vector<double>& values = smkov::recorded(solver, record);
  Rcpp::NumericVector out(values.begin(), values.end());
  set_record_dim(out, record, solver.R + 1, solver.B, solver.S, solver.Kr);
  return out;
}

// One (interval x individual) matrix per streamed cash flow, named by `rows`.
// One matrix each rather than one array the R side cuts up: allocating a large
// vector costs more than filling it (fresh pages), so every value is written
// once, into the matrix that is returned. Naming it here saves R a copy.
inline Rcpp::List stream_matrices(int count, int intervals, int individuals, SEXP rows,
                                  std::vector<double*>& values) {
  Rcpp::List out(count);
  values.resize(static_cast<std::size_t>(count));
  Rcpp::Shield<SEXP> names(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(names, 0, rows);
  for (int j = 0; j < count; ++j) {
    Rcpp::Shield<SEXP> matrix(Rf_allocMatrix(REALSXP, intervals, individuals));
    Rf_setAttrib(matrix, R_DimNamesSymbol, names);
    values[static_cast<std::size_t>(j)] = REAL(matrix);
    SET_VECTOR_ELT(out, j, matrix);
  }
  return out;
}

}  // namespace smkov_r

#endif  // SMKOV_R_SOLVER_OUTPUTS_H
