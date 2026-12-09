#ifndef SMKOV_R_BATCH_INPUTS_H
#define SMKOV_R_BATCH_INPUTS_H

#include <Rcpp.h>
#include <smkov/solve/answer.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/prepared_plan.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace smkov_r {

// Whether `name` is an element of `list` with a value.
inline bool has_value(const Rcpp::List& list, const char* name) {
  return list.containsElementNamed(name) && !Rf_isNull(list[name]);
}

// The topology of a bound model (engine_model() in R/batch_solver.R). The
// initial masses and durations come with each solve.
inline smkov::batch::Model batch_model_from_r(const Rcpp::List& model) {
  using Rcpp::as;
  smkov::batch::Model out;
  const Rcpp::List states = model["states"];
  for (R_xlen_t i = 0; i < states.size(); ++i) {
    const Rcpp::List x = states[i];
    smkov::batch::State state;
    state.has_point = as<bool>(x["has_point"]);
    state.incoming = as<bool>(x["incoming"]);
    state.exit_target = as<std::vector<int>>(x["exit_target"]);
    out.states.push_back(std::move(state));
  }
  const Rcpp::List tasks = model["tasks"];
  for (R_xlen_t i = 0; i < tasks.size(); ++i) {
    const Rcpp::List x = tasks[i];
    out.tasks.push_back(
        {as<int>(x["kind"]), as<int>(x["state"]), as<int>(x["exit"]), as<int>(x["input"])});
  }
  const Rcpp::List atts = model["atts"];
  for (R_xlen_t i = 0; i < atts.size(); ++i) {
    const Rcpp::List x = atts[i];
    out.atts.push_back({as<int>(x["task"]), as<bool>(x["event"]), as<bool>(x["weighted"])});
  }
  const Rcpp::List views = model["views"];
  for (R_xlen_t i = 0; i < views.size(); ++i) {
    const Rcpp::List x = views[i];
    smkov::batch::View view;
    view.weighted = as<bool>(x["weighted"]);
    view.terminal = as<bool>(x["terminal"]);
    const Rcpp::List sources = x["sources"];
    for (R_xlen_t j = 0; j < sources.size(); ++j) {
      view.sources.push_back(as<std::vector<int>>(sources[j]));
    }
    if (has_value(x, "coeffs")) {
      const Rcpp::List coeffs = x["coeffs"];
      for (R_xlen_t j = 0; j < coeffs.size(); ++j) {
        view.coeffs.push_back(as<std::vector<double>>(coeffs[j]));
      }
    }
    out.views.push_back(std::move(view));
  }
  return out;
}

// Give the states with an initial point mass their masses and durations, one
// vector per state (NULL for the others).
inline void set_initial_values(smkov::batch::Model& model, const Rcpp::List& masses,
                               const Rcpp::List& durations) {
  const auto states = static_cast<R_xlen_t>(model.states.size());
  if (masses.size() != states || durations.size() != states) {
    Rcpp::stop("internal: one initial mass and duration per state expected");
  }
  for (R_xlen_t i = 0; i < states; ++i) {
    smkov::batch::State& state = model.states[static_cast<std::size_t>(i)];
    if (state.has_point) {
      state.mass = Rcpp::as<std::vector<double>>(masses[i]);
      state.d0 = Rcpp::as<std::vector<double>>(durations[i]);
    }
  }
}

// The expression root of every place a request can name (answer_roots() in
// R/evaluate_answers.R), 0 for none.
inline smkov::prepared::Roots roots_from_r(const Rcpp::List& roots) {
  smkov::prepared::Roots out;
  const auto ids = [&roots](const char* name) {
    return has_value(roots, name) ? Rcpp::as<std::vector<int>>(roots[name]) : std::vector<int>();
  };
  const Rcpp::List exits = roots["exits"];
  out.exits.reserve(static_cast<std::size_t>(exits.size()));
  for (R_xlen_t s = 0; s < exits.size(); ++s) {
    out.exits.push_back(Rcpp::as<std::vector<int>>(exits[s]));
  }
  out.tasks = ids("tasks");
  out.attachments = ids("atts");
  out.views = ids("views");
  return out;
}

// A solve's data columns and parameters for the engine's tables. The engine
// borrows plain double vectors. Logical ones are converted and kept here. Any
// other column is a null pointer, and any other parameter is not ok.
struct TableInputs {
  smkov::answer::Inputs engine;
  std::vector<std::vector<double>> converted;
  std::vector<char> data_logical;   // 1 when data column i is logical in R
  std::vector<char> param_logical;  // 1 when parameter i is logical in R

  void bind(const Rcpp::List& data, const Rcpp::List& params) {
    engine = smkov::answer::Inputs();
    converted.clear();
    const auto columns = static_cast<std::size_t>(data.size());
    converted.reserve(columns);
    data_logical.assign(columns, 0);
    engine.data.reserve(columns);
    engine.data_len.reserve(columns);
    for (std::size_t i = 0; i < columns; ++i) {
      SEXP v = data[static_cast<R_xlen_t>(i)];
      const bool plain = !Rf_isObject(v) && Rf_getAttrib(v, R_DimSymbol) == R_NilValue;
      const double* values = nullptr;
      if (plain && TYPEOF(v) == REALSXP) {
        values = REAL(v);
      } else if (plain && TYPEOF(v) == LGLSXP) {
        converted.push_back(doubles(v));
        values = converted.back().data();
        data_logical[i] = 1;
      }
      engine.data.push_back(values);
      engine.data_len.push_back(values == nullptr ? 0 : static_cast<std::size_t>(Rf_xlength(v)));
    }
    const auto count = static_cast<std::size_t>(params.size());
    param_logical.assign(count, 0);
    engine.params.assign(count, 0.0);
    engine.param_ok.assign(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
      SEXP v = params[static_cast<R_xlen_t>(i)];
      if (Rf_xlength(v) != 1 || Rf_isObject(v)) {
        continue;
      }
      if (TYPEOF(v) == REALSXP) {
        engine.params[i] = REAL(v)[0];
        engine.param_ok[i] = 1;
      } else if (TYPEOF(v) == LGLSXP) {
        engine.params[i] = number(LOGICAL(v)[0]);
        engine.param_ok[i] = 1;
        param_logical[i] = 1;
      }
    }
  }

  // Whether the engine can read every column as one value per individual.
  bool every_column(int individuals) const {
    for (std::size_t i = 0; i < engine.data.size(); ++i) {
      if (engine.data[i] == nullptr ||
          engine.data_len[i] != static_cast<std::size_t>(individuals)) {
        return false;
      }
    }
    return true;
  }

  static double number(int logical) {
    return logical == NA_LOGICAL ? NA_REAL : static_cast<double>(logical);
  }

  static std::vector<double> doubles(SEXP logical) {
    const auto size = static_cast<std::size_t>(Rf_xlength(logical));
    const int* values = LOGICAL(logical);
    std::vector<double> out(size);
    for (std::size_t i = 0; i < size; ++i) {
      out[i] = number(values[i]);
    }
    return out;
  }
};

}  // namespace smkov_r

#endif  // SMKOV_R_BATCH_INPUTS_H
