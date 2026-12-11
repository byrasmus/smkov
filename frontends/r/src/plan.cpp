// R binding of the engine's planning (smkov/plan.h, smkov/model.h): the
// grid, probability records, reachability, the state space and the plan of
// a model by name. R/solve.R, R/model.R and R/state_space.R turn R objects
// into the names, integers and doubles these take; indices are zero-based
// here and one-based in R.

#include <Rcpp.h>
#include <smkov/cpu/aggregate.h>
#include <smkov/model/model.h>
#include <smkov/model/plan.h>
#include <smkov/model/portfolio.h>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "r_errors.h"
#include "r_grid_inputs.h"

using namespace Rcpp;
namespace plan = smkov::plan;
namespace portfolio = smkov::portfolio;

namespace {

SEXP limit_value(const plan::Limit& l) {
  return l.set ? wrap(l.value) : R_NilValue;
}

std::vector<int> indices(const IntegerVector& x) {
  return std::vector<int>(x.begin(), x.end());
}

int assembly_index_count(R_xlen_t count) {
  if (count > std::numeric_limits<int>::max()) {
    stop("Too many individuals for one portfolio output. Split the portfolio into smaller sets.");
  }
  return static_cast<int>(count);
}

void zero_based_indices(const IntegerVector& input, std::vector<int>& output) {
  output.resize(static_cast<std::size_t>(input.size()));
  std::transform(input.begin(), input.end(), output.begin(), [](int index) {
    // R's NA_INTEGER is INT_MIN. Check before subtracting the one-based offset.
    if (index <= 0) {
      stop("internal: portfolio indices must be positive integers");
    }
    return index - 1;
  });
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
  in.probability = smkov_r::limit_from_r(probability_limit);
  in.intensity = smkov_r::limit_from_r(intensity_limit);
  in.payment = smkov_r::limit_from_r(payment_limit);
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

// output: smkov::plan::Output; list(mask, density).
// [[Rcpp::export(.sm_record_mask, rng = false)]]
List sm_record_mask(int output, bool limit) {
  int mask = 0;
  bool density = false;
  SM_R_ERRORS(mask = plan::record_mask(output, limit); density = plan::needs_density(output);)
  return List::create(_["mask"] = mask, _["density"] = density);
}

// Recording intervals covering `n_steps` steps (smkov::plan::recording_intervals()).
// [[Rcpp::export(.sm_recording_intervals, rng = false)]]
int sm_recording_intervals(int n_steps, int record_every) {
  int intervals = 0;
  SM_R_ERRORS(intervals = plan::recording_intervals(n_steps, record_every);)
  return intervals;
}

// Values of a probability output's records (smkov::plan::record_values()).
// [[Rcpp::export(.sm_record_values, rng = false)]]
double sm_record_values(int mask, double times, double individuals, int states, int points,
                        int duration_cells) {
  double values = 0.0;
  SM_R_ERRORS(values =
                  plan::record_values(mask, times, individuals, states, points, duration_cells);)
  return values;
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

// Borrow the R mass columns and expose the shared planner's zero-based indices.
// [[Rcpp::export(.sm_classify_initial_groups, rng = false)]]
List sm_classify_initial_groups(int state_count, IntegerVector from, IntegerVector to,
                                IntegerVector start, List masses, int individuals,
                                SEXP positions = R_NilValue) {
  if (individuals <= 0)
    stop("Initial distributions must have at least one individual.");
  IntegerVector individual_group(no_init(individuals));
  smkov::portfolio::InitialGroups result;
  if (Rf_isNull(positions)) {
    SM_R_ERRORS(result = smkov::portfolio::classify_initial_groups(
                    state_count, indices(from), indices(to), indices(start), mass_columns(masses),
                    INTEGER(individual_group), static_cast<std::size_t>(individuals));)
  } else {
    const IntegerVector position_vector(positions);
    if (position_vector.size() != individuals) {
      stop("Initial state indices must contain one value per individual.");
    }
    SM_R_ERRORS(result = smkov::portfolio::classify_indexed_initial_groups(
                    state_count, indices(from), indices(to), indices(start),
                    INTEGER(position_vector), INTEGER(individual_group),
                    static_cast<std::size_t>(individuals));)
  }
  List group_states(result.groups.size());
  LogicalVector group_pure(result.groups.size());
  IntegerVector reachable_count(result.groups.size());
  for (std::size_t group = 0; group < result.groups.size(); ++group) {
    const auto& info = result.groups[group];
    group_states[group] = wrap(info.states);
    group_pure[group] = info.pure;
    reachable_count[group] = info.reachable_count;
  }
  return List::create(_["group"] = individual_group, _["group_states"] = group_states,
                      _["group_pure"] = group_pure, _["reachable_count"] = reachable_count,
                      _["all_states"] = wrap(result.all_states), _["can_prune"] = result.can_prune);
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

// The plan of a model by name (smkov::model::plan_model()). The state space
// as R keeps it (`from`, `to` zero-based, in its order). `components` gives
// each payment's state or both transition endpoints. `views` is a list of
// list(name, type, members, weighted, terminal, columns, frame), where
// `columns` is NULL or a named list of component names and `frame` is TRUE
// for a view also returned as a data frame. Returns zero-based indices:
// list(states, has_point, incoming, exits, tasks, atts, views).
// [[Rcpp::export(.sm_plan_model, rng = false)]]
List sm_plan_model(std::vector<std::string> states, IntegerVector from, IntegerVector to,
                   std::vector<std::string> initial, List components, List views, bool record) {
  smkov::model::Description d;
  d.ss.states = states;
  d.ss.from = indices(from);
  d.ss.to = indices(to);
  d.initial = initial;
  d.record = record;
  for (R_xlen_t c = 0; c < components.size(); ++c) {
    List x = components[c];
    smkov::model::NamedComponent nc;
    nc.name = as<std::string>(x["name"]);
    nc.kind = as<int>(x["kind"]);
    const CharacterVector where = x["where"];
    const CharacterVector target = x["target"];
    const CharacterVector event_key = x["event_key"];
    const IntegerVector core = x["core"];
    const LogicalVector weighted = x["weighted"];
    for (R_xlen_t i = 0; i < where.size(); ++i) {
      smkov::model::NamedPayment payment{std::string(where[i]), core[i], weighted[i] == TRUE,
                                         std::string(event_key[i])};
      if (nc.kind == smkov::model::TRANSITION_LUMP) {
        payment.where = smkov::model::Transition{std::string(where[i]), std::string(target[i])};
      }
      nc.payments.push_back(std::move(payment));
    }
    d.components.push_back(nc);
  }
  for (R_xlen_t v = 0; v < views.size(); ++v) {
    List x = views[v];
    smkov::model::NamedView nv;
    nv.name = as<std::string>(x["name"]);
    nv.type = as<int>(x["type"]);
    nv.members = as<std::vector<std::string>>(x["members"]);
    if (x.containsElementNamed("coeffs") && !Rf_isNull(x["coeffs"])) {
      nv.coeffs = as<std::vector<double>>(x["coeffs"]);
    }
    nv.weighted = as<bool>(x["weighted"]);
    nv.terminal = as<bool>(x["terminal"]);
    nv.frame = as<bool>(x["frame"]);
    const SEXP columns = x["columns"];
    if (!Rf_isNull(columns)) {
      const List by_name(columns);
      const CharacterVector names = by_name.names();
      for (R_xlen_t i = 0; i < by_name.size(); ++i) {
        SEXP col = by_name[i];
        smkov::model::NamedColumn nc;
        nc.name = std::string(names[i]);
        if (TYPEOF(col) == VECSXP) {
          List col_list(col);
          nc.members = as<std::vector<std::string>>(col_list["members"]);
          if (col_list.containsElementNamed("coeffs") && !Rf_isNull(col_list["coeffs"])) {
            nc.coeffs = as<std::vector<double>>(col_list["coeffs"]);
          }
        } else {
          nc.members = as<std::vector<std::string>>(col);
        }
        nv.columns.push_back(std::move(nc));
      }
    }
    d.views.push_back(nv);
  }
  smkov::model::Planned p;
  SM_R_ERRORS(p = smkov::model::plan_model(d);)
  const std::size_t E = p.exits.size();
  const std::size_t T = p.cf.tasks.size();
  const std::size_t A = p.cf.atts.size();
  IntegerVector e_source(E), e_target(E), e_transition(E);
  for (std::size_t i = 0; i < E; ++i) {
    e_source[i] = p.exits[i].source;
    e_target[i] = p.exits[i].target;
    e_transition[i] = p.exits[i].transition;
  }
  IntegerVector t_kind(T), t_state(T), t_exit(T), t_component(T), t_payment(T), t_core(T);
  for (std::size_t i = 0; i < T; ++i) {
    const auto& t = p.cf.tasks[i];
    t_kind[i] = t.kind;
    t_state[i] = t.state;
    t_exit[i] = t.exit;
    t_component[i] = t.component;
    t_payment[i] = t.payment;
    t_core[i] = t.core;
  }
  IntegerVector a_task(A), a_component(A), a_payment(A), a_state(A);
  LogicalVector a_event(A), a_weighted(A);
  for (std::size_t i = 0; i < A; ++i) {
    const auto& a = p.cf.atts[i];
    a_task[i] = a.task;
    a_component[i] = a.component;
    a_payment[i] = a.payment;
    a_state[i] = a.state;
    a_event[i] = a.event;
    a_weighted[i] = a.weighted;
  }
  List out_views(p.views.size());
  for (std::size_t v = 0; v < p.views.size(); ++v) {
    const auto& pv = p.views[v];
    List src(pv.sources.size());
    for (std::size_t j = 0; j < pv.sources.size(); ++j)
      src[j] = wrap(pv.sources[j]);
    RObject coeffs_obj = R_NilValue;
    if (!pv.coeffs.empty()) {
      List cf(pv.coeffs.size());
      for (std::size_t j = 0; j < pv.coeffs.size(); ++j)
        cf[j] = wrap(pv.coeffs[j]);
      coeffs_obj = cf;
    }
    out_views[v] = List::create(_["leaves"] = wrap(pv.leaves), _["sources"] = src,
                                _["coeffs"] = coeffs_obj, _["single"] = pv.single);
  }
  return List::create(_["states"] = wrap(p.states),
                      _["has_point"] = LogicalVector(p.has_point.begin(), p.has_point.end()),
                      _["incoming"] = LogicalVector(p.incoming.begin(), p.incoming.end()),
                      _["exits"] = List::create(_["source"] = e_source, _["target"] = e_target,
                                                _["transition"] = e_transition),
                      _["tasks"] = List::create(_["kind"] = t_kind, _["state"] = t_state,
                                                _["exit"] = t_exit, _["component"] = t_component,
                                                _["payment"] = t_payment, _["core"] = t_core),
                      _["atts"] = List::create(_["task"] = a_task, _["component"] = a_component,
                                               _["payment"] = a_payment, _["state"] = a_state,
                                               _["event"] = a_event, _["weighted"] = a_weighted),
                      _["views"] = out_views);
}

// Group individuals into exact equivalence classes by active data columns and
// varying initial durations, returning 1-based representative indices and
// weighted aggregated initial masses per initial state.
// [[Rcpp::export(.sm_aggregate_groups, rng = false)]]
List sm_aggregate_groups(int n, List num_cols, List int_cols, SEXP weights, List init_masses,
                         List init_durations, SEXP positions = R_NilValue) {
  const int n_num = num_cols.size();
  const int n_int = int_cols.size();
  const bool indexed = !Rf_isNull(positions);
  const int n_st = init_durations.size();
  if (!indexed && init_masses.size() != n_st) {
    stop("Initial masses and durations must name the same states.");
  }
  const int* position_data = nullptr;
  if (indexed) {
    const IntegerVector position_vector(positions);
    if (position_vector.size() != n) {
      stop("Initial state indices must contain one value per individual.");
    }
    position_data = INTEGER(position_vector);
  }
  std::vector<NumericVector> num_hold;
  std::vector<const double*> num_ptrs(n_num);
  num_hold.reserve(n_num);
  for (int i = 0; i < n_num; ++i) {
    num_hold.push_back(as<NumericVector>(num_cols[i]));
    if (num_hold.back().size() != n)
      stop("aggregate: column length mismatch");
    num_ptrs[i] = num_hold.back().begin();
  }
  std::vector<IntegerVector> int_hold;
  std::vector<const int*> int_ptrs(n_int);
  int_hold.reserve(n_int);
  for (int i = 0; i < n_int; ++i) {
    int_hold.push_back(as<IntegerVector>(int_cols[i]));
    if (int_hold.back().size() != n)
      stop("aggregate: column length mismatch");
    int_ptrs[i] = int_hold.back().begin();
  }
  NumericVector w_hold;
  const double* w_ptr = nullptr;
  int w_len = 0;
  if (!Rf_isNull(weights)) {
    w_hold = as<NumericVector>(weights);
    w_ptr = w_hold.begin();
    w_len = static_cast<int>(w_hold.size());
  }
  std::vector<NumericVector> m_hold;
  std::vector<NumericVector> d_hold;
  std::vector<const double*> m_ptrs(n_st), d_ptrs(n_st);
  std::vector<int> m_lens(n_st), d_lens(n_st);
  m_hold.reserve(n_st);
  d_hold.reserve(n_st);
  for (int s = 0; s < n_st; ++s) {
    if (!indexed) {
      m_hold.push_back(as<NumericVector>(init_masses[s]));
      m_ptrs[s] = m_hold.back().begin();
      m_lens[s] = static_cast<int>(m_hold.back().size());
    }
    d_hold.push_back(as<NumericVector>(init_durations[s]));
    d_ptrs[s] = d_hold.back().begin();
    d_lens[s] = static_cast<int>(d_hold.back().size());
  }
  smkov::aggregate::GroupPlan gp;
  SM_R_ERRORS(gp = smkov::aggregate::group_individuals(
                  n, num_ptrs.data(), n_num, int_ptrs.data(), n_int, w_ptr, w_len, m_ptrs.data(),
                  m_lens.data(), d_ptrs.data(), d_lens.data(), n_st, position_data);)
  IntegerVector rep(gp.n_groups);
  for (int g = 0; g < gp.n_groups; ++g)
    rep[g] = gp.rep[g] + 1;
  List agg_m(n_st), agg_d(n_st);
  for (int s = 0; s < n_st; ++s) {
    agg_m[s] = wrap(gp.agg_mass[s]);
    agg_d[s] = wrap(gp.agg_dur[s]);
  }
  return List::create(_["rep"] = rep, _["n_groups"] = gp.n_groups,
                      _["total_weight"] = gp.total_weight, _["masses"] = agg_m,
                      _["durations"] = agg_d);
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

// Portfolio planner regular duration cell cap using the exact make_grid() snap rule.
// [[Rcpp::export(.sm_portfolio_max_kr, rng = false)]]
int sm_portfolio_max_kr(int max_steps, int steps_per_unit, SEXP probability_limit) {
  const auto lim = smkov_r::limit_from_r(probability_limit);
  int out = 0;
  SM_R_ERRORS(out = smkov::plan::portfolio_max_kr(max_steps, steps_per_unit, lim);)
  return out;
}

// Assemble bucket probability arrays [r_bk, count, s_bk, kr_bk] into a
// column-major [t_max, n, s_all, kr_max] (or 2D/3D) array with post-horizon NA
// masking and in-horizon finiteness checking.
// [[Rcpp::export(.sm_assemble_portfolio_prob, rng = false)]]
SEXP sm_assemble_portfolio_prob(List bucket_arrays, List bucket_indices, List state_maps,
                                IntegerVector n_steps, int rec_every, int t_max, int s_all,
                                int kr_max, int rank, const std::string& label) {
  const std::size_t nb = static_cast<std::size_t>(bucket_arrays.size());
  if (static_cast<std::size_t>(bucket_indices.size()) != nb)
    stop("internal: bucket array and index list lengths differ");
  if (rank < 2 || rank > 4 || (rank == 2 && s_all != 1) || (rank < 4 && kr_max != 1)) {
    stop("internal: invalid portfolio probability array rank");
  }
  const int n = assembly_index_count(n_steps.size());
  std::size_t total = 0;
  SM_R_ERRORS(total = portfolio::probability_assembly_size(n, t_max, s_all, kr_max, R_XLEN_T_MAX);)
  std::vector<portfolio::ProbabilityBucketView> views(nb);
  std::vector<std::vector<int>> idx_hold(nb);
  std::vector<std::vector<int>> smap_hold(nb);

  for (std::size_t bi = 0; bi < nb; ++bi) {
    IntegerVector idx = bucket_indices[static_cast<R_xlen_t>(bi)];
    auto& view = views[bi];
    view.count = assembly_index_count(idx.size());
    zero_based_indices(idx, idx_hold[bi]);
    view.indices = idx_hold[bi].data();

    SEXP arr = bucket_arrays[static_cast<R_xlen_t>(bi)];
    if (Rf_isNull(arr))
      continue;
    if (TYPEOF(arr) != REALSXP)
      stop("internal: bucket probability must be numeric");
    SEXP dims = Rf_getAttrib(arr, R_DimSymbol);
    if (TYPEOF(dims) != INTSXP || Rf_length(dims) != rank || INTEGER(dims)[1] != view.count) {
      stop("internal: bucket probability array dimensions do not match its rank or individuals");
    }
    const int* shape = INTEGER(dims);
    view.r_bk = shape[0];
    view.s_bk = (rank >= 3) ? shape[2] : 1;
    view.kr_bk = (rank >= 4) ? shape[3] : 1;
    if (state_maps.size() > static_cast<R_xlen_t>(bi) &&
        !Rf_isNull(state_maps[static_cast<R_xlen_t>(bi)])) {
      IntegerVector smap = state_maps[static_cast<R_xlen_t>(bi)];
      if (smap.size() != view.s_bk) {
        stop("internal: bucket probability state map length does not match its states");
      }
      zero_based_indices(smap, smap_hold[bi]);
      view.state_map = smap_hold[bi].data();
    }
    view.data = REAL_RO(arr);
  }

  NumericVector out(no_init(static_cast<R_xlen_t>(total)));
  bool ok = false;
  SM_R_ERRORS(ok = portfolio::assemble_probability_cm(views, n_steps.begin(), n, rec_every, t_max,
                                                      s_all, kr_max, NA_REAL, out.begin());)
  if (!ok) {
    stop("The solve produced non-finite values in `%s` within policy horizon.", label.c_str());
  }
  if (rank == 2) {
    out.attr("dim") = IntegerVector::create(t_max, n);
  } else if (rank == 3) {
    out.attr("dim") = IntegerVector::create(t_max, n, s_all);
  } else {
    out.attr("dim") = IntegerVector::create(t_max, n, s_all, kr_max);
  }
  return out;
}

// Assemble bucket streamed ([r_bk, count]) or terminal ([count]) cashflow leaves.
// [[Rcpp::export(.sm_assemble_portfolio_cf, rng = false)]]
SEXP sm_assemble_portfolio_cf(List bucket_leaves, List bucket_indices, int r_max, int n,
                              bool is_matrix) {
  const std::size_t nb = static_cast<std::size_t>(bucket_leaves.size());
  if (static_cast<std::size_t>(bucket_indices.size()) != nb)
    stop("internal: cashflow leaf and index list lengths differ");
  std::size_t total = 0;
  SM_R_ERRORS(total = portfolio::cashflow_assembly_size(n, is_matrix ? r_max : 1, R_XLEN_T_MAX);)
  std::vector<portfolio::CashflowBucketView> views(nb);
  std::vector<std::vector<int>> idx_hold(nb);

  for (std::size_t bi = 0; bi < nb; ++bi) {
    IntegerVector idx = bucket_indices[static_cast<R_xlen_t>(bi)];
    auto& view = views[bi];
    view.count = assembly_index_count(idx.size());
    zero_based_indices(idx, idx_hold[bi]);
    view.indices = idx_hold[bi].data();

    SEXP leaf = bucket_leaves[static_cast<R_xlen_t>(bi)];
    if (Rf_isNull(leaf))
      continue;
    if (TYPEOF(leaf) != REALSXP)
      stop("internal: cashflow leaf must be numeric");
    if (is_matrix) {
      SEXP dims = Rf_getAttrib(leaf, R_DimSymbol);
      if (TYPEOF(dims) != INTSXP || Rf_length(dims) != 2 || INTEGER(dims)[1] != view.count) {
        stop("internal: streamed cashflow dimensions do not match the bucket individuals");
      }
      view.r_bk = INTEGER(dims)[0];
    } else if (XLENGTH(leaf) != view.count) {
      stop("internal: terminal cashflow length does not match the bucket individuals");
    }
    view.data = REAL_RO(leaf);
  }

  NumericVector out(no_init(static_cast<R_xlen_t>(total)));
  bool ok = false;
  SM_R_ERRORS(ok = is_matrix ? portfolio::assemble_cashflow_2d_cm(views, r_max, n, out.begin())
                             : portfolio::assemble_cashflow_1d_cm(views, n, out.begin());)
  if (!ok) {
    stop(
        "The solve produced non-finite values in `cashflows`; check intensities and payments for "
        "overflow or invalid values.");
  }
  if (is_matrix) {
    out.attr("dim") = IntegerVector::create(r_max, n);
  }
  return out;
}

// Optimal structural grouping and DP horizon bucketing (smkov/portfolio_plan.h).
// [[Rcpp::export(.sm_portfolio_plan, rng = false)]]
List sm_portfolio_plan(IntegerVector n_steps, IntegerVector initial_group,
                       IntegerVector reachable_count, int record_every, int max_kr,
                       bool has_duration_states, int max_batch, bool prefer_gpu,
                       bool exact_horizons_only) {
  smkov::portfolio::PlanInput in;
  in.n_steps = indices(n_steps);
  in.initial_group = indices(initial_group);
  in.reachable_count = indices(reachable_count);
  in.record_every = record_every;
  in.max_kr = max_kr;
  in.has_duration_states = has_duration_states;
  in.max_batch = max_batch;
  in.prefer_gpu = prefer_gpu;
  in.exact_horizons_only = exact_horizons_only;
  smkov::portfolio::PortfolioPlan p;
  SM_R_ERRORS(p = smkov::portfolio::plan_portfolio(in);)
  const std::size_t nb = p.buckets.size();
  List buckets(nb);
  for (std::size_t i = 0; i < nb; ++i) {
    const auto& bk = p.buckets[i];
    IntegerVector idx(bk.indices.size());
    for (std::size_t j = 0; j < bk.indices.size(); ++j)
      idx[j] = bk.indices[j] + 1;  // 1-based for R
    buckets[i] = List::create(_["initial_group"] = bk.initial_group + 1,
                              _["n_steps_min"] = bk.n_steps_min, _["n_steps_max"] = bk.n_steps_max,
                              _["uniform_horizon"] = bk.uniform_horizon, _["indices"] = idx);
  }
  IntegerVector solve_order(p.solve_order.size());
  for (std::size_t i = 0; i < p.solve_order.size(); ++i)
    solve_order[i] = p.solve_order[i] + 1;
  return List::create(_["buckets"] = buckets, _["solve_order"] = solve_order,
                      _["total_individuals"] = p.total_individuals,
                      _["n_initial_groups"] = p.n_initial_groups, _["max_steps"] = p.max_steps,
                      _["naive_work"] = p.naive_work, _["planned_work"] = p.planned_work);
}
