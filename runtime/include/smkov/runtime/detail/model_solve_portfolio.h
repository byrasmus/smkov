// Solves a portfolio in buckets and puts the results together.
//
// People with different starting states can reach different parts of the model, and people
// can have different horizons. Each bucket holds people who are alike, so nobody pays for
// states they cannot reach or for years after their horizon.

#ifndef SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H
#define SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H

#include <smkov/portfolio_plan.h>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "model_solve_engine.h"

namespace smkov {
namespace model {
namespace detail {

// A checked request.
struct Problem {
  const Model& model;
  const SolveRequest& request;
  const Cashflows& cashflows;
  const Execution& execution;
  Description description;
  std::vector<const CashflowOutput*> views;
  int probability = -1;
};

// The people of one solve.
struct People {
  const std::vector<int>* rows = nullptr;  // their positions in the request, or null for everybody
  int count = 0;
  std::vector<InitialState> initial;
  plan::GridInput grid;
  std::vector<int> stop_steps;  // the last step of each person, or empty for the whole grid
};

inline std::vector<double> select_rows(const std::vector<double>& values,
                                       const std::vector<int>& rows, std::size_t width = 1) {
  std::vector<double> out;
  out.reserve(rows.size() * width);
  for (int row : rows) {
    const auto first = values.begin() + static_cast<std::ptrdiff_t>(row * width);
    out.insert(out.end(), first, first + static_cast<std::ptrdiff_t>(width));
  }
  return out;
}

// One value for everybody, or the values of the selected people.
inline std::vector<double> select_values(const std::vector<double>& values,
                                         const std::vector<int>* rows) {
  return rows == nullptr || values.size() == 1 ? values : select_rows(values, *rows);
}

// The same function for the selected people only.
inline Function select_function(const Function& function, const std::vector<int>& rows) {
  Function out = function;
  if ((function.axes & Function::individual) == 0) {
    return out;
  }
  if (function.ir_binding) {
    auto binding = std::make_shared<Function::IrBinding>();
    binding->function = function.ir_binding->function;
    binding->param_values = function.ir_binding->param_values;
    binding->x_packed =
        select_rows(function.ir_binding->x_packed, rows, binding->function->data_names().size());
    out.ir_binding = std::move(binding);
  } else if (function.native_binding) {
    struct Rows {
      std::shared_ptr<const Function::NativeBinding> source;  // owns the parameters
      std::vector<double> x;
    };
    const auto& source = *function.native_binding;
    const std::size_t width = static_cast<std::size_t>(source.nx);
    const int last = *std::max_element(rows.begin(), rows.end());
    if ((static_cast<std::size_t>(last) + 1) * width > source.x_len) {
      fail("Native covariate buffer is shorter than individuals * nx.");
    }
    auto selected = std::make_shared<Rows>();
    selected->source = function.native_binding;
    selected->x.reserve(rows.size() * width);
    for (int row : rows) {
      const double* first = source.x + static_cast<std::size_t>(row) * width;
      selected->x.insert(selected->x.end(), first, first + width);
    }
    auto binding = std::make_shared<Function::NativeBinding>(source);
    binding->x = selected->x.data();
    binding->x_len = selected->x.size();
    binding->owner = std::move(selected);
    out.native_binding = std::move(binding);
  } else {
    out.evaluate = [evaluate = function.evaluate, &rows](double t, double d, int i) {
      return evaluate(t, d, rows[i]);
    };
  }
  return out;
}

inline Result solve_people(const Problem& problem, const People& people) {
  Description description = problem.description;
  description.initial.clear();
  for (const InitialState& start : people.initial) {
    description.initial.push_back(start.state);
  }
  const auto& cashflows = problem.cashflows;
  const auto function = [&](const Expression& x) -> const Function& {
    if (x.transition >= 0)
      return problem.model.intensity(x.transition);
    if (x.view >= 0)
      return problem.views[x.view]->weight;
    const auto& payment = cashflows.components[x.component].payments[x.payment];
    if (x.weight)
      return payment.weight;
    if (x.core >= 0)
      return cashflows.cores.at(payment.shared_core);
    return payment.amount;
  };
  SolveStorage storage;
  storage.people = people.rows;
  std::map<const Function*, Function> selected;
  const int threads = problem.execution.threads;
  const Answer answer = [&](const Expression& x, const batch::Context& context) {
    const Function* asked = &function(x);
    if (people.rows != nullptr) {
      auto known = selected.find(asked);
      if (known == selected.end()) {
        known = selected.emplace(asked, select_function(*asked, *people.rows)).first;
      }
      asked = &known->second;
    }
    return tabulate(*asked, context, storage, threads);
  };
  const EventValues events = [&](int component, int payment) {
    return select_values(cashflows.components[component].payments[payment].event, people.rows);
  };
  const plan::Grid grid = plan::make_grid(people.grid);
  auto solved = run(description, grid, people.count, people.initial, answer, problem.probability,
                    events, problem.execution, storage.row_functions, people.stop_steps);
  return collect(solved, description, problem.request, grid, threads);
}

// Who is solved together, and the states of the whole result.
struct Division {
  portfolio::InitialGroups groups;
  portfolio::PortfolioPlan plan;
  std::vector<int> steps;  // one per person
};

inline Division divide(const Problem& problem, const plan::GridInput& grid, int max_steps,
                       std::vector<int> steps) {
  const StateSpace& space = problem.description.ss;
  const std::size_t individuals = static_cast<std::size_t>(problem.request.individuals);
  std::vector<int> start;
  std::vector<plan::InitialMassColumn<const double>> masses;
  for (const InitialState& state : problem.request.initial) {
    const auto at = std::find(space.states.begin(), space.states.end(), state.state);
    start.push_back(static_cast<int>(at - space.states.begin()));
    masses.push_back({state.mass.data(), state.mass.size()});
  }
  Division out;
  portfolio::PlanInput input;
  input.initial_group.resize(individuals);
  out.groups = portfolio::classify_initial_groups(static_cast<int>(space.states.size()), space.from,
                                                  space.to, start, masses,
                                                  input.initial_group.data(), individuals);
  if (!out.groups.can_prune) {
    std::fill(input.initial_group.begin(), input.initial_group.end(), 0);
    out.groups.groups.assign(1, {start, static_cast<int>(out.groups.all_states.size()), false});
  }
  out.steps = std::move(steps);
  if (out.steps.empty()) {
    out.steps.assign(individuals, max_steps);
  }
  input.n_steps = out.steps;
  for (const auto& group : out.groups.groups) {
    input.reachable_count.push_back(group.reachable_count);
  }
  input.record_every = grid.record_every;
  input.max_kr = plan::portfolio_max_kr(max_steps, grid.steps_per_unit, grid.probability);
  input.has_duration_states = !space.from.empty();
  input.max_batch = std::numeric_limits<int>::max();
  input.prefer_gpu = static_cast<bool>(problem.execution.device);
  out.plan = portfolio::plan_portfolio(input);
  return out;
}

inline const ResultArray* find_array(const OutputResult& output, const std::string& name) {
  for (const ResultArray& array : output.arrays) {
    if (array.name == name)
      return &array;
  }
  return nullptr;
}

// Puts the results of the buckets together. Probabilities are zero for states that a person
// cannot reach and NaN after the horizon of the person. Payments after it are zero.
inline Result assemble(const Problem& problem, const Division& division,
                       const std::vector<Result>& parts, const plan::Grid& grid) {
  const int individuals = problem.request.individuals;
  const int threads = problem.execution.threads;
  const auto& buckets = division.plan.buckets;
  const int intervals = plan::recording_intervals(grid.N, grid.record_every);
  const Planned whole = plan_model(problem.description);
  Result out;
  for (int state : whole.states) {
    out.states.push_back(problem.description.ss.states[state]);
  }
  for (int i = 0; i <= intervals; ++i) {
    out.times.push_back(i * grid.record_every * grid.h);
  }
  const int states = static_cast<int>(out.states.size());
  std::vector<std::vector<int>> state_maps;
  for (const Result& part : parts) {
    state_maps.emplace_back();
    for (const std::string& state : part.states) {
      const auto at = std::find(out.states.begin(), out.states.end(), state);
      state_maps.back().push_back(static_cast<int>(at - out.states.begin()));
    }
  }

  const auto probabilities = [&](std::size_t output, const ResultArray& sample) {
    ResultArray array{sample.name, sample.axes, {intervals + 1, individuals, states}, {}};
    const bool by_duration = sample.dimensions.size() > 3;
    const int cells = by_duration ? grid.Kr : 1;
    if (by_duration) {
      array.dimensions.push_back(cells);
      for (int k = 0; k < cells; ++k) {
        out.durations.push_back((k + 0.5) * grid.h);
      }
    }
    const std::size_t size =
        portfolio::probability_assembly_size(individuals, intervals + 1, states, cells);
    if (sample.name == "tail_duration") {
      array.values.assign(size, grid.probability.value);
      return array;
    }
    std::vector<portfolio::ProbabilityBucketView> views;
    for (std::size_t b = 0; b < parts.size(); ++b) {
      const ResultArray* part = find_array(parts[b].outputs[output], sample.name);
      portfolio::ProbabilityBucketView view;
      view.indices = buckets[b].indices.data();
      view.count = static_cast<int>(buckets[b].indices.size());
      if (part != nullptr) {
        view.data = part->values.data();
        view.r_bk = part->dimensions[0];
        view.state_map = state_maps[b].data();
        view.s_bk = part->dimensions[2];
        view.kr_bk = by_duration ? part->dimensions[3] : 1;
      }
      views.push_back(view);
    }
    array.values = threading::make_zeros(size, threads);
    if (!portfolio::assemble_probability_cm(
            views, division.steps.data(), individuals, grid.record_every, intervals + 1, states,
            cells, std::numeric_limits<double>::quiet_NaN(), array.values.data(), threads)) {
      fail("Output '%s' contains a non-finite value.", parts[0].outputs[output].name.c_str());
    }
    return array;
  };

  const auto payments = [&](std::size_t output, const std::string& name, bool terminal) {
    std::vector<portfolio::CashflowBucketView> views;
    for (std::size_t b = 0; b < parts.size(); ++b) {
      const ResultArray* part = find_array(parts[b].outputs[output], name);
      portfolio::CashflowBucketView view;
      view.indices = buckets[b].indices.data();
      view.count = static_cast<int>(buckets[b].indices.size());
      if (part != nullptr) {
        view.data = part->values.data();
        view.r_bk = terminal ? 1 : part->dimensions[0];
      }
      views.push_back(view);
    }
    ResultArray array{name, {"individual"}, {individuals}, {}};
    if (!terminal) {
      array.axes.insert(array.axes.begin(), "interval");
      array.dimensions.insert(array.dimensions.begin(), intervals);
    }
    const int rows = terminal ? 1 : intervals;
    array.values =
        threading::make_zeros(portfolio::cashflow_assembly_size(individuals, rows), threads);
    double* values = array.values.data();
    const bool finite = terminal ? portfolio::assemble_cashflow_1d_cm(views, individuals, values)
                                 : portfolio::assemble_cashflow_2d_cm(views, intervals, individuals,
                                                                      values, threads);
    if (!finite) {
      fail("Output '%s' contains a non-finite value.", parts[0].outputs[output].name.c_str());
    }
    return array;
  };

  std::size_t view_index = 0;
  for (std::size_t output = 0; output < problem.request.outputs.size(); ++output) {
    OutputResult values{parts[0].outputs[output].name, {}};
    if (std::holds_alternative<ProbabilityOutput>(problem.request.outputs[output])) {
      for (const ResultArray& sample : parts[0].outputs[output].arrays) {
        values.arrays.push_back(probabilities(output, sample));
      }
    } else {
      const PlannedView& view = whole.views[view_index++];
      for (const std::string& leaf : view.leaves) {
        values.arrays.push_back(payments(output, leaf, view.terminal));
      }
    }
    out.outputs.push_back(std::move(values));
  }
  return out;
}

inline Result solve_division(const Problem& problem, const Division& division,
                             const plan::GridInput& grid) {
  const auto& buckets = division.plan.buckets;
  std::vector<Result> parts(buckets.size());
  for (int position : division.plan.solve_order) {
    const portfolio::Bucket& bucket = buckets[static_cast<std::size_t>(position)];
    People people;
    people.rows = &bucket.indices;
    people.count = static_cast<int>(bucket.indices.size());
    people.grid = grid;
    people.grid.steps = bucket.n_steps_max;
    people.grid.allow_partial_record = true;
    const auto& group = division.groups.groups[static_cast<std::size_t>(bucket.initial_group)];
    for (int state : group.states) {
      const std::string& name = problem.description.ss.states[static_cast<std::size_t>(state)];
      for (const InitialState& start : problem.request.initial) {
        if (start.state == name) {
          people.initial.push_back({name, select_values(start.mass, people.rows),
                                    select_values(start.duration, people.rows)});
        }
      }
    }
    if (!bucket.uniform_horizon) {
      for (int row : bucket.indices) {
        people.stop_steps.push_back(division.steps[static_cast<std::size_t>(row)]);
      }
    }
    parts[static_cast<std::size_t>(position)] = solve_people(problem, people);
  }
  plan::GridInput longest = grid;
  longest.steps = division.plan.max_steps;
  longest.allow_partial_record = true;
  return assemble(problem, division, parts, plan::make_grid(longest));
}

}  // namespace detail
}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H
