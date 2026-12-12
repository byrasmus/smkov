// Solves a portfolio in buckets and puts the results together.
//
// People with different starting states can reach different parts of the model, and people
// can have different horizons. Each bucket holds people who are alike, so nobody pays for
// states they cannot reach or for years after their horizon.

#ifndef SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H
#define SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H

#include <smkov/model/portfolio.h>
#include <smkov/solve/engine.h>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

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
  const Planned* prepared = nullptr;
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
  if (values.size() == 1)
    return {values.front()};
  return rows == nullptr ? values : select_rows(values, *rows);
}

inline void check_bound_rows(const double* values, std::size_t size, std::size_t width,
                             std::size_t individuals) {
  if (width != 0 && (values == nullptr || size / width < individuals)) {
    fail("Bound covariates must contain one row per individual.");
  }
}

// The same function for the selected people only.
inline Function select_function(const Function& function, const std::vector<int>& rows) {
  Function out = function;
  if ((function.axes & Function::individual) == 0) {
    return out;
  }
  if (function.terms) {
    Function::Terms terms = *function.terms;
    for (auto& term : terms) {
      for (Function& part : term)
        part = select_function(part, rows);
    }
    out.terms = std::make_shared<const Function::Terms>(std::move(terms));
  } else if (function.ir_binding) {
    auto binding = std::make_shared<Function::IrBinding>();
    binding->function = function.ir_binding->function;
    binding->param_values = function.ir_binding->param_values;
    const auto& data = function.ir_binding->x_packed;
    const std::size_t width = binding->function->data_names().size();
    if (width != 0) {
      const auto required =
          static_cast<std::size_t>(*std::max_element(rows.begin(), rows.end())) + 1;
      check_bound_rows(data.data(), data.size(), width, required);
      binding->x_packed = select_rows(data, rows, width);
    }
    out.ir_binding = std::move(binding);
  } else if (function.native_binding) {
    struct Rows {
      std::shared_ptr<const Function::NativeBinding> source;  // owns the parameters
      std::vector<double> x;
    };
    const auto& source = *function.native_binding;
    const std::size_t width = static_cast<std::size_t>(source.nx);
    if (width == 0) {
      return out;
    }
    const auto required = static_cast<std::size_t>(*std::max_element(rows.begin(), rows.end())) + 1;
    check_bound_rows(source.x, source.x_len, width, required);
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
  } else if (function.evaluate_block) {
    out.evaluate_block = [evaluate = function.evaluate_block, &rows](
                             const double* t, const double* d, const int* individual,
                             std::size_t count, double* values) {
      std::vector<int> original(count);
      for (std::size_t j = 0; j < count; ++j)
        original[j] = rows[individual[j]];
      evaluate(t, d, original.data(), count, values);
    };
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
  const bool reuse = problem.prepared && description.initial == problem.description.initial;
  const Planned local = reuse ? Planned{} : plan_model(description);
  const Planned& planned = reuse ? *problem.prepared : local;
  auto solved =
      run(description, planned, grid, people.count, people.initial, answer, problem.probability,
          events, problem.execution, storage.row_functions, people.stop_steps);
  solved.report.prepared_plan = reuse;
  return collect(solved, description, planned, problem.request, grid, threads);
}

// Who is solved together, and the states of the whole result.
struct Division {
  portfolio::InitialGroups groups;
  portfolio::PortfolioPlan plan;
  std::vector<int> steps;  // one per person
};

inline Division divide(const Problem& problem, const People& people, int max_steps,
                       std::vector<int> steps) {
  const StateSpace& space = problem.description.ss;
  const std::size_t individuals = static_cast<std::size_t>(people.count);
  std::vector<int> start;
  std::vector<plan::InitialMassColumn<const double>> masses;
  for (const InitialState& state : people.initial) {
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
  input.record_every = people.grid.record_every;
  input.max_kr =
      plan::portfolio_max_kr(max_steps, people.grid.steps_per_unit, people.grid.probability);
  input.has_duration_states = !space.from.empty();
  input.max_batch = problem.execution.batch_size;
  input.prefer_gpu = static_cast<bool>(problem.execution.device);
  // Full duration density without a fixed probability_limit folds cell N into N-1,
  // so keep buckets horizon-uniform to match single-individual density bit-for-bit.
  input.exact_horizons_only =
      (problem.probability == plan::OUTPUT_DENSITY || problem.probability == plan::OUTPUT_FULL) &&
      !people.grid.probability.set;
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

// Allocate the combined portfolio result once so each bucket can scatter its
// outputs directly into place and release its own buffers immediately.
inline Result allocate_portfolio_result(const Problem& problem, const Planned& whole,
                                        const plan::Grid& grid, int individuals,
                                        double unrecorded) {
  const int threads = problem.execution.threads;
  const int intervals = plan::recording_intervals(grid.N, grid.record_every);
  Result out;
  for (int state : whole.states) {
    out.states.push_back(problem.description.ss.states[static_cast<std::size_t>(state)]);
  }
  for (int i = 0; i <= intervals; ++i) {
    out.times.push_back(i * grid.record_every * grid.h);
  }
  const int states = static_cast<int>(out.states.size());
  const char* prob_names[] = {"occupancy", "density_marginal", "point_mass", "tail_mass",
                              "density"};
  std::size_t view_index = 0;
  out.outputs.reserve(problem.request.outputs.size());
  for (const Output& output : problem.request.outputs) {
    if (const auto* p = std::get_if<ProbabilityOutput>(&output)) {
      OutputResult values{p->name, {}};
      const int mask = plan::record_mask(p->type, grid.probability.set);
      for (int type = 0; type < 5; ++type) {
        if (!(mask & (1 << type)))
          continue;
        const bool by_duration = (type == 4);
        const int cells = by_duration ? grid.Kr : 1;
        std::vector<std::string> axes{"time", "individual", "state"};
        std::vector<int> dims{intervals + 1, individuals, states};
        if (by_duration) {
          axes.push_back("duration");
          dims.push_back(cells);
          // The outputs of a solve share one duration axis.
          for (int k = static_cast<int>(out.durations.size()); k < cells; ++k) {
            out.durations.push_back((k + 0.5) * grid.h);
          }
        }
        const std::size_t size =
            portfolio::probability_assembly_size(individuals, intervals + 1, states, cells);
        if (type == 3) {
          values.arrays.push_back(
              {"tail_duration", axes, dims, std::vector<double>(size, grid.probability.value)});
        }
        std::vector<double> buf(size);
        portfolio::detail::fill_output(buf.data(), size, unrecorded, threads);
        values.arrays.push_back(
            {prob_names[type], std::move(axes), std::move(dims), std::move(buf)});
      }
      out.outputs.push_back(std::move(values));
      continue;
    }
    const PlannedView& view = whole.views[view_index++];
    OutputResult values{view.name, {}};
    values.arrays.reserve(view.leaves.size());
    const int rows = view.terminal ? 1 : intervals;
    const std::size_t leaf_size = portfolio::cashflow_assembly_size(individuals, rows);
    for (const std::string& leaf : view.leaves) {
      if (view.terminal) {
        values.arrays.push_back(
            {leaf, {"individual"}, {individuals}, threading::make_zeros(leaf_size, threads)});
      } else {
        values.arrays.push_back({leaf,
                                 {"interval", "individual"},
                                 {intervals, individuals},
                                 threading::make_zeros(leaf_size, threads)});
      }
    }
    out.outputs.push_back(std::move(values));
  }
  return out;
}

// Execute planned buckets in descending max-horizon order, passing each bucket
// and its sliced People descriptor to `on_bucket` without retaining prior buckets.
template <class OnBucket>
inline void for_each_bucket_in_order(const StateSpace& space, const People& everybody,
                                     const Division& division, OnBucket&& on_bucket) {
  const auto& buckets = division.plan.buckets;
  for (int position : division.plan.solve_order) {
    const portfolio::Bucket& bucket = buckets[static_cast<std::size_t>(position)];
    People people;
    people.rows = &bucket.indices;
    std::vector<int> source_rows;
    if (everybody.rows != nullptr) {
      source_rows.reserve(bucket.indices.size());
      for (int row : bucket.indices) {
        source_rows.push_back((*everybody.rows)[row]);
      }
      people.rows = &source_rows;
    }
    people.count = static_cast<int>(bucket.indices.size());
    people.grid = everybody.grid;
    people.grid.steps = bucket.n_steps_max;
    people.grid.allow_partial_record = true;
    const auto& group = division.groups.groups[static_cast<std::size_t>(bucket.initial_group)];
    for (int state : group.states) {
      const std::string& name = space.states[static_cast<std::size_t>(state)];
      for (const InitialState& start : everybody.initial) {
        if (start.state == name) {
          people.initial.push_back({name, select_values(start.mass, &bucket.indices),
                                    select_values(start.duration, &bucket.indices)});
        }
      }
    }
    if (!bucket.uniform_horizon) {
      for (int row : bucket.indices) {
        people.stop_steps.push_back(division.steps[static_cast<std::size_t>(row)]);
      }
    }
    on_bucket(bucket, people);
  }
}

// Solves each bucket in descending horizon order and scatters its outputs
// directly into the pre-allocated portfolio result so peak memory stays bounded
// by one bucket rather than holding every bucket simultaneously.
template <bool Sum = false>
inline Result solve_division(const Problem& problem, const Planned& whole, const People& everybody,
                             const Division& division) {
  plan::GridInput longest = everybody.grid;
  longest.steps = division.plan.max_steps;
  longest.allow_partial_record = true;
  const plan::Grid longest_grid = plan::make_grid(longest);

  const int individuals = Sum ? 1 : everybody.count;
  const int intervals = plan::recording_intervals(longest_grid.N, longest_grid.record_every);
  const int t_max = intervals + 1;
  std::vector<int> recorded_rows(static_cast<std::size_t>(everybody.count));
  for (int i = 0; i < everybody.count; ++i) {
    recorded_rows[static_cast<std::size_t>(i)] =
        std::min(division.steps[static_cast<std::size_t>(i)] / longest_grid.record_every,
                 intervals) +
        1;
  }

  const double unrecorded = Sum ? 0.0 : std::numeric_limits<double>::quiet_NaN();
  Result out = allocate_portfolio_result(problem, whole, longest_grid, individuals, unrecorded);
  const int states = static_cast<int>(out.states.size());

  bool have_report = false;
  for_each_bucket_in_order(
      problem.description.ss, everybody, division,
      [&](const portfolio::Bucket& bucket, const People& people) {
        const Result part = solve_people(problem, people);
        if (!have_report) {
          out.report = part.report;
          have_report = true;
        } else {
          if (out.report.kernel != part.report.kernel)
            out.report.kernel = "mixed";
          if (out.report.device != part.report.device)
            out.report.device = "mixed";
          if (out.report.fallback_reason.empty())
            out.report.fallback_reason = part.report.fallback_reason;
          out.report.chunks += part.report.chunks;
          out.report.row_groups = std::max(out.report.row_groups, part.report.row_groups);
          out.report.prepared_plan = out.report.prepared_plan || part.report.prepared_plan;
        }
        std::vector<int> state_map;
        state_map.reserve(part.states.size());
        for (const std::string& state : part.states) {
          const auto at = std::find(out.states.begin(), out.states.end(), state);
          state_map.push_back(static_cast<int>(at - out.states.begin()));
        }

        for (std::size_t oi = 0; oi < out.outputs.size(); ++oi) {
          OutputResult& dst_out = out.outputs[oi];
          const OutputResult& src_out = part.outputs[oi];
          if (std::holds_alternative<ProbabilityOutput>(problem.request.outputs[oi])) {
            for (ResultArray& dst_arr : dst_out.arrays) {
              if (dst_arr.name == "tail_duration")
                continue;
              const bool by_duration = dst_arr.dimensions.size() > 3;
              const int cells = by_duration ? longest_grid.Kr : 1;
              const ResultArray* src_arr = find_array(src_out, dst_arr.name);
              portfolio::ProbabilityBucketView view;
              view.indices = bucket.indices.data();
              view.count = static_cast<int>(bucket.indices.size());
              if (src_arr != nullptr) {
                view.data = src_arr->values.data();
                view.r_bk = src_arr->dimensions[0];
                view.state_map = state_map.data();
                view.s_bk = src_arr->dimensions[2];
                view.kr_bk = by_duration ? src_arr->dimensions[3] : 1;
              }
              if (!portfolio::scatter_probability_bucket<Sum>(view, recorded_rows.data(),
                                                              individuals, t_max, states, cells,
                                                              dst_arr.values.data())) {
                fail("Output '%s' contains a non-finite value.", dst_out.name.c_str());
              }
            }
          } else {
            for (ResultArray& dst_arr : dst_out.arrays) {
              const bool terminal = (dst_arr.dimensions.size() == 1);
              const ResultArray* src_arr = find_array(src_out, dst_arr.name);
              portfolio::CashflowBucketView view;
              view.indices = bucket.indices.data();
              view.count = static_cast<int>(bucket.indices.size());
              if (src_arr != nullptr) {
                view.data = src_arr->values.data();
                view.r_bk = terminal ? 1 : src_arr->dimensions[0];
              }
              const bool ok =
                  terminal ? portfolio::scatter_cashflow_1d_bucket<Sum>(view, dst_arr.values.data())
                           : portfolio::scatter_cashflow_2d_bucket<Sum>(view, intervals,
                                                                        dst_arr.values.data());
              if (!ok) {
                fail("Output '%s' contains a non-finite value.", dst_out.name.c_str());
              }
            }
          }
        }
      });
  if constexpr (Sum) {
    for (const auto& output : out.outputs) {
      for (const auto& array : output.arrays) {
        if (!all_finite(array.values.data(), array.values.size(), problem.execution.threads)) {
          fail("Weighted total for output '%s' is not finite. Reduce the size of the weights.",
               output.name.c_str());
        }
      }
    }
  }
  return out;
}

}  // namespace detail
}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_SOLVE_PORTFOLIO_H
