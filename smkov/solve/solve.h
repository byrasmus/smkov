// smkov solve: plan, batch and solve a model by name in one call.
//
// A model binds expressions to a checked topology. A solve provides the
// initial distribution, grid and output selection and returns named arrays.
// People who can reach different states, or have different horizons, are solved
// in buckets.
//
// The R package plans with the same plan_model() and batch, and adds what is
// R's own: functions evaluated in R at every step, kernels compiled for the
// model and a probability function.

#ifndef SMKOV_SOLVE_H
#define SMKOV_SOLVE_H

#include <smkov/solve/aggregate.h>

#include <algorithm>
#include <cmath>

namespace smkov {
namespace model {
namespace detail {

// A callback of individual, time and duration fills a table over every step and duration cell
// of each person in a batch. Batches hold so few people that one such table fits in this size.
constexpr double kCallbackTableBytes = 64.0 * 1024 * 1024;

inline bool callback_on_every_axis(const Function& function) {
  if (function.terms) {
    for (const auto& term : *function.terms) {
      for (const Function& part : term) {
        if (callback_on_every_axis(part))
          return true;
      }
    }
    return false;
  }
  return function.evaluate_block && (function.axes & Function::all) == Function::all;
}

// The largest batch whose callback tables fit in kCallbackTableBytes, at most `batch_size`.
inline int callback_batch_size(const Model& model, const Cashflows& cashflows,
                               const plan::GridInput& grid_input, int batch_size) {
  bool found = false;
  const auto transitions = static_cast<int>(model.state_space().from.size());
  for (int transition = 0; transition < transitions; ++transition)
    found = found || callback_on_every_axis(model.intensity(transition));
  for (const auto& component : cashflows.components) {
    for (const auto& payment : component.payments) {
      found =
          found || callback_on_every_axis(payment.amount) || callback_on_every_axis(payment.weight);
    }
  }
  for (const auto& core : cashflows.cores)
    found = found || callback_on_every_axis(core.second);
  if (!found)
    return batch_size;
  const plan::Grid grid = plan::describe_grid(grid_input);
  const double per_person = 8.0 * std::max(1, grid.N) * std::max(1, grid.Wt);
  return static_cast<int>(
      std::clamp(std::floor(kCallbackTableBytes / per_person), 1.0, double(batch_size)));
}

inline void check_individuals(const SolveRequest& request) {
  if (request.individuals < 1) {
    fail("`individuals` must be at least 1 (got %d).", request.individuals);
  }
}

inline void describe_projection(Problem& problem, bool allow_empty_outputs = false) {
  const Model& model = problem.model;
  const SolveRequest& request = problem.request;
  const Cashflows& cashflows = problem.cashflows;
  if (!allow_empty_outputs && request.outputs.empty() && !problem.execution.on_record)
    fail("Request at least one output.");
  check_initial(request.initial, request.individuals,
                !request.aggregation && request.check_unit_mass);
  Description& description = problem.description;
  description.ss = model.state_space();
  for (const auto& start : request.initial)
    description.initial.push_back(start.state);
  detail::describe_cashflows(description, cashflows, request.individuals);
  std::set<std::string> names;
  for (const Output& output : request.outputs) {
    const auto* p = std::get_if<ProbabilityOutput>(&output);
    const std::string& name = p ? p->name : std::get<CashflowOutput>(output).name;
    if (name.empty() || !names.insert(name).second)
      fail("Output names must be unique and non-empty ('%s').", name.c_str());
    if (p) {
      if (problem.probability >= 0 || p->type < plan::OUTPUT_STATE || p->type > plan::OUTPUT_FULL) {
        fail("Request one valid probability output ('%s').", name.c_str());
      }
      problem.probability = p->type;
    } else {
      const auto& v = std::get<CashflowOutput>(output);
      if (cashflows.components.empty())
        fail("Output '%s' requires cashflows.", name.c_str());
      detail::check_weight(v.weight, name);
      description.views.push_back({name, v.type, v.members, detail::weighted(v.weight), v.terminal,
                                   v.columns, v.frame, v.coeffs});
      problem.views.push_back(&v);
    }
  }
  description.record = problem.probability >= 0 || static_cast<bool>(problem.execution.on_record);
}

}  // namespace detail

// Reusable topology and output routing. Each solve still binds fresh functions,
// values and grids. A change to the routing (e.g. events that no longer share
// dates) uses the ordinary planner for that solve.
class ProjectionPlan {
 public:
  explicit ProjectionPlan(Description description)
      : description_(std::move(description)), planned_(plan_model(description_)) {}

  const Planned* match(const Description& description) const {
    return description == description_ ? &planned_ : nullptr;
  }

 private:
  Description description_;
  Planned planned_;
};

inline ProjectionPlan prepare_projection(const Model& model, const SolveRequest& request,
                                         const Cashflows& cashflows = {}) {
  detail::check_individuals(request);
  const Execution execution(1);
  detail::Problem problem{model, request, cashflows, execution, {}, {}};
  detail::describe_projection(problem);
  return ProjectionPlan(std::move(problem.description));
}

namespace detail {

inline std::vector<BucketDescription> describe_buckets(const StateSpace& space,
                                                       const Division& division) {
  std::vector<BucketDescription> out;
  out.reserve(division.plan.buckets.size());
  for (const auto& bucket : division.plan.buckets) {
    BucketDescription bd;
    bd.individuals = static_cast<int>(bucket.indices.size());
    bd.min_steps = bucket.n_steps_min;
    bd.max_steps = bucket.n_steps_max;
    bd.uniform_horizon = bucket.uniform_horizon;
    const auto& grp = division.groups.groups[static_cast<std::size_t>(bucket.initial_group)];
    for (int state : grp.states) {
      bd.initial_states.push_back(space.states[static_cast<std::size_t>(state)]);
    }
    out.push_back(std::move(bd));
  }
  return out;
}

inline Result solve_projection(const Model& model, const SolveRequest& request,
                               const Cashflows& cashflows, const Execution& execution,
                               const ProjectionPlan* prepared) {
  check_individuals(request);
  if (execution.threads < 1) {
    fail("`threads` must be at least 1 (got %d).", execution.threads);
  }
  if (execution.batch_size < 1) {
    fail("`batch_size` must be at least 1 (got %d).", execution.batch_size);
  }
  Execution limited = execution;
  detail::Problem problem{model, request, cashflows, limited, {}, {}};
  detail::describe_projection(problem);
  if (prepared != nullptr)
    problem.prepared = prepared->match(problem.description);

  detail::People everybody{nullptr, request.individuals, request.initial, request.grid, {}};
  std::vector<int> steps;
  if (!request.horizons.empty()) {
    steps = plan::resolve_horizons(request.horizons.data(), request.horizons.size(),
                                   request.grid.steps_per_unit,
                                   static_cast<std::size_t>(request.individuals));
    everybody.grid.steps = *std::max_element(steps.begin(), steps.end());
    everybody.grid.allow_partial_record = true;
  }
  const bool has_horizons = !steps.empty();
  limited.batch_size =
      detail::callback_batch_size(model, cashflows, everybody.grid, execution.batch_size);
  auto run_single_batch = [&]() -> Result {
    const double t0 = smkov::detail::wall_time();
    Result out = detail::solve_people(problem, everybody);
    const double dt = smkov::detail::wall_time() - t0;
    ProgressEvent ev{1,  1,  everybody.count,  everybody.count, dt,
                     dt, 0.0, out.report.kernel, out.report.device};
    out.report.batches.push_back(ev);
    if (problem.execution.on_progress) {
      problem.execution.on_progress(ev);
    }
    return out;
  };
  if (!request.aggregation && !has_horizons && request.individuals <= limited.batch_size &&
      (request.initial.size() < 2 || request.individuals < 2 ||
       static_cast<bool>(execution.on_record)))
    return run_single_batch();
  const Planned local = problem.prepared ? Planned{} : plan_model(problem.description);
  const Planned& planned = problem.prepared ? *problem.prepared : local;
  const plan::Grid grid = plan::describe_grid(everybody.grid);
  if (request.aggregation) {
    return detail::solve_aggregate(problem, planned, std::move(everybody), std::move(steps),
                                   grid.N);
  }
  const auto division = detail::divide(problem, everybody, grid.N, std::move(steps));
  const auto& buckets = division.plan.buckets;
  Result out =
      (buckets.size() == 1 && buckets[0].uniform_horizon && grid.N % grid.record_every == 0)
          ? run_single_batch()
          : detail::solve_division(problem, planned, everybody, division);
  if (has_horizons || division.groups.can_prune) {
    out.buckets = describe_buckets(problem.description.ss, division);
  }
  return out;
}

}  // namespace detail

inline SolveDescription describe(const Model& model, const SolveRequest& request,
                                 const Cashflows& cashflows = {},
                                 const Execution& execution = {}) {
  detail::check_individuals(request);
  if (execution.threads < 1) {
    fail("`threads` must be at least 1 (got %d).", execution.threads);
  }
  if (execution.batch_size < 1) {
    fail("`batch_size` must be at least 1 (got %d).", execution.batch_size);
  }
  detail::Problem problem{model, request, cashflows, execution, {}, {}};
  detail::describe_projection(problem, true);

  detail::People everybody{nullptr, request.individuals, request.initial, request.grid, {}};
  std::vector<int> steps;
  if (!request.horizons.empty()) {
    steps = plan::resolve_horizons(request.horizons.data(), request.horizons.size(),
                                   request.grid.steps_per_unit,
                                   static_cast<std::size_t>(request.individuals));
    everybody.grid.steps = *std::max_element(steps.begin(), steps.end());
    everybody.grid.allow_partial_record = true;
  }
  const plan::Grid grid = plan::describe_grid(everybody.grid);
  const Planned planned = plan_model(problem.description);
  const StateSpace& space = problem.description.ss;

  SolveDescription out;
  out.individuals = request.individuals;
  out.steps = grid.N;
  out.steps_per_unit = everybody.grid.steps_per_unit;
  out.record_every = grid.record_every;
  out.intervals = plan::recording_intervals(grid.N, grid.record_every);
  out.duration_cells = grid.Kr;
  out.has_tail = grid.has_tail;
  out.times.resize(static_cast<std::size_t>(out.intervals) + 1u);
  for (int i = 0; i <= out.intervals; ++i) {
    out.times[static_cast<std::size_t>(i)] =
        static_cast<double>(i) * static_cast<double>(grid.record_every) * grid.h;
  }

  for (int state : planned.states) {
    out.states.push_back(space.states[static_cast<std::size_t>(state)]);
  }
  for (int hp : planned.has_point) {
    out.point_states += hp != 0 ? 1 : 0;
  }

  const bool check_portfolio =
      !steps.empty() ||
      (!execution.on_record && request.initial.size() >= 2 && request.individuals >= 2);
  if (check_portfolio) {
    const auto division = detail::divide(problem, everybody, grid.N, steps);
    if (!steps.empty() || division.groups.can_prune) {
      out.states.clear();
      out.states.reserve(division.groups.all_states.size());
      out.point_states = 0;
      for (int state : division.groups.all_states) {
        const std::string& nm = space.states[static_cast<std::size_t>(state)];
        out.states.push_back(nm);
        for (const auto& start : request.initial) {
          if (start.state == nm) {
            ++out.point_states;
            break;
          }
        }
      }
      out.batches = static_cast<int>(division.plan.buckets.size());
      out.buckets = detail::describe_buckets(space, division);
    } else {
      out.batches = (request.individuals + execution.batch_size - 1) / execution.batch_size;
    }
  } else {
    out.batches = (request.individuals + execution.batch_size - 1) / execution.batch_size;
  }

  const double out_individuals = static_cast<double>(request.aggregation ? 1 : request.individuals);
  const double times_count = static_cast<double>(out.intervals) + 1.0;
  std::size_t view_index = 0;
  out.outputs.reserve(request.outputs.size());
  for (const Output& output : request.outputs) {
    if (const auto* p = std::get_if<ProbabilityOutput>(&output)) {
      OutputDescription od;
      od.name = p->name;
      od.is_probability = true;
      od.probability_type = p->type;
      const int mask = plan::record_mask(p->type, grid.probability.set);
      const double cells = plan::record_values(
          mask, times_count, out_individuals, static_cast<int>(out.states.size()), out.point_states,
          grid.Kr);
      od.bytes = 8.0 * cells;
      out.outputs.push_back(std::move(od));
    } else {
      const PlannedView& view = planned.views[view_index++];
      OutputDescription od;
      od.name = view.name;
      od.is_probability = false;
      od.terminal = view.terminal;
      od.leaves = view.leaves;
      const double rows = view.terminal ? 1.0 : static_cast<double>(out.intervals);
      od.bytes = 8.0 * static_cast<double>(view.leaves.size()) * rows * out_individuals;
      out.outputs.push_back(std::move(od));
    }
  }
  return out;
}

inline Result solve(const Model& model, const SolveRequest& request,
                    const Cashflows& cashflows = {}, const Execution& execution = {}) {
  return detail::solve_projection(model, request, cashflows, execution, nullptr);
}

inline Result solve_prepared(const ProjectionPlan& plan, const Model& model,
                             const SolveRequest& request, const Cashflows& cashflows = {},
                             const Execution& execution = {}) {
  return detail::solve_projection(model, request, cashflows, execution, &plan);
}

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_SOLVE_H
