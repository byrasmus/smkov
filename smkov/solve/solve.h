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

inline void describe_projection(Problem& problem) {
  const Model& model = problem.model;
  const SolveRequest& request = problem.request;
  const Cashflows& cashflows = problem.cashflows;
  if (request.outputs.empty())
    fail("Request at least one output.");
  check_initial(request.initial, request.individuals, !request.aggregation);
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
  description.record = problem.probability >= 0;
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
  limited.batch_size =
      detail::callback_batch_size(model, cashflows, everybody.grid, execution.batch_size);
  if (!request.aggregation && steps.empty() && request.individuals <= limited.batch_size &&
      (request.initial.size() < 2 || request.individuals < 2))
    return detail::solve_people(problem, everybody);
  const Planned local = problem.prepared ? Planned{} : plan_model(problem.description);
  const Planned& planned = problem.prepared ? *problem.prepared : local;
  const plan::Grid grid = plan::describe_grid(everybody.grid);
  if (request.aggregation) {
    return detail::solve_aggregate(problem, planned, std::move(everybody), std::move(steps),
                                   grid.N);
  }
  const auto division = detail::divide(problem, everybody, grid.N, std::move(steps));
  const auto& buckets = division.plan.buckets;
  if (buckets.size() == 1 && buckets[0].uniform_horizon && grid.N % grid.record_every == 0)
    return detail::solve_people(problem, everybody);
  return detail::solve_division(problem, planned, everybody, division);
}

}  // namespace detail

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
