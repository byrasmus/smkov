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

namespace smkov {
namespace model {

inline Result solve(const Model& model, const SolveRequest& request,
                    const Cashflows& cashflows = {}, const Execution& execution = {}) {
  if (request.individuals < 1) {
    fail("`individuals` must be at least 1 (got %d).", request.individuals);
  }
  if (execution.threads < 1) {
    fail("`threads` must be at least 1 (got %d).", execution.threads);
  }
  if (execution.batch_size < 1) {
    fail("`batch_size` must be at least 1 (got %d).", execution.batch_size);
  }
  if (request.outputs.empty())
    fail("Request at least one output.");
  detail::check_initial(request.initial, request.individuals, !request.aggregation);
  detail::Problem problem{model, request, cashflows, execution, {}, {}};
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

  detail::People everybody{nullptr, request.individuals, request.initial, request.grid, {}};
  std::vector<int> steps;
  if (!request.horizons.empty()) {
    steps = plan::resolve_horizons(request.horizons.data(), request.horizons.size(),
                                   request.grid.steps_per_unit,
                                   static_cast<std::size_t>(request.individuals));
    everybody.grid.steps = *std::max_element(steps.begin(), steps.end());
    everybody.grid.allow_partial_record = true;
  }
  if (!request.aggregation && steps.empty() && request.individuals <= execution.batch_size &&
      (request.initial.size() < 2 || request.individuals < 2))
    return detail::solve_people(problem, everybody);
  const auto planned = plan_model(description);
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

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_SOLVE_H
