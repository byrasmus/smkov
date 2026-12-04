// smkov solve: plan, batch and solve a model by name in one call.
//
// A model binds expressions to a checked topology. A solve provides the
// initial distribution, grid and output selection and returns named arrays.
//
// The R package plans with the same plan_model() and batch, and adds what is
// R's own: functions evaluated in R at every step, kernels compiled for the
// model and a probability function.

#ifndef SMKOV_SOLVE_H
#define SMKOV_SOLVE_H

#include "runtime/detail/model_solve_engine.h"

namespace smkov {
namespace model {

inline Result solve(const Model& model, const SolveRequest& request,
                    const Cashflows& cashflows = {}, const Execution& execution = {}) {
  if (request.individuals < 1 || execution.threads < 1)
    fail("Individuals and threads must be positive.");
  if (request.outputs.empty())
    fail("Request at least one output.");
  const plan::Grid grid = plan::make_grid(request.grid);
  detail::check_initial(request.initial, request.individuals);
  Description description;
  description.ss = model.state_space();
  for (const auto& start : request.initial)
    description.initial.push_back(start.state);
  detail::describe_cashflows(description, cashflows, request.individuals);
  int probability = -1;
  std::vector<const CashflowOutput*> views;
  std::set<std::string> names;
  for (const Output& output : request.outputs) {
    const auto* p = std::get_if<ProbabilityOutput>(&output);
    const std::string& name = p ? p->name : std::get<CashflowOutput>(output).name;
    if (name.empty() || !names.insert(name).second)
      fail("Output names must be unique and non-empty ('%s').", name.c_str());
    if (p) {
      if (probability >= 0 || p->type < plan::OUTPUT_STATE || p->type > plan::OUTPUT_FULL) {
        fail("Request one valid probability output ('%s').", name.c_str());
      }
      probability = p->type;
    } else {
      const auto& v = std::get<CashflowOutput>(output);
      if (cashflows.components.empty())
        fail("Output '%s' requires cashflows.", name.c_str());
      detail::check_weight(v.weight, name);
      description.views.push_back({name, v.type, v.members, detail::weighted(v.weight), v.terminal,
                                   v.columns, v.frame, v.coeffs});
      views.push_back(&v);
    }
  }
  description.record = probability >= 0;
  detail::SolveStorage storage;
  const auto function = [&](const detail::Expression& x) -> const Function& {
    if (x.transition >= 0)
      return model.intensity(x.transition);
    if (x.view >= 0)
      return views[x.view]->weight;
    const auto& payment = cashflows.components[x.component].payments[x.payment];
    if (x.weight)
      return payment.weight;
    if (x.core >= 0)
      return cashflows.cores.at(payment.shared_core);
    return payment.amount;
  };
  const detail::Answer answer = [&](const detail::Expression& x, const batch::Context& context) {
    return detail::tabulate(function(x), context, storage, execution.threads);
  };
  const detail::EventValues events = [&](int component, int payment) {
    return cashflows.components[component].payments[payment].event;
  };
  auto solved = detail::run(description, grid, request.individuals, request.initial, answer,
                            probability, events, execution, storage.row_functions);
  return detail::collect(solved, description, request, grid, execution.threads);
}

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_SOLVE_H
