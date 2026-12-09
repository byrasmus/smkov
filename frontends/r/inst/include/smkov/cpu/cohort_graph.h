#ifndef SMKOV_SOLVER_DETAIL_COHORT_GRAPH_H
#define SMKOV_SOLVER_DETAIL_COHORT_GRAPH_H

#include <smkov/model/cashflow_kind.h>
#include <smkov/model/reachability.h>

namespace smkov::detail {

template <class SolverT, class Mask>
inline void mark_cohort_downstream(const SolverT& solver, const Mask& is_cohort, Mask& downstream) {
  const auto visit_targets = [&](int state, const auto& mark) {
    for (int exit : solver.st[state].exits) {
      const int target = solver.exits[exit].target;
      if (target >= 0 && target < solver.S)
        mark(target);
    }
  };
  // Seed with exit targets so a cohort state is marked only if a path leads to it.
  const auto seed = [&](const auto& mark) {
    for (int state = 0; state < solver.S; ++state) {
      if (is_cohort[state])
        visit_targets(state, mark);
    }
  };
  mark_reachable(downstream, seed, visit_targets);
}

// CPU and OpenCL share structural eligibility. The callers own constraints on
// kernel shape and expression support.
template <class Solver, class Mask, class AddCohort, class CheckCohort>
bool classify_cohort(const Solver& solver, Mask& cohort, Mask& downstream, Mask& upstream,
                     const AddCohort& add_cohort, const CheckCohort& check_cohort) {
  cohort.assign(solver.S, false);
  downstream.assign(solver.S, false);
  upstream.assign(solver.S, false);
  bool has_cohort = false;
  for (int state = 0; state < solver.S; ++state) {
    if (!solver.st[state].empty && !solver.st[state].scalar) {
      cohort[state] = true;
      has_cohort = true;
      add_cohort(state);
    }
  }
  if (!has_cohort)
    return false;

  mark_cohort_downstream(solver, cohort, downstream);
  for (int state = 0; state < solver.S; ++state) {
    if (cohort[state] && (downstream[state] || !check_cohort(solver.st[state])))
      return false;
  }
  for (int state = 0; state < solver.S; ++state) {
    if (downstream[state]) {
      if (!solver.st[state].scalar || !solver.st[state].exits.empty())
        return false;
    } else if (!cohort[state]) {
      upstream[state] = true;
    }
  }
  // Transition lumps for an exit into a downstream state belong to its source.
  for (const auto& task : solver.tasks) {
    if (task.state >= 0 && task.state < solver.S && downstream[task.state] &&
        task.kind != model::TRANSITION_LUMP)
      return false;
  }
  return true;
}

}  // namespace smkov::detail

#endif  // SMKOV_SOLVER_DETAIL_COHORT_GRAPH_H
