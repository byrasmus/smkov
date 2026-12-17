// Group a solve's bound inputs and project only the weighted representatives.

#ifndef SMKOV_DETAIL_SOLVE_AGGREGATE_H
#define SMKOV_DETAIL_SOLVE_AGGREGATE_H

#include <smkov/cpu/aggregate.h>
#include <smkov/solve/portfolio.h>

namespace smkov::model::detail {

struct AggregateKeys {
  std::vector<aggregate::NumericKey> columns;
  std::set<const Function*> seen;
  std::set<const std::vector<double>*> seen_covariates;
  bool uses_individual_index = false;

  void add(const Function& function, std::size_t individuals) {
    if (!(function.axes & Function::individual) || !seen.insert(&function).second)
      return;
    if (function.terms) {
      for (const auto& term : *function.terms) {
        for (const Function& part : term)
          add(part, individuals);
      }
    } else if (function.ir_binding) {
      const auto& binding = *function.ir_binding;
      const std::size_t width = binding.function->data_names().size();
      if (width > 0) {
        if (binding.x_packed && !seen_covariates.insert(binding.x_packed.get()).second)
          return;
        add_rows(binding.x_packed ? binding.x_packed->data() : nullptr,
                 binding.x_packed ? binding.x_packed->size() : 0u, width, individuals);
      }
    } else if (function.native_binding) {
      const auto& binding = *function.native_binding;
      add_rows(binding.x, binding.x_len, static_cast<std::size_t>(binding.nx), individuals);
    } else {
      // An opaque callback can read the original row index even when all supplied values agree.
      uses_individual_index = true;
    }
  }

 private:
  void add_rows(const double* values, std::size_t size, std::size_t width,
                std::size_t individuals) {
    check_bound_rows(values, size, width, individuals);
    for (std::size_t column = 0; column < width; ++column) {
      columns.push_back({values + column, width});
    }
  }
};

inline AggregateKeys aggregate_keys(const Problem& problem, const Planned& planned) {
  AggregateKeys keys;
  const std::size_t individuals = static_cast<std::size_t>(problem.request.individuals);
  for (const PlannedExit& exit : planned.exits) {
    keys.add(problem.model.intensity(exit.transition), individuals);
  }
  const auto& cashflows = problem.cashflows;
  for (const Task& task : planned.cf.tasks) {
    const auto& payment = cashflows.components[task.component].payments[task.payment];
    keys.add(task.core >= 0 ? cashflows.cores.at(payment.shared_core) : payment.amount,
             individuals);
    if (is_event(task.kind) && payment.event.size() > 1) {
      keys.columns.push_back({payment.event.data(), 1});
    }
  }
  for (const Attachment& attachment : planned.cf.atts) {
    if (attachment.weighted) {
      const auto& payment = cashflows.components[attachment.component].payments[attachment.payment];
      keys.add(payment.weight, individuals);
    }
  }
  for (const auto* view : problem.views) {
    keys.add(view->weight, individuals);
  }
  return keys;
}

inline aggregate::GroupPlan group_portfolio(const Problem& problem, const Planned& planned,
                                            const People& people, const std::vector<int>& steps) {
  const auto& weights = problem.request.aggregation->weights;
  if (!weights.empty() && weights.size() != 1 &&
      weights.size() != static_cast<std::size_t>(people.count)) {
    fail("`weights` must have one value or one per individual.");
  }
  std::vector<aggregate::NumericKey> numeric_keys;
  std::vector<const int*> int_keys;
  std::vector<int> row_index;
  if (problem.request.aggregation->explicit_keys) {
    for (const auto& col : problem.request.aggregation->double_keys) {
      if (col.size() != static_cast<std::size_t>(people.count))
        fail("Explicit aggregation key column length mismatch.");
      numeric_keys.push_back({col.data(), 1});
    }
    for (const auto& col : problem.request.aggregation->int_keys) {
      if (col.size() != static_cast<std::size_t>(people.count))
        fail("Explicit aggregation key column length mismatch.");
      int_keys.push_back(col.data());
    }
    if (!steps.empty()) {
      int_keys.push_back(steps.data());
    }
  } else {
    auto keys = aggregate_keys(problem, planned);
    if (keys.uses_individual_index) {
      row_index.resize(static_cast<std::size_t>(people.count));
      std::iota(row_index.begin(), row_index.end(), 0);
      int_keys.push_back(row_index.data());
    } else {
      numeric_keys = std::move(keys.columns);
      if (!steps.empty()) {
        int_keys.push_back(steps.data());
      }
    }
  }
  std::vector<const double*> masses, durations;
  std::vector<int> mass_lengths, duration_lengths;
  for (const auto& start : people.initial) {
    masses.push_back(start.mass.data());
    durations.push_back(start.duration.data());
    mass_lengths.push_back(static_cast<int>(start.mass.size()));
    duration_lengths.push_back(static_cast<int>(start.duration.size()));
  }
  return aggregate::group_keyed_individuals(
      people.count, numeric_keys.empty() ? nullptr : numeric_keys.data(),
      static_cast<int>(numeric_keys.size()), int_keys.empty() ? nullptr : int_keys.data(),
      static_cast<int>(int_keys.size()), weights.empty() ? nullptr : weights.data(),
      static_cast<int>(weights.size()), masses.data(), mass_lengths.data(), durations.data(),
      duration_lengths.data(), static_cast<int>(people.initial.size()), nullptr,
      problem.execution.threads);
}

inline Result solve_aggregate(const Problem& problem, const Planned& planned, People people,
                              std::vector<int> steps, int max_steps) {
  auto groups = group_portfolio(problem, planned, people, steps);
  if (!std::isfinite(groups.total_weight)) {
    fail("The sum of `weights` is too large. Reduce the size of the weights.");
  }
  const AggregationSummary summary{groups.n_in, groups.n_groups, groups.total_weight};
  const auto representatives = std::move(groups.rep);
  people.rows = &representatives;
  people.count = summary.groups;
  for (std::size_t state = 0; state < people.initial.size(); ++state) {
    people.initial[state].mass = std::move(groups.agg_mass[state]);
    people.initial[state].duration = std::move(groups.agg_dur[state]);
  }
  groups = {};
  check_initial(people.initial, people.count, false);
  if (!steps.empty()) {
    for (std::size_t i = 0; i < representatives.size(); ++i) {
      // Representatives are in first-occurrence order, so this compacts in place.
      steps[i] = steps[representatives[i]];
    }
    steps.resize(representatives.size());
  }
  const auto division = divide(problem, people, max_steps, std::move(steps));
  auto result = solve_division<true>(problem, planned, people, division);
  result.aggregation = summary;
  return result;
}

}  // namespace smkov::model::detail

#endif  // SMKOV_DETAIL_SOLVE_AGGREGATE_H
