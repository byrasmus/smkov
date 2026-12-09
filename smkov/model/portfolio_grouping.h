// Structural initial-state grouping shared by CPU and GPU portfolio planning.

#ifndef SMKOV_DETAIL_PORTFOLIO_GROUPING_H
#define SMKOV_DETAIL_PORTFOLIO_GROUPING_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include <smkov/model/plan.h>
#include <smkov/model/initial_mass.h>

namespace smkov {
namespace portfolio {

struct InitialGroup {
  std::vector<int> states;
  int reachable_count = 0;
  bool pure = false;
};

struct InitialGroups {
  std::vector<InitialGroup> groups;
  std::vector<int> all_states;
  bool can_prune = false;
};

namespace detail {

inline bool valid_portfolio_mass(double mass) {
  return std::isfinite(mass) && mass >= 0.0;
}

inline void assign_positive_masses(const plan::InitialMassColumn<const double>& column, int state,
                                   int mixture, int* individual_group, std::size_t individuals) {
  const auto add_state = [state, mixture](int& group) { group = group < 0 ? state : mixture; };
  if (column.length == 1) {
    if (column.values[0] > 0.0)
      std::for_each(individual_group, individual_group + individuals, add_state);
    return;
  }
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    if (column.values[individual] > 0.0)
      add_state(individual_group[individual]);
  }
}

inline std::vector<int> canonical_groups(const plan::detail::StateGraph& graph,
                                         const std::vector<int>& start, std::vector<char> all_seen,
                                         InitialGroups& result) {
  std::map<std::vector<char>, int> signatures;
  std::vector<int> canonical;
  canonical.reserve(start.size() + 1);
  const auto register_group = [&](std::vector<char> seen) -> InitialGroup& {
    const auto group_id = static_cast<int>(result.groups.size());
    const auto entry = signatures.try_emplace(std::move(seen), group_id);
    canonical.push_back(entry.first->second);
    if (entry.second) {
      const auto& mask = entry.first->first;
      const auto count = static_cast<int>(std::count(mask.begin(), mask.end(), 1));
      result.groups.push_back({{}, count, false});
    }
    return result.groups[entry.first->second];
  };
  for (int state : start) {
    auto& group = register_group(plan::detail::reachable_states(graph, &state, 1));
    group.states.push_back(state);
    group.pure = group.states.size() == 1;
  }
  const auto existing = signatures.find(all_seen);
  if (existing != signatures.end() &&
      result.groups[existing->second].states.size() == start.size()) {
    canonical.push_back(existing->second);
  } else {
    const auto group_id = static_cast<int>(result.groups.size());
    canonical.push_back(group_id);
    const auto count = static_cast<int>(std::count(all_seen.begin(), all_seen.end(), 1));
    result.groups.push_back({start, count, false});
  }
  return canonical;
}

template <class ResolveInitial>
inline InitialGroups classify_initial_groups_impl(int state_count, const std::vector<int>& from,
                                                  const std::vector<int>& to,
                                                  const std::vector<int>& start,
                                                  int* individual_group, std::size_t individuals,
                                                  ResolveInitial resolve_initial) {
  if (state_count <= 0 || individuals == 0 || individual_group == nullptr || start.empty() ||
      start.size() > static_cast<std::size_t>(state_count)) {
    fail("internal: invalid dimensions for initial-state grouping");
  }

  InitialGroups result;
  const auto graph = plan::detail::make_state_graph(state_count, from, to);
  auto seen = plan::detail::reachable_states(graph, start.data(), start.size());
  result.all_states = plan::detail::ordered_states(seen, start);
  const auto state_groups = static_cast<int>(start.size());
  const auto union_count = static_cast<int>(result.all_states.size());
  if (state_groups == 1) {
    result.groups.push_back({start, union_count, true});
    std::fill_n(individual_group, individuals, 0);
    return result;
  }

  auto distinct = start;
  std::sort(distinct.begin(), distinct.end());
  if (std::adjacent_find(distinct.begin(), distinct.end()) != distinct.end())
    fail("Initial states must be unique. Check the initial distribution.");
  const auto canonical = canonical_groups(graph, start, std::move(seen), result);
  const int* positions = resolve_initial(state_groups);

  const int first_group = positions[0];
  const int first_canonical = canonical[first_group < 0 ? state_groups : first_group];
  bool multiple_groups = false;
  bool smaller_group = false;
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    const int position = positions[individual];
    const int group = canonical[position < 0 ? state_groups : position];
    individual_group[individual] = group;
    multiple_groups |= group != first_canonical;
    smaller_group |= result.groups[group].reachable_count < union_count;
  }
  result.can_prune = multiple_groups && smaller_group;
  return result;
}

}  // namespace detail

// Group IDs follow declaration order, merging states with identical reachability.
// Mass columns are read in place. A row with no positive mass uses the mixture group.
inline InitialGroups classify_initial_groups(
    int state_count, const std::vector<int>& from, const std::vector<int>& to,
    const std::vector<int>& start, const std::vector<plan::InitialMassColumn<const double>>& masses,
    int* individual_group, std::size_t individuals) {
  if (masses.size() != start.size()) {
    fail("internal: invalid dimensions for initial-state grouping");
  }
  for (std::size_t state = 0; state < masses.size(); ++state) {
    const auto& column = masses[state];
    if (column.values == nullptr || (column.length != 1 && column.length != individuals))
      fail("internal: invalid mass column for initial-state grouping");
    if (!std::all_of(column.values, column.values + column.length, detail::valid_portfolio_mass))
      fail(
          "Initial mass column %d must contain finite and non-negative values. "
          "Check the initial distribution.",
          static_cast<int>(state) + 1);
  }
  return detail::classify_initial_groups_impl(
      state_count, from, to, start, individual_group, individuals, [&](int state_groups) {
        std::fill_n(individual_group, individuals, -1);
        for (int group = 0; group < state_groups; ++group) {
          detail::assign_positive_masses(masses[group], group, state_groups, individual_group,
                                         individuals);
        }
        return individual_group;
      });
}

// Each index is a zero-based position in the declared starting states.
inline InitialGroups classify_indexed_initial_groups(int state_count, const std::vector<int>& from,
                                                     const std::vector<int>& to,
                                                     const std::vector<int>& start,
                                                     const int* positions, int* individual_group,
                                                     std::size_t individuals) {
  if (state_count < 1 || start.size() > static_cast<std::size_t>(state_count)) {
    fail("internal: invalid dimensions for initial-state grouping");
  }
  plan::validate_initial_indices(positions, individuals, static_cast<int>(start.size()));
  return detail::classify_initial_groups_impl(state_count, from, to, start, individual_group,
                                              individuals, [&](int) { return positions; });
}

}  // namespace portfolio
}  // namespace smkov

#endif  // SMKOV_DETAIL_PORTFOLIO_GROUPING_H
