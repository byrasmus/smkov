#ifndef SMKOV_PLAN_DETAIL_REACHABILITY_H
#define SMKOV_PLAN_DETAIL_REACHABILITY_H

#include <cstddef>
#include <vector>

namespace smkov::detail {

// Both providers supply valid indices into the initially clear mask.
template <class Mask, class Seed, class VisitTargets>
inline void mark_reachable(Mask& seen, const Seed& seed, const VisitTargets& visit_targets) {
  std::vector<int> queue;
  const auto mark = [&](int state) {
    if (!seen[state]) {
      seen[state] = true;
      queue.push_back(state);
    }
  };
  seed(mark);
  for (std::size_t position = 0; position < queue.size(); ++position) {
    visit_targets(queue[position], mark);
  }
}

}  // namespace smkov::detail

#endif  // SMKOV_PLAN_DETAIL_REACHABILITY_H
