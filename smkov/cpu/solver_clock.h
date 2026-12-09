#ifndef SMKOV_SOLVER_DETAIL_SOLVER_CLOCK_H
#define SMKOV_SOLVER_DETAIL_SOLVER_CLOCK_H

#include <chrono>

namespace smkov::detail {

inline double wall_time() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace smkov::detail

#endif  // SMKOV_SOLVER_DETAIL_SOLVER_CLOCK_H
