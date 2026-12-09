#ifndef SMKOV_PROB_FRAME_DETAIL_HELPERS_H
#define SMKOV_PROB_FRAME_DETAIL_HELPERS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <smkov/base/checked_size.h>
#include <smkov/base/error.h>
#include <smkov/model/plan.h>

namespace smkov {
namespace prob_frame {

struct Source;
struct StateSource;

namespace detail {

inline void check_indices(const std::vector<std::size_t>& indices, std::size_t limit,
                          const char* what) {
  for (std::size_t index : indices) {
    if (index >= limit)
      fail("internal: a probability frame %s is out of range", what);
  }
}

// False for zero and for NaN.
inline bool has_probability(double value) {
  return value > 0.0 || value < 0.0;
}

// A time or duration in steps, whole where it is on the grid as the solver
// places times.
inline double in_steps(double x, double steps_per_unit) {
  const double steps = x * steps_per_unit;
  const double whole = std::nearbyint(steps);
  return std::fabs(steps - whole) <= plan::detail::snap_tolerance() ? whole : steps;
}

inline bool same_steps(double a, double b) {
  return std::fabs(a - b) <= plan::detail::snap_tolerance();
}

// The sum of two parts at one duration, a part without probability left out.
inline double combined(double a, double b) {
  if (!has_probability(b))
    return a;
  return has_probability(a) ? a + b : b;
}

// Sorted, deduplicated wanted durations in grid steps.
inline std::vector<double> prepare_wanted_durations(const std::vector<double>& durations,
                                                    double steps_per_unit) {
  std::vector<double> wanted;
  wanted.reserve(durations.size());
  for (double duration : durations)
    wanted.push_back(in_steps(duration, steps_per_unit));
  std::sort(wanted.begin(), wanted.end());
  std::vector<double> unique;
  unique.reserve(wanted.size());
  for (double steps : wanted) {
    if (unique.empty() || !same_steps(unique.back(), steps))
      unique.push_back(steps);
  }
  return unique;
}

struct PointMass {
  double value = 0.0;
  double steps = 0.0;
  double duration = 0.0;
  bool present = false;
};

struct AxisSelection {
  bool all_t = true;
  bool all_b = true;
  bool all_s = true;
  std::size_t n_t = 0;
  std::size_t n_b = 0;
  std::size_t n_s = 0;
};

template <class S>
inline AxisSelection select_axes(const S& source) {
  AxisSelection ax;
  ax.all_t = source.recordings.empty();
  ax.all_b = source.individuals_sel.empty();
  ax.all_s = source.states_sel.empty();
  ax.n_t = ax.all_t ? source.times : source.recordings.size();
  ax.n_b = ax.all_b ? source.individuals : source.individuals_sel.size();
  ax.n_s = ax.all_s ? source.states : source.states_sel.size();
  return ax;
}

}  // namespace detail
}  // namespace prob_frame
}  // namespace smkov

#endif  // SMKOV_PROB_FRAME_DETAIL_HELPERS_H
