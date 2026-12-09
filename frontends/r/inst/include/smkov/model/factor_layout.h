// Strides for a compact factor on any ordered subset of the solver's axes.

#ifndef SMKOV_DETAIL_FACTOR_LAYOUT_H
#define SMKOV_DETAIL_FACTOR_LAYOUT_H

#include <array>
#include <cstddef>
#include <limits>

#include <smkov/base/error.h>

namespace smkov {
namespace plan {

// Axis IDs are batch, time, duration in canonical order. The last supplied
// axis varies fastest. Scalar factors broadcast over every axis.
inline std::array<long, 3> factor_strides(std::size_t values, const std::array<int, 3>& axes,
                                          std::size_t count,
                                          const std::array<std::size_t, 3>& sizes) {
  std::array<long, 3> strides{};
  if (values <= 1) {
    return strides;
  }
  if (count > axes.size()) {
    fail("internal: too many factor axes");
  }
  std::size_t span = 1;
  for (std::size_t i = count; i > 0; --i) {
    const int axis = axes[i - 1];
    if (axis < 0 || axis >= static_cast<int>(sizes.size()) || strides[axis] != 0) {
      fail("internal: invalid or repeated factor axis");
    }
    const auto size = sizes[axis];
    if (size == 0 || span > values / size ||
        span > static_cast<std::size_t>(std::numeric_limits<long>::max())) {
      fail("internal: factor dimensions exceed the available values or stride range");
    }
    strides[axis] = static_cast<long>(span);
    span *= size;
  }
  return strides;
}

}  // namespace plan
}  // namespace smkov

#endif  // SMKOV_DETAIL_FACTOR_LAYOUT_H
