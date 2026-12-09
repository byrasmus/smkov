#ifndef SMKOV_DETAIL_CHECKED_SIZE_H
#define SMKOV_DETAIL_CHECKED_SIZE_H

#include <cstddef>

#include <smkov/base/error.h>

namespace smkov {
namespace detail {

inline std::size_t checked_size_product(std::size_t a, std::size_t b, std::size_t limit,
                                        const char* message) {
  if (a != 0 && b > limit / a) {
    fail("%s", message);
  }
  return a * b;
}

}  // namespace detail
}  // namespace smkov

#endif  // SMKOV_DETAIL_CHECKED_SIZE_H
