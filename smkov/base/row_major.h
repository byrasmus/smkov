// Copy column-major results to the row-major order of C and NumPy.

#ifndef SMKOV_ROW_MAJOR_H
#define SMKOV_ROW_MAJOR_H

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>

namespace smkov {

// `out[i0][i1]...` becomes the value that `in` holds with its first axis fastest. Both have one
// value per element of `dimensions`.
inline void to_row_major(const double* in, const std::vector<int>& dimensions, double* out,
                         int threads = 1) {
  std::size_t count = 1;
  for (int size : dimensions) {
    if (size < 0) {
      fail("internal: negative array dimension");
    }
    count *= static_cast<std::size_t>(size);
  }
  if (count == 0) {
    return;
  }
  if (dimensions.size() < 2) {
    std::copy_n(in, count, out);
    return;
  }
  // The last axes form one run per (row, column). Its elements are `offsets` columns apart.
  const std::size_t rows = static_cast<std::size_t>(dimensions[0]);
  const std::size_t columns = static_cast<std::size_t>(dimensions[1]);
  std::vector<std::size_t> offsets{0};
  std::size_t stride = rows * columns;
  for (std::size_t axis = 2; axis < dimensions.size(); ++axis) {
    const std::size_t size = static_cast<std::size_t>(dimensions[axis]);
    std::vector<std::size_t> next;
    next.reserve(offsets.size() * size);
    for (const std::size_t offset : offsets) {
      for (std::size_t i = 0; i < size; ++i) {
        next.push_back(offset + i * stride);
      }
    }
    offsets = std::move(next);
    stride *= size;
  }
  const std::size_t run = offsets.size();
  // Rows of a tile are neighbours in `in`, so a tile reads whole cache lines.
  constexpr std::size_t kTile = 16;
  const std::size_t tiles = (rows + kTile - 1) / kTile;
  const int team = threading::memory_team(threads, count);
  threading::for_static(team, tiles, [&](int, std::size_t first, std::size_t last) {
    for (std::size_t tile = first; tile < last; ++tile) {
      const std::size_t begin = tile * kTile;
      const std::size_t end = std::min(rows, begin + kTile);
      for (std::size_t column = 0; column < columns; ++column) {
        const double* from = in + column * rows;
        double* to = out + column * run;
        for (std::size_t i = 0; i < run; ++i) {
          const double* source = from + offsets[i];
          for (std::size_t row = begin; row < end; ++row) {
            to[row * columns * run + i] = source[row];
          }
        }
      }
    }
  });
}

}  // namespace smkov

#endif  // SMKOV_ROW_MAJOR_H
