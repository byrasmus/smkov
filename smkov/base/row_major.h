// Copy column-major results to the row-major order of C and NumPy.

#ifndef SMKOV_ROW_MAJOR_H
#define SMKOV_ROW_MAJOR_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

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
    const int team = threading::memory_team(threads, count);
    threading::for_static(team, count, [&](int, std::size_t beg, std::size_t end) {
      std::copy_n(in + beg, end - beg, out + beg);
    });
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
  const std::size_t row_stride = columns * run;
  // 2D cache-tiled transpose: 8 rows = 1 cache line in `in`, and tiling over
  // both rows and columns keeps L1/TLB pressure bounded while scaling across
  // threads even when `rows` is small (e.g. 5-15 recording times x 50k people).
  constexpr std::size_t kRowTile = 8;
  constexpr std::size_t kColTile = 16;
  const std::size_t row_tiles = (rows + kRowTile - 1) / kRowTile;
  const std::size_t col_tiles = (columns + kColTile - 1) / kColTile;
  const std::size_t total_tiles = row_tiles * col_tiles;
  const int team = threading::memory_team(threads, count);
  threading::for_static(team, total_tiles, [&](int, std::size_t first, std::size_t last) {
    for (std::size_t tile = first; tile < last; ++tile) {
      const std::size_t r0 = (tile / col_tiles) * kRowTile;
      const std::size_t r1 = std::min(rows, r0 + kRowTile);
      const std::size_t c0 = (tile % col_tiles) * kColTile;
      const std::size_t c1 = std::min(columns, c0 + kColTile);
      if (run == 1u) {
        double buf[kRowTile][kColTile];
        const std::size_t nr = r1 - r0;
        const std::size_t nc = c1 - c0;
        for (std::size_t lc = 0; lc < nc; ++lc) {
          const double* src = in + (c0 + lc) * rows + r0;
          for (std::size_t lr = 0; lr < nr; ++lr) {
            buf[lr][lc] = src[lr];
          }
        }
        for (std::size_t lr = 0; lr < nr; ++lr) {
          std::copy_n(buf[lr], nc, out + (r0 + lr) * columns + c0);
        }
      } else {
        for (std::size_t column = c0; column < c1; ++column) {
          const double* from = in + column * rows;
          double* to = out + column * run;
          for (std::size_t i = 0; i < run; ++i) {
            const double* source = from + offsets[i];
            for (std::size_t row = r0; row < r1; ++row) {
              to[row * row_stride + i] = source[row];
            }
          }
        }
      }
    }
  });
}

}  // namespace smkov

#endif  // SMKOV_ROW_MAJOR_H
