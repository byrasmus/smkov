// smkov tables: values of a function on a grid, computed before a solve.
//
//   * vector_math(): the package's elementary functions (smkov/fastmath.h)
//     over an array, with an AVX2 copy chosen at run time;
//   * IrTable: a small straight-line program of the intermediate
//     representation (IR) evaluated over arrays of inputs, the interpreter
//     for traced functions of one or two inputs;
//   * tabulate_rows(): a compiled row function (smkov/plugin.h) on a grid
//     of (individual, time step, duration cell).
//
// Plain arrays in, plain arrays out; invalid input throws smkov::error. No
// language runtime is included.

#ifndef SMKOV_TABULATE_H
#define SMKOV_TABULATE_H

#include <smkov/ir/axes.h>
#include <smkov/ir/table.h>
#include <smkov/table/table.h>

namespace smkov {
namespace table {

// Shared relative tolerance when verifying tabulated IR/compiled values
// against a host reference callback.
inline constexpr double kTableProbeRelTol = 1e-12;

// Compare a host reference value and a tabulated candidate value using the
// shared relative tolerance. Infinities agree when their signs do, and NaN
// agrees with nothing.
inline bool probe_values_agree(double reference, double candidate,
                               double rel_tol = kTableProbeRelTol) {
  if (reference == candidate) {
    return true;
  }
  if (!std::isfinite(reference) || !std::isfinite(candidate)) {
    return false;
  }
  return std::abs(reference - candidate) <=
         rel_tol * std::max(std::abs(reference), std::abs(candidate));
}

// Fill up to 3 representative offsets (first, middle, last) within a block of
// `size` points and return the number of points (0..3).
inline int table_probe_indices(int size, int out_points[3]) {
  if (size <= 0) {
    return 0;
  }
  out_points[0] = 0;
  out_points[1] = size <= 2 ? size - 1 : (size - 1) / 2;
  out_points[2] = size - 1;
  return std::min(size, 3);
}

// Element offset inside an IrInput buffer for flat point index `point` in a
// row-major grid of `cols` columns.
inline std::size_t ir_input_index(int axes, std::size_t point, std::size_t cols) {
  if (axes == IR_ROWS) {
    return point / cols;
  }
  if (axes == IR_COLS) {
    return point % cols;
  }
  return point;
}

// Iterate over row blocks of a `rows` x `cols` table and invoke
// `check_block(offset, points, count)` on each block. Stops early on failure.
template <class CheckBlock>
inline bool check_table_blocks(int rows, int cols, int block_rows, CheckBlock&& check_block) {
  const int step = block_rows < 1 ? 1 : block_rows;
  for (int r0 = 0; r0 < rows; r0 += step) {
    const std::int64_t points_in_block =
        static_cast<std::int64_t>(std::min(step, rows - r0)) * cols;
    if (points_in_block > std::numeric_limits<int>::max())
      fail("internal: a table block holds too many points to check");
    const int block_size = static_cast<int>(points_in_block);
    int points[3];
    const int count = table_probe_indices(block_size, points);
    if (!check_block(static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols), points,
                     count)) {
      return false;
    }
  }
  return true;
}

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_TABULATE_H
