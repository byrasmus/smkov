// Groups of an sm_table() data set by its `by` columns.
//
// The binding codes each `by` column as 0-based level indices (its level
// order is the binding's, e.g. locale collation for strings). The rows are
// then sorted lexicographically by their codes, first column most
// significant, ties kept in row order, and split into runs of equal codes:
// the groups whose rows table packing reads contiguously.

#ifndef SMKOV_DETAIL_TABLE_GROUPS_H
#define SMKOV_DETAIL_TABLE_GROUPS_H

#include <cstddef>
#include <vector>

#include <smkov/base/error.h>

namespace smkov {
namespace interp_table {

struct TableGroups {
  std::vector<int> row_order;     // 0-based rows in group order
  std::vector<int> group_starts;  // 0-based first position of each group in row_order
  std::vector<int> group_ends;    // one past each group's last position
  // key_cols[c][g]: the code of column c shared by group g's rows.
  std::vector<std::vector<int>> key_cols;
};

// Groups `n_rows` rows by `n_cols` code columns, each code in
// [0, cardinalities[c]). Without columns every row is in one group. A stable
// least-significant-column counting sort gives the same order as a stable
// lexicographic sort in O(n_rows * n_cols).
inline TableGroups group_table_rows(const int* const* code_cols, int n_cols, int n_rows,
                                    const int* cardinalities) {
  if (n_cols < 0 || n_rows < 0) {
    fail("internal: negative table group dimensions");
  }
  for (int c = 0; c < n_cols; ++c) {
    if (code_cols[c] == nullptr && n_rows > 0) {
      fail("internal: table group codes are null");
    }
    if (cardinalities[c] < 1) {
      fail("internal: table group column without levels");
    }
    for (int i = 0; i < n_rows; ++i) {
      const int code = code_cols[c][i];
      if (code < 0 || code >= cardinalities[c]) {
        fail("internal: table group code %d outside [0, %d)", code, cardinalities[c]);
      }
    }
  }

  TableGroups out;
  out.key_cols.resize(static_cast<std::size_t>(n_cols));
  out.row_order.resize(static_cast<std::size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    out.row_order[static_cast<std::size_t>(i)] = i;
  }
  if (n_rows == 0) {
    return out;
  }

  std::vector<int> sorted(static_cast<std::size_t>(n_rows));
  std::vector<int> counts;
  for (int c = n_cols - 1; c >= 0; --c) {
    const int* codes = code_cols[c];
    counts.assign(static_cast<std::size_t>(cardinalities[c]) + 1u, 0);
    for (int i = 0; i < n_rows; ++i) {
      ++counts[static_cast<std::size_t>(codes[i]) + 1u];
    }
    for (std::size_t k = 1; k < counts.size(); ++k) {
      counts[k] += counts[k - 1];
    }
    for (int row : out.row_order) {
      sorted[static_cast<std::size_t>(counts[static_cast<std::size_t>(codes[row])]++)] = row;
    }
    out.row_order.swap(sorted);
  }

  out.group_starts.push_back(0);
  for (int i = 1; i < n_rows; ++i) {
    const int row = out.row_order[static_cast<std::size_t>(i)];
    const int prev = out.row_order[static_cast<std::size_t>(i - 1)];
    for (int c = 0; c < n_cols; ++c) {
      if (code_cols[c][row] != code_cols[c][prev]) {
        out.group_ends.push_back(i);
        out.group_starts.push_back(i);
        break;
      }
    }
  }
  out.group_ends.push_back(n_rows);
  for (int c = 0; c < n_cols; ++c) {
    std::vector<int>& keys = out.key_cols[static_cast<std::size_t>(c)];
    keys.reserve(out.group_starts.size());
    for (int start : out.group_starts) {
      keys.push_back(code_cols[c][out.row_order[static_cast<std::size_t>(start)]]);
    }
  }
  return out;
}

}  // namespace interp_table
}  // namespace smkov

#endif  // SMKOV_DETAIL_TABLE_GROUPS_H
