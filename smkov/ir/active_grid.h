// Active (n, k) grid geometry and 3D gather/scatter helpers for batched external
// predictors (`sm_predict()` in R, or Python/C++ batched models).

#ifndef SMKOV_IR_DETAIL_ACTIVE_GRID_H
#define SMKOV_IR_DETAIL_ACTIVE_GRID_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace table {

// Compact map of reachable (n, k) grid cells with repeated durations collapsed
// per step (duration_limits). `src_idx[j]` is the 0-based active evaluation
// index to read for cell `dst_idx[j] = n * duration_cells + k`.
// `act_n`, `act_k`, `act_dst` store the first grid coordinate of each unique
// active evaluation `0 .. n_active - 1` so gather operations need no search.
struct ActiveMap {
  std::vector<double> t;
  std::vector<double> d;
  int n_active = 0;
  std::vector<int> src_idx;
  std::vector<int> dst_idx;
  std::vector<int> act_n;
  std::vector<int> act_k;
  std::vector<int> act_dst;
};

namespace detail {

inline std::uint64_t canonical_double_bits(double v) {
  if (v == 0.0) {
    v = 0.0;  // normalize -0.0 and +0.0 to match R's unique()/match()
  }
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

}  // namespace detail

// Build an ActiveMap over (time_steps x duration_cells), optionally skipping
// unreachable upper-triangle cells (k > n) and deduplicating repeated durations
// within each step.
inline ActiveMap build_active_map(const double* t_vals, int time_steps, const double* d_vals,
                                  int duration_cells, bool triangular, int regular_cells,
                                  bool has_tail) {
  if (time_steps < 0 || duration_cells < 0) {
    fail("internal: negative active-grid dimensions");
  }
  ActiveMap out;
  if (time_steps == 0 || duration_cells == 0) {
    return out;
  }

  bool has_dup_d = false;
  {
    std::unordered_map<std::uint64_t, int> seen;
    seen.reserve(static_cast<std::size_t>(duration_cells));
    for (int k = 0; k < duration_cells; ++k) {
      if (!seen.emplace(detail::canonical_double_bits(d_vals[k]), k).second) {
        has_dup_d = true;
        break;
      }
    }
  }

  const int reg = triangular ? regular_cells : duration_cells;
  const std::size_t max_cells =
      static_cast<std::size_t>(time_steps) * static_cast<std::size_t>(duration_cells);
  out.t.reserve(max_cells);
  out.d.reserve(max_cells);
  out.src_idx.reserve(max_cells);
  out.dst_idx.reserve(max_cells);
  out.act_n.reserve(max_cells);
  out.act_k.reserve(max_cells);
  out.act_dst.reserve(max_cells);

  std::unordered_map<std::uint64_t, int> step_seen;
  if (has_dup_d) {
    step_seen.reserve(static_cast<std::size_t>(duration_cells));
  }

  int offset = 0;
  for (int n = 0; n < time_steps; ++n) {
    const double tv = t_vals[n];
    const int k_hi = triangular ? std::min(n, reg - 1) : (duration_cells - 1);
    const bool include_tail = triangular && has_tail && n >= std::max(0, reg - 1);

    if (!has_dup_d) {
      for (int k = 0; k <= k_hi; ++k) {
        const int dst = n * duration_cells + k;
        out.t.push_back(tv);
        out.d.push_back(d_vals[k]);
        out.src_idx.push_back(offset);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
        ++offset;
      }
      if (include_tail) {
        const int k = duration_cells - 1;
        const int dst = n * duration_cells + k;
        out.t.push_back(tv);
        out.d.push_back(d_vals[k]);
        out.src_idx.push_back(offset);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
        ++offset;
      }
      continue;
    }

    step_seen.clear();
    auto push_cell = [&](int k) {
      const double dv = d_vals[k];
      const int dst = n * duration_cells + k;
      const std::uint64_t bits = detail::canonical_double_bits(dv);
      const auto it = step_seen.find(bits);
      if (it == step_seen.end()) {
        const int idx = offset++;
        step_seen.emplace(bits, idx);
        out.t.push_back(tv);
        out.d.push_back(dv);
        out.src_idx.push_back(idx);
        out.dst_idx.push_back(dst);
        out.act_n.push_back(n);
        out.act_k.push_back(k);
        out.act_dst.push_back(dst);
      } else {
        out.src_idx.push_back(it->second);
        out.dst_idx.push_back(dst);
      }
    };

    for (int k = 0; k <= k_hi; ++k) {
      push_cell(k);
    }
    if (include_tail) {
      push_cell(duration_cells - 1);
    }
  }
  out.n_active = offset;
  return out;
}

// Scatter block predictions `vals` (shape [n_ind, n_active], active fastest)
// into a 3D kernel buffer `out` (shape [B, N, Wt], duration fastest):
//   out[(b_start + m) * stride_b + dst_idx[j]] = vals[m * n_active + src_idx[j]].
inline void scatter_active_3d(double* out, std::size_t out_len, const double* vals,
                              std::size_t vals_len, int b_start, int n_ind, int stride_b,
                              int n_active, const int* src_idx, const int* dst_idx,
                              std::size_t n_map) {
  if (b_start < 0 || n_ind < 0 || stride_b < 1 || n_active < 0) {
    fail("internal: invalid 3D scatter dimensions");
  }
  if (static_cast<double>(b_start + n_ind) * static_cast<double>(stride_b) >
      static_cast<double>(out_len)) {
    fail("internal: 3D scatter target too short");
  }
  if (static_cast<std::size_t>(n_ind) * static_cast<std::size_t>(n_active) != vals_len) {
    fail("internal: 3D scatter source length mismatch");
  }
  for (std::size_t j = 0; j < n_map; ++j) {
    if (src_idx[j] < 0 || src_idx[j] >= n_active || dst_idx[j] < 0 || dst_idx[j] >= stride_b) {
      fail("internal: 3D scatter index out of bounds");
    }
  }
  for (int m = 0; m < n_ind; ++m) {
    double* dst_b =
        out + static_cast<std::size_t>(b_start + m) * static_cast<std::size_t>(stride_b);
    const double* src_b = vals + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_active);
    for (std::size_t j = 0; j < n_map; ++j) {
      dst_b[dst_idx[j]] = src_b[src_idx[j]];
    }
  }
}

// Axis-mask encoding for gather_active_3d():
//   1 = "n", 2 = "k", 3 = ("n","k"), 5 = ("b","n"), 6 = ("b","k").
// Gathers `m * n_active` values for individuals `b0 .. b0 + m - 1` (0-based)
// into `out` (active cell fastest, individual outer).
inline void gather_active_3d(const double* src, std::size_t src_len, int axis_mask, int b0, int m,
                             int time_steps, int duration_cells, const int* act_n, const int* act_k,
                             const int* act_dst, int n_active, double* out) {
  if (b0 < 0 || m < 0 || n_active < 0) {
    fail("internal: invalid 3D gather dimensions");
  }
  if (m == 0 || n_active == 0) {
    return;
  }
  const std::size_t na = static_cast<std::size_t>(n_active);
  if (axis_mask == 1 || axis_mask == 2 || axis_mask == 3) {
    const int* idx = (axis_mask == 1) ? act_n : ((axis_mask == 2) ? act_k : act_dst);
    for (int a = 0; a < n_active; ++a) {
      if (idx[a] < 0 || static_cast<std::size_t>(idx[a]) >= src_len) {
        fail("internal: 3D gather index out of bounds");
      }
      out[a] = src[idx[a]];
    }
    for (int i = 1; i < m; ++i) {
      std::memcpy(out + static_cast<std::size_t>(i) * na, out, na * sizeof(double));
    }
    return;
  }
  if (axis_mask == 5 || axis_mask == 6) {
    const int stride = (axis_mask == 5) ? time_steps : duration_cells;
    const int* coord = (axis_mask == 5) ? act_n : act_k;
    const std::size_t max_off =
        static_cast<std::size_t>(b0 + m - 1) * static_cast<std::size_t>(stride);
    for (int a = 0; a < n_active; ++a) {
      if (coord[a] < 0 || max_off + static_cast<std::size_t>(coord[a]) >= src_len) {
        fail("internal: 3D gather index out of bounds");
      }
    }
    for (int i = 0; i < m; ++i) {
      const double* row = src + static_cast<std::size_t>(b0 + i) * static_cast<std::size_t>(stride);
      double* dst = out + static_cast<std::size_t>(i) * na;
      for (int a = 0; a < n_active; ++a) {
        dst[a] = row[coord[a]];
      }
    }
    return;
  }
  fail("internal: unsupported 3D gather axis mask %d", axis_mask);
}

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_IR_DETAIL_ACTIVE_GRID_H
