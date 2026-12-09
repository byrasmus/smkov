// Column-major scatter, post-horizon masking, and finiteness validation for
// heterogeneous portfolio outputs across buckets.

#ifndef SMKOV_DETAIL_PORTFOLIO_ASSEMBLE_H
#define SMKOV_DETAIL_PORTFOLIO_ASSEMBLE_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <smkov/base/checked_size.h>
#include <smkov/base/parallel.h>

namespace smkov {
namespace portfolio {

// One bucket's contribution to an assembled column-major probability array
// [t_max, n, s_all, kr_max] (with s_all = 1, kr_max = 1 for 2D point-mass
// matrices, and kr_max = 1 for 3D occupancy/density_marginal/tail arrays).
// `data` may be nullptr when the bucket does not contain the target state
// (e.g. a point-mass state absent from that bucket); in-horizon cells are then
// zero-filled and post-horizon cells remain `na_sentinel`.
struct ProbabilityBucketView {
  const double* data = nullptr;    // [r_bk, count, s_bk, kr_bk] column-major, or nullptr
  const int* indices = nullptr;    // 0-based global individual indices (length count)
  int count = 0;                   // individuals in this bucket
  int r_bk = 0;                    // recorded rows in `data` (<= t_max)
  const int* state_map = nullptr;  // 0-based global state index for each local state (length s_bk)
  int s_bk = 0;                    // states in `data` (1 for 2D)
  int kr_bk = 1;                   // duration cells in `data` (1 for 2D/3D)
};

// One bucket's contribution to a streamed [r_max, n] or terminal [n] cashflow
// array. `data` may be nullptr when an unreachable component is absent from the
// bucket; those entries remain 0.0.
struct CashflowBucketView {
  const double* data = nullptr;  // [r_bk, count] or [count] column-major, or nullptr
  const int* indices = nullptr;  // 0-based global individual indices (length count)
  int count = 0;
  int r_bk = 0;  // recorded intervals in `data` (ignored for 1D terminal)
};

namespace detail {

// Bound both the allocation's byte size and pointer arithmetic within it.
constexpr std::size_t kMaxOutputValues =
    static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
constexpr std::size_t kParallelOutputValues = 65536;

inline std::size_t output_product(std::size_t left, std::size_t right, std::size_t max_values,
                                  const char* message) {
  return smkov::detail::checked_size_product(left, right, std::min(max_values, kMaxOutputValues),
                                             message);
}

inline void fill_output(double* out, std::size_t size, double value, int threads) {
  if (size == 0) {
    return;
  }
  if (threads > 1 && size >= kParallelOutputValues) {
    threading::for_static(threads, size, [&](int, std::size_t begin, std::size_t end) {
      std::fill(out + begin, out + end, value);
    });
  } else {
    std::fill(out, out + size, value);
  }
}

template <class Visit>
void validate_indices(const int* indices, int count, int individuals, Visit visit) {
  if (count < 0 || count > individuals || (count > 0 && indices == nullptr)) {
    fail("internal: invalid portfolio bucket individual count or indices");
  }
  for (int member = 0; member < count; ++member) {
    const int individual = indices[member];
    if (individual < 0 || individual >= individuals) {
      fail("internal: bucket individual index out of bounds");
    }
    visit(individual);
  }
}

inline void validate_cashflow_buckets(const std::vector<CashflowBucketView>& buckets, int n,
                                      int rows, bool streamed) {
  std::vector<unsigned char> seen(buckets.empty() ? 0u : static_cast<std::size_t>(n));
  for (const auto& bucket : buckets) {
    if (bucket.count == 0 || bucket.data == nullptr) {
      continue;
    }
    if (streamed && (bucket.r_bk < 0 || bucket.r_bk > rows)) {
      fail("internal: invalid cashflow bucket view");
    }
    validate_indices(bucket.indices, bucket.count, n, [&](int individual) {
      if (seen[individual]) {
        fail("internal: portfolio cashflow buckets contain a repeated individual");
      }
      seen[individual] = 1;
    });
  }
}

}  // namespace detail

// Count values before allocating an output. A binding can impose its own limit.
inline std::size_t probability_assembly_size(int n, int times, int states, int cells,
                                             std::size_t max_values = detail::kMaxOutputValues) {
  if (n < 0 || times < 1 || states < 1 || cells < 1) {
    fail("internal: invalid portfolio probability assembly dimensions");
  }
  constexpr const char* kMessage =
      "Portfolio probability output is too large. Use fewer individuals, a shorter horizon, "
      "or a smaller probability output.";
  const auto rows = detail::output_product(n, times, max_values, kMessage);
  const auto state_values = detail::output_product(rows, states, max_values, kMessage);
  return detail::output_product(state_values, cells, max_values, kMessage);
}

inline std::size_t cashflow_assembly_size(int n, int rows,
                                          std::size_t max_values = detail::kMaxOutputValues) {
  if (n < 0 || rows < 0) {
    fail("internal: invalid portfolio cashflow dimensions");
  }
  return detail::output_product(n, rows, max_values,
                                "Portfolio cashflow output is too large. Use fewer individuals, "
                                "a shorter horizon, or a terminal cashflow view.");
}

// Scatter one bucket's probability array into a pre-initialized (na_sentinel-filled)
// column-major output buffer [t_max, n, s_all, kr_max]. Returns true if all copied
// in-horizon values are finite.
inline bool scatter_probability_bucket(const ProbabilityBucketView& bk, const int* recorded_rows,
                                       int n, int t_max, int s_all, int kr_max, double* out) {
  if (bk.count == 0)
    return true;
  const std::size_t t_u = static_cast<std::size_t>(t_max);
  const std::size_t n_u = static_cast<std::size_t>(n);
  const std::size_t s_u = static_cast<std::size_t>(s_all);
  const bool has_data = (bk.data != nullptr);
  std::vector<char> state_present(s_u, 0);
  if (has_data) {
    for (int ls = 0; ls < bk.s_bk; ++ls) {
      const int gs = bk.state_map != nullptr ? bk.state_map[ls] : ls;
      state_present[static_cast<std::size_t>(gs)] = 1;
    }
  }
  const std::size_t r_bk_u = static_cast<std::size_t>(bk.r_bk);
  const std::size_t cnt_u = static_cast<std::size_t>(bk.count);
  const std::size_t s_bk_u = static_cast<std::size_t>(bk.s_bk);
  bool local_ok = true;

  if (has_data) {
    for (int lk = 0; lk < bk.kr_bk; ++lk) {
      const std::size_t dst_k_base = static_cast<std::size_t>(lk) * s_u * n_u * t_u;
      const std::size_t src_k_base = static_cast<std::size_t>(lk) * s_bk_u * cnt_u * r_bk_u;
      for (int ls = 0; ls < bk.s_bk; ++ls) {
        const int gs = bk.state_map != nullptr ? bk.state_map[ls] : ls;
        const std::size_t dst_s_base = dst_k_base + static_cast<std::size_t>(gs) * n_u * t_u;
        const std::size_t src_s_base = src_k_base + static_cast<std::size_t>(ls) * cnt_u * r_bk_u;
        for (int m = 0; m < bk.count; ++m) {
          const int gi = bk.indices[m];
          const int mv = recorded_rows[gi];
          const int copy_rows = std::min(bk.r_bk, mv);
          double* dst = out + dst_s_base + static_cast<std::size_t>(gi) * t_u;
          const double* src = bk.data + src_s_base + static_cast<std::size_t>(m) * r_bk_u;
          double sum = 0.0;
          for (int r = 0; r < copy_rows; ++r) {
            const double v = src[r];
            dst[r] = v;
            sum += v;
          }
          if (!std::isfinite(sum)) {
            for (int r = 0; r < copy_rows; ++r) {
              if (!std::isfinite(dst[r])) {
                local_ok = false;
                break;
              }
            }
          }
          if (copy_rows < mv) {
            local_ok = false;
          }
        }
      }
    }
  }

  const int covered_k = has_data ? bk.kr_bk : 0;
  for (int lk = 0; lk < kr_max; ++lk) {
    const bool cell_uncovered = (lk >= covered_k);
    const std::size_t dst_k_base = static_cast<std::size_t>(lk) * s_u * n_u * t_u;
    for (int gs = 0; gs < s_all; ++gs) {
      if (!cell_uncovered && state_present[static_cast<std::size_t>(gs)])
        continue;
      const std::size_t dst_s_base = dst_k_base + static_cast<std::size_t>(gs) * n_u * t_u;
      for (int m = 0; m < bk.count; ++m) {
        const int gi = bk.indices[m];
        const int mv = recorded_rows[gi];
        double* dst = out + dst_s_base + static_cast<std::size_t>(gi) * t_u;
        std::fill(dst, dst + mv, 0.0);
      }
    }
  }
  return local_ok;
}

// Scatter one bucket's streamed cashflow matrix [r_bk, count] into zero-initialized
// column-major [r_max, n]. Returns true if all copied values are finite.
inline bool scatter_cashflow_2d_bucket(const CashflowBucketView& bk, int r_max, double* out) {
  if (bk.count == 0 || bk.data == nullptr)
    return true;
  const std::size_t r_u = static_cast<std::size_t>(r_max);
  const std::size_t r_bk_u = static_cast<std::size_t>(bk.r_bk);
  bool local_ok = true;
  for (int m = 0; m < bk.count; ++m) {
    const int gi = bk.indices[m];
    double* dst = out + static_cast<std::size_t>(gi) * r_u;
    const double* src = bk.data + static_cast<std::size_t>(m) * r_bk_u;
    double sum = 0.0;
    for (int r = 0; r < bk.r_bk; ++r) {
      const double v = src[r];
      dst[r] = v;
      sum += v;
    }
    if (!std::isfinite(sum)) {
      for (int r = 0; r < bk.r_bk; ++r) {
        if (!std::isfinite(dst[r])) {
          local_ok = false;
          break;
        }
      }
    }
  }
  return local_ok;
}

// Scatter one bucket's terminal cashflow vector [count] into zero-initialized [n].
// Returns true if all copied values are finite.
inline bool scatter_cashflow_1d_bucket(const CashflowBucketView& bk, double* out) {
  if (bk.count == 0 || bk.data == nullptr)
    return true;
  bool local_ok = true;
  double sum = 0.0;
  for (int m = 0; m < bk.count; ++m) {
    const int gi = bk.indices[m];
    const double v = bk.data[m];
    out[gi] = v;
    sum += v;
  }
  if (!std::isfinite(sum)) {
    for (int m = 0; m < bk.count; ++m) {
      if (!std::isfinite(bk.data[m])) {
        local_ok = false;
        break;
      }
    }
  }
  return local_ok;
}

// Assemble bucket probability arrays into column-major `out` of shape
// [t_max, n, s_all, kr_max], zero-filling unreachable states and cells >= kr_bk
// within each individual's horizon `mv = min(t_max, n_steps[i] / rec_every + 1)`,
// setting post-horizon cells `[mv, t_max)` to `na_sentinel`, and validating that
// every in-horizon cell written from bucket data is finite.
// Views must name disjoint individuals and unique states per bucket. Callers
// supply buffers spanning the dimensions in each view and an output of the
// checked size above. Invalid metadata is rejected before the first write.
// Returns true if all in-horizon values are finite; false otherwise. Uses at most
// `threads` threads, or all for zero.
inline bool assemble_probability_cm(const std::vector<ProbabilityBucketView>& buckets,
                                    const int* n_steps, int n, int rec_every, int t_max, int s_all,
                                    int kr_max, double na_sentinel, double* out, int threads = 0) {
  const auto total = probability_assembly_size(n, t_max, s_all, kr_max);
  if (rec_every < 1 || (total != 0 && out == nullptr)) {
    fail("internal: invalid portfolio probability recording interval or output buffer");
  }
  const std::size_t n_u = static_cast<std::size_t>(n);
  const std::size_t s_u = static_cast<std::size_t>(s_all);

  // Zero denotes an unvisited individual. Every valid horizon includes time zero.
  std::vector<int> recorded_rows(buckets.empty() ? 0u : n_u);
  std::vector<unsigned char> seen_states;
  for (const auto& bk : buckets) {
    if (bk.count == 0) {
      continue;
    }
    detail::validate_indices(bk.indices, bk.count, n, [&](int individual) {
      if (n_steps == nullptr || n_steps[individual] < 0) {
        fail("internal: portfolio probability horizons must have non-negative step counts");
      }
      if (recorded_rows[individual] != 0) {
        fail("internal: portfolio probability buckets contain a repeated individual");
      }
      // Clamp the interval count before adding the row for time zero.
      recorded_rows[individual] = std::min(n_steps[individual] / rec_every, t_max - 1) + 1;
    });
    if (bk.data != nullptr) {
      if (bk.r_bk < 0 || bk.r_bk > t_max || bk.s_bk < 0 || bk.s_bk > s_all || bk.kr_bk < 0 ||
          bk.kr_bk > kr_max) {
        fail("internal: bucket probability dimensions out of bounds");
      }
      if (bk.s_bk > 0 && bk.state_map == nullptr && s_all > 1) {
        fail("internal: missing bucket state map");
      }
      seen_states.assign(s_u, 0);
      for (int ls = 0; ls < bk.s_bk; ++ls) {
        const int gs = bk.state_map != nullptr ? bk.state_map[ls] : ls;
        if (gs < 0 || gs >= s_all)
          fail("internal: bucket state index out of bounds");
        if (seen_states[gs]) {
          fail("internal: portfolio probability bucket contains a repeated state");
        }
        seen_states[gs] = 1;
      }
    }
  }

  const int max_t = threads > 0 ? threads : threading::max_threads();
  detail::fill_output(out, total, na_sentinel, max_t);
  std::atomic<bool> all_ok{true};
  auto process_bucket = [&](const ProbabilityBucketView& bk) {
    if (!scatter_probability_bucket(bk, recorded_rows.data(), n, t_max, s_all, kr_max, out)) {
      all_ok.store(false, std::memory_order_relaxed);
    }
  };

  if (max_t > 1 && buckets.size() >= 2u && total >= detail::kParallelOutputValues) {
    const int team = static_cast<int>(std::min<std::size_t>(max_t, buckets.size()));
    smkov::threading::for_static(team, buckets.size(), [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t bi = beg; bi < end; ++bi) {
        process_bucket(buckets[bi]);
      }
    });
  } else {
    for (const auto& bk : buckets) {
      process_bucket(bk);
    }
  }
  return all_ok.load(std::memory_order_relaxed);
}

// Assemble bucket streamed cashflow matrices [r_bk, count] into zero-initialized
// column-major `out` of shape [r_max, n]. Returns true if all copied values are
// finite. Buckets with data must name disjoint individuals. `threads` is as above.
inline bool assemble_cashflow_2d_cm(const std::vector<CashflowBucketView>& buckets, int r_max,
                                    int n, double* out, int threads = 0) {
  const auto total = cashflow_assembly_size(n, r_max);
  if (total != 0 && out == nullptr) {
    fail("internal: missing portfolio cashflow output buffer");
  }
  detail::validate_cashflow_buckets(buckets, n, r_max, true);
  if (total == 0) {
    return true;
  }
  const int max_t = threads > 0 ? threads : threading::max_threads();
  detail::fill_output(out, total, 0.0, max_t);
  std::atomic<bool> all_ok{true};
  auto process_bk = [&](const CashflowBucketView& bk) {
    if (!scatter_cashflow_2d_bucket(bk, r_max, out)) {
      all_ok.store(false, std::memory_order_relaxed);
    }
  };
  if (max_t > 1 && buckets.size() >= 2u && total >= detail::kParallelOutputValues) {
    const int team = static_cast<int>(std::min<std::size_t>(max_t, buckets.size()));
    smkov::threading::for_static(team, buckets.size(), [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t bi = beg; bi < end; ++bi)
        process_bk(buckets[bi]);
    });
  } else {
    for (const auto& bk : buckets)
      process_bk(bk);
  }
  return all_ok.load(std::memory_order_relaxed);
}

// Assemble bucket terminal cashflow vectors [count] into zero-initialized `out`
// of length `n`. Returns true if all copied values are finite. Buckets with
// data must name disjoint individuals.
inline bool assemble_cashflow_1d_cm(const std::vector<CashflowBucketView>& buckets, int n,
                                    double* out) {
  const auto total = cashflow_assembly_size(n, 1);
  if (total != 0 && out == nullptr) {
    fail("internal: missing portfolio cashflow output buffer");
  }
  detail::validate_cashflow_buckets(buckets, n, 1, false);
  detail::fill_output(out, total, 0.0, 1);
  bool all_ok = true;
  for (const auto& bk : buckets) {
    if (!scatter_cashflow_1d_bucket(bk, out)) {
      all_ok = false;
    }
  }
  return all_ok;
}

}  // namespace portfolio
}  // namespace smkov

#endif  // SMKOV_DETAIL_PORTFOLIO_ASSEMBLE_H
