// smkov portfolio planner: optimal structural grouping and dynamic-programming
// horizon bucketing for heterogeneous portfolios.
//
// Given a portfolio where individuals may differ in starting state(s) and time
// horizon (step count), plan_portfolio() partitions individuals into solve
// buckets that:
//   1. Separate distinct structural initial-state groups so unreachable states
//      are pruned and unneeded point-mass tracking is avoided.
//   2. Sort individuals by step count within each group and find the globally
//      optimal horizon bucket partition via dynamic programming, balancing
//      per-batch setup overhead against tabulation and execution padding.
//   3. Slice oversized buckets to respect max_batch while preserving ascending
//      step order so every sub-batch uses the tightest possible horizon and
//      unlocks uniform-horizon fast paths whenever all members match.
//
// Header-only C++17 with no language runtime dependencies.

#ifndef SMKOV_MODEL_PORTFOLIO_H
#define SMKOV_MODEL_PORTFOLIO_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

namespace smkov {
namespace portfolio {

struct InitialGroup {
  std::vector<int> states;
  int reachable_count = 0;
  bool pure = false;
};

struct InitialGroups {
  std::vector<InitialGroup> groups;
  std::vector<int> all_states;
  bool can_prune = false;
};

namespace detail {

inline bool valid_portfolio_mass(double mass) {
  return std::isfinite(mass) && mass >= 0.0;
}

inline void assign_positive_masses(const plan::InitialMassColumn<const double>& column, int state,
                                   int mixture, int* individual_group, std::size_t individuals) {
  const auto add_state = [state, mixture](int& group) { group = group < 0 ? state : mixture; };
  if (column.length == 1) {
    if (column.values[0] > 0.0)
      std::for_each(individual_group, individual_group + individuals, add_state);
    return;
  }
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    if (column.values[individual] > 0.0)
      add_state(individual_group[individual]);
  }
}

inline std::vector<int> canonical_groups(const plan::detail::StateGraph& graph,
                                         const std::vector<int>& start, std::vector<char> all_seen,
                                         InitialGroups& result) {
  std::map<std::vector<char>, int> signatures;
  std::vector<int> canonical;
  canonical.reserve(start.size() + 1);
  const auto register_group = [&](std::vector<char> seen) -> InitialGroup& {
    const auto group_id = static_cast<int>(result.groups.size());
    const auto entry = signatures.try_emplace(std::move(seen), group_id);
    canonical.push_back(entry.first->second);
    if (entry.second) {
      const auto& mask = entry.first->first;
      const auto count = static_cast<int>(std::count(mask.begin(), mask.end(), 1));
      result.groups.push_back({{}, count, false});
    }
    return result.groups[entry.first->second];
  };
  for (int state : start) {
    auto& group = register_group(plan::detail::reachable_states(graph, &state, 1));
    group.states.push_back(state);
    group.pure = group.states.size() == 1;
  }
  const auto existing = signatures.find(all_seen);
  if (existing != signatures.end() &&
      result.groups[existing->second].states.size() == start.size()) {
    canonical.push_back(existing->second);
  } else {
    const auto group_id = static_cast<int>(result.groups.size());
    canonical.push_back(group_id);
    const auto count = static_cast<int>(std::count(all_seen.begin(), all_seen.end(), 1));
    result.groups.push_back({start, count, false});
  }
  return canonical;
}

template <class ResolveInitial>
inline InitialGroups classify_initial_groups_impl(int state_count, const std::vector<int>& from,
                                                  const std::vector<int>& to,
                                                  const std::vector<int>& start,
                                                  int* individual_group, std::size_t individuals,
                                                  ResolveInitial resolve_initial) {
  if (state_count <= 0 || individuals == 0 || individual_group == nullptr || start.empty() ||
      start.size() > static_cast<std::size_t>(state_count)) {
    fail("internal: invalid dimensions for initial-state grouping");
  }

  InitialGroups result;
  const auto graph = plan::detail::make_state_graph(state_count, from, to);
  auto seen = plan::detail::reachable_states(graph, start.data(), start.size());
  result.all_states = plan::detail::ordered_states(seen, start);
  const auto state_groups = static_cast<int>(start.size());
  const auto union_count = static_cast<int>(result.all_states.size());
  if (state_groups == 1) {
    result.groups.push_back({start, union_count, true});
    std::fill_n(individual_group, individuals, 0);
    return result;
  }

  auto distinct = start;
  std::sort(distinct.begin(), distinct.end());
  if (std::adjacent_find(distinct.begin(), distinct.end()) != distinct.end())
    fail("Initial states must be unique. Check the initial distribution.");
  const auto canonical = canonical_groups(graph, start, std::move(seen), result);
  const int* positions = resolve_initial(state_groups);

  const int first_group = positions[0];
  const int first_canonical = canonical[first_group < 0 ? state_groups : first_group];
  bool multiple_groups = false;
  bool smaller_group = false;
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    const int position = positions[individual];
    const int group = canonical[position < 0 ? state_groups : position];
    individual_group[individual] = group;
    multiple_groups |= group != first_canonical;
    smaller_group |= result.groups[group].reachable_count < union_count;
  }
  result.can_prune = multiple_groups && smaller_group;
  return result;
}

}  // namespace detail

// Group IDs follow declaration order, merging states with identical reachability.
// Mass columns are read in place. A row with no positive mass uses the mixture group.
inline InitialGroups classify_initial_groups(
    int state_count, const std::vector<int>& from, const std::vector<int>& to,
    const std::vector<int>& start, const std::vector<plan::InitialMassColumn<const double>>& masses,
    int* individual_group, std::size_t individuals, int threads = 1) {
  if (masses.size() != start.size()) {
    fail("internal: invalid dimensions for initial-state grouping");
  }
  const int vteam = threading::memory_team(threads, individuals);
  for (std::size_t state = 0; state < masses.size(); ++state) {
    const auto& column = masses[state];
    if (column.values == nullptr || (column.length != 1 && column.length != individuals))
      fail("internal: invalid mass column for initial-state grouping");
    bool ok = true;
    if (column.length == individuals && vteam > 1) {
      std::atomic<bool> all_ok{true};
      threading::for_static(vteam, individuals, [&](int, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
          if (!detail::valid_portfolio_mass(column.values[i])) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
          }
        }
      });
      ok = all_ok.load(std::memory_order_relaxed);
    } else {
      ok = std::all_of(column.values, column.values + column.length, detail::valid_portfolio_mass);
    }
    if (!ok)
      fail(
          "Initial mass column %d must contain finite and non-negative values. "
          "Check the initial distribution.",
          static_cast<int>(state) + 1);
  }
  return detail::classify_initial_groups_impl(
      state_count, from, to, start, individual_group, individuals, [&](int state_groups) {
        if (vteam > 1) {
          threading::for_static(vteam, individuals, [&](int, std::size_t beg, std::size_t end) {
            std::fill(individual_group + beg, individual_group + end, -1);
            for (int group = 0; group < state_groups; ++group) {
              const auto& col = masses[group];
              if (col.length == 1) {
                if (col.values[0] > 0.0) {
                  for (std::size_t i = beg; i < end; ++i)
                    individual_group[i] = individual_group[i] < 0 ? group : state_groups;
                }
              } else {
                for (std::size_t i = beg; i < end; ++i) {
                  if (col.values[i] > 0.0)
                    individual_group[i] = individual_group[i] < 0 ? group : state_groups;
                }
              }
            }
          });
        } else {
          std::fill_n(individual_group, individuals, -1);
          for (int group = 0; group < state_groups; ++group) {
            detail::assign_positive_masses(masses[group], group, state_groups, individual_group,
                                           individuals);
          }
        }
        return individual_group;
      });
}

// Each index is a zero-based position in the declared starting states.
inline InitialGroups classify_indexed_initial_groups(int state_count, const std::vector<int>& from,
                                                     const std::vector<int>& to,
                                                     const std::vector<int>& start,
                                                     const int* positions, int* individual_group,
                                                     std::size_t individuals) {
  if (state_count < 1 || start.size() > static_cast<std::size_t>(state_count)) {
    fail("internal: invalid dimensions for initial-state grouping");
  }
  plan::validate_initial_indices(positions, individuals, static_cast<int>(start.size()));
  return detail::classify_initial_groups_impl(state_count, from, to, start, individual_group,
                                              individuals, [&](int) { return positions; });
}

}  // namespace portfolio
}  // namespace smkov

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
template <bool Sum = false>
inline bool scatter_probability_bucket(const ProbabilityBucketView& bk, const int* recorded_rows,
                                       int n, int t_max, int s_all, int kr_max, double* out,
                                       int threads = 1) {
  if (bk.count == 0)
    return true;
  const std::size_t t_u = static_cast<std::size_t>(t_max);
  const std::size_t n_u = static_cast<std::size_t>(n);
  const std::size_t s_u = static_cast<std::size_t>(s_all);
  const bool has_data = (bk.data != nullptr);
  std::vector<char> state_present;
  if constexpr (!Sum) {
    state_present.resize(s_u, 0);
    if (has_data) {
      for (int ls = 0; ls < bk.s_bk; ++ls) {
        const int gs = bk.state_map != nullptr ? bk.state_map[ls] : ls;
        state_present[static_cast<std::size_t>(gs)] = 1;
      }
    }
  }
  const std::size_t r_bk_u = static_cast<std::size_t>(bk.r_bk);
  const std::size_t cnt_u = static_cast<std::size_t>(bk.count);
  const std::size_t s_bk_u = static_cast<std::size_t>(bk.s_bk);
  std::atomic<bool> ok_flag{true};

  if (has_data) {
    const std::size_t planes = static_cast<std::size_t>(bk.kr_bk) * s_bk_u;
    const std::size_t total_ops = planes * cnt_u * r_bk_u;
    const auto scatter_slice = [&](int lk, int ls, int m_beg, int m_end) {
      const int gs = bk.state_map != nullptr ? bk.state_map[ls] : ls;
      const std::size_t dst_s_base =
          (static_cast<std::size_t>(lk) * s_u + static_cast<std::size_t>(gs)) * n_u * t_u;
      const std::size_t src_s_base =
          (static_cast<std::size_t>(lk) * s_bk_u + static_cast<std::size_t>(ls)) * cnt_u * r_bk_u;
      bool slice_ok = true;
      for (int m = m_beg; m < m_end; ++m) {
        const int gi = bk.indices[m];
        const int mv = recorded_rows[gi];
        const int copy_rows = std::min(bk.r_bk, mv);
        double* dst = out + dst_s_base + (Sum ? 0u : static_cast<std::size_t>(gi) * t_u);
        const double* src = bk.data + src_s_base + static_cast<std::size_t>(m) * r_bk_u;
        double sum = 0.0;
        for (int r = 0; r < copy_rows; ++r) {
          const double v = src[r];
          if constexpr (Sum) {
            dst[r] += v;
          } else {
            dst[r] = v;
          }
          sum += v;
        }
        if (!std::isfinite(sum)) {
          for (int r = 0; r < copy_rows; ++r) {
            if (!std::isfinite(src[r])) {
              slice_ok = false;
              break;
            }
          }
        }
        if (copy_rows < mv) {
          slice_ok = false;
        }
      }
      if (!slice_ok) {
        ok_flag.store(false, std::memory_order_relaxed);
      }
    };
    const int team =
        (threads > 1 && total_ops >= detail::kParallelOutputValues) ? std::max(1, threads) : 1;
    if (team > 1 && planes >= static_cast<std::size_t>(Sum ? 2 : team)) {
      threading::for_static(std::min<int>(team, static_cast<int>(planes)), planes,
                            [&](int, std::size_t p_beg, std::size_t p_end) {
                              for (std::size_t p = p_beg; p < p_end; ++p) {
                                const int lk = static_cast<int>(p / s_bk_u);
                                const int ls = static_cast<int>(p % s_bk_u);
                                scatter_slice(lk, ls, 0, bk.count);
                              }
                            });
    } else if (!Sum && team > 1 && bk.count >= 2) {
      threading::for_static(std::min(team, bk.count), bk.count, [&](int, int m_beg, int m_end) {
        for (int lk = 0; lk < bk.kr_bk; ++lk) {
          for (int ls = 0; ls < bk.s_bk; ++ls) {
            scatter_slice(lk, ls, m_beg, m_end);
          }
        }
      });
    } else {
      for (int lk = 0; lk < bk.kr_bk; ++lk) {
        for (int ls = 0; ls < bk.s_bk; ++ls) {
          scatter_slice(lk, ls, 0, bk.count);
        }
      }
    }
  }

  if constexpr (!Sum) {
    const int covered_k = has_data ? bk.kr_bk : 0;
    std::vector<std::pair<int, int>> missing_planes;
    for (int lk = 0; lk < kr_max; ++lk) {
      const bool cell_uncovered = (lk >= covered_k);
      for (int gs = 0; gs < s_all; ++gs) {
        if (!cell_uncovered && state_present[static_cast<std::size_t>(gs)])
          continue;
        missing_planes.emplace_back(lk, gs);
      }
    }
    if (!missing_planes.empty()) {
      const std::size_t zero_ops = missing_planes.size() * cnt_u * t_u;
      const int zteam =
          (threads > 1 && zero_ops >= detail::kParallelOutputValues) ? std::max(1, threads) : 1;
      if (zteam > 1 && missing_planes.size() >= static_cast<std::size_t>(zteam)) {
        threading::for_static(
            std::min<int>(zteam, static_cast<int>(missing_planes.size())), missing_planes.size(),
            [&](int, std::size_t p_beg, std::size_t p_end) {
              for (std::size_t p = p_beg; p < p_end; ++p) {
                const auto [lk, gs] = missing_planes[p];
                const std::size_t dst_s_base =
                    (static_cast<std::size_t>(lk) * s_u + static_cast<std::size_t>(gs)) * n_u * t_u;
                for (int m = 0; m < bk.count; ++m) {
                  const int gi = bk.indices[m];
                  const int mv = recorded_rows[gi];
                  double* dst = out + dst_s_base + static_cast<std::size_t>(gi) * t_u;
                  std::fill(dst, dst + mv, 0.0);
                }
              }
            });
      } else if (zteam > 1 && bk.count >= 2) {
        threading::for_static(std::min(zteam, bk.count), bk.count, [&](int, int m_beg, int m_end) {
          for (const auto& [lk, gs] : missing_planes) {
            const std::size_t dst_s_base =
                (static_cast<std::size_t>(lk) * s_u + static_cast<std::size_t>(gs)) * n_u * t_u;
            for (int m = m_beg; m < m_end; ++m) {
              const int gi = bk.indices[m];
              const int mv = recorded_rows[gi];
              double* dst = out + dst_s_base + static_cast<std::size_t>(gi) * t_u;
              std::fill(dst, dst + mv, 0.0);
            }
          }
        });
      } else {
        for (const auto& [lk, gs] : missing_planes) {
          const std::size_t dst_s_base =
              (static_cast<std::size_t>(lk) * s_u + static_cast<std::size_t>(gs)) * n_u * t_u;
          for (int m = 0; m < bk.count; ++m) {
            const int gi = bk.indices[m];
            const int mv = recorded_rows[gi];
            double* dst = out + dst_s_base + static_cast<std::size_t>(gi) * t_u;
            std::fill(dst, dst + mv, 0.0);
          }
        }
      }
    }
  }
  return ok_flag.load(std::memory_order_relaxed);
}

// Scatter one bucket's streamed cashflow matrix [r_bk, count] into zero-initialized
// column-major [r_max, n]. Returns true if all copied values are finite.
template <bool Sum = false>
inline bool scatter_cashflow_2d_bucket(const CashflowBucketView& bk, int r_max, double* out,
                                       int threads = 1) {
  if (bk.count == 0 || bk.data == nullptr)
    return true;
  const std::size_t r_u = static_cast<std::size_t>(r_max);
  const std::size_t r_bk_u = static_cast<std::size_t>(bk.r_bk);
  std::atomic<bool> ok_flag{true};
  const auto run_range = [&](int m_beg, int m_end) {
    bool slice_ok = true;
    for (int m = m_beg; m < m_end; ++m) {
      const int gi = bk.indices[m];
      double* dst = out + (Sum ? 0u : static_cast<std::size_t>(gi) * r_u);
      const double* src = bk.data + static_cast<std::size_t>(m) * r_bk_u;
      double sum = 0.0;
      for (int r = 0; r < bk.r_bk; ++r) {
        const double v = src[r];
        if constexpr (Sum) {
          dst[r] += v;
        } else {
          dst[r] = v;
        }
        sum += v;
      }
      if (!std::isfinite(sum)) {
        for (int r = 0; r < bk.r_bk; ++r) {
          if (!std::isfinite(src[r])) {
            slice_ok = false;
            break;
          }
        }
      }
    }
    if (!slice_ok) {
      ok_flag.store(false, std::memory_order_relaxed);
    }
  };
  const std::size_t total_ops = static_cast<std::size_t>(bk.count) * r_bk_u;
  if (!Sum && threads > 1 && bk.count >= 2 && total_ops >= detail::kParallelOutputValues) {
    threading::for_static(std::min(threads, bk.count), bk.count,
                          [&](int, int m_beg, int m_end) { run_range(m_beg, m_end); });
  } else {
    run_range(0, bk.count);
  }
  return ok_flag.load(std::memory_order_relaxed);
}

// Scatter one bucket's terminal cashflow vector [count] into zero-initialized [n].
// Returns true if all copied values are finite.
template <bool Sum = false>
inline bool scatter_cashflow_1d_bucket(const CashflowBucketView& bk, double* out) {
  if (bk.count == 0 || bk.data == nullptr)
    return true;
  bool local_ok = true;
  double sum = 0.0;
  for (int m = 0; m < bk.count; ++m) {
    const int gi = bk.indices[m];
    const double v = bk.data[m];
    if constexpr (Sum) {
      out[0] += v;
    } else {
      out[gi] = v;
    }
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

namespace smkov {
namespace portfolio {

struct PlanInput {
  std::vector<int> n_steps;          // per-individual positive step count (length n)
  std::vector<int> initial_group;    // per-individual structural group id >= 0 (length n)
  std::vector<int> reachable_count;  // optional per-group reachable state count
  int record_every = 1;
  int max_kr = 0;                   // 0 = unlimited duration cells (Kr = N)
  bool has_duration_states = true;  // true for semi-Markov O(N * min(N, Kr)), false for O(N)
  int max_batch = 2000;
  bool prefer_gpu = false;
  bool exact_horizons_only = false;  // true forbids mixing distinct n_steps inside a bucket
};

struct Bucket {
  int initial_group = 0;
  int n_steps_min = 0;
  int n_steps_max = 0;
  bool uniform_horizon = true;
  std::vector<int> indices;  // 0-based original individual indices, sorted by n_steps ascending
};

struct PortfolioPlan {
  std::vector<Bucket> buckets;
  std::vector<int> solve_order;  // 0-based bucket execution order (descending n_steps_max)
  int total_individuals = 0;
  int n_initial_groups = 0;
  int max_steps = 0;
  double naive_work = 0.0;
  double planned_work = 0.0;
};

namespace detail {

inline double unit_step_work(int n_steps, int max_kr, bool has_duration_states) {
  const double n = static_cast<double>(n_steps);
  if (!has_duration_states)
    return n;
  const int kr = (max_kr > 0 && max_kr < n_steps) ? max_kr : n_steps;
  return n * static_cast<double>(kr);
}

struct Level {
  int steps = 0;
  int count = 0;
  int start_pos = 0;  // start offset in sorted group indices
  double sum_steps = 0.0;
  double sum_work = 0.0;
};

inline void sort_horizons(std::vector<int>& order, const std::vector<int>& n_steps, int max_steps) {
  constexpr std::size_t kMinCountingSortSize = 1024;
  constexpr int kMaxCountingSortSpan = 65536;
  const auto by_horizon = [&](int left, int right) { return n_steps[left] < n_steps[right]; };
  if (order.size() < kMinCountingSortSize) {
    std::stable_sort(order.begin(), order.end(), by_horizon);
    return;
  }

  int first = 0;
  int last = max_steps;
  if (last > kMaxCountingSortSpan) {
    // A long horizon in another structural group should not rule out counting
    // sort here. Use the span of this group, which also bounds the scratch space.
    first = n_steps[order.front()];
    last = first;
    for (int index : order) {
      const int steps = n_steps[index];
      first = std::min(first, steps);
      last = std::max(last, steps);
      if (last - first > kMaxCountingSortSpan) {
        std::stable_sort(order.begin(), order.end(), by_horizon);
        return;
      }
    }
  }

  std::vector<int> offsets(static_cast<std::size_t>(last - first) + 2, 0);
  for (int index : order) {
    ++offsets[n_steps[index] - first + 1];
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  std::vector<int> sorted(order.size());
  for (int index : order) {
    sorted[offsets[n_steps[index] - first]++] = index;
  }
  order.swap(sorted);
}

// Compress > kMaxLevels unique step levels into contiguous quantile blocks so
// the O(U^2) dynamic program stays sub-millisecond even for 1M policies.
inline std::vector<Level> build_levels(const std::vector<int>& order,
                                       const std::vector<int>& n_steps, int max_kr,
                                       bool has_duration_states, bool exact_only) {
  std::vector<Level> raw;
  const int m = static_cast<int>(order.size());
  for (int pos = 0; pos < m;) {
    const int s = n_steps[order[pos]];
    int end = pos + 1;
    while (end < m && n_steps[order[end]] == s)
      ++end;
    const int cnt = end - pos;
    const double w = unit_step_work(s, max_kr, has_duration_states);
    raw.push_back(Level{s, cnt, pos, static_cast<double>(cnt) * s, static_cast<double>(cnt) * w});
    pos = end;
  }
  constexpr int kMaxLevels = 128;
  if (exact_only || static_cast<int>(raw.size()) <= kMaxLevels)
    return raw;

  // Merge adjacent raw levels into kMaxLevels balanced blocks (each block keeps
  // its exact max step count and exact summed individual work).
  std::vector<Level> binned;
  binned.reserve(kMaxLevels);
  const int u = static_cast<int>(raw.size());
  for (int b = 0; b < kMaxLevels; ++b) {
    const int lo = static_cast<int>(static_cast<long long>(b) * u / kMaxLevels);
    const int hi = static_cast<int>(static_cast<long long>(b + 1) * u / kMaxLevels);
    if (lo >= hi)
      continue;
    Level lv;
    lv.steps = raw[hi - 1].steps;
    lv.start_pos = raw[lo].start_pos;
    for (int j = lo; j < hi; ++j) {
      lv.count += raw[j].count;
      lv.sum_steps += raw[j].sum_steps;
      lv.sum_work += raw[j].sum_work;
    }
    binned.push_back(lv);
  }
  return binned;
}

inline void emit_sliced_buckets(std::vector<Bucket>& out, int group_id,
                                const std::vector<int>& order, int pos_lo, int pos_hi,
                                const std::vector<int>& n_steps, int max_batch) {
  // Each slice of the stable horizon order has its bounds at the endpoints.
  for (int begin = pos_lo; begin < pos_hi;) {
    const int end = begin + std::min(max_batch, pos_hi - begin);
    Bucket bucket;
    bucket.initial_group = group_id;
    bucket.indices.assign(order.begin() + begin, order.begin() + end);
    bucket.n_steps_min = n_steps[bucket.indices.front()];
    bucket.n_steps_max = n_steps[bucket.indices.back()];
    bucket.uniform_horizon = bucket.n_steps_min == bucket.n_steps_max;
    out.push_back(std::move(bucket));
    begin = end;
  }
}

}  // namespace detail

inline PortfolioPlan plan_portfolio(const PlanInput& in, int threads = 1) {
  if (in.n_steps.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    fail("The portfolio has too many individuals for one solve. Split it into smaller sets.");
  const int n = static_cast<int>(in.n_steps.size());
  if (n < 1)
    fail("internal: portfolio planner needs at least one individual");
  if (in.initial_group.size() != in.n_steps.size())
    fail("internal: portfolio planner initial_group length mismatch");
  if (in.record_every < 1)
    fail("internal: portfolio planner record_every must be positive");
  if (in.max_batch < 1)
    fail("internal: portfolio planner max_batch must be positive");

  int max_group = 0;
  int max_steps = 0;
  for (int i = 0; i < n; ++i) {
    if (in.n_steps[i] < 1)
      fail("internal: portfolio planner step count must be positive");
    if (in.initial_group[i] < 0)
      fail("internal: portfolio planner initial_group must be non-negative");
    if (in.initial_group[i] > max_group)
      max_group = in.initial_group[i];
    if (in.n_steps[i] > max_steps)
      max_steps = in.n_steps[i];
  }

  std::vector<std::vector<int>> groups;
  std::vector<int> sparse_labels;
  if (max_group < n) {
    groups.resize(static_cast<std::size_t>(max_group) + 1);
    for (int i = 0; i < n; ++i)
      groups[static_cast<std::size_t>(in.initial_group[i])].push_back(i);
  } else {
    // Labels are identifiers. The number of occupied slots is bounded by the input length.
    std::map<int, std::vector<int>> sparse_groups;
    for (int i = 0; i < n; ++i)
      sparse_groups[in.initial_group[i]].push_back(i);
    groups.reserve(sparse_groups.size());
    sparse_labels.reserve(sparse_groups.size());
    for (auto& [label, indices] : sparse_groups) {
      sparse_labels.push_back(label);
      groups.push_back(std::move(indices));
    }
  }

  PortfolioPlan plan;
  plan.total_individuals = n;
  plan.max_steps = max_steps;
  plan.naive_work =
      static_cast<double>(n) * detail::unit_step_work(max_steps, in.max_kr, in.has_duration_states);

  const double setup_cost = in.prefer_gpu ? 1.2e6 : 4.0e5;
  const double tab_pad_weight = in.prefer_gpu ? 1.5 : 1.0;
  const double mix_pad_weight = in.prefer_gpu ? 0.003 : 0.002;

  std::vector<std::size_t> active_groups;
  active_groups.reserve(groups.size());
  for (std::size_t group_pos = 0; group_pos < groups.size(); ++group_pos) {
    if (!groups[group_pos].empty())
      active_groups.push_back(group_pos);
  }
  plan.n_initial_groups = static_cast<int>(active_groups.size());
  std::vector<std::vector<Bucket>> group_buckets(active_groups.size());

  const auto plan_one_group = [&](std::size_t idx) {
    const std::size_t group_pos = active_groups[idx];
    auto& order = groups[group_pos];
    const int group_id =
        sparse_labels.empty() ? static_cast<int>(group_pos) : sparse_labels[group_pos];
    auto& out_buckets = group_buckets[idx];

    detail::sort_horizons(order, in.n_steps, max_steps);

    const std::vector<detail::Level> levels = detail::build_levels(
        order, in.n_steps, in.max_kr, in.has_duration_states, in.exact_horizons_only);
    const int u = static_cast<int>(levels.size());

    if (in.exact_horizons_only || u == 1) {
      for (int j = 0; j < u; ++j) {
        const int lo = levels[j].start_pos;
        const int hi = lo + levels[j].count;
        detail::emit_sliced_buckets(out_buckets, group_id, order, lo, hi, in.n_steps, in.max_batch);
      }
      return;
    }

    std::vector<int> pref_cnt(static_cast<std::size_t>(u + 1), 0);
    std::vector<double> pref_steps(static_cast<std::size_t>(u + 1), 0.0);
    std::vector<double> pref_work(static_cast<std::size_t>(u + 1), 0.0);
    for (int j = 0; j < u; ++j) {
      pref_cnt[j + 1] = pref_cnt[j] + levels[j].count;
      pref_steps[j + 1] = pref_steps[j] + levels[j].sum_steps;
      pref_work[j + 1] = pref_work[j] + levels[j].sum_work;
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp(static_cast<std::size_t>(u + 1), inf);
    std::vector<int> prev(static_cast<std::size_t>(u + 1), 0);
    dp[0] = 0.0;

    for (int b = 1; b <= u; ++b) {
      const int max_s = levels[b - 1].steps;
      const double max_w = detail::unit_step_work(max_s, in.max_kr, in.has_duration_states);
      for (int a = 0; a < b; ++a) {
        const int cnt = pref_cnt[b] - pref_cnt[a];
        const int n_batches = 1 + (cnt - 1) / in.max_batch;
        const double sum_s = pref_steps[b] - pref_steps[a];
        const double sum_w = pref_work[b] - pref_work[a];
        const double tab_pad = std::max(0.0, static_cast<double>(cnt) * max_s - sum_s);
        const double work_pad = std::max(0.0, static_cast<double>(cnt) * max_w - sum_w);
        const bool mixed = (levels[a].steps < max_s);
        const double bucket_cost = static_cast<double>(n_batches) * setup_cost +
                                   tab_pad_weight * tab_pad +
                                   (mixed ? mix_pad_weight * work_pad : 0.0);
        const double cand = dp[a] + bucket_cost;
        if (cand < dp[b]) {
          dp[b] = cand;
          prev[b] = a;
        }
      }
    }

    std::vector<std::pair<int, int>> ranges;
    for (int cur = u; cur > 0; cur = prev[cur])
      ranges.emplace_back(prev[cur], cur);
    std::reverse(ranges.begin(), ranges.end());

    for (const auto& [a, b] : ranges) {
      const int pos_lo = levels[a].start_pos;
      const int pos_hi = levels[b - 1].start_pos + levels[b - 1].count;
      detail::emit_sliced_buckets(out_buckets, group_id, order, pos_lo, pos_hi, in.n_steps,
                                  in.max_batch);
    }
  };

  const int gteam = (threads > 1 && active_groups.size() >= 2u && n >= 16384)
                        ? std::min<int>(threads, static_cast<int>(active_groups.size()))
                        : 1;
  threading::for_static(gteam, active_groups.size(), [&](int, std::size_t beg, std::size_t end) {
    for (std::size_t idx = beg; idx < end; ++idx) {
      plan_one_group(idx);
    }
  });
  for (auto& gb : group_buckets) {
    for (auto& bk : gb) {
      plan.buckets.push_back(std::move(bk));
    }
  }

  for (const Bucket& bk : plan.buckets) {
    plan.planned_work += static_cast<double>(bk.indices.size()) *
                         detail::unit_step_work(bk.n_steps_max, in.max_kr, in.has_duration_states);
  }
  plan.solve_order.resize(plan.buckets.size());
  std::iota(plan.solve_order.begin(), plan.solve_order.end(), 0);
  std::stable_sort(plan.solve_order.begin(), plan.solve_order.end(), [&](int a, int b) {
    return plan.buckets[static_cast<std::size_t>(a)].n_steps_max >
           plan.buckets[static_cast<std::size_t>(b)].n_steps_max;
  });
  return plan;
}

}  // namespace portfolio
}  // namespace smkov

#endif  // SMKOV_MODEL_PORTFOLIO_H
