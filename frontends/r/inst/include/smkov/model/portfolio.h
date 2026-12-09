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

#ifndef SMKOV_PORTFOLIO_PLAN_H
#define SMKOV_PORTFOLIO_PLAN_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/model/portfolio_assemble.h>
#include <smkov/model/portfolio_grouping.h>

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

inline PortfolioPlan plan_portfolio(const PlanInput& in) {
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

  // Cost model parameters (expressed in normalized cell-step work units).
  // Both CPU (per-individual / sorted SIMD chunk stop_step) and GPU (per-workgroup
  // 2D / sorted-warp 1D stop_step) early-exit at each policy's own horizon, so
  // stepping waste inside a sorted bucket is near zero. Bucket splits are driven
  // by tabulation/VRAM padding vs per-bucket setup + launch cost (higher on GPU).
  const double setup_cost = in.prefer_gpu ? 1.2e6 : 4.0e5;
  const double tab_pad_weight = in.prefer_gpu ? 1.5 : 1.0;
  const double mix_pad_weight = in.prefer_gpu ? 0.003 : 0.002;

  for (std::size_t group_pos = 0; group_pos < groups.size(); ++group_pos) {
    auto& order = groups[group_pos];
    if (order.empty())
      continue;
    const int group_id =
        sparse_labels.empty() ? static_cast<int>(group_pos) : sparse_labels[group_pos];
    ++plan.n_initial_groups;

    detail::sort_horizons(order, in.n_steps, max_steps);

    const std::vector<detail::Level> levels = detail::build_levels(
        order, in.n_steps, in.max_kr, in.has_duration_states, in.exact_horizons_only);
    const int u = static_cast<int>(levels.size());

    if (in.exact_horizons_only || u == 1) {
      for (int j = 0; j < u; ++j) {
        const int lo = levels[j].start_pos;
        const int hi = lo + levels[j].count;
        detail::emit_sliced_buckets(plan.buckets, group_id, order, lo, hi, in.n_steps,
                                    in.max_batch);
      }
      continue;
    }

    // Prefix sums over levels for O(1) range cost evaluation.
    std::vector<int> pref_cnt(static_cast<std::size_t>(u + 1), 0);
    std::vector<double> pref_steps(static_cast<std::size_t>(u + 1), 0.0);
    std::vector<double> pref_work(static_cast<std::size_t>(u + 1), 0.0);
    for (int j = 0; j < u; ++j) {
      pref_cnt[j + 1] = pref_cnt[j] + levels[j].count;
      pref_steps[j + 1] = pref_steps[j] + levels[j].sum_steps;
      pref_work[j + 1] = pref_work[j] + levels[j].sum_work;
    }

    // Exact DP: dp[j] = minimum cost to cover levels 0 .. j - 1.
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

    // Reconstruct optimal level intervals [a, b) in ascending order.
    std::vector<std::pair<int, int>> ranges;
    for (int cur = u; cur > 0; cur = prev[cur])
      ranges.emplace_back(prev[cur], cur);
    std::reverse(ranges.begin(), ranges.end());

    for (const auto& [a, b] : ranges) {
      const int pos_lo = levels[a].start_pos;
      const int pos_hi = levels[b - 1].start_pos + levels[b - 1].count;
      detail::emit_sliced_buckets(plan.buckets, group_id, order, pos_lo, pos_hi, in.n_steps,
                                  in.max_batch);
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

#endif  // SMKOV_PORTFOLIO_PLAN_H
