// The standalone portfolio planner and output assembly, without a solver backend.

#include <smkov/cpu/aggregate.h>
#include <smkov/model/portfolio.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

template <class F>
bool throws(F f) {
  try {
    f();
  } catch (const smkov::error&) {
    return true;
  }
  return false;
}

void check_portfolio_planner() {
  using namespace smkov::portfolio;
  PlanInput in;
  // 2400 policies across 2 initial groups and bimodal horizons (short 12..36 vs long 360..450)
  for (int i = 0; i < 2400; ++i) {
    const int grp = (i % 4 == 0) ? 1 : 0;
    const int steps = (i < 1800) ? (12 + (i % 3) * 12) : (360 + (i % 4) * 30);
    in.initial_group.push_back(grp);
    in.n_steps.push_back(steps);
  }
  in.reachable_count = {3, 2};
  in.record_every = 12;
  in.has_duration_states = true;
  in.max_batch = 2000;
  const PortfolioPlan p = plan_portfolio(in);
  check(p.total_individuals == 2400 && p.n_initial_groups == 2 && p.max_steps == 450,
        "portfolio planner tracks totals and initial groups");
  check(p.planned_work < p.naive_work * 0.5,
        "portfolio DP planner cuts semi-Markov work substantially vs naive max(horizon)");
  // Small batches split the sorted horizon ranges across bucket boundaries.
  PlanInput in_cap = in;
  in_cap.max_batch = 250;
  const PortfolioPlan p_cap = plan_portfolio(in_cap);
  bool cap_ok = !p_cap.buckets.empty();
  const auto by_horizon = [&](int left, int right) { return in.n_steps[left] < in.n_steps[right]; };
  for (const Bucket& bk : p_cap.buckets) {
    cap_ok &= !bk.indices.empty() && static_cast<int>(bk.indices.size()) <= in_cap.max_batch;
    const auto [first, last] =
        std::minmax_element(bk.indices.begin(), bk.indices.end(), by_horizon);
    check(first != bk.indices.end() && bk.n_steps_min == in.n_steps[*first] &&
              bk.n_steps_max == in.n_steps[*last] &&
              bk.uniform_horizon == (bk.n_steps_min == bk.n_steps_max),
          "sliced portfolio buckets report the exact horizon bounds of their members");
    check(std::is_sorted(bk.indices.begin(), bk.indices.end(),
                         [&](int left, int right) {
                           return by_horizon(left, right) ||
                                  (in.n_steps[left] == in.n_steps[right] && left < right);
                         }),
          "sliced portfolio buckets preserve the original order at equal horizons");
  }
  check(cap_ok, "portfolio planner enforces max_batch cap on every sliced bucket");
  // GPU mode avoids over-splitting small groups (higher launch cost) while still
  // separating large bimodal horizon groups to save VRAM and tabulation work.
  PlanInput in_gpu = in;
  in_gpu.prefer_gpu = true;
  const PortfolioPlan p_gpu = plan_portfolio(in_gpu);
  check(p_gpu.planned_work < p_gpu.naive_work * 0.5 && p_gpu.buckets.size() <= p.buckets.size(),
        "portfolio DP planner balances GPU launch cost and horizon bucketing");
  // Every original index appears exactly once and every bucket respects max_batch & group purity
  std::vector<int> seen(2400, 0);
  for (const Bucket& bk : p.buckets) {
    check(!bk.indices.empty() && static_cast<int>(bk.indices.size()) <= in.max_batch,
          "portfolio bucket respects max_batch");
    for (int idx : bk.indices) {
      ++seen[static_cast<std::size_t>(idx)];
      check(in.initial_group[static_cast<std::size_t>(idx)] == bk.initial_group,
            "portfolio bucket preserves structural initial group");
      check(in.n_steps[static_cast<std::size_t>(idx)] <= bk.n_steps_max &&
                in.n_steps[static_cast<std::size_t>(idx)] >= bk.n_steps_min,
            "portfolio bucket bounds match member step counts");
    }
  }
  bool all_once = true;
  for (int c : seen)
    all_once = all_once && (c == 1);
  check(all_once, "portfolio planner covers every individual exactly once");

  // exact_horizons_only never mixes distinct step counts inside one bucket
  in.exact_horizons_only = true;
  const PortfolioPlan p_ex = plan_portfolio(in);
  bool all_uniform = true;
  for (const Bucket& bk : p_ex.buckets)
    all_uniform = all_uniform && bk.uniform_horizon && (bk.n_steps_min == bk.n_steps_max);
  check(all_uniform, "exact_horizons_only keeps every bucket strictly uniform");
}

void check_portfolio_initial_groups() {
  const std::vector<int> from{2, 3, 3};
  const std::vector<int> to{3, 2, 0};
  const double first[] = {1, 0, 0, 1, 0};
  const double equivalent[] = {0, 1, 0, 0, 0};
  const double separate[] = {0, 0, 1, 1, 0};
  std::vector<int> groups(5);
  const auto mixed = smkov::portfolio::classify_initial_groups(
      4, from, to, {3, 2, 1}, {{first, 5}, {equivalent, 5}, {separate, 5}}, groups.data(),
      groups.size());
  check(mixed.all_states == std::vector<int>{1, 2, 3, 0} &&
            groups == std::vector<int>{0, 0, 1, 2, 2} && mixed.can_prune,
        "equal reach sets coalesce and mixed and zero rows keep every starting state");
  check(mixed.groups.size() == 3 && mixed.groups[0].states == std::vector<int>{3, 2} &&
            mixed.groups[0].reachable_count == 3 && !mixed.groups[0].pure &&
            mixed.groups[1].states == std::vector<int>{1} && mixed.groups[1].reachable_count == 1 &&
            mixed.groups[1].pure && mixed.groups[2].states == std::vector<int>{3, 2, 1} &&
            mixed.groups[2].reachable_count == 4 && !mixed.groups[2].pure,
        "each group keeps exactly the declarations that its bucket may need");

  const double zero = 0;
  const auto equal = smkov::portfolio::classify_initial_groups(
      4, from, to, {3, 2}, {{first, 5}, {&zero, 1}}, groups.data(), groups.size());
  check(equal.groups.size() == 1 && equal.groups[0].states == std::vector<int>{3, 2} &&
            groups == std::vector<int>(5, 0) && !equal.can_prune,
        "the mixture merges with a pure reach set when it already covers the union");

  // 3-state illness-death: Healthy (0) reaches the union {0,1,2}, Disabled (1)
  // reaches {1,2}. Pure Healthy individuals must keep a pure single-state group
  // rather than being overwritten by the {0,1} mixture group.
  const std::vector<int> id_from{0, 0, 1};
  const std::vector<int> id_to{1, 2, 2};
  const int id_idx[] = {0, 1, 0, 1, 0};
  std::vector<int> id_groups(5, -1);
  const auto id_cls = smkov::portfolio::classify_indexed_initial_groups(
      3, id_from, id_to, {0, 1}, id_idx, id_groups.data(), id_groups.size());
  check(id_cls.can_prune && id_cls.groups.size() == 3 &&
            id_cls.groups[0].states == std::vector<int>{0} && id_cls.groups[0].pure &&
            id_cls.groups[0].reachable_count == 3 &&
            id_cls.groups[1].states == std::vector<int>{1} && id_cls.groups[1].pure &&
            id_cls.groups[1].reachable_count == 2 &&
            id_cls.groups[2].states == std::vector<int>{0, 1} && !id_cls.groups[2].pure &&
            id_groups == std::vector<int>{0, 1, 0, 1, 0},
        "illness-death preserves pure single-state groups even when one state reaches the union");

  const double infinite = std::numeric_limits<double>::infinity();
  check(throws([&] {
          smkov::portfolio::classify_initial_groups(
              4, from, to, {3, 2}, {{first, 5}, {&infinite, 1}}, groups.data(), groups.size());
        }) &&
            groups == std::vector<int>(5, 0),
        "invalid mass above the first column leaves the caller's group IDs intact");

  const int indexed[] = {0, 1, 2, 2, 0};
  const auto compact = smkov::portfolio::classify_indexed_initial_groups(
      4, from, to, {3, 2, 1}, indexed, groups.data(), groups.size());
  check(compact.can_prune && groups == std::vector<int>{0, 0, 1, 1, 0},
        "compact initial indices select the same reachability groups as pure masses");
  const int invalid[] = {0, 1, 2, 3, 0};
  check(throws([&] {
          smkov::portfolio::classify_indexed_initial_groups(4, from, to, {3, 2, 1}, invalid,
                                                            groups.data(), groups.size());
        }) &&
            groups == std::vector<int>{0, 0, 1, 1, 0},
        "invalid compact indices leave the output untouched");

  check(throws([&] {
          smkov::portfolio::classify_indexed_initial_groups(4, {1}, {4}, {3, 2, 0}, indexed,
                                                            groups.data(), groups.size());
        }) &&
            groups == std::vector<int>{0, 0, 1, 1, 0},
        "an invalid transition outside the start states is rejected before writing groups");

  const double durations[] = {1, 1, 2, 2, 1};
  const double* shared_durations[] = {durations, durations, durations};
  const double weights[] = {2, 3, 4, 5, 6};
  const int lengths[] = {5, 5, 5};
  const auto aggregated =
      smkov::aggregate::group_individuals(5, nullptr, 0, nullptr, 0, weights, 5, nullptr, nullptr,
                                          shared_durations, lengths, 3, indexed);
  check(aggregated.n_groups == 2 &&
            aggregated.agg_mass == std::vector<std::vector<double>>{{8, 0}, {3, 0}, {0, 9}},
        "compact weighted aggregation mixes starts that share the same duration");
}

void check_portfolio_index_limits() {
  using namespace smkov::portfolio;
  constexpr int kMaxIndex = std::numeric_limits<int>::max();
  PlanInput input;
  input.n_steps = {1, 2};
  input.initial_group = {0, 0};
  input.max_batch = kMaxIndex;
  input.exact_horizons_only = true;
  const auto exact = plan_portfolio(input);
  check(exact.buckets.size() == 2 && exact.buckets[1].indices == std::vector<int>{1},
        "an unlimited batch cap still slices buckets with nonzero offsets");

  input.exact_horizons_only = false;
  const auto mixed = plan_portfolio(input);
  check(mixed.buckets.size() == 1 && mixed.buckets[0].indices == std::vector<int>({0, 1}),
        "two close horizons need one batch even when the batch cap is at the index limit");

  input.initial_group = {kMaxIndex, 0};
  const auto sparse = plan_portfolio(input);
  check(sparse.buckets.size() == 2 && sparse.buckets.front().initial_group == 0 &&
            sparse.buckets.back().initial_group == kMaxIndex,
        "sparse group labels are preserved without allocating slots for unused groups");

  input.n_steps = {kMaxIndex};
  input.initial_group = {1};
  input.exact_horizons_only = true;
  std::vector<int> shorter;
  std::vector<int> longer;
  for (int person = 1; person <= 1024; ++person) {
    const bool shorter_horizon = person % 2 == 0;
    input.n_steps.push_back(shorter_horizon ? kMaxIndex - 3 : kMaxIndex - 2);
    input.initial_group.push_back(0);
    (shorter_horizon ? shorter : longer).push_back(person);
  }
  const auto shifted = plan_portfolio(input);
  check(shifted.buckets.size() == 3 && shifted.buckets[0].indices == shorter &&
            shifted.buckets[1].indices == longer &&
            shifted.buckets[2].indices == std::vector<int>{0},
        "narrow horizon groups near the index limit retain stable ordering and bucket membership");
}

void check_portfolio_probability_assembly() {
  // 2 individuals, rec_every=2, t_max=3 (rows 0,1,2), s_all=2, kr_max=1.
  // Individual 0: n_steps=4 (mv=3), bucket 0 has states {0, 1}.
  // Individual 1: n_steps=2 (mv=2), bucket 1 has only state {0} (state 1 unreachable -> 0 in-horizon, NaN post).
  const int n_steps[2] = {4, 2};
  const int idx0[1] = {0};
  const int idx1[1] = {1};
  const int smap0[2] = {0, 1};
  const int smap1[1] = {0};
  const double d0[6] = {1.0, 0.8, 0.6, 0.0, 0.2, 0.4};
  const double d1[2] = {1.0, 0.7};
  std::vector<smkov::portfolio::ProbabilityBucketView> views(2);
  views[0] = {d0, idx0, 1, 3, smap0, 2, 1};
  views[1] = {d1, idx1, 1, 2, smap1, 1, 1};
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  double out[12] = {};
  const bool ok =
      smkov::portfolio::assemble_probability_cm(views, n_steps, 2, 2, 3, 2, 1, qnan, out);
  check(ok, "assemble_probability_cm finite");
  check(out[0] == 1.0 && out[2] == 0.6, "assemble ind 0 state 0");
  check(out[3] == 1.0 && out[4] == 0.7 && std::isnan(out[5]),
        "assemble ind 1 state 0 + post-horizon NaN");
  check(out[9] == 0.0 && out[10] == 0.0 && std::isnan(out[11]),
        "assemble ind 1 unreachable state 1 zero in-horizon, NaN post");

  const int longest[] = {std::numeric_limits<int>::max()};
  const std::vector<smkov::portfolio::ProbabilityBucketView> two_rows{
      {d1, idx0, 1, 2, nullptr, 1, 1}};
  double capped[2] = {};
  const bool capped_ok =
      smkov::portfolio::assemble_probability_cm(two_rows, longest, 1, 1, 2, 1, 1, qnan, capped);
  check(capped_ok && capped[0] == d1[0] && capped[1] == d1[1],
        "probability assembly clamps a maximum step count before adding the initial time");
}

void check_portfolio_assembly_rejects_invalid_input_before_writing() {
  using namespace smkov::portfolio;
  const double missing = std::numeric_limits<double>::quiet_NaN();
  const int initial_values[] = {2, 1};
  const int negative_horizon[] = {-2};
  const int first[] = {0};
  const int repeated[] = {0, 0};
  const int out_of_range[] = {2};
  const double input[] = {1.0, 0.5};
  const double sentinel = 7.0;
  double out[] = {sentinel, sentinel, sentinel, sentinel};
  const auto untouched = [&] {
    return std::all_of(std::begin(out), std::end(out),
                       [&](double value) { return value == sentinel; });
  };
  const auto reset = [&] { std::fill(std::begin(out), std::end(out), sentinel); };
  check(throws([&] {
          assemble_probability_cm({{input, first, 1, 2, nullptr, 1, 1}}, negative_horizon, 1, 1, 2,
                                  1, 1, missing, out);
        }) &&
            untouched(),
        "negative probability horizons are rejected before writing output");
  reset();

  constexpr int kExtent = 1 << 30;
  check(throws([&] {
          assemble_probability_cm({}, nullptr, kExtent, 1, kExtent, 16, 1, missing, out);
        }) &&
            untouched(),
        "portfolio probability extents that wrap to zero are rejected");
  reset();

  check(throws([&] {
          const std::vector<ProbabilityBucketView> overlapping{{input, first, 1, 2, nullptr, 1, 1},
                                                               {input, first, 1, 2, nullptr, 1, 1}};
          assemble_probability_cm(overlapping, initial_values, 2, 1, 2, 1, 1, missing, out);
        }) &&
            untouched(),
        "overlapping probability buckets cannot write the same individual's output");
  reset();

  check(
      throws([&] { assemble_cashflow_2d_cm({{input, repeated, 2, 1}}, 1, 2, out); }) && untouched(),
      "streamed cashflow bucket indices must be unique before writing output");
  reset();

  check(throws([&] { assemble_cashflow_1d_cm({{input, out_of_range, 1, 0}}, 2, out); }) &&
            untouched(),
        "terminal cashflow bucket indices must be in range before writing output");
}

}  // namespace

int main() {
  check_portfolio_planner();
  check_portfolio_initial_groups();
  check_portfolio_index_limits();
  check_portfolio_probability_assembly();
  check_portfolio_assembly_rejects_invalid_input_before_writing();
  if (failures == 0)
    std::printf("all portfolio planning checks passed\n");
  return failures == 0 ? 0 : 1;
}
