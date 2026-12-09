// Eligibility and topology analysis for the CPU cohort solver.

#ifndef SMKOV_DETAIL_COHORT_TOPOLOGY_H
#define SMKOV_DETAIL_COHORT_TOPOLOGY_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <smkov/base/fastmath.h>
#include <smkov/cpu/kernel.h>
#include <smkov/base/parallel.h>
#include <smkov/model/cashflow_kind.h>
#include <smkov/cpu/plugin.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/cohort_graph.h>
#include <smkov/cpu/factor_kind.h>

namespace smkov {
namespace cohort_cpu {

namespace detail {

#if SM_HAVE_SIMD
// Evaluate `e` at (b, n, k0), (b, n, k0-1), (b, n, k0-2), (b, n, k0-3)
// into a pack<4> (lane j has duration cell k0 - j). Since sk is 0 or 1,
// loading k0-3..k0 is one contiguous vector load reversed in registers.
template <class Expr>
SM_INLINE smkov::simd::pack<4> eval_k_rev4(const Expr& e, int b, int n, int k0) {
  using Pack4 = smkov::simd::pack<4>;
  Pack4 sum(0.0);
  for (const auto& term : e.terms) {
    Pack4 prod(1.0);
    for (const auto& f : term) {
      const std::size_t base =
          static_cast<std::size_t>(b) * f.sb + static_cast<std::size_t>(n) * f.sn;
      if (f.sk == 0) {
        prod = prod * Pack4(f.p[base]);
      } else {
        const double* p = f.p + base + static_cast<std::size_t>(k0 - 3) * f.sk;
        const double rev[4] = {p[3 * f.sk], p[2 * f.sk], p[f.sk], p[0]};
        prod = prod * Pack4::load(rev);
      }
    }
    sum = sum + prod;
  }
  return sum;
}
#endif

}  // namespace detail

struct Topology {
  bool eligible = false;
  std::vector<char> is_cohort;
  std::vector<char> is_downstream;
  std::vector<char> is_upstream;
  std::vector<int> cohort_states;
};

template <class SolverT>
inline Topology detect(const SolverT& s) {
  Topology t;
  const int S = s.S;
  if (!s.whole || S <= 0 || s.has_tail || s.Kr < s.N || s.N < 64)
    return t;
  if ((s.rec_mask & 24) != 0)
    return t;  // full 3D density / tail outputs use row solver
  if (!smkov::detail::classify_cohort(
          s, t.is_cohort, t.is_downstream, t.is_upstream,
          [&](int state) { t.cohort_states.push_back(state); },
          [](const auto& state) { return !state.has_point && state.exits.size() <= 16; }))
    return t;

  // Check expressions are table-only and tasks are supported.
  for (const auto& x : s.exits) {
    if (!smkov::detail::is_table_expression(x.grid) || !smkov::detail::is_table_expression(x.point))
      return t;
  }
  for (const auto& tk : s.tasks) {
    if (t.is_cohort[tk.state] && tk.kind == model::DURATION_EVENT)
      return t;
    if (!smkov::detail::is_table_expression(tk.grid) ||
        !smkov::detail::is_table_expression(tk.point) ||
        !smkov::detail::is_table_expression(tk.inflow) ||
        !smkov::detail::is_table_expression(tk.chain) ||
        !smkov::detail::is_table_expression(tk.value)) {
      return t;
    }
  }
  for (const auto& at : s.atts) {
    if (!smkov::detail::is_table_expression(at.weight))
      return t;
  }
  for (const auto& vw : s.views) {
    if (!smkov::detail::is_table_expression(vw.w_mid) ||
        !smkov::detail::is_table_expression(vw.w_left))
      return t;
  }
  t.eligible = true;
  return t;
}

}  // namespace cohort_cpu
}  // namespace smkov

#endif  // SMKOV_DETAIL_COHORT_TOPOLOGY_H
