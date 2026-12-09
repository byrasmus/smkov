// Register-resident SIMD characteristic (cohort) solver for CPU.
//
// For acyclic semi-Markov topologies (upstream point/scalar states feeding
// acyclic duration-density states that exit only to absorbing downstream
// states, sharing the same topology rule as the GPU cohort backend), advancing
// 4 consecutive entry cohorts (c, c+1, c+2, c+3) together in a SIMD register
// along their characteristics k = n - c eliminates all density-row reads,
// writes, shifts, and L1/L2 cache traffic.

#ifndef SMKOV_COHORT_CPU_H
#define SMKOV_COHORT_CPU_H

#include <smkov/cpu/cohort_step.h>

namespace smkov {
namespace cohort_cpu {

template <class SolverT>
SM_FLATTEN inline void solve_one_cohort_base(SolverT& s, const Topology& topo, int b,
                                             CohortScratch& sc) {
  solve_one_cohort(s, topo, b, sc);
}

#if SM_X86_DISPATCH
template <class SolverT>
__attribute__((target("avx2,fma"), flatten)) inline void solve_one_cohort_avx2(SolverT& s,
                                                                               const Topology& topo,
                                                                               int b,
                                                                               CohortScratch& sc) {
  solve_one_cohort(s, topo, b, sc);
}
#endif

template <class SolverT, class Interrupt>
inline void solve_cohort_parallel(SolverT& s, const Topology& topo, int threads,
                                  Interrupt&& interrupt) {
  const int B = s.B;
  const int team = std::max(1, std::min(threads, B));
  [[maybe_unused]] const bool use_avx2 =
#if SM_X86_DISPATCH
      smkov::detail::cpu_has_avx2_fma();
#else
      false;
#endif
  const long long unit = static_cast<long long>(team);
  long long block = unit;
  if (static_cast<double>(B) * s.N * (static_cast<double>(s.Kr) + 1.0) <= 2e7)
    block = B;
  for (int b0 = 0; b0 < B;) {
    const int b1 = static_cast<int>(std::min<long long>(B, static_cast<long long>(b0) + block));
    const int nb = b1 - b0;
    const int blk_team = std::max(1, std::min(team, nb));
    smkov::threading::for_static(blk_team, nb, [&](int, int i_beg, int i_end) {
      CohortScratch sc;
      for (int i = i_beg; i < i_end; ++i) {
        const int b = b0 + i;
#if SM_X86_DISPATCH
        if (use_avx2)
          solve_one_cohort_avx2(s, topo, b, sc);
        else
#endif
          solve_one_cohort_base(s, topo, b, sc);
      }
    });
    b0 = b1;
    block = std::min<long long>(B, std::max<long long>(unit * 4, block * 4));
    interrupt();
  }
}

}  // namespace cohort_cpu
}  // namespace smkov

#endif
