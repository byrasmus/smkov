#ifndef SMKOV_FFT_VOLTERRA_H
#define SMKOV_FFT_VOLTERRA_H

// Exact O(N log^2 N) divide-and-conquer (relaxed) FFT Volterra solver for
// time-homogeneous semi-Markov models (cyclic or acyclic).
//
// In the midpoint characteristic scheme, when a density state's exit hazards
// depend only on duration k (stride sn == 0, table-only), its duration-cell
// occupancy at step n is an exact discrete causal convolution of its step-wise
// cell-0 and cell-1 inflows (a_s[m], b_s[m]) with the fixed duration-survival
// kernels U0_s and U1_s. Divide-and-conquer (CDQ) recursion with radix-2 FFT
// computes all N steps of the coupled (possibly cyclic) renewal system in
// O(N log^2 N) instead of O(N * min(N, Wt)), and then evaluates state
// occupancies and separable cashflows via single O(N log N) FFT convolutions.

#include "plan/detail/cashflow_kind.h"
#include "plugin.h"
#include "solver/detail/solver_clock.h"
#include "solver/detail/volterra_individual.h"

namespace smkov {
namespace fft_volterra {

template <class SolverT>
inline bool eligible(const SolverT& s, bool has_fused_kernel) {
  if (!s.whole)
    return false;
  if (s.rec_mask & 16)
    return false;  // full 3D density grid is O(R * Kr)
  // Crossover: FFT beats generic O(N * min(N, Wt)) around N >= 192, Wt >= 64,
  // and beats SIMD fused kernels around N >= 384, Wt >= 128.
  const int min_n = has_fused_kernel ? 384 : 192;
  const int min_w = has_fused_kernel ? 128 : 64;
  if (s.N < min_n || s.Wt < min_w)
    return false;

  // Need at least one duration-varying density state with exits (otherwise
  // the problem is already O(N) or pure point-mass).
  bool has_dens_exit = false;
  for (int i = 0; i < s.S; ++i) {
    const auto& sd = s.st[i];
    if (sd.has_point) {
      for (int e : sd.exits) {
        if (!smkov::detail::is_table_expression(s.exits[e].point))
          return false;
      }
    }
    if (sd.empty)
      continue;
    if (sd.scalar) {
      for (int e : sd.exits) {
        if (!smkov::detail::is_table_expression(s.exits[e].grid))
          return false;
      }
      continue;
    }
    if (!sd.exits.empty()) {
      if (!sd.kconst)
        has_dens_exit = true;
      for (int e : sd.exits) {
        if (!detail::is_time_homog_table(s.exits[e].grid))
          return false;
      }
    }
  }
  if (!has_dens_exit)
    return false;

  for (const auto& t : s.tasks) {
    const auto& sd = s.st[t.state];
    if (sd.has_point && !smkov::detail::is_table_expression(t.point))
      return false;
    if (t.kind == model::STATE_RATE) {
      if (!sd.empty && !sd.scalar) {
        if (!detail::is_separable_table(t.grid))
          return false;
      } else if (!sd.empty) {
        if (!smkov::detail::is_table_expression(t.grid))
          return false;
      }
      if (sd.incoming && !smkov::detail::is_table_expression(t.inflow))
        return false;
    } else if (t.kind == model::TRANSITION_LUMP) {
      if (!sd.empty && !sd.scalar) {
        if (!detail::is_separable_table(t.grid))
          return false;
      } else if (!sd.empty) {
        if (!smkov::detail::is_table_expression(t.grid))
          return false;
      }
      if (sd.incoming && !smkov::detail::is_table_expression(t.chain))
        return false;
    } else if (t.kind == model::SCHEDULED_EVENT) {
      if (!sd.empty && !smkov::detail::is_table_expression(t.grid))
        return false;
    } else {  // DURATION
      if (!smkov::detail::is_table_expression(t.value))
        return false;
      if (!sd.empty && !sd.scalar) {
        for (int b = 0; b < s.B; ++b) {
          const int c = t.dur_cell[b];
          if (c >= s.Wt - 1)
            return false;  // absorbing boundary cell
        }
      }
    }
  }
  for (const auto& a : s.atts) {
    if (a.weight.present() && !smkov::detail::is_table_expression(a.weight))
      return false;
  }
  for (const auto& v : s.views) {
    if (v.w_mid.present() && !smkov::detail::is_table_expression(v.w_mid))
      return false;
    if (v.w_left.present() && !smkov::detail::is_table_expression(v.w_left))
      return false;
  }
  return true;
}

template <class SolverT>
inline bool outputs_identical_across_individuals(const SolverT& s) {
  if (s.B <= 1)
    return false;
  const int S = s.S;
  const double* pi0 = s.init0.data();
  for (int b = 1; b < s.B; ++b) {
    const double* pib = pi0 + static_cast<std::size_t>(b) * S;
    for (int i = 0; i < S; ++i) {
      if (!(pib[i] == pi0[i]))
        return false;
    }
  }
  for (const auto& e : s.exits) {
    if (!detail::is_b_invariant_expr(e.grid) || !detail::is_b_invariant_expr(e.point))
      return false;
  }
  for (const auto& t : s.tasks) {
    if (!detail::is_b_invariant_expr(t.grid) || !detail::is_b_invariant_expr(t.point) ||
        !detail::is_b_invariant_expr(t.inflow) || !detail::is_b_invariant_expr(t.chain) ||
        !detail::is_b_invariant_expr(t.value)) {
      return false;
    }
    if (!t.ev_idx.empty()) {
      const int v0 = t.ev_idx[0];
      for (int b = 1; b < s.B; ++b)
        if (t.ev_idx[b] != v0)
          return false;
    }
    if (!t.dur_cell.empty()) {
      const int v0 = t.dur_cell[0];
      for (int b = 1; b < s.B; ++b)
        if (t.dur_cell[b] != v0)
          return false;
    }
    if (!t.dur_trig.empty()) {
      const int v0 = t.dur_trig[0];
      for (int b = 1; b < s.B; ++b)
        if (t.dur_trig[b] != v0)
          return false;
    }
  }
  for (const auto& a : s.atts) {
    if (a.weight.present() && !detail::is_b_invariant_expr(a.weight))
      return false;
  }
  for (const auto& v : s.views) {
    if ((v.w_mid.present() && !detail::is_b_invariant_expr(v.w_mid)) ||
        (v.w_left.present() && !detail::is_b_invariant_expr(v.w_left))) {
      return false;
    }
  }
  return true;
}

template <class SolverT, class Interrupt>
inline void solve_parallel(SolverT& s, int threads, Interrupt&& interrupt) {
  const int B = s.B;
  const int team = std::max(1, std::min(threads, B));
  detail::FftPlan plan;
  plan.ensure(detail::next_pow2(2 * s.N));
#if SM_X86_AVX512_DISPATCH
  plan.use_avx512 = smkov::detail::cpu_has_avx512();
#endif
#if SM_X86_DISPATCH
  plan.use_avx2 = smkov::detail::cpu_has_avx2_fma();
#endif
  if (outputs_identical_across_individuals(s)) {
    detail::ThreadWork work0;
    if (detail::solve_individual(s, 0, plan, work0, nullptr, interrupt)) {
      interrupt();
      const std::size_t T_rec = static_cast<std::size_t>(s.R) + 1;
      const std::size_t B_sz = static_cast<std::size_t>(B);
      const std::size_t strm_stride = static_cast<std::size_t>(s.R) * s.n_stream;
      const std::size_t term_stride = static_cast<std::size_t>(s.n_terminal);
      smkov::threading::for_static(team, B - 1, [&](int, int beg, int end) {
        for (int idx = beg; idx < end; ++idx) {
          const int b = idx + 1;
          if (s.rec_mask != 0) {
            for (int i = 0; i < s.S; ++i) {
              const std::size_t src = T_rec * (B_sz * i);
              const std::size_t dst = T_rec * (static_cast<std::size_t>(b) + B_sz * i);
              if (s.rec_mask & 1)
                std::copy_n(s.rec_ptr[0] + src, T_rec, s.rec_ptr[0] + dst);
              if (s.rec_mask & 2)
                std::copy_n(s.rec_ptr[1] + src, T_rec, s.rec_ptr[1] + dst);
              if (s.rec_mask & 4)
                std::copy_n(s.rec_ptr[2] + src, T_rec, s.rec_ptr[2] + dst);
              if (s.rec_mask & 8)
                std::copy_n(s.rec_ptr[3] + src, T_rec, s.rec_ptr[3] + dst);
            }
          }
          if (strm_stride > 0) {
            std::copy_n(s.stream_rec.data(), strm_stride,
                        s.stream_rec.data() + static_cast<std::size_t>(b) * strm_stride);
          }
          if (term_stride > 0) {
            std::copy_n(s.terminal.data(), term_stride,
                        s.terminal.data() + static_cast<std::size_t>(b) * term_stride);
          }
        }
      });
      return;
    }
  }

  detail::SharedDensityCache shared_cache;
  const detail::SharedDensityCache* shared_ptr = nullptr;
  if (B > 1) {
    detail::build_shared_density_cache(s, plan, shared_cache);
    shared_ptr = &shared_cache;
  }

  std::vector<detail::ThreadWork> works(static_cast<std::size_t>(team));
  std::vector<unsigned char> fallback(static_cast<std::size_t>(B), 0);

  // Adaptive interruptible blocks (preserves interrupt responsiveness between blocks).
  long long block = std::max(1, team);
  for (int b0 = 0; b0 < B;) {
    const int b1 = static_cast<int>(std::min<long long>(B, static_cast<long long>(b0) + block));
    const int n = b1 - b0;
    const double t0 = smkov::detail::wall_time();
    if (team <= 1 || n <= 1) {
      for (int b = b0; b < b1; ++b) {
        if (!detail::solve_individual(s, b, plan, works[0], shared_ptr, interrupt))
          fallback[b] = 1;
      }
    } else {
      const int chunk = std::max(1, std::min(8, n / (team * 2)));
      smkov::threading::for_dynamic(team, n, chunk, [&](int slot, int i) {
        const int b = b0 + i;
        if (!detail::solve_individual(s, b, plan, works[static_cast<std::size_t>(slot)], shared_ptr,
                                      [] {})) {
          fallback[b] = 1;
        }
      });
    }
    const double dt = smkov::detail::wall_time() - t0;
    const double per = dt / n;
    b0 = b1;
    const double want = per > 0 ? 0.2 / per : 1e9;
    if (want > 4.0 * block)
      block = static_cast<long long>(std::min(4.0 * block + 16.0 * team, 1e9));
    else
      block = static_cast<long long>(std::max<double>(team, std::min(want, 1e9)));
    interrupt();
  }

  // Exact fallback for any individual that encountered NaN/Inf.
  bool any_fb = false;
  for (int b = 0; b < B; ++b) {
    if (fallback[b]) {
      any_fb = true;
      break;
    }
  }
  if (any_fb) {
    s.ensure_generic(1);
    for (int b = 0; b < B; ++b) {
      if (fallback[b])
        s.solve_one(b, 0);
    }
  }
}

}  // namespace fft_volterra
}  // namespace smkov

#endif
