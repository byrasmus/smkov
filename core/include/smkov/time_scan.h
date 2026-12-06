// Parallel-in-time SIMD prefix scan for pure point-mass / competing-risk models.
//
// When a model's non-absorbing states carry initial point masses only (no
// duration densities with exits or density tasks) and the batch has fewer
// individuals than available threads or a long time horizon, parallelizing over
// individuals alone leaves cores idle and serializes the log-survival recursion
// LS[n+1] = LS[n] - ptot[n].
//
// Because log-survival is an associative prefix sum over time steps n = 0..N-1,
// the horizon splits into P blocks solved in parallel across threads, with each
// block evaluating 4 steps at a time in SIMD (pack<4> exp and transfer_poly).

#ifndef SMKOV_TIME_SCAN_H
#define SMKOV_TIME_SCAN_H

#include "solver/detail/time_scan_block.h"

namespace smkov {
namespace time_scan {

template <class SolverT>
SM_FLATTEN inline void run_block_base(SolverT& s, int b, int n_beg, int n_end,
                                      const double* ls_init, double* block_term,
                                      double* block_inflow) {
  run_block(s, b, n_beg, n_end, ls_init, block_term, block_inflow);
}

#if SM_X86_DISPATCH
template <class SolverT>
__attribute__((target("avx2,fma"), flatten)) inline void run_block_avx2(SolverT& s, int b,
                                                                        int n_beg, int n_end,
                                                                        const double* ls_init,
                                                                        double* block_term,
                                                                        double* block_inflow) {
  run_block(s, b, n_beg, n_end, ls_init, block_term, block_inflow);
}
#endif

// Solve all B individuals using parallel-in-time SIMD prefix scan.
template <class SolverT, class Interrupt>
inline void solve_point_parallel(SolverT& s, int threads, Interrupt&& interrupt) {
  const int B = s.B;
  const int S = s.S;
  const int N = s.N;
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1;
  const std::size_t B_sz = static_cast<std::size_t>(B);
  [[maybe_unused]] const bool use_avx2 =
#if SM_X86_DISPATCH
      smkov::detail::cpu_has_avx2_fma();
#else
      false;
#endif

  // Align block boundaries on recording intervals when streaming/recording,
  // or split evenly across threads when only terminal outputs are needed.
  int P = std::max(1, std::min(threads, N / threading::kMinStepsPerWorker));
  std::vector<int> bounds(P + 1, 0);
  if (s.n_stream > 0 && R >= P) {
    for (int p = 1; p < P; ++p)
      bounds[p] = (R * p / P) * rec_every;
    bounds[P] = N;
  } else if (s.n_stream > 0) {
    P = std::max(1, R);
    bounds.resize(P + 1);
    bounds[0] = 0;
    for (int p = 1; p <= P; ++p)
      bounds[p] = p * rec_every;
    bounds[P] = N;
  } else {
    for (int p = 1; p < P; ++p)
      bounds[p] = (N * p / P);
    bounds[P] = N;
  }

  std::vector<double> block_dls(static_cast<std::size_t>(P) * S, 0.0);
  std::vector<double> start_ls(static_cast<std::size_t>(P) * S, 0.0);
  std::vector<double> block_terms(static_cast<std::size_t>(P) * std::max(1, s.n_terminal), 0.0);
  std::vector<double> block_inflows(static_cast<std::size_t>(P) * S, 0.0);

  for (int b = 0; b < B; ++b) {
    // Record t = 0.
    if (rec_mask != 0) {
      for (int i = 0; i < S; ++i) {
        const std::size_t at = T_rec * (static_cast<std::size_t>(b) + B_sz * i);
        const double pi = s.init0[static_cast<std::size_t>(b) * S + i];
        if (rec_mask & 1)
          s.rec_ptr[0][at] = s.st[i].has_point ? pi : 0.0;
        if (rec_mask & 2)
          s.rec_ptr[1][at] = 0.0;
        if (rec_mask & 4)
          s.rec_ptr[2][at] = pi;
      }
    }

    // Parallel block hazard sums (skip when P == 1).
    if (P > 1) {
      smkov::threading::for_static(P, P, [&](int, int p_beg, int p_end) {
        for (int p = p_beg; p < p_end; ++p) {
          const int nb = bounds[p];
          const int ne = bounds[p + 1];
          for (int i = 0; i < S; ++i) {
            const auto& sd = s.st[i];
            if (!sd.has_point || sd.exits.empty()) {
              block_dls[static_cast<std::size_t>(p) * S + i] = 0.0;
              continue;
            }
            double sum = 0.0;
            int n = nb;
#if SM_HAVE_SIMD
            using Pack4 = smkov::simd::pack<4>;
            Pack4 acc4(0.0), zero4(0.0), h4(h);
            for (; n + 4 <= ne; n += 4) {
              for (int e : sd.exits) {
                const Pack4 raw = h4 * detail::eval_tab_4(s.exits[e].point, b, n);
                acc4 = acc4 + smkov::simd::select(raw >= zero4, raw, zero4);
              }
            }
            sum = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);
#endif
            for (; n < ne; ++n) {
              for (int e : sd.exits) {
                const double raw = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n);
                sum += raw < 0.0 ? 0.0 : raw;
              }
            }
            block_dls[static_cast<std::size_t>(p) * S + i] = -sum;
          }
        }
      });
      // O(P) exclusive prefix sum of log-survival across blocks.
      for (int i = 0; i < S; ++i) {
        double acc = 0.0;
        for (int p = 0; p < P; ++p) {
          start_ls[static_cast<std::size_t>(p) * S + i] = acc;
          acc += block_dls[static_cast<std::size_t>(p) * S + i];
        }
      }
    } else {
      std::fill(start_ls.begin(), start_ls.end(), 0.0);
    }

    // Parallel SIMD block evaluation.
    std::fill(block_terms.begin(), block_terms.end(), 0.0);
    std::fill(block_inflows.begin(), block_inflows.end(), 0.0);
    smkov::threading::for_static(P, P, [&](int, int p_beg, int p_end) {
      for (int p = p_beg; p < p_end; ++p) {
        double* bt = block_terms.data() + static_cast<std::size_t>(p) * std::max(1, s.n_terminal);
        double* bi = block_inflows.data() + static_cast<std::size_t>(p) * S;
        const double* lsi = start_ls.data() + static_cast<std::size_t>(p) * S;
#if SM_X86_DISPATCH
        if (use_avx2)
          run_block_avx2(s, b, bounds[p], bounds[p + 1], lsi, bt, bi);
        else
#endif
          run_block_base(s, b, bounds[p], bounds[p + 1], lsi, bt, bi);
      }
    });

    // Reduce terminal cashflows and fix up absorbing state cumulative inflows.
    if (s.n_terminal > 0) {
      double* te = s.terminal.data() + static_cast<std::size_t>(b) * s.n_terminal;
      for (int j = 0; j < s.n_terminal; ++j) {
        double sum = 0.0;
        for (int p = 0; p < P; ++p)
          sum += block_terms[static_cast<std::size_t>(p) * s.n_terminal + j];
        te[j] = sum;
      }
    }
    if (rec_mask != 0 && P > 1) {
      for (int i = 0; i < S; ++i) {
        if (s.st[i].empty)
          continue;  // absorbing incoming states only
        double prefix = 0.0;
        for (int p = 0; p < P; ++p) {
          if (prefix != 0.0) {
            const int r_beg = bounds[p] / rec_every + 1;
            const int r_end = bounds[p + 1] / rec_every;
            for (int r = r_beg; r <= r_end; ++r) {
              const std::size_t at =
                  static_cast<std::size_t>(r) + T_rec * (static_cast<std::size_t>(b) + B_sz * i);
              if (rec_mask & 1)
                s.rec_ptr[0][at] += prefix;
              if (rec_mask & 2)
                s.rec_ptr[1][at] += prefix;
            }
          }
          prefix += block_inflows[static_cast<std::size_t>(p) * S + i];
        }
      }
    }
    interrupt();
  }
}

}  // namespace time_scan
}  // namespace smkov

#endif
