// General Markov parallel-in-time associative block-matrix prefix scan.
//
// Extends parallel-in-time execution to arbitrary cyclic or multi-stage
// scalar Markov models (S <= 8, table-only, small B < threads, long N >= 1024).
// Each time block p = [n_beg, n_end) computes its exact affine density map
//   D(n_end) = M_p * D(n_beg) + v_p
// in parallel, a microsecond serial prefix scan resolves exact D(n_beg) for
// every block, and a second parallel pass records all probabilities and views.

#ifndef SMKOV_SOLVER_DETAIL_TIME_SCAN_MARKOV_H
#define SMKOV_SOLVER_DETAIL_TIME_SCAN_MARKOV_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "../../fastmath.h"
#include "../../kernel.h"
#include "../../parallel.h"
#include "../../plugin.h"
#include "../../simd.h"
#include "factor_kind.h"
#include "solver_model.h"
#include "view_fold.h"

namespace smkov {
namespace time_scan {

// The scan multiplies whole matrices, so it does several times the work of a compiled kernel. On
// twelve threads it took as long as the kernel on one, for 2 to 4 states and 2,000 to 30,000 steps.
constexpr int kMinThreadsWithKernel = 16;
constexpr int kMinStepsWithKernel = 16384;

template <class SolverT>
inline bool markov_eligible(const SolverT& s, int threads, bool has_kernel) {
  if (has_kernel && (threads < kMinThreadsWithKernel || s.N < kMinStepsWithKernel))
    return false;
  if (!s.whole || threads < 3 || s.S < 2 || s.S > 8 || s.N < 1024)
    return false;
  if (s.B >= threads)
    return false;
  if ((s.rec_mask & 16) != 0)
    return false;
  bool has_active_scalar = false;
  for (int i = 0; i < s.S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar)
      return false;
    if (!s.st[i].empty && !s.st[i].exits.empty())
      has_active_scalar = true;
  }
  if (!has_active_scalar)
    return false;  // handled by simpler point-mass time_scan
  for (const auto& x : s.exits) {
    if (!smkov::detail::is_table_expression(x.grid) ||
        !smkov::detail::is_table_expression(x.point)) {
      return false;
    }
  }
  for (const auto& tk : s.tasks) {
    if (tk.kind == smkov::engine::DURATION)
      return false;
    if (!smkov::detail::is_table_expression(tk.grid) ||
        !smkov::detail::is_table_expression(tk.point) ||
        !smkov::detail::is_table_expression(tk.inflow) ||
        !smkov::detail::is_table_expression(tk.chain) ||
        !smkov::detail::is_table_expression(tk.value)) {
      return false;
    }
  }
  for (const auto& at : s.atts) {
    if (!smkov::detail::is_table_expression(at.weight))
      return false;
  }
  for (const auto& vw : s.views) {
    if (!smkov::detail::is_table_expression(vw.w_mid) ||
        !smkov::detail::is_table_expression(vw.w_left)) {
      return false;
    }
  }
  return true;
}

namespace detail {

// Compute exact block affine map (M, v): D(n_end) = M * D(n_beg) + v.
// M is stored row-major [S * S] (row r, col c -> M[r * S + c]).
template <class SolverT>
SM_INLINE void markov_block_map(const SolverT& s, int b, int n_beg, int n_end,
                                const double* ls_init, double* M_out, double* v_out) {
  using namespace smkov::scheme;
  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const double h = s.h;

  double M[8][8];
  double M_next[8][8];
  double raw_M[8][8];
  double v[8];
  double raw_v[8];
  double PI[8], LS[8], PV[8];
  double tot[8], em[8], tf[8], ptotal[8], ptf[8];
  std::vector<double> dh(std::max(1, E), 0.0), ph(std::max(1, E), 0.0);

  for (int i = 0; i < S; ++i) {
    PI[i] = s.init0[static_cast<std::size_t>(b) * S + i];
    LS[i] = ls_init[i];
    PV[i] = s.st[i].has_point ? PI[i] * smkov::math::exp(LS[i]) : PI[i];
    v[i] = 0.0;
    for (int j = 0; j < S; ++j)
      M[i][j] = (i == j && !s.st[i].empty) ? 1.0 : 0.0;
  }

  for (int n = n_beg; n < n_end; ++n) {
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      tot[i] = 0.0;
      em[i] = 0.0;
      tf[i] = 1.0;
      ptotal[i] = 0.0;
      ptf[i] = 1.0;
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        double tsum = 0.0;
        for (int e : sd.exits) {
          double val = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n);
          val = val < 0.0 ? 0.0 : val;
          dh[e] = val;
          tsum += val;
        }
        tot[i] = tsum;
        survival_one(tsum, em[i], tf[i]);
      }
      if (sd.has_point) {
        double ptsum = 0.0;
        for (int e : sd.exits) {
          double val = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n);
          val = val < 0.0 ? 0.0 : val;
          ph[e] = val;
          ptsum += val;
        }
        ptotal[i] = ptsum;
        ptf[i] = transfer_factor(ptsum);
      }
    }

    // Zero raw_M and raw_v
    for (int i = 0; i < S; ++i) {
      raw_v[i] = 0.0;
      for (int c = 0; c < S; ++c)
        raw_M[i][c] = 0.0;
    }

    // Accumulate exits into raw_M (from D) and raw_v (from D's affine v + point mass PV)
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        for (int e : sd.exits) {
          const double w = dh[e] * tf[i];
          const int tgt = s.exits[e].target;
          raw_v[tgt] += w * v[i];
          for (int c = 0; c < S; ++c)
            raw_M[tgt][c] += w * M[i][c];
        }
      }
      if (sd.has_point) {
        const double pv_tf = PV[i] * ptf[i];
        for (int e : sd.exits)
          raw_v[s.exits[e].target] += pv_tf * ph[e];
      }
    }

    // Base survived density -> M_next and v_next
    double v_next[8];
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.empty) {
        v_next[i] = 0.0;
        for (int c = 0; c < S; ++c)
          M_next[i][c] = 0.0;
      } else {
        const double surv = sd.exits.empty() ? 1.0 : std::max(0.0, 1.0 + em[i]);
        v_next[i] = surv * v[i];
        for (int c = 0; c < S; ++c)
          M_next[i][c] = surv * M[i][c];
      }
    }

    // Inflow survival and same-step chaining
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.incoming)
        continue;
      if (!sd.exits.empty()) {
        const double ht = 0.5 * tot[i];
        const double hs = smkov::math::exp(-ht);
        const double htf = transfer_factor(ht);
        if (!sd.empty) {
          v_next[i] += hs * raw_v[i];
          for (int c = 0; c < S; ++c)
            M_next[i][c] += hs * raw_M[i][c];
        }
        const double ch_scale = 0.5 * htf;
        for (int e : sd.exits) {
          const int tgt = s.exits[e].target;
          if (s.st[tgt].empty)
            continue;
          const double cw = ch_scale * dh[e];
          v_next[tgt] += cw * raw_v[i];
          for (int c = 0; c < S; ++c)
            M_next[tgt][c] += cw * raw_M[i][c];
        }
      } else if (!sd.empty) {
        v_next[i] += raw_v[i];
        for (int c = 0; c < S; ++c)
          M_next[i][c] += raw_M[i][c];
      }
    }

    for (int i = 0; i < S; ++i) {
      v[i] = v_next[i];
      for (int c = 0; c < S; ++c)
        M[i][c] = M_next[i][c];
      if (s.st[i].has_point) {
        LS[i] -= ptotal[i];
        PV[i] = PI[i] * smkov::math::exp(LS[i]);
      }
    }
  }

  for (int i = 0; i < S; ++i) {
    v_out[i] = v[i];
    for (int c = 0; c < S; ++c)
      M_out[i * S + c] = M[i][c];
  }
}

// Replay block [n_beg, n_end) from exact starting (ls_init, d_init) and record outputs.
template <class SolverT>
SM_INLINE void markov_block_replay(SolverT& s, int b, int n_beg, int n_end, const double* ls_init,
                                   const double* d_init, double* block_term) {
  using namespace smkov::scheme;
  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1u;
  const std::size_t B_sz = static_cast<std::size_t>(s.B);

  double D[8], PI[8], LS[8], PV[8];
  double tot[8], em[8], tf[8], mf[8], ptotal[8], ptf[8];
  double raw[8], surv_in[8], next0[8], next1[8];
  std::vector<double> dh(std::max(1, E), 0.0), ph(std::max(1, E), 0.0);
  std::vector<double> exit_sum(std::max(1, E), 0.0), chained(std::max(1, E), 0.0);
  std::vector<double> task_c(std::max(1, NT), 0.0), att_c(std::max(1, NA), 0.0);
  std::vector<double> strm_buf(std::max(1, s.n_stream), 0.0);

  for (int i = 0; i < S; ++i) {
    D[i] = d_init[i];
    PI[i] = s.init0[static_cast<std::size_t>(b) * S + i];
    LS[i] = ls_init[i];
    PV[i] = s.st[i].has_point ? PI[i] * smkov::math::exp(LS[i]) : PI[i];
  }

  for (int n = n_beg; n < n_end; ++n) {
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      tot[i] = 0.0;
      em[i] = 0.0;
      tf[i] = 1.0;
      ptotal[i] = 0.0;
      ptf[i] = 1.0;
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        double tsum = 0.0;
        for (int e : sd.exits) {
          double val = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n);
          val = val < 0.0 ? 0.0 : val;
          dh[e] = val;
          tsum += val;
        }
        tot[i] = tsum;
        survival_one(tsum, em[i], tf[i]);
      }
      if (sd.has_point) {
        double ptsum = 0.0;
        for (int e : sd.exits) {
          double val = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n);
          val = val < 0.0 ? 0.0 : val;
          ph[e] = val;
          ptsum += val;
        }
        ptotal[i] = ptsum;
        ptf[i] = transfer_factor(ptsum);
      }
    }

    for (int i = 0; i < S; ++i)
      raw[i] = 0.0;
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        for (int e : sd.exits) {
          const double acc = D[i] * (dh[e] * tf[i]);
          exit_sum[e] = acc;
          raw[s.exits[e].target] += acc;
        }
      } else {
        for (int e : sd.exits)
          exit_sum[e] = 0.0;
      }
      if (sd.has_point) {
        for (int e : sd.exits)
          raw[s.exits[e].target] += PV[i] * ph[e] * ptf[i];
      }
    }
    for (int i = 0; i < S; ++i) {
      surv_in[i] = 0.0;
      next0[i] = 0.0;
      next1[i] = 0.0;
    }
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.incoming) {
        for (int e : sd.exits)
          chained[e] = 0.0;
        continue;
      }
      const double inflow = raw[i];
      if (!sd.exits.empty()) {
        const double ht = 0.5 * tot[i];
        const double hs = smkov::math::exp(-ht);
        const double htf = transfer_factor(ht);
        const double sv = inflow * hs;
        surv_in[i] += sv;
        const double z = 0.5 * sv;
        next0[i] += z;
        next1[i] += sv - z;
        for (int e : sd.exits) {
          const double ch = inflow * (0.5 * dh[e]) * htf;
          next0[s.exits[e].target] += ch;
          chained[e] = ch;
        }
      } else {
        surv_in[i] += inflow;
        const double z = 0.5 * inflow;
        next0[i] += z;
        next1[i] += inflow - z;
      }
    }

    if (NT > 0) {
      for (int i = 0; i < S; ++i) {
        if (!s.st[i].empty && !s.st[i].exits.empty())
          mf[i] = half_survival(tot[i], em[i]);
      }
      for (int ti = 0; ti < NT; ++ti) {
        const auto& tk = s.tasks[ti];
        const int si = tk.state;
        const auto& sd = s.st[si];
        double c = 0.0;
        if (tk.kind == smkov::engine::STATE_RATE) {
          if (!sd.empty) {
            const double mid = sd.exits.empty() ? D[si] : (D[si] * mf[si]);
            c = h * mid * smkov::detail::eval_table_expr(tk.grid, b, n);
          }
          if (sd.has_point) {
            const double pmid = PI[si] * smkov::math::exp(LS[si] - 0.5 * ptotal[si]);
            c += h * pmid * smkov::detail::eval_table_expr(tk.point, b, n);
          }
          if (!sd.empty && sd.incoming)
            c += 0.5 * h * surv_in[si] * smkov::detail::eval_table_expr(tk.inflow, b, n);
        } else if (tk.kind == smkov::engine::TRANSITION_LUMP) {
          const int e = tk.exit;
          if (!sd.empty)
            c = exit_sum[e] * smkov::detail::eval_table_expr(tk.grid, b, n);
          if (sd.has_point)
            c += PV[si] * ph[e] * ptf[si] * smkov::detail::eval_table_expr(tk.point, b, n);
          if (!sd.empty && sd.incoming)
            c += chained[e] * smkov::detail::eval_table_expr(tk.chain, b, n);
        } else if (tk.kind == smkov::engine::SCHEDULED) {
          if (tk.ev_idx[b] == n) {
            if (!sd.empty)
              c = D[si] * smkov::detail::eval_table_expr(tk.grid, b, n);
            if (sd.has_point)
              c += PV[si] * smkov::detail::eval_table_expr(tk.point, b, n);
          }
        }
        task_c[ti] = c;
      }
      smkov::detail::fold_views<double>(
          s, [&](int ti) { return task_c[ti]; },
          [&](const auto& w) { return smkov::detail::eval_table_expr(w, b, n); }, att_c.data(),
          strm_buf.data(), block_term);
    }

    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.has_point) {
        LS[i] -= ptotal[i];
        PV[i] = PI[i] * smkov::math::exp(LS[i]);
      }
      if (!sd.empty) {
        D[i] = (sd.exits.empty() ? D[i] : survive_em(D[i], em[i])) + next0[i] + next1[i];
      }
    }

    if ((n + 1) % rec_every == 0) {
      const int r_idx = (n + 1) / rec_every;
      if (rec_mask != 0) {
        for (int i = 0; i < S; ++i) {
          const std::size_t at =
              static_cast<std::size_t>(r_idx) + T_rec * (static_cast<std::size_t>(b) + B_sz * i);
          const double dn = s.st[i].empty ? 0.0 : D[i];
          if (rec_mask & 1)
            s.rec_ptr[0][at] = s.st[i].has_point ? (dn + PV[i]) : dn;
          if (rec_mask & 2)
            s.rec_ptr[1][at] = dn;
          if (rec_mask & 4)
            s.rec_ptr[2][at] = PV[i];
          if (rec_mask & 8)
            s.rec_ptr[3][at] = 0.0;
        }
      }
      if (s.n_stream > 0) {
        const std::size_t r_pos = static_cast<std::size_t>(r_idx - 1);
        double* dst = s.stream_rec.data() + (static_cast<std::size_t>(b) * R + r_pos) * s.n_stream;
        for (int c = 0; c < s.n_stream; ++c) {
          dst[c] = strm_buf[c];
          strm_buf[c] = 0.0;
        }
      }
    }
  }
}

template <class SolverT>
inline void markov_block_map_base(const SolverT& s, int b, int nb, int ne, const double* lsi,
                                  double* M, double* v) {
  markov_block_map(s, b, nb, ne, lsi, M, v);
}
template <class SolverT>
inline void markov_block_replay_base(SolverT& s, int b, int nb, int ne, const double* lsi,
                                     const double* di, double* bt) {
  markov_block_replay(s, b, nb, ne, lsi, di, bt);
}

#if SM_X86_DISPATCH
template <class SolverT>
__attribute__((target("avx2,fma"))) inline void markov_block_map_avx2(const SolverT& s, int b,
                                                                      int nb, int ne,
                                                                      const double* lsi, double* M,
                                                                      double* v) {
  markov_block_map(s, b, nb, ne, lsi, M, v);
}
template <class SolverT>
__attribute__((target("avx2,fma"))) inline void markov_block_replay_avx2(SolverT& s, int b, int nb,
                                                                         int ne, const double* lsi,
                                                                         const double* di,
                                                                         double* bt) {
  markov_block_replay(s, b, nb, ne, lsi, di, bt);
}
#endif

}  // namespace detail

template <class SolverT, class Interrupt>
inline void solve_markov_parallel(SolverT& s, int threads, Interrupt&& interrupt) {
  const int B = s.B;
  const int S = s.S;
  const int N = s.N;
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1u;
  const std::size_t B_sz = static_cast<std::size_t>(B);
  [[maybe_unused]] const bool use_avx2 =
#if SM_X86_DISPATCH
      smkov::detail::cpu_has_avx2_fma();
#else
      false;
#endif

  int P = std::max(1, std::min(threads, N / 256));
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
  std::vector<double> block_M(static_cast<std::size_t>(P) * S * S, 0.0);
  std::vector<double> block_v(static_cast<std::size_t>(P) * S, 0.0);
  std::vector<double> start_d(static_cast<std::size_t>(P) * S, 0.0);
  std::vector<double> block_terms(static_cast<std::size_t>(P) * std::max(1, s.n_terminal), 0.0);

  for (int b = 0; b < B; ++b) {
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
        if (rec_mask & 8)
          s.rec_ptr[3][at] = 0.0;
      }
    }

    // 1. Parallel point-mass log-survival prefix sums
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
            for (int n = nb; n < ne; ++n) {
              for (int e : sd.exits) {
                const double raw = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n);
                sum += raw < 0.0 ? 0.0 : raw;
              }
            }
            block_dls[static_cast<std::size_t>(p) * S + i] = -sum;
          }
        }
      });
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

    // 2. Parallel affine block maps (M_p, v_p) for p = 0..P-2 (last block doesn't need M_p)
    if (P > 1) {
      const int map_blocks = P - 1;
      smkov::threading::for_static(map_blocks, map_blocks, [&](int, int p_beg, int p_end) {
        for (int p = p_beg; p < p_end; ++p) {
          const double* lsi = start_ls.data() + static_cast<std::size_t>(p) * S;
          double* Mp = block_M.data() + static_cast<std::size_t>(p) * S * S;
          double* vp = block_v.data() + static_cast<std::size_t>(p) * S;
#if SM_X86_DISPATCH
          if (use_avx2)
            detail::markov_block_map_avx2(s, b, bounds[p], bounds[p + 1], lsi, Mp, vp);
          else
#endif
            detail::markov_block_map_base(s, b, bounds[p], bounds[p + 1], lsi, Mp, vp);
        }
      });
      // O(P * S^2) prefix scan: D_start[p+1] = M_p * D_start[p] + v_p
      std::fill(start_d.begin(), start_d.end(), 0.0);
      for (int p = 0; p < P - 1; ++p) {
        const double* Mp = block_M.data() + static_cast<std::size_t>(p) * S * S;
        const double* vp = block_v.data() + static_cast<std::size_t>(p) * S;
        const double* dp = start_d.data() + static_cast<std::size_t>(p) * S;
        double* dn = start_d.data() + static_cast<std::size_t>(p + 1) * S;
        for (int r = 0; r < S; ++r) {
          double acc = vp[r];
          for (int c = 0; c < S; ++c)
            acc += Mp[r * S + c] * dp[c];
          dn[r] = acc;
        }
      }
    } else {
      std::fill(start_d.begin(), start_d.end(), 0.0);
    }

    // 3. Parallel exact block replay + recording
    std::fill(block_terms.begin(), block_terms.end(), 0.0);
    smkov::threading::for_static(P, P, [&](int, int p_beg, int p_end) {
      for (int p = p_beg; p < p_end; ++p) {
        const double* lsi = start_ls.data() + static_cast<std::size_t>(p) * S;
        const double* di = start_d.data() + static_cast<std::size_t>(p) * S;
        double* bt = block_terms.data() + static_cast<std::size_t>(p) * std::max(1, s.n_terminal);
#if SM_X86_DISPATCH
        if (use_avx2)
          detail::markov_block_replay_avx2(s, b, bounds[p], bounds[p + 1], lsi, di, bt);
        else
#endif
          detail::markov_block_replay_base(s, b, bounds[p], bounds[p + 1], lsi, di, bt);
      }
    });

    if (s.n_terminal > 0) {
      double* te = s.terminal.data() + static_cast<std::size_t>(b) * s.n_terminal;
      for (int j = 0; j < s.n_terminal; ++j) {
        double sum = 0.0;
        for (int p = 0; p < P; ++p)
          sum += block_terms[static_cast<std::size_t>(p) * s.n_terminal + j];
        te[j] = sum;
      }
    }
    interrupt();
  }
}

}  // namespace time_scan
}  // namespace smkov

#endif  // SMKOV_SOLVER_DETAIL_TIME_SCAN_MARKOV_H
