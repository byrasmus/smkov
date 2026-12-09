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

#ifndef SMKOV_CPU_TIME_SCAN_H
#define SMKOV_CPU_TIME_SCAN_H

#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver_common.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace smkov {
namespace time_scan {

// Compute floor(total * p / P) * scale without signed 32-bit overflow.
inline int block_bound(int total, int p, int P, int scale = 1) noexcept {
  return static_cast<int>((static_cast<long long>(total) * p / P) * scale);
}

// Effective parallel time-block count accounting for per-worker step minimum
// and streaming-record alignment.
inline int effective_blocks(int N, int R, bool align_rec, int threads) noexcept {
  int P = std::max(1, std::min(threads, N / threading::kMinStepsPerWorker));
  if (align_rec && R < P) {
    P = std::max(1, R);
  }
  return P;
}

// Partition [0, N) into P parallel blocks, aligning boundaries to recording
// intervals when streaming outputs are requested.
inline std::vector<int> block_bounds(int N, int R, int rec_every, bool align_rec, int& P) {
  std::vector<int> bounds(P + 1, 0);
  if (align_rec && R >= P) {
    for (int p = 1; p < P; ++p)
      bounds[p] = block_bound(R, p, P, rec_every);
    bounds[P] = N;
  } else if (align_rec) {
    P = std::max(1, R);
    bounds.resize(P + 1);
    bounds[0] = 0;
    for (int p = 1; p < P; ++p)
      bounds[p] = static_cast<int>(static_cast<long long>(p) * rec_every);
    bounds[P] = N;
  } else {
    for (int p = 1; p < P; ++p)
      bounds[p] = block_bound(N, p, P);
    bounds[P] = N;
  }
  return bounds;
}

namespace detail {

#if SM_HAVE_SIMD
template <class Expr>
SM_INLINE smkov::simd::pack<4> eval_tab_4(const Expr& e, int b, int n) {
  using Pack4 = smkov::simd::pack<4>;
  Pack4 sum(0.0);
  for (const auto& term : e.terms) {
    Pack4 prod(1.0);
    for (const auto& f : term) {
      const std::size_t base =
          static_cast<std::size_t>(b) * f.sb + static_cast<std::size_t>(n) * f.sn;
      if (f.sn == 0) {
        prod = prod * Pack4(f.p[base]);
      } else if (f.sn == 1) {
        prod = prod * Pack4::load(f.p + base);
      } else {
        double tmp[4] = {f.p[base], f.p[base + f.sn], f.p[base + 2 * f.sn], f.p[base + 3 * f.sn]};
        prod = prod * Pack4::load(tmp);
      }
    }
    sum = sum + prod;
  }
  return sum;
}
#endif

}  // namespace detail

// True if `s` is a whole-horizon pure point-mass / competing-risk model with
// table-only expressions where parallel-in-time SIMD prefix scan applies.
template <class SolverT>
inline bool eligible(const SolverT& s, int threads) {
  if (!s.whole || s.N < 256)
    return false;
  // Parallel-in-time only helps when individuals do not already saturate threads
  // and the horizon splits into at least two parallel blocks.
  if (s.B >= threads)
    return false;
  if (effective_blocks(s.N, s.R, s.n_stream > 0, threads) < 2)
    return false;
  if ((s.rec_mask & 24) != 0)
    return false;  // density / tail outputs excluded
  for (int i = 0; i < s.S; ++i) {
    const auto& sd = s.st[i];
    if (!sd.empty) {
      // Incoming states must be pure absorbing (no exits) and have no tasks.
      if (!sd.exits.empty())
        return false;
    }
  }
  for (const auto& x : s.exits) {
    if (!smkov::detail::is_table_expression(x.point))
      return false;
  }
  for (const auto& tk : s.tasks) {
    if (!s.st[tk.state].empty)
      return false;
    if (!smkov::detail::is_table_expression(tk.point))
      return false;
    if (!smkov::detail::is_table_expression(tk.value))
      return false;
  }
  for (const auto& at : s.atts) {
    if (!smkov::detail::is_table_expression(at.weight))
      return false;
  }
  for (const auto& vw : s.views) {
    if (!smkov::detail::is_table_expression(vw.w_mid) ||
        !smkov::detail::is_table_expression(vw.w_left))
      return false;
  }
  return true;
}

template <class SolverT>
SM_INLINE void run_block(SolverT& s, int b, int n_beg, int n_end, const double* ls_init,
                         double* block_term, double* block_inflow) {
  using namespace smkov::scheme;
  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1;
  const std::size_t B_sz = static_cast<std::size_t>(s.B);

  std::vector<double> PI(S), LS(S), inflow_acc(S, 0.0);
  for (int i = 0; i < S; ++i) {
    PI[i] = s.init0[static_cast<std::size_t>(b) * S + i];
    LS[i] = ls_init[i];
  }
  std::vector<double> strm_buf(s.n_stream, 0.0);
  double term_small[16] = {};
  std::vector<double> term_vec;
  double* term_acc = term_small;
  if (s.n_terminal > 16) {
    term_vec.assign(static_cast<std::size_t>(s.n_terminal), 0.0);
    term_acc = term_vec.data();
  }
  std::vector<double> ph_buf(E, 0.0), task_c(NT, 0.0), att_c(NA, 0.0);
  std::vector<double> pv(S, 0.0), pmid(S, 0.0), ptf(S, 1.0);

  int n = n_beg;
#if SM_HAVE_SIMD
  using Pack4 = smkov::simd::pack<4>;
  const Pack4 zero4(0.0), half4(0.5), h4(h);
  // Fast 4-step SIMD path when no streaming/recording boundary falls inside [n, n+4)
  // and no scheduled/duration event triggers inside [n, n+4).
  auto has_event_in = [&](int n0, int n1) {
    for (int i = 0; i < NT; ++i) {
      const auto& tk = s.tasks[i];
      if (tk.kind == model::SCHEDULED_EVENT && tk.ev_idx[b] >= n0 && tk.ev_idx[b] < n1)
        return true;
      if (tk.kind == model::DURATION_EVENT && tk.dur_trig[b] >= n0 && tk.dur_trig[b] < n1)
        return true;
    }
    return false;
  };
  std::vector<Pack4> pv4(S), pmid4(S), ptf4(S), ph4(E), tc4(NT), ac4(NA);
  auto step_simd_4 = [&]() __attribute__((always_inline)) {
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.has_point)
        continue;
      Pack4 pt(0.0);
      for (int e : sd.exits) {
        const Pack4 raw = h4 * detail::eval_tab_4(s.exits[e].point, b, n);
        const Pack4 cl = smkov::simd::select(raw < zero4, zero4, raw);
        ph4[e] = cl;
        pt = pt + cl;
      }
      const double l0 = LS[i];
      const double l1 = l0 - pt[0];
      const double l2 = l1 - pt[1];
      const double l3 = l2 - pt[2];
      LS[i] = l3 - pt[3];
      const double lb_arr[4] = {l0, l1, l2, l3};
      const Pack4 ls_before = Pack4::load(lb_arr);
      const Pack4 pi4(PI[i]);
      pv4[i] = pi4 * smkov::math::exp(ls_before);
      pmid4[i] = pi4 * smkov::math::exp(ls_before - half4 * pt);
      if (smkov::simd::all(pt < kPolyMax)) {
        ptf4[i] = transfer_poly(pt);
      } else {
        double tfa[4];
        for (int lane = 0; lane < 4; ++lane)
          tfa[lane] = transfer_factor(pt[lane]);
        ptf4[i] = Pack4::load(tfa);
      }
      if (rec_mask != 0) {
        for (int e : sd.exits) {
          const Pack4 tr = pv4[i] * ph4[e] * ptf4[i];
          inflow_acc[s.exits[e].target] += (tr[0] + tr[1]) + (tr[2] + tr[3]);
        }
      }
    }
    if (NT > 0) {
      for (int i = 0; i < NT; ++i) {
        const auto& tk = s.tasks[i];
        const int st_i = tk.state;
        if (!s.st[st_i].has_point) {
          tc4[i] = zero4;
          continue;
        }
        if (tk.kind == model::STATE_RATE) {
          tc4[i] = h4 * pmid4[st_i] * detail::eval_tab_4(tk.point, b, n);
        } else if (tk.kind == model::TRANSITION_LUMP) {
          tc4[i] = pv4[st_i] * ph4[tk.exit] * ptf4[st_i] * detail::eval_tab_4(tk.point, b, n);
        } else {
          tc4[i] = zero4;
        }
      }
      for (int i = 0; i < NA; ++i) {
        const auto& at = s.atts[i];
        Pack4 c = tc4[at.task];
        if (at.weight.present())
          c = c * detail::eval_tab_4(at.weight, b, n);
        ac4[i] = c;
      }
      for (const auto& vw : s.views) {
        const Pack4 wm = vw.w_mid.present() ? detail::eval_tab_4(vw.w_mid, b, n) : Pack4(1.0);
        double* acc = (vw.terminal ? term_acc : strm_buf.data()) + vw.offset;
        for (std::size_t j = 0; j < vw.sources.size(); ++j) {
          Pack4 mid(0.0);
          if (!vw.has_coeffs) {
            for (int ai : vw.sources[j]) {
              if (!s.atts[ai].event)
                mid = mid + ac4[ai];
            }
          } else {
            for (std::size_t k = 0; k < vw.sources[j].size(); ++k) {
              const int ai = vw.sources[j][k];
              if (!s.atts[ai].event)
                mid = mid + Pack4(vw.coeffs[j][k]) * ac4[ai];
            }
          }
          const Pack4 prod = mid * wm;
          acc[j] += (prod[0] + prod[1]) + (prod[2] + prod[3]);
        }
      }
    }
  };
#endif

  for (; n < n_end; ++n) {
#if SM_HAVE_SIMD
    if (n + 4 <= n_end && ((n / rec_every) == ((n + 3) / rec_every)) &&
        !(((n + 4) % rec_every) == 0 && (rec_mask != 0 || s.n_stream > 0)) &&
        !has_event_in(n, n + 4)) {
      step_simd_4();
      n += 3;
      continue;
    }
#endif
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.has_point)
        continue;
      double pt = 0.0;
      for (int e : sd.exits) {
        const double raw = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n);
        const double cl = raw < 0.0 ? 0.0 : raw;
        ph_buf[e] = cl;
        pt += cl;
      }
      pv[i] = PI[i] * smkov::math::exp(LS[i]);
      pmid[i] = PI[i] * smkov::math::exp(LS[i] - 0.5 * pt);
      ptf[i] = transfer_factor(pt);
      LS[i] -= pt;
      if (rec_mask != 0) {
        for (int e : sd.exits) {
          inflow_acc[s.exits[e].target] += pv[i] * ph_buf[e] * ptf[i];
        }
      }
    }
    if (NT > 0) {
      for (int i = 0; i < NT; ++i) {
        const auto& tk = s.tasks[i];
        const int st_i = tk.state;
        double cv = 0.0;
        if (s.st[st_i].has_point) {
          if (tk.kind == model::STATE_RATE) {
            cv = h * pmid[st_i] * smkov::detail::eval_table_expr(tk.point, b, n);
          } else if (tk.kind == model::TRANSITION_LUMP) {
            cv = pv[st_i] * ph_buf[tk.exit] * ptf[st_i] *
                 smkov::detail::eval_table_expr(tk.point, b, n);
          } else if (tk.kind == model::SCHEDULED_EVENT) {
            if (tk.ev_idx[b] == n)
              cv = pv[st_i] * smkov::detail::eval_table_expr(tk.point, b, n);
          } else if (tk.dur_trig[b] == n) {
            cv = pv[st_i] * smkov::detail::eval_table_expr(tk.value, b, n);
          }
        }
        task_c[i] = cv;
      }
      smkov::detail::fold_views(
          s, [&](int task) { return task_c[task]; },
          [&](const auto& weight) { return smkov::detail::eval_table_expr(weight, b, n); },
          att_c.data(), strm_buf.data(), term_acc);
    }
    if ((n + 1) % rec_every == 0) {
      const int r = (n + 1) / rec_every;
      if (rec_mask != 0) {
        for (int i = 0; i < S; ++i) {
          const std::size_t at =
              static_cast<std::size_t>(r) + T_rec * (static_cast<std::size_t>(b) + B_sz * i);
          const double pv_now = s.st[i].has_point ? (PI[i] * smkov::math::exp(LS[i])) : 0.0;
          if (rec_mask & 1)
            s.rec_ptr[0][at] = pv_now + inflow_acc[i];
          if (rec_mask & 2)
            s.rec_ptr[1][at] = inflow_acc[i];
          if (rec_mask & 4)
            s.rec_ptr[2][at] = pv_now;
        }
      }
      if (s.n_stream > 0) {
        double* dst =
            s.stream_rec.data() + (static_cast<std::size_t>(b) * R + (r - 1)) * s.n_stream;
        for (int j = 0; j < s.n_stream; ++j) {
          dst[j] = strm_buf[j];
          strm_buf[j] = 0.0;
        }
      }
    }
  }
  for (int i = 0; i < S; ++i)
    block_inflow[i] = inflow_acc[i];
  for (int j = 0; j < s.n_terminal; ++j)
    block_term[j] = term_acc[j];
}

}  // namespace time_scan
}  // namespace smkov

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
  int P = effective_blocks(N, R, s.n_stream > 0, threads);
  std::vector<int> bounds = block_bounds(N, R, rec_every, s.n_stream > 0, P);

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
                acc4 = acc4 + smkov::simd::select(raw < zero4, zero4, raw);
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

#endif  // SMKOV_CPU_TIME_SCAN_H
