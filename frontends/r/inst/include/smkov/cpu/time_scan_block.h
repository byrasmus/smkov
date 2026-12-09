// Eligibility and SIMD stepping of one time-scan block.

#ifndef SMKOV_DETAIL_TIME_SCAN_BLOCK_H
#define SMKOV_DETAIL_TIME_SCAN_BLOCK_H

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
#include <smkov/cpu/factor_kind.h>
#include <smkov/cpu/view_fold.h>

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

#endif  // SMKOV_DETAIL_TIME_SCAN_BLOCK_H
