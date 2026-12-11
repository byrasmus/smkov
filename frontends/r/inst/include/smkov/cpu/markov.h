// Data-driven SoA SIMD Markov solver for arbitrary state count S.
//
// Processes W individuals simultaneously in SIMD packs (W = 4 on AVX2, W = 8
// on AVX-512, W = 2 on SSE2/NEON) using sparse edge iteration O(E) and zero
// template instantiation over S. Eliminates the scalar fallback for large
// Markov state spaces (S > 16 / S > 32) and toolchain-free solves.

#ifndef SMKOV_CPU_MARKOV_H
#define SMKOV_CPU_MARKOV_H

#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver_common.h>
#include <smkov/cpu/solver_model.h>
#include <smkov/cpu/time_scan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace smkov {
namespace markov_soa {

namespace detail {

template <class SolverT>
inline bool is_pure_table_markov(const SolverT& s) {
  if (!s.whole || s.S <= 0 || s.B < 4 || s.N <= 0)
    return false;
  if ((s.rec_mask & 16) != 0)
    return false;  // full duration density not applicable to scalar/empty states
  for (int i = 0; i < s.S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar)
      return false;
  }
  for (const auto& ex : s.exits) {
    if (!smkov::detail::is_table_expression(ex.grid) ||
        !smkov::detail::is_table_expression(ex.point)) {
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

#if SM_HAVE_SIMD
template <int W>
SM_INLINE smkov::simd::pack<W> simd_transfer_factor(const smkov::simd::pack<W>& x) {
  using P = smkov::simd::pack<W>;
  const P zero(0.0);
  const P poly_max(smkov::scheme::kPolyMax);
  const auto in_poly = (x >= zero) & (x < poly_max);
  if (smkov::simd::all(in_poly))
    return smkov::scheme::transfer_poly(x);
  const P poly = smkov::scheme::transfer_poly(x);
  const P pos_mask_val = smkov::simd::select(x <= zero, P(1.0), x);
  const P exact = (-smkov::math::expm1(-x)) / pos_mask_val;
  const P fallback = smkov::simd::select(x <= zero, P(1.0), exact);
  return smkov::simd::select(in_poly, poly, fallback);
}

template <int W>
SM_INLINE void simd_survival_one(const smkov::simd::pack<W>& x, smkov::simd::pack<W>& em,
                                 smkov::simd::pack<W>& tf) {
  using P = smkov::simd::pack<W>;
  const P zero(0.0);
  const P poly_max(smkov::scheme::kPolyMax);
  const auto in_poly = (x >= zero) & (x < poly_max);
  if (smkov::simd::all(in_poly)) {
    tf = smkov::scheme::transfer_poly(x);
    em = (-x) * tf;
    return;
  }
  const P poly_tf = smkov::scheme::transfer_poly(x);
  const P poly_em = (-x) * poly_tf;
  const P ex_em = smkov::math::expm1(-x);
  const P safe_x = smkov::simd::select(x <= zero, P(1.0), x);
  const P ex_tf = smkov::simd::select(x <= zero, P(1.0), (-ex_em) / safe_x);
  em = smkov::simd::select(in_poly, poly_em, ex_em);
  tf = smkov::simd::select(in_poly, poly_tf, ex_tf);
}

template <int W>
SM_INLINE smkov::simd::pack<W> simd_half_survival(const smkov::simd::pack<W>& tot,
                                                  const smkov::simd::pack<W>& em) {
  using P = smkov::simd::pack<W>;
  const P zero(0.0);
  const P poly_max(smkov::scheme::kPolyMax);
  const auto in_poly = (tot >= zero) & (tot < poly_max);
  if (smkov::simd::all(in_poly))
    return smkov::math::sqrt(P(1.0) + em);
  const P fast = smkov::math::sqrt(smkov::simd::select(in_poly, P(1.0) + em, P(1.0)));
  const P slow = smkov::math::exp(P(-0.5) * tot);
  return smkov::simd::select(in_poly, fast, slow);
}

template <int W>
struct MarkovSoaScratch {
  using P = smkov::simd::pack<W>;
  std::vector<P> D, PV, PI, LS;
  std::vector<P> tot, em, tf, mf;
  std::vector<P> ptotal, ptf;
  std::vector<P> dh, ph, exit_sum, chained;
  std::vector<P> raw, surv_in, next0, next1;
  std::vector<P> task_c, att_c;
  std::vector<P> strm_buf, term_buf;

  void init(int S, int E, int NT, int NA, int n_stream, int n_terminal) {
    const P zero(0.0);
    const P one(1.0);
    D.assign(S, zero);
    PV.assign(S, zero);
    PI.assign(S, zero);
    LS.assign(S, zero);
    tot.assign(S, zero);
    em.assign(S, zero);
    tf.assign(S, one);
    mf.assign(S, one);
    ptotal.assign(S, zero);
    ptf.assign(S, one);
    dh.assign(std::max(1, E), zero);
    ph.assign(std::max(1, E), zero);
    exit_sum.assign(std::max(1, E), zero);
    chained.assign(std::max(1, E), zero);
    raw.assign(S, zero);
    surv_in.assign(S, zero);
    next0.assign(S, zero);
    next1.assign(S, zero);
    task_c.assign(std::max(1, NT), zero);
    att_c.assign(std::max(1, NA), zero);
    strm_buf.assign(std::max(1, n_stream), zero);
    term_buf.assign(std::max(1, n_terminal), zero);
  }

  void reset_for_pack() {
    const P zero(0.0);
    const P one(1.0);
    std::fill(D.begin(), D.end(), zero);
    std::fill(LS.begin(), LS.end(), zero);
    std::fill(tot.begin(), tot.end(), zero);
    std::fill(em.begin(), em.end(), zero);
    std::fill(tf.begin(), tf.end(), one);
    std::fill(mf.begin(), mf.end(), one);
    std::fill(ptotal.begin(), ptotal.end(), zero);
    std::fill(ptf.begin(), ptf.end(), one);
    std::fill(dh.begin(), dh.end(), zero);
    std::fill(ph.begin(), ph.end(), zero);
    std::fill(exit_sum.begin(), exit_sum.end(), zero);
    std::fill(chained.begin(), chained.end(), zero);
    std::fill(strm_buf.begin(), strm_buf.end(), zero);
    std::fill(term_buf.begin(), term_buf.end(), zero);
  }
};

template <int W, bool Partial = false, class Expr>
SM_INLINE smkov::simd::pack<W> eval_expr_pack(const Expr& e, int b_base, int valid, int n) {
  using P = smkov::simd::pack<W>;
  P sum(0.0);
  for (const auto& term : e.terms) {
    P prod(1.0);
    for (const auto& f : term) {
      const std::size_t n_off = static_cast<std::size_t>(n) * static_cast<std::size_t>(f.sn);
      if (f.sb == 0) {
        prod = prod * P(f.p[n_off]);
      } else if (!Partial && f.sb == 1) {
        prod = prod * P::load(f.p + static_cast<std::size_t>(b_base) + n_off);
      } else {
        double tmp[W];
        const std::size_t sb = static_cast<std::size_t>(f.sb);
        for (int l = 0; l < W; ++l) {
          const int lb = b_base + (Partial ? (l < valid ? l : (valid - 1)) : l);
          tmp[l] = f.p[static_cast<std::size_t>(lb) * sb + n_off];
        }
        prod = prod * P::load(tmp);
      }
    }
    sum = sum + prod;
  }
  return sum;
}

template <int W, bool Partial, class SolverT>
SM_INLINE void solve_pack_impl(SolverT& s, int b_base, int valid, MarkovSoaScratch<W>& sc) {
  using P = smkov::simd::pack<W>;
  const int S = s.S;
  const int NT = static_cast<int>(s.tasks.size());
  const int N = s.N;
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const P ph_scale(h);
  const P zero(0.0);
  const P half(0.5);
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1u;
  const std::size_t B_sz = static_cast<std::size_t>(s.B);
  const int n_store = Partial ? valid : W;

  sc.reset_for_pack();
  auto& D = sc.D;
  auto& PV = sc.PV;
  auto& PI = sc.PI;
  auto& LS = sc.LS;
  auto& tot = sc.tot;
  auto& em = sc.em;
  auto& tf = sc.tf;
  auto& mf = sc.mf;
  auto& ptotal = sc.ptotal;
  auto& ptf = sc.ptf;
  auto& dh = sc.dh;
  auto& ph = sc.ph;
  auto& exit_sum = sc.exit_sum;
  auto& chained = sc.chained;
  auto& raw = sc.raw;
  auto& surv_in = sc.surv_in;
  auto& next0 = sc.next0;
  auto& next1 = sc.next1;
  auto& task_c = sc.task_c;
  auto& att_c = sc.att_c;
  auto& strm_buf = sc.strm_buf;
  auto& term_buf = sc.term_buf;

  for (int i = 0; i < S; ++i) {
    double init_v[W];
    for (int l = 0; l < W; ++l) {
      const int lb = b_base + (Partial ? (l < valid ? l : (valid - 1)) : l);
      init_v[l] = s.init0[static_cast<std::size_t>(lb) * S + i];
    }
    PI[i] = P::load(init_v);
    PV[i] = PI[i];
  }

  auto record_state = [&](int r_idx) {
    const std::size_t r_off = static_cast<std::size_t>(r_idx);
    for (int i = 0; i < S; ++i) {
      double p_tot[W], p_pt[W], p_dn[W];
      const P dn = s.st[i].empty ? zero : D[i];
      const P tot_p = s.st[i].has_point ? (dn + PV[i]) : dn;
      tot_p.store(p_tot);
      PV[i].store(p_pt);
      dn.store(p_dn);
      const std::size_t state_off = static_cast<std::size_t>(i) * T_rec * B_sz;
      for (int l = 0; l < n_store; ++l) {
        const std::size_t idx = state_off + static_cast<std::size_t>(b_base + l) * T_rec + r_off;
        if (rec_mask & 1)
          s.rec_ptr[0][idx] = p_tot[l];
        if (rec_mask & 2)
          s.rec_ptr[1][idx] = p_dn[l];
        if (rec_mask & 4)
          s.rec_ptr[2][idx] = p_pt[l];
        if (rec_mask & 8)
          s.rec_ptr[3][idx] = 0.0;
      }
    }
  };

  if (rec_mask != 0)
    record_state(0);

  for (int n = 0; n < N; ++n) {
    // 1. Hazards per source state (sparse over actual exits)
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      ptotal[i] = zero;
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        P tsum(0.0);
        for (int e : sd.exits) {
          P v = ph_scale * eval_expr_pack<W, Partial>(s.exits[e].grid, b_base, valid, n);
          v = smkov::simd::select(v < zero, zero, v);
          dh[e] = v;
          tsum = tsum + v;
        }
        tot[i] = tsum;
        simd_survival_one<W>(tsum, em[i], tf[i]);
      }
      if (sd.has_point) {
        P ptsum(0.0);
        for (int e : sd.exits) {
          P v = ph_scale * eval_expr_pack<W, Partial>(s.exits[e].point, b_base, valid, n);
          v = smkov::simd::select(v < zero, zero, v);
          ph[e] = v;
          ptsum = ptsum + v;
        }
        ptotal[i] = ptsum;
        ptf[i] = simd_transfer_factor<W>(ptsum);
      }
    }

    // 2. Same-step transfers (sparse O(E))
    std::fill(raw.begin(), raw.end(), zero);
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.exits.empty())
        continue;
      if (!sd.empty) {
        const P d_tf = D[i] * tf[i];
        for (int e : sd.exits) {
          const P acc = d_tf * dh[e];
          exit_sum[e] = acc;
          raw[s.exits[e].target] = raw[s.exits[e].target] + acc;
        }
      } else {
        for (int e : sd.exits)
          exit_sum[e] = zero;
      }
      if (sd.has_point) {
        const P pv_tf = PV[i] * ptf[i];
        for (int e : sd.exits) {
          const int tgt = s.exits[e].target;
          raw[tgt] = raw[tgt] + pv_tf * ph[e];
        }
      }
    }
    std::fill(surv_in.begin(), surv_in.end(), zero);
    std::fill(next0.begin(), next0.end(), zero);
    std::fill(next1.begin(), next1.end(), zero);
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (!sd.incoming) {
        for (int e : sd.exits)
          chained[e] = zero;
        continue;
      }
      const P inflow = raw[i];
      if (!sd.exits.empty()) {
        const P ht = half * tot[i];
        const P hs = smkov::math::exp(-ht);
        const P htf = simd_transfer_factor<W>(ht);
        const P sv = inflow * hs;
        surv_in[i] = surv_in[i] + sv;
        const P z = half * sv;
        next0[i] = next0[i] + z;
        next1[i] = next1[i] + (sv - z);
        const P inf_htf = inflow * (half * htf);
        for (int e : sd.exits) {
          const P ch = inf_htf * dh[e];
          const int tgt = s.exits[e].target;
          next0[tgt] = next0[tgt] + ch;
          chained[e] = ch;
        }
      } else {
        surv_in[i] = surv_in[i] + inflow;
        const P z = half * inflow;
        next0[i] = next0[i] + z;
        next1[i] = next1[i] + (inflow - z);
      }
    }

    // 3. Cashflows
    if (NT > 0) {
      for (int i = 0; i < S; ++i) {
        if (!s.st[i].empty && !s.st[i].exits.empty())
          mf[i] = simd_half_survival<W>(tot[i], em[i]);
      }
      for (int ti = 0; ti < NT; ++ti) {
        const auto& tk = s.tasks[ti];
        const int si = tk.state;
        const auto& sd = s.st[si];
        P c(0.0);
        if (tk.kind == smkov::engine::STATE_RATE) {
          if (!sd.empty) {
            const P mid = sd.exits.empty() ? D[si] : (D[si] * mf[si]);
            c = ph_scale * mid * eval_expr_pack<W, Partial>(tk.grid, b_base, valid, n);
          }
          if (sd.has_point) {
            const P pmid = PI[si] * smkov::math::exp(LS[si] - half * ptotal[si]);
            c = c + ph_scale * pmid * eval_expr_pack<W, Partial>(tk.point, b_base, valid, n);
          }
          if (!sd.empty && sd.incoming) {
            c = c + (half * ph_scale) * surv_in[si] *
                        eval_expr_pack<W, Partial>(tk.inflow, b_base, valid, n);
          }
        } else if (tk.kind == smkov::engine::TRANSITION_LUMP) {
          const int e = tk.exit;
          if (!sd.empty)
            c = exit_sum[e] * eval_expr_pack<W, Partial>(tk.grid, b_base, valid, n);
          if (sd.has_point)
            c = c +
                PV[si] * ph[e] * ptf[si] * eval_expr_pack<W, Partial>(tk.point, b_base, valid, n);
          if (!sd.empty && sd.incoming)
            c = c + chained[e] * eval_expr_pack<W, Partial>(tk.chain, b_base, valid, n);
        } else if (tk.kind == smkov::engine::SCHEDULED) {
          double mask_v[W];
          bool any = false;
          for (int l = 0; l < W; ++l) {
            const int lb = b_base + (Partial ? (l < valid ? l : (valid - 1)) : l);
            const bool hit = (!Partial || l < valid) && (tk.ev_idx[lb] == n);
            mask_v[l] = hit ? 1.0 : 0.0;
            if (hit)
              any = true;
          }
          if (any) {
            const P hit_m = P::load(mask_v);
            if (!sd.empty)
              c = D[si] * eval_expr_pack<W, Partial>(tk.grid, b_base, valid, n);
            if (sd.has_point)
              c = c + PV[si] * eval_expr_pack<W, Partial>(tk.point, b_base, valid, n);
            c = c * hit_m;
          }
        }
        task_c[ti] = c;
      }
      smkov::detail::fold_views<P>(
          s, [&](int ti) { return task_c[ti]; },
          [&](const auto& w) { return eval_expr_pack<W, Partial>(w, b_base, valid, n); },
          att_c.data(), strm_buf.data(), term_buf.data());
    }

    // 4. Advance point masses & scalar densities
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.has_point) {
        LS[i] = LS[i] - ptotal[i];
        PV[i] = PI[i] * smkov::math::exp(LS[i]);
      }
      if (!sd.empty) {
        if (sd.exits.empty()) {
          D[i] = D[i] + next0[i] + next1[i];
        } else {
          const P surv = D[i] + D[i] * em[i];
          D[i] = smkov::simd::select(surv < zero, zero, surv) + next0[i] + next1[i];
        }
      }
    }

    // 5. Record outputs
    if ((n + 1) % rec_every == 0) {
      const int r_idx = (n + 1) / rec_every;
      if (rec_mask != 0)
        record_state(r_idx);
      if (s.n_stream > 0) {
        const std::size_t r_pos = static_cast<std::size_t>(r_idx - 1);
        for (int c = 0; c < s.n_stream; ++c) {
          double sv[W];
          strm_buf[c].store(sv);
          strm_buf[c] = zero;
          for (int l = 0; l < n_store; ++l) {
            s.stream_rec[(static_cast<std::size_t>(b_base + l) * R + r_pos) * s.n_stream + c] =
                sv[l];
          }
        }
      }
    }
  }

  if (s.n_terminal > 0) {
    for (int c = 0; c < s.n_terminal; ++c) {
      double tv[W];
      term_buf[c].store(tv);
      for (int l = 0; l < n_store; ++l) {
        s.terminal[static_cast<std::size_t>(b_base + l) * s.n_terminal + c] = tv[l];
      }
    }
  }
}

template <int W, class SolverT, class Interrupt, class FullFn, class PartialFn>
inline void run_packs(SolverT& s, int threads, Interrupt&& interrupt, FullFn&& full_fn,
                      PartialFn&& partial_fn) {
  const int n_packs = s.B / W;
  const int rem_beg = n_packs * W;
  const int team = std::max(1, std::min(threads, std::max(1, n_packs)));
  std::vector<MarkovSoaScratch<W>> scratches(static_cast<std::size_t>(team));
  const int E = static_cast<int>(s.exits.size());
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());
  for (int t = 0; t < team; ++t) {
    scratches[static_cast<std::size_t>(t)].init(s.S, E, NT, NA, s.n_stream, s.n_terminal);
  }
  const int chunk_packs = std::max(1, std::min(n_packs, std::max(team * 4, 256 / W)));
  for (int p0 = 0; p0 < n_packs; p0 += chunk_packs) {
    const int p1 = std::min(n_packs, p0 + chunk_packs);
    smkov::threading::for_static(std::min(team, p1 - p0), p1 - p0, [&](int tid, int beg, int end) {
      auto& sc = scratches[static_cast<std::size_t>(tid)];
      for (int idx = beg; idx < end; ++idx)
        full_fn(s, (p0 + idx) * W, sc);
    });
    interrupt();
  }
  if (rem_beg < s.B) {
    partial_fn(s, rem_beg, s.B - rem_beg, scratches[0]);
    interrupt();
  }
}

template <class SolverT>
inline void solve_pack_base(SolverT& s, int b_base, MarkovSoaScratch<SM_NATIVE_WIDTH>& sc) {
  solve_pack_impl<SM_NATIVE_WIDTH, false>(s, b_base, SM_NATIVE_WIDTH, sc);
}

template <class SolverT>
inline void solve_pack_partial_base(SolverT& s, int b_base, int valid,
                                    MarkovSoaScratch<SM_NATIVE_WIDTH>& sc) {
  solve_pack_impl<SM_NATIVE_WIDTH, true>(s, b_base, valid, sc);
}

#if SM_X86_DISPATCH
template <class SolverT>
__attribute__((target("avx2,fma"))) inline void solve_pack_avx2(SolverT& s, int b_base,
                                                                MarkovSoaScratch<4>& sc) {
  solve_pack_impl<4, false>(s, b_base, 4, sc);
}

template <class SolverT>
__attribute__((target("avx2,fma"))) inline void solve_pack_partial_avx2(SolverT& s, int b_base,
                                                                        int valid,
                                                                        MarkovSoaScratch<4>& sc) {
  solve_pack_impl<4, true>(s, b_base, valid, sc);
}
#endif

#if SM_X86_AVX512_DISPATCH
template <class SolverT>
__attribute__((target("avx512f,avx512dq,avx512vl,fma"))) inline void solve_pack_avx512(
    SolverT& s, int b_base, MarkovSoaScratch<8>& sc) {
  solve_pack_impl<8, false>(s, b_base, 8, sc);
}

template <class SolverT>
__attribute__((target("avx512f,avx512dq,avx512vl,fma"))) inline void solve_pack_partial_avx512(
    SolverT& s, int b_base, int valid, MarkovSoaScratch<8>& sc) {
  solve_pack_impl<8, true>(s, b_base, valid, sc);
}
#endif
#endif  // SM_HAVE_SIMD

}  // namespace detail

template <class SolverT>
inline bool eligible(const SolverT& s, bool has_compiled_kernel) {
#if !SM_HAVE_SIMD
  (void)s;
  (void)has_compiled_kernel;
  return false;
#else
  if (!detail::is_pure_table_markov(s))
    return false;
  // Use data-driven SoA SIMD whenever running toolchain-free (no compiled
  // kernel) or when S > 16 (where fused kernels drop out of SIMD row lanes).
  if (!has_compiled_kernel)
    return true;
  return s.S > 16 && !s.shared_states;
#endif
}

template <class SolverT, class Interrupt>
inline void solve_parallel(SolverT& s, int threads, Interrupt&& interrupt) {
#if SM_HAVE_SIMD
#if SM_X86_AVX512_DISPATCH
  if (smkov::detail::cpu_has_avx512()) {
    detail::run_packs<8>(s, threads, interrupt, &detail::solve_pack_avx512<SolverT>,
                         &detail::solve_pack_partial_avx512<SolverT>);
    return;
  }
#endif
#if SM_X86_DISPATCH
  if (smkov::detail::cpu_has_avx2_fma()) {
    detail::run_packs<4>(s, threads, interrupt, &detail::solve_pack_avx2<SolverT>,
                         &detail::solve_pack_partial_avx2<SolverT>);
    return;
  }
#endif
  detail::run_packs<SM_NATIVE_WIDTH>(s, threads, interrupt, &detail::solve_pack_base<SolverT>,
                                     &detail::solve_pack_partial_base<SolverT>);
#else
  (void)s;
  (void)threads;
  (void)interrupt;
#endif
}

}  // namespace markov_soa
}  // namespace smkov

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
  if (effective_blocks(s.N, s.R, s.n_stream > 0, threads) < 2)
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

  int P = effective_blocks(N, R, s.n_stream > 0, threads);
  std::vector<int> bounds = block_bounds(N, R, rec_every, s.n_stream > 0, P);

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

#endif  // SMKOV_CPU_MARKOV_H
