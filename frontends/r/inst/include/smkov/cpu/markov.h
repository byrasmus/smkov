// Data-driven SoA SIMD Markov solver for arbitrary state count S.
//
// Processes W individuals simultaneously in SIMD packs (W = 4 on AVX2, W = 8
// on AVX-512, W = 2 on SSE2/NEON) using sparse edge iteration O(E) and zero
// template instantiation over S. Eliminates the scalar fallback for large
// Markov state spaces (S > 16 / S > 32) and toolchain-free solves.

#ifndef SMKOV_SOLVER_DETAIL_MARKOV_SOA_H
#define SMKOV_SOLVER_DETAIL_MARKOV_SOA_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <smkov/base/fastmath.h>
#include <smkov/cpu/kernel.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/base/simd.h>
#include <smkov/cpu/factor_kind.h>
#include <smkov/cpu/solver_model.h>
#include <smkov/cpu/view_fold.h>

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
  const P pos_mask_val = smkov::simd::select(x > zero, x, P(1.0));
  const P exact = (-smkov::math::expm1(-x)) / pos_mask_val;
  const P fallback = smkov::simd::select(x > zero, exact, P(1.0));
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
  const P safe_x = smkov::simd::select(x > zero, x, P(1.0));
  const P ex_tf = smkov::simd::select(x > zero, (-ex_em) / safe_x, P(1.0));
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
          D[i] = smkov::simd::select(surv >= zero, surv, zero) + next0[i] + next1[i];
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

#endif  // SMKOV_SOLVER_DETAIL_MARKOV_SOA_H
