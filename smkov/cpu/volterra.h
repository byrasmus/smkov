// Exact Volterra evolution for one individual.

#ifndef SMKOV_CPU_VOLTERRA_H
#define SMKOV_CPU_VOLTERRA_H

#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver_common.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace smkov {
namespace fft_volterra {
namespace detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr int kBaseCase = 32;

inline int next_pow2(int n) {
  int m = 1;
  while (m < n)
    m <<= 1;
  return m;
}

inline int ilog2(int m) {
  int l = 0;
  while ((1 << l) < m)
    ++l;
  return l;
}

inline double clip_pos(double x) {
  return x < 0.0 ? 0.0 : x;
}

// The survival terms of a step are the ones every engine uses, so this solver
// agrees with the direct one cell for cell.
using smkov::scheme::half_survival;
using smkov::scheme::survive_em;
using smkov::scheme::transfer_factor;

// Precomputed bit-reversal and twiddle tables for power-of-2 radix-2 FFTs.
struct FftPlan {
  int max_log = 0;
  std::vector<std::vector<int>> rev;
  std::vector<std::vector<double>> wr;  // cos(-2*pi*j/len) for len = 2..max_m
  std::vector<std::vector<double>> wi;  // sin(-2*pi*j/len)

  void ensure(int max_m) {
    const int lg = ilog2(max_m);
    if (lg <= max_log)
      return;
    rev.resize(lg + 1);
    wr.resize(lg + 1);
    wi.resize(lg + 1);
    for (int l = max_log + 1; l <= lg; ++l) {
      const int m = 1 << l;
      rev[l].resize(m);
      for (int i = 0; i < m; ++i) {
        rev[l][i] = (rev[l][i >> 1] >> 1) | ((i & 1) << (l - 1));
      }
      const int half = m >> 1;
      wr[l].resize(half);
      wi[l].resize(half);
      const double ang = -2.0 * kPi / static_cast<double>(m);
      for (int j = 0; j < half; ++j) {
        wr[l][j] = std::cos(ang * j);
        wi[l][j] = std::sin(ang * j);
      }
    }
    max_log = lg;
  }

  // One radix-2 butterfly at index j of u = (ru, iu) and v = (rv, iv) with the
  // twiddle (twr, twi), conjugated for the inverse. V is double or a pack of
  // four doubles; each keeps its own form of the products, as their roundings
  // (and fused multiply-adds) depend on it.
  template <bool Inv, class V>
  static SM_INLINE void butterfly(double* __restrict ru, double* __restrict iu,
                                  double* __restrict rv, double* __restrict iv,
                                  const double* __restrict twr, const double* __restrict twi,
                                  int j) {
    if constexpr (std::is_same_v<V, double>) {
      const double vr = rv[j];
      const double vi = iv[j];
      double tr;
      double ti;
      if constexpr (Inv) {
        tr = vr * twr[j] + vi * twi[j];
        ti = -vr * twi[j] + vi * twr[j];
      } else {
        tr = vr * twr[j] - vi * twi[j];
        ti = vr * twi[j] + vi * twr[j];
      }
      rv[j] = ru[j] - tr;
      iv[j] = iu[j] - ti;
      ru[j] += tr;
      iu[j] += ti;
    } else {
      const V ur = V::load(ru + j);
      const V ui = V::load(iu + j);
      const V vr = V::load(rv + j);
      const V vi = V::load(iv + j);
      const V wrv = V::load(twr + j);
      const V wiv = V::load(twi + j);
      V tr;
      V ti;
      if constexpr (Inv) {
        tr = vr * wrv + vi * wiv;
        ti = vi * wrv - vr * wiv;
      } else {
        tr = vr * wrv - vi * wiv;
        ti = vr * wiv + vi * wrv;
      }
      (ur - tr).store(rv + j);
      (ui - ti).store(iv + j);
      (ur + tr).store(ru + j);
      (ui + ti).store(iu + j);
    }
  }

  // One stage of butterflies of span len: W at a time while they fit, then one.
  template <bool Inv, int W>
  SM_INLINE void stage(double* __restrict re, double* __restrict im, int m, int l) const {
    const int len = 1 << l;
    const int half = len >> 1;
    const double* __restrict twr = wr[l].data();
    const double* __restrict twi = wi[l].data();
    for (int i = 0; i < m; i += len) {
      double* __restrict ru = re + i;
      double* __restrict iu = im + i;
      double* __restrict rv = ru + half;
      double* __restrict iv = iu + half;
      int j = 0;
#if SM_HAVE_SIMD
      if constexpr (W > 1) {
        for (; j + W <= half; j += W)
          butterfly<Inv, smkov::simd::pack<W>>(ru, iu, rv, iv, twr, twi, j);
      }
#endif
      for (; j < half; ++j)
        butterfly<Inv, double>(ru, iu, rv, iv, twr, twi, j);
    }
  }

  // In-place iterative Cooley-Tukey radix-2 FFT (forward if !inv, inverse if
  // inv), W butterflies at a time (W = 1 without SIMD).
  template <int W>
  SM_INLINE void transform_with(double* __restrict re, double* __restrict im, int m,
                                bool inv) const {
    const int lg = ilog2(m);
    const int* r = rev[lg].data();
    for (int i = 0; i < m; ++i) {
      const int j = r[i];
      if (i < j) {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }
    for (int l = 1; l <= lg; ++l) {
      if (inv)
        stage<true, W>(re, im, m, l);
      else
        stage<false, W>(re, im, m, l);
    }
    if (inv) {
      const double scale = 1.0 / static_cast<double>(m);
      int i = 0;
#if SM_HAVE_SIMD
      if constexpr (W > 1) {
        using Pack = smkov::simd::pack<W>;
        const Pack sc(scale);
        for (; i + W <= m; i += W) {
          (Pack::load(re + i) * sc).store(re + i);
          (Pack::load(im + i) * sc).store(im + i);
        }
      }
#endif
      for (; i < m; ++i) {
        re[i] *= scale;
        im[i] *= scale;
      }
    }
  }

  void transform_impl(double* __restrict re, double* __restrict im, int m, bool inv) const {
#if SM_HAVE_SIMD
    transform_with<SM_NATIVE_WIDTH>(re, im, m, inv);
#else
    transform_with<1>(re, im, m, inv);
#endif
  }

#if SM_X86_AVX512_DISPATCH && SM_HAVE_SIMD
  __attribute__((target("avx512f,avx512dq,avx512vl,fma"))) void transform_avx512(
      double* __restrict re, double* __restrict im, int m, bool inv) const {
    transform_with<8>(re, im, m, inv);
  }
#endif

#if SM_X86_DISPATCH && SM_HAVE_SIMD
  __attribute__((target("avx2,fma"))) void transform_avx2(double* __restrict re,
                                                          double* __restrict im, int m,
                                                          bool inv) const {
    transform_with<4>(re, im, m, inv);
  }
#endif

  bool use_avx512 = false;
  bool use_avx2 = false;

  void transform(double* re, double* im, int m, bool inv) const {
#if SM_X86_AVX512_DISPATCH && SM_HAVE_SIMD
    if (use_avx512) {
      transform_avx512(re, im, m, inv);
      return;
    }
#endif
#if SM_X86_DISPATCH && SM_HAVE_SIMD
    if (use_avx2) {
      transform_avx2(re, im, m, inv);
      return;
    }
#endif
    transform_impl(re, im, m, inv);
  }

  // Forward FFT of two real signals x, y of length m packed into z = x + i*y,
  // unpacked into separate complex spectra (xr, xi) and (yr, yi).
  void rfft2(const double* x, const double* y, int m, double* xr, double* xi, double* yr,
             double* yi) const {
    for (int i = 0; i < m; ++i) {
      xr[i] = x[i];
      xi[i] = y[i];
    }
    transform(xr, xi, m, false);
    // Z[k] = X[k] + i*Y[k], conj(Z[m-k]) = X[k] - i*Y[k]
    yr[0] = xi[0];
    yi[0] = 0.0;
    xi[0] = 0.0;
    const int half = m >> 1;
    if (half > 0) {
      yr[half] = xi[half];
      yi[half] = 0.0;
      xi[half] = 0.0;
    }
    for (int k = 1; k < half; ++k) {
      const int mk = m - k;
      const double ar = xr[k];
      const double ai = xi[k];
      const double br = xr[mk];
      const double bi = xi[mk];
      const double xkr = 0.5 * (ar + br);
      const double xki = 0.5 * (ai - bi);
      const double ykr = 0.5 * (ai + bi);
      const double yki = 0.5 * (br - ar);
      xr[k] = xkr;
      xi[k] = xki;
      xr[mk] = xkr;
      xi[mk] = -xki;
      yr[k] = ykr;
      yi[k] = yki;
      yr[mk] = ykr;
      yi[mk] = -yki;
    }
  }
};

}  // namespace detail
}  // namespace fft_volterra
}  // namespace smkov

namespace smkov {
namespace fft_volterra {
namespace detail {

template <class ExprT>
inline bool is_b_invariant_expr(const ExprT& e) {
  for (const auto& term : e.terms) {
    for (const auto& f : term) {
      if (f.sb != 0)
        return false;
    }
  }
  return true;
}

template <class ExprT>
inline bool is_time_homog_table(const ExprT& e) {
  for (const auto& term : e.terms) {
    for (const auto& f : term) {
      if (!smkov::detail::is_table_factor(f) || f.sn != 0)
        return false;
    }
  }
  return true;
}

template <class ExprT>
inline bool is_separable_table(const ExprT& e) {
  for (const auto& term : e.terms) {
    for (const auto& f : term) {
      if (!smkov::detail::is_table_factor(f))
        return false;
      if (f.sn != 0 && f.sk != 0)
        return false;
    }
  }
  return true;
}

template <class TermT>
inline double eval_term_time(const TermT& term, int b, int n) {
  double prod = 1.0;
  for (const auto& f : term) {
    if (f.sk == 0) {
      prod *= f.p[static_cast<std::size_t>(b) * f.sb + static_cast<std::size_t>(n) * f.sn];
    }
  }
  return prod;
}

template <class TermT>
inline double eval_term_dur(const TermT& term, int b, int k) {
  double prod = 1.0;
  for (const auto& f : term) {
    if (f.sk != 0) {
      prod *= f.p[static_cast<std::size_t>(b) * f.sb + static_cast<std::size_t>(k) * f.sk];
    }
  }
  return prod;
}

// Per-thread workspace reused across individuals.
struct ThreadWork {
  std::vector<double> tmp_re;
  std::vector<double> tmp_im;
  std::vector<double> x0r;
  std::vector<double> x0i;
  std::vector<double> x1r;
  std::vector<double> x1i;
  std::vector<double> out_re;
  std::vector<double> out_im;
  // Per-individual time series (indexed by [state][n] or [exit][n]).
  // S * N
  std::vector<double> a_s;
  std::vector<double> b_s;
  std::vector<double> exit_sum;    // E * N
  std::vector<double> surv_in;     // S * N
  std::vector<double> chained;     // E * N
  std::vector<double> pv_hist;     // S * (N + 1)
  std::vector<double> pmid_hist;   // S * N
  std::vector<double> ph_hist;     // E * N
  std::vector<double> ptf_hist;    // S * N
  std::vector<double> ds_hist;     // S * (N + 1) (for scalar states)
  std::vector<double> sc_dh_hist;  // E * N (for scalar states)
  std::vector<double> sc_tf_hist;  // S * N (for scalar states)
  std::vector<double> sc_mf_hist;  // S * N (for scalar states)
  // Per-individual duration vectors (length Wt or N + 1).
  std::vector<double> dh_grid;   // E * Wt
  std::vector<double> tot_grid;  // S * Wt
  std::vector<double> em_grid;   // S * Wt
  std::vector<double> tf_grid;   // S * Wt
  std::vector<double> mf_grid;   // S * Wt
  // S * (N + 1)
  std::vector<double> U0;
  std::vector<double> U1;
  // S
  std::vector<double> half_surv;
  std::vector<double> half_tf;
  // Precomputed FFTs of exit kernels K0_e, K1_e per power-of-2 level.
  // Level l (size m = 1 << l) stored at flat offset level_off[l].
  std::vector<int> level_off;
  // E * total_fft_len
  std::vector<double> K0_re;
  std::vector<double> K0_im;
  std::vector<double> K1_re;
  std::vector<double> K1_im;
  // Raw K0_e, K1_e for direct base-case convolution (E * (kBaseCase + 1)).
  std::vector<double> K0_raw;
  std::vector<double> K1_raw;
  // Post-CDQ spectra of a_s and b_s at full size M_full = next_pow2(2 * N)
  // (max linear convolution index is (N - 1) + N = 2*N - 1 < 2*N <= M_full).
  // S * M_full
  std::vector<double> A_full_r;
  std::vector<double> A_full_i;
  // S * M_full
  std::vector<double> B_full_r;
  std::vector<double> B_full_i;
  // M_full
  std::vector<double> g0r;
  std::vector<double> g0i;
  std::vector<double> g1r;
  std::vector<double> g1i;
  // Task / att / view buffers (length N for tasks, scalar per step for views).
  std::vector<double> task_c;             // NT * N
  std::vector<double> mid_sum_s;          // S * N (cached when needed)
  std::vector<unsigned char> mid_done_s;  // S
  std::vector<double> occ_buf;            // N + 1
  std::vector<double> tail_buf;           // N + 1
  std::vector<double> sched_d;            // Wt
  std::vector<double> raw_step;
  std::vector<double> pv_cur;
  std::vector<double> ls_cur;
  std::vector<double> ds_cur;
  std::vector<double> att_c;
  std::vector<double> strm_acc;
  std::vector<double> term_acc;
};

// Precomputed duration survival chains and CDQ exit kernel FFTs for density
// states whose exit hazards do not vary across individuals (sb == 0).
struct SharedDensityCache {
  int total_fft = 0;
  std::vector<unsigned char> state_ready;
  std::vector<double> dh_grid;
  std::vector<double> tot_grid;
  std::vector<double> em_grid;
  std::vector<double> tf_grid;
  std::vector<double> mf_grid;
  std::vector<double> U0;
  std::vector<double> U1;
  std::vector<double> half_surv;
  std::vector<double> half_tf;
  std::vector<double> K0_re;
  std::vector<double> K0_im;
  std::vector<double> K1_re;
  std::vector<double> K1_im;
  std::vector<double> K0_raw;
  std::vector<double> K1_raw;
};

template <class SolverT>
inline void build_shared_density_cache(const SolverT& s, const FftPlan& plan,
                                       SharedDensityCache& cache) {
  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const int N = s.N;
  const int Wt = s.Wt;
  const double h = s.h;
  const int M_cdq = next_pow2(std::max(N, 2));
  const int max_lg = ilog2(M_cdq);
  std::vector<int> level_off(max_lg + 1, 0);
  int total_fft = 0;
  for (int l = 1; l <= max_lg; ++l) {
    const int m = 1 << l;
    if (m > kBaseCase) {
      level_off[l] = total_fft;
      total_fft += m;
    }
  }
  cache.total_fft = total_fft;
  cache.state_ready.assign(S, 0);

  bool any = false;
  for (int i = 0; i < S; ++i) {
    const auto& sd = s.st[i];
    if (sd.empty || sd.scalar)
      continue;
    bool ok = true;
    for (int e : sd.exits) {
      if (!is_b_invariant_expr(s.exits[e].grid)) {
        ok = false;
        break;
      }
    }
    if (ok) {
      cache.state_ready[i] = 1;
      any = true;
    }
  }
  if (!any)
    return;

  cache.dh_grid.resize(static_cast<std::size_t>(E) * Wt);
  cache.tot_grid.resize(static_cast<std::size_t>(S) * Wt);
  cache.em_grid.resize(static_cast<std::size_t>(S) * Wt);
  cache.tf_grid.resize(static_cast<std::size_t>(S) * Wt);
  cache.mf_grid.resize(static_cast<std::size_t>(S) * Wt);
  cache.U0.resize(static_cast<std::size_t>(S) * (N + 1));
  cache.U1.resize(static_cast<std::size_t>(S) * (N + 1));
  cache.half_surv.resize(S);
  cache.half_tf.resize(S);
  cache.K0_re.resize(static_cast<std::size_t>(E) * std::max(1, total_fft));
  cache.K0_im.resize(static_cast<std::size_t>(E) * std::max(1, total_fft));
  cache.K1_re.resize(static_cast<std::size_t>(E) * std::max(1, total_fft));
  cache.K1_im.resize(static_cast<std::size_t>(E) * std::max(1, total_fft));
  cache.K0_raw.resize(static_cast<std::size_t>(E) * (kBaseCase + 1));
  cache.K1_raw.resize(static_cast<std::size_t>(E) * (kBaseCase + 1));

  std::vector<double> tmp_re(M_cdq);
  std::vector<double> tmp_im(M_cdq);
  auto idx_cell = [Wt](int k) -> int { return k < Wt ? k : (Wt - 1); };

  for (int i = 0; i < S; ++i) {
    if (!cache.state_ready[i])
      continue;
    const auto& sd = s.st[i];
    double* tot = cache.tot_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* em = cache.em_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* tf = cache.tf_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* mf = cache.mf_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* U0 = cache.U0.data() + static_cast<std::size_t>(i) * (N + 1);
    double* U1 = cache.U1.data() + static_cast<std::size_t>(i) * (N + 1);

    if (sd.exits.empty()) {
      for (int k = 0; k < Wt; ++k) {
        tot[k] = 0.0;
        em[k] = 0.0;
        tf[k] = 1.0;
        mf[k] = 1.0;
      }
      cache.half_surv[i] = 1.0;
      cache.half_tf[i] = 1.0;
      for (int j = 0; j <= N; ++j) {
        U0[j] = 1.0;
        U1[j] = 1.0;
      }
      continue;
    }

    for (int k = 0; k < Wt; ++k)
      tot[k] = 0.0;
    bool finite_ok = true;
    for (int e : sd.exits) {
      double* dh = cache.dh_grid.data() + static_cast<std::size_t>(e) * Wt;
      for (int k = 0; k < Wt; ++k) {
        const double raw = h * smkov::detail::eval_table_expr(s.exits[e].grid, 0, 0, k);
        if (!std::isfinite(raw)) {
          finite_ok = false;
          break;
        }
        const double v = clip_pos(raw);
        dh[k] = v;
        tot[k] += v;
      }
      if (!finite_ok)
        break;
    }
    if (!finite_ok) {
      cache.state_ready[i] = 0;
      continue;
    }
    for (int k = 0; k < Wt; ++k) {
      const double t = tot[k];
      em[k] = smkov::math::expm1(-t);
      tf[k] = transfer_factor(t);
      mf[k] = half_survival(t, em[k]);
    }
    const double ht = 0.5 * tot[0];
    cache.half_surv[i] = smkov::math::exp(-ht);
    cache.half_tf[i] = transfer_factor(ht);

    U0[0] = 1.0;
    for (int j = 0; j < N; ++j)
      U0[j + 1] = survive_em(U0[j], em[idx_cell(j)]);
    U1[0] = 0.0;
    U1[1] = 1.0;
    for (int j = 1; j < N; ++j)
      U1[j + 1] = survive_em(U1[j], em[idx_cell(j)]);

    for (int e : sd.exits) {
      const double* dh = cache.dh_grid.data() + static_cast<std::size_t>(e) * Wt;
      double* k0_raw = cache.K0_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      double* k1_raw = cache.K1_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      k0_raw[0] = 0.0;
      k1_raw[0] = 0.0;
      for (int d = 1; d <= kBaseCase && d <= N; ++d) {
        const int c0 = idx_cell(d - 1);
        const int c1 = idx_cell(d);
        k0_raw[d] = U0[d - 1] * (dh[c0] * tf[c0]);
        k1_raw[d] = U1[d] * (dh[c1] * tf[c1]);
      }
      for (int l = 1; l <= max_lg; ++l) {
        const int m = 1 << l;
        if (m <= kBaseCase)
          continue;
        const int off = level_off[l];
        double* k0r = cache.K0_re.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k0i = cache.K0_im.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k1r = cache.K1_re.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k1i = cache.K1_im.data() + static_cast<std::size_t>(e) * total_fft + off;
        tmp_re[0] = 0.0;
        tmp_im[0] = 0.0;
        const int lim = std::min(m, N);
        for (int d = 1; d < lim; ++d) {
          const int c0 = idx_cell(d - 1);
          const int c1 = idx_cell(d);
          tmp_re[d] = U0[d - 1] * (dh[c0] * tf[c0]);
          tmp_im[d] = U1[d] * (dh[c1] * tf[c1]);
        }
        for (int d = lim; d < m; ++d) {
          tmp_re[d] = 0.0;
          tmp_im[d] = 0.0;
        }
        plan.rfft2(tmp_re.data(), tmp_im.data(), m, k0r, k0i, k1r, k1i);
      }
    }
  }
}

struct NoopInterrupt {
  void operator()() const noexcept {}
};

template <class SolverT, class Interrupt = NoopInterrupt>
inline bool solve_individual(SolverT& s, int b, const FftPlan& plan, ThreadWork& w,
                             const SharedDensityCache* shared = nullptr,
                             Interrupt&& interrupt = {}) {
  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const int N = s.N;
  const int Wt = s.Wt;
  const int Kr = s.Kr;
  const int R = s.R;
  const int rec_every = s.rec_every;
  const int rec_mask = s.rec_mask;
  const double h = s.h;
  const std::size_t T_rec = static_cast<std::size_t>(R) + 1;
  const std::size_t B_sz = static_cast<std::size_t>(s.B);
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());

  const int M_cdq = next_pow2(std::max(N, 2));
  const int M_full = next_pow2(2 * N);

  // Build level offsets for CDQ kernel FFTs (sizes > kBaseCase up to M_cdq).
  const int max_lg = ilog2(M_cdq);
  w.level_off.assign(max_lg + 1, 0);
  int total_fft = 0;
  for (int l = 1; l <= max_lg; ++l) {
    const int m = 1 << l;
    if (m > kBaseCase) {
      w.level_off[l] = total_fft;
      total_fft += m;
    }
  }

  // Ensure buffers (no reallocation after first individual per thread).
  const auto ensure_sz = [](std::vector<double>& v, std::size_t n) {
    if (v.size() < n)
      v.resize(n);
  };
  ensure_sz(w.tmp_re, M_full);
  ensure_sz(w.tmp_im, M_full);
  ensure_sz(w.x0r, M_full);
  ensure_sz(w.x0i, M_full);
  ensure_sz(w.x1r, M_full);
  ensure_sz(w.x1i, M_full);
  ensure_sz(w.out_re, M_full);
  ensure_sz(w.out_im, M_full);
  ensure_sz(w.g0r, M_full);
  ensure_sz(w.g0i, M_full);
  ensure_sz(w.g1r, M_full);
  ensure_sz(w.g1i, M_full);

  w.a_s.assign(static_cast<std::size_t>(S) * N, 0.0);
  w.b_s.assign(static_cast<std::size_t>(S) * N, 0.0);
  w.exit_sum.assign(static_cast<std::size_t>(E) * N, 0.0);
  ensure_sz(w.surv_in, static_cast<std::size_t>(S) * N);
  ensure_sz(w.chained, static_cast<std::size_t>(E) * N);
  ensure_sz(w.pv_hist, static_cast<std::size_t>(S) * (N + 1));
  ensure_sz(w.pmid_hist, static_cast<std::size_t>(S) * N);
  ensure_sz(w.ph_hist, static_cast<std::size_t>(E) * N);
  ensure_sz(w.ptf_hist, static_cast<std::size_t>(S) * N);
  ensure_sz(w.ds_hist, static_cast<std::size_t>(S) * (N + 1));
  ensure_sz(w.sc_dh_hist, static_cast<std::size_t>(E) * N);
  ensure_sz(w.sc_tf_hist, static_cast<std::size_t>(S) * N);
  ensure_sz(w.sc_mf_hist, static_cast<std::size_t>(S) * N);

  auto state_is_shared = [&](int i) -> bool {
    return shared != nullptr && i < static_cast<int>(shared->state_ready.size()) &&
           shared->state_ready[i];
  };
  bool any_unshared_dens = false;
  for (int i = 0; i < S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar && !state_is_shared(i)) {
      any_unshared_dens = true;
      break;
    }
  }
  if (any_unshared_dens) {
    ensure_sz(w.dh_grid, static_cast<std::size_t>(E) * Wt);
    ensure_sz(w.tot_grid, static_cast<std::size_t>(S) * Wt);
    ensure_sz(w.em_grid, static_cast<std::size_t>(S) * Wt);
    ensure_sz(w.tf_grid, static_cast<std::size_t>(S) * Wt);
    ensure_sz(w.mf_grid, static_cast<std::size_t>(S) * Wt);
    ensure_sz(w.U0, static_cast<std::size_t>(S) * (N + 1));
    ensure_sz(w.U1, static_cast<std::size_t>(S) * (N + 1));
    ensure_sz(w.K0_re, static_cast<std::size_t>(E) * std::max(1, total_fft));
    ensure_sz(w.K0_im, static_cast<std::size_t>(E) * std::max(1, total_fft));
    ensure_sz(w.K1_re, static_cast<std::size_t>(E) * std::max(1, total_fft));
    ensure_sz(w.K1_im, static_cast<std::size_t>(E) * std::max(1, total_fft));
    ensure_sz(w.K0_raw, static_cast<std::size_t>(E) * (kBaseCase + 1));
    ensure_sz(w.K1_raw, static_cast<std::size_t>(E) * (kBaseCase + 1));
  }
  ensure_sz(w.half_surv, S);
  ensure_sz(w.half_tf, S);
  ensure_sz(w.A_full_r, static_cast<std::size_t>(S) * M_full);
  ensure_sz(w.A_full_i, static_cast<std::size_t>(S) * M_full);
  ensure_sz(w.B_full_r, static_cast<std::size_t>(S) * M_full);
  ensure_sz(w.B_full_i, static_cast<std::size_t>(S) * M_full);
  if (NT > 0)
    w.task_c.assign(static_cast<std::size_t>(NT) * N, 0.0);
  ensure_sz(w.mid_sum_s, static_cast<std::size_t>(S) * N);
  w.mid_done_s.assign(S, 0);
  ensure_sz(w.occ_buf, N + 1);
  ensure_sz(w.tail_buf, N + 1);
  ensure_sz(w.sched_d, Wt);
  ensure_sz(w.raw_step, S);
  ensure_sz(w.pv_cur, S);
  ensure_sz(w.ls_cur, S);
  ensure_sz(w.ds_cur, S);
  ensure_sz(w.att_c, std::max(1, NA));
  w.strm_acc.assign(std::max(1, s.n_stream), 0.0);
  w.term_acc.assign(std::max(1, s.n_terminal), 0.0);

  // Check initial values are finite (otherwise fall back for exact NaN/Inf).
  const double* pi = s.init0.data() + static_cast<std::size_t>(b) * S;
  for (int i = 0; i < S; ++i) {
    if (!std::isfinite(pi[i]))
      return false;
    w.pv_cur[i] = pi[i];
    w.ls_cur[i] = 0.0;
    w.ds_cur[i] = 0.0;
    w.pv_hist[static_cast<std::size_t>(i) * (N + 1) + 0] = pi[i];
    w.ds_hist[static_cast<std::size_t>(i) * (N + 1) + 0] = 0.0;
  }

  // 1. Precompute O(Wt) duration-dependent exit hazards, survival chains U0/U1,
  //    and exit transfer kernels K0_e / K1_e for density states.
  auto idx_cell = [Wt](int k) -> int { return k < Wt ? k : (Wt - 1); };
  std::vector<int> dens_states;
  std::vector<int> dens_exits;
  dens_states.reserve(S);
  dens_exits.reserve(E);

  // Read-only per-state / per-exit pointer tables avoid copying SharedDensityCache
  // spectra into per-thread buffers when density states are individual-invariant.
  std::vector<const double*> tf_ptr(static_cast<std::size_t>(S), nullptr);
  std::vector<const double*> mf_ptr(static_cast<std::size_t>(S), nullptr);
  std::vector<const double*> u0_ptr(static_cast<std::size_t>(S), nullptr);
  std::vector<const double*> u1_ptr(static_cast<std::size_t>(S), nullptr);
  std::vector<const double*> dh_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k0_raw_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k1_raw_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k0_re_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k0_im_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k1_re_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);
  std::vector<const double*> k1_im_ptr(static_cast<std::size_t>(std::max(1, E)), nullptr);

  for (int i = 0; i < S; ++i) {
    const auto& sd = s.st[i];
    if (sd.empty || sd.scalar)
      continue;
    dens_states.push_back(i);

    if (state_is_shared(i)) {
      tf_ptr[i] = shared->tf_grid.data() + static_cast<std::size_t>(i) * Wt;
      mf_ptr[i] = shared->mf_grid.data() + static_cast<std::size_t>(i) * Wt;
      u0_ptr[i] = shared->U0.data() + static_cast<std::size_t>(i) * (N + 1);
      u1_ptr[i] = shared->U1.data() + static_cast<std::size_t>(i) * (N + 1);
      w.half_surv[i] = shared->half_surv[i];
      w.half_tf[i] = shared->half_tf[i];
      for (int e : sd.exits) {
        dens_exits.push_back(e);
        dh_ptr[e] = shared->dh_grid.data() + static_cast<std::size_t>(e) * Wt;
        k0_raw_ptr[e] = shared->K0_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
        k1_raw_ptr[e] = shared->K1_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
        if (total_fft > 0) {
          const std::size_t eo = static_cast<std::size_t>(e) * total_fft;
          k0_re_ptr[e] = shared->K0_re.data() + eo;
          k0_im_ptr[e] = shared->K0_im.data() + eo;
          k1_re_ptr[e] = shared->K1_re.data() + eo;
          k1_im_ptr[e] = shared->K1_im.data() + eo;
        }
      }
      continue;
    }

    double* tot = w.tot_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* em = w.em_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* tf = w.tf_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* mf = w.mf_grid.data() + static_cast<std::size_t>(i) * Wt;
    double* U0 = w.U0.data() + static_cast<std::size_t>(i) * (N + 1);
    double* U1 = w.U1.data() + static_cast<std::size_t>(i) * (N + 1);
    tf_ptr[i] = tf;
    mf_ptr[i] = mf;
    u0_ptr[i] = U0;
    u1_ptr[i] = U1;
    for (int e : sd.exits) {
      dh_ptr[e] = w.dh_grid.data() + static_cast<std::size_t>(e) * Wt;
      k0_raw_ptr[e] = w.K0_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      k1_raw_ptr[e] = w.K1_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      if (total_fft > 0) {
        const std::size_t eo = static_cast<std::size_t>(e) * total_fft;
        k0_re_ptr[e] = w.K0_re.data() + eo;
        k0_im_ptr[e] = w.K0_im.data() + eo;
        k1_re_ptr[e] = w.K1_re.data() + eo;
        k1_im_ptr[e] = w.K1_im.data() + eo;
      }
    }

    if (sd.exits.empty()) {
      for (int k = 0; k < Wt; ++k) {
        tot[k] = 0.0;
        em[k] = 0.0;
        tf[k] = 1.0;
        mf[k] = 1.0;
      }
      w.half_surv[i] = 1.0;
      w.half_tf[i] = 1.0;
      for (int j = 0; j <= N; ++j) {
        U0[j] = 1.0;
        U1[j] = 1.0;
      }
      continue;
    }

    for (int k = 0; k < Wt; ++k)
      tot[k] = 0.0;
    for (int e : sd.exits) {
      dens_exits.push_back(e);
      double* dh = w.dh_grid.data() + static_cast<std::size_t>(e) * Wt;
      for (int k = 0; k < Wt; ++k) {
        const double raw = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, 0, k);
        if (!std::isfinite(raw))
          return false;
        const double v = clip_pos(raw);
        dh[k] = v;
        tot[k] += v;
      }
    }
    for (int k = 0; k < Wt; ++k) {
      const double t = tot[k];
      em[k] = smkov::math::expm1(-t);
      tf[k] = transfer_factor(t);
      mf[k] = half_survival(t, em[k]);
    }
    const double ht = 0.5 * tot[0];
    w.half_surv[i] = smkov::math::exp(-ht);
    w.half_tf[i] = transfer_factor(ht);

    // Survival chains: U0[j] starts at cell 0, U1[j] starts at cell 1 (j >= 1).
    U0[0] = 1.0;
    for (int j = 0; j < N; ++j) {
      U0[j + 1] = survive_em(U0[j], em[idx_cell(j)]);
    }
    U1[0] = 0.0;
    U1[1] = 1.0;
    for (int j = 1; j < N; ++j) {
      U1[j + 1] = survive_em(U1[j], em[idx_cell(j)]);
    }

    // Precompute exit kernel FFTs for every CDQ level m > kBaseCase and raw
    // lags 1..kBaseCase for the direct base case.
    for (int e : sd.exits) {
      const double* dh = w.dh_grid.data() + static_cast<std::size_t>(e) * Wt;
      double* k0_raw = w.K0_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      double* k1_raw = w.K1_raw.data() + static_cast<std::size_t>(e) * (kBaseCase + 1);
      k0_raw[0] = 0.0;
      k1_raw[0] = 0.0;
      for (int d = 1; d <= kBaseCase && d <= N; ++d) {
        const int c0 = idx_cell(d - 1);
        const int c1 = idx_cell(d);
        k0_raw[d] = U0[d - 1] * (dh[c0] * tf[c0]);
        k1_raw[d] = U1[d] * (dh[c1] * tf[c1]);
      }
      for (int l = 1; l <= max_lg; ++l) {
        const int m = 1 << l;
        if (m <= kBaseCase)
          continue;
        const int off = w.level_off[l];
        double* k0r = w.K0_re.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k0i = w.K0_im.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k1r = w.K1_re.data() + static_cast<std::size_t>(e) * total_fft + off;
        double* k1i = w.K1_im.data() + static_cast<std::size_t>(e) * total_fft + off;
        w.tmp_re[0] = 0.0;
        w.tmp_im[0] = 0.0;
        const int lim = std::min(m, N);
        for (int d = 1; d < lim; ++d) {
          const int c0 = idx_cell(d - 1);
          const int c1 = idx_cell(d);
          w.tmp_re[d] = U0[d - 1] * (dh[c0] * tf[c0]);
          w.tmp_im[d] = U1[d] * (dh[c1] * tf[c1]);
        }
        for (int d = lim; d < m; ++d) {
          w.tmp_re[d] = 0.0;
          w.tmp_im[d] = 0.0;
        }
        plan.rfft2(w.tmp_re.data(), w.tmp_im.data(), m, k0r, k0i, k1r, k1i);
      }
    }
  }

  // 2. Precompute O(N) point-mass trajectories (independent of density states!).
  for (int i = 0; i < S; ++i) {
    const auto& sd = s.st[i];
    if (!sd.has_point)
      continue;
    double* pvh = w.pv_hist.data() + static_cast<std::size_t>(i) * (N + 1);
    double* pmidh = w.pmid_hist.data() + static_cast<std::size_t>(i) * N;
    double* ptfh = w.ptf_hist.data() + static_cast<std::size_t>(i) * N;
    double pv = pi[i];
    double ls = 0.0;
    pvh[0] = pv;
    for (int n = 0; n < N; ++n) {
      double ptot = 0.0;
      for (int e : sd.exits) {
        const double raw = h * smkov::detail::eval_table_expr(s.exits[e].point, b, n, 0);
        if (!std::isfinite(raw))
          return false;
        const double ph = clip_pos(raw);
        w.ph_hist[static_cast<std::size_t>(e) * N + n] = ph;
        ptot += ph;
      }
      ptfh[n] = transfer_factor(ptot);
      pmidh[n] = pi[i] * smkov::math::exp(ls - 0.5 * ptot);
      ls -= ptot;
      pv = pi[i] * smkov::math::exp(ls);
      pvh[n + 1] = pv;
    }
  }

  // Precompute scalar state exit hazards (may depend on n).
  for (int i = 0; i < S; ++i) {
    const auto& sd = s.st[i];
    if (sd.empty || !sd.scalar)
      continue;
    double* stf = w.sc_tf_hist.data() + static_cast<std::size_t>(i) * N;
    double* smf = w.sc_mf_hist.data() + static_cast<std::size_t>(i) * N;
    for (int n = 0; n < N; ++n) {
      double tot = 0.0;
      for (int e : sd.exits) {
        const double raw = h * smkov::detail::eval_table_expr(s.exits[e].grid, b, n, 0);
        if (!std::isfinite(raw))
          return false;
        const double v = clip_pos(raw);
        w.sc_dh_hist[static_cast<std::size_t>(e) * N + n] = v;
        tot += v;
      }
      const double em = smkov::math::expm1(-tot);
      stf[n] = transfer_factor(tot);
      smf[n] = half_survival(tot, em);
    }
  }

  // 3. Relaxed / CDQ divide-and-conquer over n in [0, N).
  //    Computes exact a_s[0..N-1], b_s[0..N-1], exit_sum[e][0..N-1],
  //    surv_in[s][0..N-1], chained[e][0..N-1], and scalar ds_hist[s][0..N].
  auto solve_step = [&](int n) {
    for (int i = 0; i < S; ++i)
      w.raw_step[i] = 0.0;
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.exits.empty())
        continue;
      if (!sd.empty && !sd.scalar) {
        for (int e : sd.exits) {
          w.raw_step[s.exits[e].target] += w.exit_sum[static_cast<std::size_t>(e) * N + n];
        }
      } else if (!sd.empty && sd.scalar) {
        const double ds = w.ds_cur[i];
        const double tf = w.sc_tf_hist[static_cast<std::size_t>(i) * N + n];
        for (int e : sd.exits) {
          const double acc = ds * (w.sc_dh_hist[static_cast<std::size_t>(e) * N + n] * tf);
          w.exit_sum[static_cast<std::size_t>(e) * N + n] = acc;
          w.raw_step[s.exits[e].target] += acc;
        }
      }
      if (sd.has_point) {
        const double pv = w.pv_hist[static_cast<std::size_t>(i) * (N + 1) + n];
        const double ptf = w.ptf_hist[static_cast<std::size_t>(i) * N + n];
        for (int e : sd.exits) {
          const double ph = w.ph_hist[static_cast<std::size_t>(e) * N + n];
          w.raw_step[s.exits[e].target] += pv * ph * ptf;
        }
      }
    }

    for (int i = 0; i < S; ++i) {
      w.surv_in[static_cast<std::size_t>(i) * N + n] = 0.0;
      w.a_s[static_cast<std::size_t>(i) * N + n] = 0.0;
      w.b_s[static_cast<std::size_t>(i) * N + n] = 0.0;
    }
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      const double inflow = w.raw_step[i];
      if (sd.incoming) {
        if (!sd.exits.empty()) {
          double hs;
          double htf;
          if (!sd.scalar) {
            hs = w.half_surv[i];
            htf = w.half_tf[i];
          } else {
            double tot = 0.0;
            for (int e : sd.exits)
              tot += w.sc_dh_hist[static_cast<std::size_t>(e) * N + n];
            const double ht = 0.5 * tot;
            hs = smkov::math::exp(-ht);
            htf = transfer_factor(ht);
          }
          const double survived = inflow * hs;
          w.surv_in[static_cast<std::size_t>(i) * N + n] += survived;
          const double zero = 0.5 * survived;
          w.a_s[static_cast<std::size_t>(i) * N + n] += zero;
          w.b_s[static_cast<std::size_t>(i) * N + n] += survived - zero;
          for (int e : sd.exits) {
            const double dh0 =
                sd.scalar ? w.sc_dh_hist[static_cast<std::size_t>(e) * N + n] : dh_ptr[e][0];
            const double ch = inflow * (0.5 * dh0) * htf;
            w.a_s[static_cast<std::size_t>(s.exits[e].target) * N + n] += ch;
            w.chained[static_cast<std::size_t>(e) * N + n] = ch;
          }
        } else {
          w.surv_in[static_cast<std::size_t>(i) * N + n] += inflow;
          const double zero = 0.5 * inflow;
          w.a_s[static_cast<std::size_t>(i) * N + n] += zero;
          w.b_s[static_cast<std::size_t>(i) * N + n] += inflow - zero;
        }
      } else {
        for (int e : sd.exits)
          w.chained[static_cast<std::size_t>(e) * N + n] = 0.0;
      }
    }

    // Advance scalar states directly.
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      if (sd.empty || !sd.scalar)
        continue;
      double surv = w.ds_cur[i];
      if (!sd.exits.empty()) {
        double tot = 0.0;
        for (int e : sd.exits)
          tot += w.sc_dh_hist[static_cast<std::size_t>(e) * N + n];
        surv = survive_em(surv, smkov::math::expm1(-tot));
      }
      const double nxt = surv + w.a_s[static_cast<std::size_t>(i) * N + n] +
                         w.b_s[static_cast<std::size_t>(i) * N + n];
      w.ds_cur[i] = nxt;
      w.ds_hist[static_cast<std::size_t>(i) * (N + 1) + n + 1] = nxt;
    }
  };

  auto cdq = [&](auto&& self, int l, int r) -> void {
    const int len = r - l;
    if (len <= kBaseCase) {
      for (int n = l; n < r; ++n) {
        if (n > l) {
          for (int i : dens_states) {
            const auto& sd = s.st[i];
            if (sd.exits.empty())
              continue;
            const double* as = w.a_s.data() + static_cast<std::size_t>(i) * N;
            const double* bs = w.b_s.data() + static_cast<std::size_t>(i) * N;
            for (int e : sd.exits) {
              const double* k0 = k0_raw_ptr[e];
              const double* k1 = k1_raw_ptr[e];
              double acc = 0.0;
              for (int m = l; m < n; ++m) {
                const int d = n - m;
                acc += as[m] * k0[d] + bs[m] * k1[d];
              }
              w.exit_sum[static_cast<std::size_t>(e) * N + n] += acc;
            }
          }
        }
        solve_step(n);
      }
      return;
    }

    if (len >= 4096) {
      interrupt();
    }
    const int mid = l + (len >> 1);
    self(self, l, mid);
    if (len >= 4096) {
      interrupt();
    }

    // Transfer [l, mid) -> [mid, r) via circular FFT of size M = next_pow2(len).
    // For p in [0, mid - l) and q in [mid - l, len), d = q - p is in [1, len - 1] < M,
    // so circular convolution of size M has zero wrap-around on [mid - l, len).
    const int m = next_pow2(len);
    const int lg = ilog2(m);
    const int off = w.level_off[lg];
    const int left_len = mid - l;
    const int right_len = r - mid;

    for (int i : dens_states) {
      const auto& sd = s.st[i];
      if (sd.exits.empty())
        continue;
      const double* as = w.a_s.data() + static_cast<std::size_t>(i) * N + l;
      const double* bs = w.b_s.data() + static_cast<std::size_t>(i) * N + l;
      for (int p = 0; p < left_len; ++p) {
        w.tmp_re[p] = as[p];
        w.tmp_im[p] = bs[p];
      }
      for (int p = left_len; p < m; ++p) {
        w.tmp_re[p] = 0.0;
        w.tmp_im[p] = 0.0;
      }
      plan.rfft2(w.tmp_re.data(), w.tmp_im.data(), m, w.x0r.data(), w.x0i.data(), w.x1r.data(),
                 w.x1i.data());

      // Pack pairs of exits into one complex inverse FFT (real + i*imag).
      const int ne = static_cast<int>(sd.exits.size());
      for (int ei = 0; ei < ne; ei += 2) {
        const int e0 = sd.exits[ei];
        const double* k0r0 = k0_re_ptr[e0] + off;
        const double* k0i0 = k0_im_ptr[e0] + off;
        const double* k1r0 = k1_re_ptr[e0] + off;
        const double* k1i0 = k1_im_ptr[e0] + off;
        if (ei + 1 < ne) {
          const int e1 = sd.exits[ei + 1];
          const double* k0r1 = k0_re_ptr[e1] + off;
          const double* k0i1 = k0_im_ptr[e1] + off;
          const double* k1r1 = k1_re_ptr[e1] + off;
          const double* k1i1 = k1_im_ptr[e1] + off;
          for (int k = 0; k < m; ++k) {
            const double a0r = w.x0r[k];
            const double a0i = w.x0i[k];
            const double b0r = w.x1r[k];
            const double b0i = w.x1i[k];
            const double r0 = (a0r * k0r0[k] - a0i * k0i0[k]) + (b0r * k1r0[k] - b0i * k1i0[k]);
            const double i0 = (a0r * k0i0[k] + a0i * k0r0[k]) + (b0r * k1i0[k] + b0i * k1r0[k]);
            const double r1 = (a0r * k0r1[k] - a0i * k0i1[k]) + (b0r * k1r1[k] - b0i * k1i1[k]);
            const double i1 = (a0r * k0i1[k] + a0i * k0r1[k]) + (b0r * k1i1[k] + b0i * k1r1[k]);
            // Z = Y0 + i*Y1
            w.out_re[k] = r0 - i1;
            w.out_im[k] = i0 + r1;
          }
          plan.transform(w.out_re.data(), w.out_im.data(), m, true);
          double* es0 = w.exit_sum.data() + static_cast<std::size_t>(e0) * N + mid;
          double* es1 = w.exit_sum.data() + static_cast<std::size_t>(e1) * N + mid;
          for (int q = 0; q < right_len; ++q) {
            es0[q] += w.out_re[left_len + q];
            es1[q] += w.out_im[left_len + q];
          }
        } else {
          for (int k = 0; k < m; ++k) {
            const double a0r = w.x0r[k];
            const double a0i = w.x0i[k];
            const double b0r = w.x1r[k];
            const double b0i = w.x1i[k];
            w.out_re[k] = (a0r * k0r0[k] - a0i * k0i0[k]) + (b0r * k1r0[k] - b0i * k1i0[k]);
            w.out_im[k] = (a0r * k0i0[k] + a0i * k0r0[k]) + (b0r * k1i0[k] + b0i * k1r0[k]);
          }
          plan.transform(w.out_re.data(), w.out_im.data(), m, true);
          double* es0 = w.exit_sum.data() + static_cast<std::size_t>(e0) * N + mid;
          for (int q = 0; q < right_len; ++q) {
            es0[q] += w.out_re[left_len + q];
          }
        }
      }
    }

    self(self, mid, r);
  };

  interrupt();
  cdq(cdq, 0, N);
  interrupt();

  // 4. Transform full-length a_s and b_s once per density state (used for
  //    recorded occupancies/tails and post-CDQ separable cashflow convolutions).
  const bool need_full_fft = (rec_mask & (1 | 2 | 8)) != 0 || NT > 0;
  if (need_full_fft) {
    for (int i : dens_states) {
      const double* as = w.a_s.data() + static_cast<std::size_t>(i) * N;
      const double* bs = w.b_s.data() + static_cast<std::size_t>(i) * N;
      for (int n = 0; n < N; ++n) {
        w.tmp_re[n] = as[n];
        w.tmp_im[n] = bs[n];
      }
      for (int n = N; n < M_full; ++n) {
        w.tmp_re[n] = 0.0;
        w.tmp_im[n] = 0.0;
      }
      plan.rfft2(w.tmp_re.data(), w.tmp_im.data(), M_full,
                 w.A_full_r.data() + static_cast<std::size_t>(i) * M_full,
                 w.A_full_i.data() + static_cast<std::size_t>(i) * M_full,
                 w.B_full_r.data() + static_cast<std::size_t>(i) * M_full,
                 w.B_full_i.data() + static_cast<std::size_t>(i) * M_full);
    }
  }

  // Helper: linear convolution (a_s * g0 + b_s * g1)[0..out_len-1] via M_full FFT.
  auto convolve_full = [&](int st_idx, const double* g0, const double* g1, int g_len, double* dst,
                           int out_len) {
    for (int d = 0; d < g_len; ++d) {
      w.tmp_re[d] = g0[d];
      w.tmp_im[d] = g1[d];
    }
    for (int d = g_len; d < M_full; ++d) {
      w.tmp_re[d] = 0.0;
      w.tmp_im[d] = 0.0;
    }
    plan.rfft2(w.tmp_re.data(), w.tmp_im.data(), M_full, w.g0r.data(), w.g0i.data(), w.g1r.data(),
               w.g1i.data());
    const double* ar = w.A_full_r.data() + static_cast<std::size_t>(st_idx) * M_full;
    const double* ai = w.A_full_i.data() + static_cast<std::size_t>(st_idx) * M_full;
    const double* br = w.B_full_r.data() + static_cast<std::size_t>(st_idx) * M_full;
    const double* bi = w.B_full_i.data() + static_cast<std::size_t>(st_idx) * M_full;
    for (int k = 0; k < M_full; ++k) {
      w.out_re[k] = (ar[k] * w.g0r[k] - ai[k] * w.g0i[k]) + (br[k] * w.g1r[k] - bi[k] * w.g1i[k]);
      w.out_im[k] = (ar[k] * w.g0i[k] + ai[k] * w.g0r[k]) + (br[k] * w.g1i[k] + bi[k] * w.g1r[k]);
    }
    plan.transform(w.out_re.data(), w.out_im.data(), M_full, true);
    for (int n = 0; n < out_len; ++n)
      dst[n] = w.out_re[n];
  };

  // 5. Write recorded probabilities (t = 0, rec_every, ..., N).
  if (rec_mask != 0) {
    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      const std::size_t base = T_rec * (static_cast<std::size_t>(b) + B_sz * i);
      const double* pvh = w.pv_hist.data() + static_cast<std::size_t>(i) * (N + 1);
      if (sd.empty) {
        for (int r = 0; r <= R; ++r) {
          const int t = r * rec_every;
          const double pv = sd.has_point ? pvh[t] : 0.0;
          if (rec_mask & 1)
            s.rec_ptr[0][base + r] = pv;
          if (rec_mask & 2)
            s.rec_ptr[1][base + r] = 0.0;
          if (rec_mask & 4)
            s.rec_ptr[2][base + r] = pvh[t];
          if (rec_mask & 8)
            s.rec_ptr[3][base + r] = 0.0;
        }
      } else if (sd.scalar) {
        const double* dsh = w.ds_hist.data() + static_cast<std::size_t>(i) * (N + 1);
        for (int r = 0; r <= R; ++r) {
          const int t = r * rec_every;
          const double d = dsh[t];
          if (rec_mask & 1)
            s.rec_ptr[0][base + r] = d + (sd.has_point ? pvh[t] : 0.0);
          if (rec_mask & 2)
            s.rec_ptr[1][base + r] = d;
          if (rec_mask & 4)
            s.rec_ptr[2][base + r] = pvh[t];
          if (rec_mask & 8)
            s.rec_ptr[3][base + r] = 0.0;
        }
      } else {
        const double* U0 = u0_ptr[i];
        const double* U1 = u1_ptr[i];
        if (rec_mask & (1 | 2)) {
          w.x0r[0] = 0.0;
          w.x1r[0] = 0.0;
          for (int d = 1; d <= N; ++d) {
            w.x0r[d] = U0[d - 1];
            w.x1r[d] = U1[d];
          }
          convolve_full(i, w.x0r.data(), w.x1r.data(), N + 1, w.occ_buf.data(), N + 1);
          w.occ_buf[0] = 0.0;
        }
        if ((rec_mask & 8) && s.has_tail) {
          w.x0r[0] = 0.0;
          w.x1r[0] = 0.0;
          for (int d = 1; d <= N; ++d) {
            w.x0r[d] = (d - 1 >= Kr) ? U0[d - 1] : 0.0;
            w.x1r[d] = (d >= Kr) ? U1[d] : 0.0;
          }
          convolve_full(i, w.x0r.data(), w.x1r.data(), N + 1, w.tail_buf.data(), N + 1);
          w.tail_buf[0] = 0.0;
        }
        for (int r = 0; r <= R; ++r) {
          const int t = r * rec_every;
          const double d = (rec_mask & (1 | 2)) ? w.occ_buf[t] : 0.0;
          if (rec_mask & 1)
            s.rec_ptr[0][base + r] = d + (sd.has_point ? pvh[t] : 0.0);
          if (rec_mask & 2)
            s.rec_ptr[1][base + r] = d;
          if (rec_mask & 4)
            s.rec_ptr[2][base + r] = pvh[t];
          if (rec_mask & 8)
            s.rec_ptr[3][base + r] = s.has_tail ? w.tail_buf[t] : 0.0;
        }
      }
    }
  }

  // 6. Cashflows (tasks -> attachments -> views).
  if (NT > 0) {
    for (int ti = 0; ti < NT; ++ti) {
      const auto& t = s.tasks[ti];
      const int st_idx = t.state;
      const auto& sd = s.st[st_idx];
      double* tc = w.task_c.data() + static_cast<std::size_t>(ti) * N;
      const double* pvh = w.pv_hist.data() + static_cast<std::size_t>(st_idx) * (N + 1);
      const double* pmidh = w.pmid_hist.data() + static_cast<std::size_t>(st_idx) * N;
      const double* ptfh = w.ptf_hist.data() + static_cast<std::size_t>(st_idx) * N;
      const double* sin_h = w.surv_in.data() + static_cast<std::size_t>(st_idx) * N;

      if (sd.empty) {
        if (sd.has_point) {
          if (t.kind == model::STATE_RATE) {
            for (int n = 0; n < N; ++n)
              tc[n] = h * pmidh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
          } else if (t.kind == model::TRANSITION_LUMP) {
            const double* phh = w.ph_hist.data() + static_cast<std::size_t>(t.exit) * N;
            for (int n = 0; n < N; ++n)
              tc[n] = pvh[n] * phh[n] * ptfh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
          } else if (t.kind == model::SCHEDULED_EVENT) {
            const int ev = t.ev_idx[b];
            if (ev >= 0 && ev < N)
              tc[ev] = pvh[ev] * smkov::detail::eval_table_expr(t.point, b, ev, 0);
          } else {  // DURATION
            const int tr = t.dur_trig[b];
            if (tr >= 0 && tr < N)
              tc[tr] = pvh[tr] * smkov::detail::eval_table_expr(t.value, b, tr, 0);
          }
        }
        continue;
      }

      if (sd.scalar) {
        const double* dsh = w.ds_hist.data() + static_cast<std::size_t>(st_idx) * (N + 1);
        const double* smf = w.sc_mf_hist.data() + static_cast<std::size_t>(st_idx) * N;
        if (t.kind == model::STATE_RATE) {
          for (int n = 0; n < N; ++n) {
            const double m = sd.exits.empty() ? dsh[n] : (dsh[n] * smf[n]);
            double c = h * m * smkov::detail::eval_table_expr(t.grid, b, n, 0);
            if (sd.has_point)
              c += h * pmidh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
            if (sd.incoming)
              c += 0.5 * h * sin_h[n] * smkov::detail::eval_table_expr(t.inflow, b, n, 0);
            tc[n] = c;
          }
        } else if (t.kind == model::TRANSITION_LUMP) {
          const int e = t.exit;
          const double* es = w.exit_sum.data() + static_cast<std::size_t>(e) * N;
          const double* phh = w.ph_hist.data() + static_cast<std::size_t>(e) * N;
          const double* chh = w.chained.data() + static_cast<std::size_t>(e) * N;
          for (int n = 0; n < N; ++n) {
            double c = es[n] * smkov::detail::eval_table_expr(t.grid, b, n, 0);
            if (sd.has_point)
              c += pvh[n] * phh[n] * ptfh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
            if (sd.incoming)
              c += chh[n] * smkov::detail::eval_table_expr(t.chain, b, n, 0);
            tc[n] = c;
          }
        } else if (t.kind == model::SCHEDULED_EVENT) {
          const int ev = t.ev_idx[b];
          if (ev >= 0 && ev < N) {
            double c = dsh[ev] * smkov::detail::eval_table_expr(t.grid, b, ev, 0);
            if (sd.has_point)
              c += pvh[ev] * smkov::detail::eval_table_expr(t.point, b, ev, 0);
            tc[ev] = c;
          }
        } else {  // DURATION
          const int cell = t.dur_cell[b];
          const int tr = t.dur_trig[b];
          for (int n = 0; n < N; ++n) {
            const bool don = (cell == 0);
            const bool pon = sd.has_point && tr == n;
            if (don || pon) {
              const double pay = smkov::detail::eval_table_expr(t.value, b, n, 0);
              double c = 0.0;
              if (don)
                c += dsh[n] * pay;
              if (pon)
                c += pvh[n] * pay;
              tc[n] = c;
            }
          }
        }
        continue;
      }

      // Density state tasks.
      const double* U0 = u0_ptr[st_idx];
      const double* U1 = u1_ptr[st_idx];
      const double* mf = mf_ptr[st_idx];

      if (t.kind == model::STATE_RATE) {
        if (t.grid_kconst) {
          if (!w.mid_done_s[st_idx]) {
            w.x0r[0] = 0.0;
            w.x1r[0] = 0.0;
            for (int d = 1; d < N; ++d) {
              w.x0r[d] = U0[d - 1] * mf[idx_cell(d - 1)];
              w.x1r[d] = U1[d] * mf[idx_cell(d)];
            }
            convolve_full(st_idx, w.x0r.data(), w.x1r.data(), N,
                          w.mid_sum_s.data() + static_cast<std::size_t>(st_idx) * N, N);
            w.mid_done_s[st_idx] = 1;
          }
          const double* ms = w.mid_sum_s.data() + static_cast<std::size_t>(st_idx) * N;
          for (int n = 0; n < N; ++n) {
            tc[n] = h * ms[n] * smkov::detail::eval_table_expr(t.grid, b, n, 0);
          }
        } else {
          for (const auto& term : t.grid.terms) {
            w.x0r[0] = 0.0;
            w.x1r[0] = 0.0;
            for (int d = 1; d < N; ++d) {
              const int c0 = idx_cell(d - 1);
              const int c1 = idx_cell(d);
              w.x0r[d] = U0[d - 1] * mf[c0] * eval_term_dur(term, b, c0);
              w.x1r[d] = U1[d] * mf[c1] * eval_term_dur(term, b, c1);
            }
            convolve_full(st_idx, w.x0r.data(), w.x1r.data(), N, w.occ_buf.data(), N);
            for (int n = 0; n < N; ++n) {
              tc[n] += h * w.occ_buf[n] * eval_term_time(term, b, n);
            }
          }
        }
        if (sd.has_point) {
          for (int n = 0; n < N; ++n)
            tc[n] += h * pmidh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
        }
        if (sd.incoming) {
          for (int n = 0; n < N; ++n)
            tc[n] += 0.5 * h * sin_h[n] * smkov::detail::eval_table_expr(t.inflow, b, n, 0);
        }
      } else if (t.kind == model::TRANSITION_LUMP) {
        const int e = t.exit;
        const double* es = w.exit_sum.data() + static_cast<std::size_t>(e) * N;
        const double* phh = w.ph_hist.data() + static_cast<std::size_t>(e) * N;
        const double* chh = w.chained.data() + static_cast<std::size_t>(e) * N;
        if (t.grid_kconst) {
          for (int n = 0; n < N; ++n)
            tc[n] = es[n] * smkov::detail::eval_table_expr(t.grid, b, n, 0);
        } else {
          const double* dh = dh_ptr[e];
          const double* tf = tf_ptr[st_idx];
          for (const auto& term : t.grid.terms) {
            w.x0r[0] = 0.0;
            w.x1r[0] = 0.0;
            for (int d = 1; d < N; ++d) {
              const int c0 = idx_cell(d - 1);
              const int c1 = idx_cell(d);
              w.x0r[d] = U0[d - 1] * (dh[c0] * tf[c0]) * eval_term_dur(term, b, c0);
              w.x1r[d] = U1[d] * (dh[c1] * tf[c1]) * eval_term_dur(term, b, c1);
            }
            convolve_full(st_idx, w.x0r.data(), w.x1r.data(), N, w.occ_buf.data(), N);
            for (int n = 0; n < N; ++n) {
              tc[n] += w.occ_buf[n] * eval_term_time(term, b, n);
            }
          }
        }
        if (sd.has_point) {
          for (int n = 0; n < N; ++n)
            tc[n] += pvh[n] * phh[n] * ptfh[n] * smkov::detail::eval_table_expr(t.point, b, n, 0);
        }
        if (sd.incoming) {
          for (int n = 0; n < N; ++n)
            tc[n] += chh[n] * smkov::detail::eval_table_expr(t.chain, b, n, 0);
        }
      } else if (t.kind == model::SCHEDULED_EVENT) {
        const int ev = t.ev_idx[b];
        if (ev >= 0 && ev < N) {
          std::fill_n(w.sched_d.data(), Wt, 0.0);
          const double* as = w.a_s.data() + static_cast<std::size_t>(st_idx) * N;
          const double* bs = w.b_s.data() + static_cast<std::size_t>(st_idx) * N;
          for (int m = 0; m < ev; ++m) {
            const int d = ev - m;
            w.sched_d[idx_cell(d - 1)] += as[m] * U0[d - 1];
            w.sched_d[idx_cell(d)] += bs[m] * U1[d];
          }
          double acc = 0.0;
          for (int k = 0; k < Wt; ++k) {
            if (w.sched_d[k] != 0.0)
              acc += w.sched_d[k] * smkov::detail::eval_table_expr(t.grid, b, ev, k);
          }
          if (sd.has_point)
            acc += pvh[ev] * smkov::detail::eval_table_expr(t.point, b, ev, 0);
          tc[ev] = acc;
        }
      } else {  // DURATION on non-absorbing cell (cell < Wt - 1)
        const int cell = t.dur_cell[b];
        const int tr = t.dur_trig[b];
        const double* as = w.a_s.data() + static_cast<std::size_t>(st_idx) * N;
        const double* bs = w.b_s.data() + static_cast<std::size_t>(st_idx) * N;
        for (int n = 0; n < N; ++n) {
          double dmass = 0.0;
          if (cell >= 0 && cell < Wt - 1) {
            if (n - 1 - cell >= 0)
              dmass += as[n - 1 - cell] * U0[cell];
            if (cell >= 1 && n - cell >= 0)
              dmass += bs[n - cell] * U1[cell];
          }
          const bool pon = sd.has_point && tr == n;
          if (dmass != 0.0 || pon) {
            const double pay = smkov::detail::eval_table_expr(t.value, b, n, 0);
            tc[n] = dmass * pay + (pon ? pvh[n] * pay : 0.0);
          }
        }
      }
    }

    // Fold attachments into views (streamed & terminal).
    int step_in_rec = 0;
    int rec_idx = 0;
    for (int n = 0; n < N; ++n) {
      smkov::detail::fold_views(
          s, [&](int task) { return w.task_c[static_cast<std::size_t>(task) * N + n]; },
          [&](const auto& weight) { return smkov::detail::eval_table_expr(weight, b, n); },
          w.att_c.data(), w.strm_acc.data(), w.term_acc.data());
      if (s.n_stream > 0 && ++step_in_rec == rec_every) {
        step_in_rec = 0;
        double* dst =
            s.stream_rec.data() + (static_cast<std::size_t>(b) * R + rec_idx) * s.n_stream;
        for (int j = 0; j < s.n_stream; ++j) {
          dst[j] = w.strm_acc[j];
          w.strm_acc[j] = 0.0;
        }
        ++rec_idx;
      }
    }
    if (s.n_terminal > 0) {
      double* te = s.terminal.data() + static_cast<std::size_t>(b) * s.n_terminal;
      for (int j = 0; j < s.n_terminal; ++j)
        te[j] = w.term_acc[j];
    }
  }

  return true;
}

}  // namespace detail
}  // namespace fft_volterra
}  // namespace smkov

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

namespace smkov {
namespace fft_volterra {

// Whether no state can be entered again after it was left.
template <class SolverT>
inline bool is_acyclic(const SolverT& s) {
  std::vector<char> reached(static_cast<std::size_t>(s.S));
  for (int start = 0; start < s.S; ++start) {
    std::fill(reached.begin(), reached.end(), 0);
    std::vector<int> open{start};
    while (!open.empty()) {
      const int from = open.back();
      open.pop_back();
      for (int e : s.st[from].exits) {
        const int to = s.exits[e].target;
        if (to == start)
          return false;
        if (reached[static_cast<std::size_t>(to)] == 0) {
          reached[static_cast<std::size_t>(to)] = 1;
          open.push_back(to);
        }
      }
    }
  }
  return true;
}

// Whether the FFT beats a compiled kernel from the size where it beats the generic one.
// An acyclic model needs no recursion over the steps, which makes the FFT up to four times
// as fast (measured for 192 to 372 steps and 4 to 64 people, with 1 and 6 threads). The
// kernel stays faster for models with cycles, for a few people and for people who share
// their states, whom it solves as one.
template <class SolverT>
inline bool beats_compiled_kernel_early(const SolverT& s) {
  constexpr int kLeastPeople = 4;
  if (s.B < kLeastPeople || !is_acyclic(s))
    return false;
  for (const auto& e : s.exits) {
    if (!detail::is_b_invariant_expr(e.grid) || !detail::is_b_invariant_expr(e.point))
      return true;
  }
  return false;
}

template <class SolverT>
inline bool eligible(const SolverT& s, bool has_fused_kernel) {
  if (!s.whole)
    return false;
  if (s.rec_mask & 16)
    return false;  // full 3D density grid is O(R * Kr)
  // Crossover: FFT beats generic O(N * min(N, Wt)) around N >= 192, Wt >= 64,
  // and beats SIMD fused kernels around N >= 384, Wt >= 128 (earlier for acyclic models).
  if (s.N < 192 || s.Wt < 64)
    return false;
  if (has_fused_kernel && (s.N < 384 || s.Wt < 128) && !beats_compiled_kernel_early(s))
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

#endif  // SMKOV_CPU_VOLTERRA_H
