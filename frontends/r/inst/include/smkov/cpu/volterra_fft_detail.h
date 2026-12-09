// Radix-2 FFT and convolution for the Volterra solver.

#ifndef SMKOV_DETAIL_VOLTERRA_FFT_H
#define SMKOV_DETAIL_VOLTERRA_FFT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <smkov/base/fastmath.h>
#include <smkov/cpu/kernel.h>
#include <smkov/base/parallel.h>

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

#endif  // SMKOV_DETAIL_VOLTERRA_FFT_H
