// Fast, accurate double-precision elementary functions for smkov.
//
// The C runtime's exp/log/sin/... are slow on some platforms (notably the
// Windows UCRT used by R) and cannot be vectorised. These replacements are
// within about 1-2 units in the last place of the correctly rounded result,
// handle NaN, +/-Inf, zero and subnormal inputs like the C library, and are
// written without integer<->double conversions, so the same code runs on
// one double or on a SIMD pack of doubles (smkov::simd::pack<W>, see
// smkov/simd.h).
//
// Design: argument reduction followed by Taylor / minimax polynomials. The
// polynomials are evaluated with short dependency chains (Estrin's scheme)
// and rare arguments (zero, negative, subnormal, huge, non-finite) are
// handled off the main path, because the throughput of out-of-order CPUs on
// this kind of code is limited by the length of the dependency chain.

#ifndef SMKOV_MATH_H
#define SMKOV_MATH_H

#include <cstddef>

#include "math/detail/fastmath_polynomials.h"

namespace smkov {
namespace math {

// ---- scalar interface -------------------------------------------------------

SM_INLINE double exp(double x) {
  return detail::exp_impl(x);
}
SM_INLINE double expm1(double x) {
  return detail::expm1_impl(x);
}
SM_INLINE double log(double x) {
  return detail::log_impl(x);
}
SM_INLINE double log1p(double x) {
  return detail::log1p_impl(x);
}
SM_INLINE double tanh(double x) {
  return detail::tanh_impl(x);
}
SM_INLINE double sigmoid(double x) {
  return detail::sigmoid_impl(x);
}
SM_INLINE double softplus(double x) {
  return detail::softplus_impl(x);
}
SM_INLINE double sin(double x) {
  return detail::sincos_impl(x, 0);
}
SM_INLINE double cos(double x) {
  return detail::sincos_impl(x, 1);
}
SM_INLINE double log2(double x) {
  return detail::log_impl(x) * detail::kInvLn2;
}
SM_INLINE double log10(double x) {
  return detail::log_impl(x) * 0.43429448190325182765;
}
SM_INLINE double floor(double x) {
  return std::floor(x);
}
SM_INLINE double ceil(double x) {
  return std::ceil(x);
}
SM_INLINE double trunc(double x) {
  return std::trunc(x);
}
SM_INLINE double round(double x) {
  return std::round(x);
}
SM_INLINE double sqrt(double x) {
  return std::sqrt(x);
}
SM_INLINE double fabs(double x) {
  return std::fabs(x);
}
SM_INLINE double fmin(double a, double b) {
  return std::fmin(a, b);
}
SM_INLINE double fmax(double a, double b) {
  return std::fmax(a, b);
}
SM_INLINE double pow(double a, double b) {
  return detail::pow_impl(a, b);
}

// ---- pack interface ---------------------------------------------------------

#if SM_HAVE_SIMD
using simd::dual_mask;
using simd::dual_pack;
using simd::mask;
using simd::pack;

template <int W>
SM_INLINE pack<W> exp(const pack<W>& x) {
  return detail::exp_impl(x);
}
template <int W>
SM_INLINE pack<W> expm1(const pack<W>& x) {
  return detail::expm1_impl(x);
}
template <int W>
SM_INLINE pack<W> log(const pack<W>& x) {
  return detail::log_impl(x);
}
template <int W>
SM_INLINE pack<W> log1p(const pack<W>& x) {
  return detail::log1p_impl(x);
}
template <int W>
SM_INLINE pack<W> tanh(const pack<W>& x) {
  return detail::tanh_impl(x);
}
template <int W>
SM_INLINE pack<W> sigmoid(const pack<W>& x) {
  return detail::sigmoid_impl(x);
}
template <int W>
SM_INLINE pack<W> softplus(const pack<W>& x) {
  return detail::softplus_impl(x);
}
template <int W>
SM_INLINE pack<W> sin(const pack<W>& x) {
  return detail::sincos_impl(x, 0);
}
template <int W>
SM_INLINE pack<W> cos(const pack<W>& x) {
  return detail::sincos_impl(x, 1);
}
template <int W>
SM_INLINE pack<W> fabs(const pack<W>& x) {
  return detail::abs_impl(x);
}

// Taking fabs() before __builtin_sqrt proves the argument is non-negative, so
// GCC/Clang emit a single vector square-root instruction even under default
// -fmath-errno; negative lanes become NaN and -0.0 preserves its sign bit.
template <int W>
SM_INLINE pack<W> sqrt(const pack<W>& x) {
  pack<W> r;
  for (int i = 0; i < W; ++i)
    r.v[i] = __builtin_sqrt(__builtin_fabs(x.v[i]));
  r = select(x < 0.0, pack<W>(std::numeric_limits<double>::quiet_NaN()), r);
  return select(x == 0.0, x, r);
}

template <int W>
SM_INLINE pack<W> log2(const pack<W>& x) {
  return detail::log_impl(x) * detail::kInvLn2;
}
template <int W>
SM_INLINE pack<W> log10(const pack<W>& x) {
  return detail::log_impl(x) * 0.43429448190325182765;
}
template <int W>
SM_INLINE pack<W> floor(const pack<W>& x) {
  return detail::floor_impl(x);
}
template <int W>
SM_INLINE pack<W> ceil(const pack<W>& x) {
  return detail::ceil_impl(x);
}
template <int W>
SM_INLINE pack<W> trunc(const pack<W>& x) {
  return detail::trunc_impl(x);
}
template <int W>
SM_INLINE pack<W> round(const pack<W>& x) {
  return detail::round_impl(x);
}

// fmin / fmax: the other operand where one is NaN, like the C library
template <int W>
SM_INLINE pack<W> fmin(const pack<W>& a, const pack<W>& b) {
  return select((a < b) | (b != b), a, b);
}
template <int W>
SM_INLINE pack<W> fmax(const pack<W>& a, const pack<W>& b) {
  return select((a > b) | (b != b), a, b);
}
template <int W>
SM_INLINE pack<W> fmin(const pack<W>& a, double b) {
  return fmin(a, pack<W>(b));
}
template <int W>
SM_INLINE pack<W> fmin(double a, const pack<W>& b) {
  return fmin(pack<W>(a), b);
}
template <int W>
SM_INLINE pack<W> fmax(const pack<W>& a, double b) {
  return fmax(a, pack<W>(b));
}
template <int W>
SM_INLINE pack<W> fmax(double a, const pack<W>& b) {
  return fmax(pack<W>(a), b);
}

// pow: extended-precision SIMD exp(b * log(a)) for normal positive bases,
// falling back lane-by-lane to std::pow for special/boundary arguments.
template <int W>
SM_INLINE pack<W> pow(const pack<W>& a, const pack<W>& b) {
  return detail::pow_impl(a, b);
}
template <int W>
SM_INLINE pack<W> pow(const pack<W>& a, double b) {
  return pow(a, pack<W>(b));
}
template <int W>
SM_INLINE pack<W> pow(double a, const pack<W>& b) {
  return pow(pack<W>(a), b);
}

#define SM_DUAL_UNARY(fn)                            \
  template <int W>                                   \
  SM_INLINE dual_pack<W> fn(const dual_pack<W>& x) { \
    return dual_pack<W>(fn(x.lo), fn(x.hi));         \
  }
SM_DUAL_UNARY(exp)
SM_DUAL_UNARY(expm1)
SM_DUAL_UNARY(log)
SM_DUAL_UNARY(log1p)
SM_DUAL_UNARY(tanh)
SM_DUAL_UNARY(sigmoid)
SM_DUAL_UNARY(softplus)
SM_DUAL_UNARY(sin)
SM_DUAL_UNARY(cos)
SM_DUAL_UNARY(fabs)
SM_DUAL_UNARY(sqrt)
SM_DUAL_UNARY(log2)
SM_DUAL_UNARY(log10)
SM_DUAL_UNARY(floor)
SM_DUAL_UNARY(ceil)
SM_DUAL_UNARY(trunc)
SM_DUAL_UNARY(round)
#undef SM_DUAL_UNARY

#define SM_DUAL_BINARY(fn)                                                  \
  template <int W>                                                          \
  SM_INLINE dual_pack<W> fn(const dual_pack<W>& a, const dual_pack<W>& b) { \
    return dual_pack<W>(fn(a.lo, b.lo), fn(a.hi, b.hi));                    \
  }                                                                         \
  template <int W>                                                          \
  SM_INLINE dual_pack<W> fn(const dual_pack<W>& a, double b) {              \
    return dual_pack<W>(fn(a.lo, b), fn(a.hi, b));                          \
  }                                                                         \
  template <int W>                                                          \
  SM_INLINE dual_pack<W> fn(double a, const dual_pack<W>& b) {              \
    return dual_pack<W>(fn(a, b.lo), fn(a, b.hi));                          \
  }
SM_DUAL_BINARY(fmin)
SM_DUAL_BINARY(fmax)
SM_DUAL_BINARY(pow)
#undef SM_DUAL_BINARY
#endif

// ---- tables (real = double or a pack) -----------------------------------------

// table[floor(index)], with the index limited to 0 .. n - 1: a step function
// such as a mortality table by integer age, sm_lookup(q_, age + t, 121). The
// index can never leave the table; a NaN index gives NaN.
SM_INLINE double sm_lookup(const double* table, double index, int n) {
  if (n < 1 || index != index)
    return std::numeric_limits<double>::quiet_NaN();
  const double c = index < 0.0 ? 0.0 : (index > n - 1.0 ? n - 1.0 : index);
  return table[static_cast<int>(c)];
}

// Linear interpolation in a table whose entry i belongs to position i:
// sm_interp(tab_, x, n) is table[0] for x <= 0, table[n - 1] for x >= n - 1
// and the straight line between neighbours in between.
SM_INLINE double sm_interp(const double* table, double x, int n) {
  if (n < 1 || x != x)
    return std::numeric_limits<double>::quiet_NaN();
  if (x <= 0.0)
    return table[0];
  if (x >= n - 1.0)
    return table[n - 1];
  const int i = static_cast<int>(x);
  return table[i] + (x - i) * (table[i + 1] - table[i]);
}

#if SM_HAVE_SIMD
template <int W>
SM_INLINE pack<W> sm_lookup(const double* table, const pack<W>& index, int n) {
  pack<W> r;
  for (int i = 0; i < W; ++i)
    r.v[i] = sm_lookup(table, static_cast<double>(index.v[i]), n);
  return r;
}
template <int W>
SM_INLINE pack<W> sm_interp(const double* table, const pack<W>& x, int n) {
  pack<W> r;
  for (int i = 0; i < W; ++i)
    r.v[i] = sm_interp(table, static_cast<double>(x.v[i]), n);
  return r;
}
template <int W>
SM_INLINE dual_pack<W> sm_lookup(const double* table, const dual_pack<W>& index, int n) {
  return dual_pack<W>(sm_lookup(table, index.lo, n), sm_lookup(table, index.hi, n));
}
template <int W>
SM_INLINE dual_pack<W> sm_interp(const double* table, const dual_pack<W>& x, int n) {
  return dual_pack<W>(sm_interp(table, x.lo, n), sm_interp(table, x.hi, n));
}
#endif

// ---- small dense linear algebra (real = double or a pack) --------------------

// sum_i x[i] * w[i], i < n
template <class real>
SM_INLINE real sm_dot(const real* x, const double* w, int n) {
  real a0(0.0), a1(0.0), a2(0.0), a3(0.0);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    a0 += x[i] * w[i];
    a1 += x[i + 1] * w[i + 1];
    a2 += x[i + 2] * w[i + 2];
    a3 += x[i + 3] * w[i + 3];
  }
  for (; i < n; ++i)
    a0 += x[i] * w[i];
  return (a0 + a1) + (a2 + a3);
}

// Dense layer: y[j] = b[j] + sum_i x[i] * w[i * n_out + j] for j < n_out;
// `w` is row-major with one row per input, `b` may be null (no offset).
// `y` must not overlap `x`. Eight outputs are accumulated in registers at a
// time, which keeps the multiply-add units busy.
template <class real>
SM_INLINE void sm_affine(real* y, const real* x, const double* w, const double* b, int n_in,
                         int n_out) {
  int j = 0;
  for (; j + 8 <= n_out; j += 8) {
    real a0(b ? b[j] : 0.0), a1(b ? b[j + 1] : 0.0), a2(b ? b[j + 2] : 0.0), a3(b ? b[j + 3] : 0.0),
        a4(b ? b[j + 4] : 0.0), a5(b ? b[j + 5] : 0.0), a6(b ? b[j + 6] : 0.0),
        a7(b ? b[j + 7] : 0.0);
    for (int i = 0; i < n_in; ++i) {
      const real xi = x[i];
      const double* r = w + static_cast<std::ptrdiff_t>(i) * n_out + j;
      a0 += xi * r[0];
      a1 += xi * r[1];
      a2 += xi * r[2];
      a3 += xi * r[3];
      a4 += xi * r[4];
      a5 += xi * r[5];
      a6 += xi * r[6];
      a7 += xi * r[7];
    }
    y[j] = a0;
    y[j + 1] = a1;
    y[j + 2] = a2;
    y[j + 3] = a3;
    y[j + 4] = a4;
    y[j + 5] = a5;
    y[j + 6] = a6;
    y[j + 7] = a7;
  }
  for (; j < n_out; ++j) {
    real a(b ? b[j] : 0.0);
    for (int i = 0; i < n_in; ++i)
      a += x[i] * w[static_cast<std::ptrdiff_t>(i) * n_out + j];
    y[j] = a;
  }
}

#if SM_HAVE_SIMD
// Dual-register dense layer: four outputs x two hardware packs = 8 live SIMD
// accumulators (zero register spills on 16-register x86-64) while halving
// weight loads from L1 relative to a single pack<W>.
template <int W>
SM_INLINE void sm_affine(dual_pack<W>* y, const dual_pack<W>* x, const double* w, const double* b,
                         int n_in, int n_out) {
  int j = 0;
  for (; j + 4 <= n_out; j += 4) {
    pack<W> a0(b ? b[j] : 0.0), b0(b ? b[j] : 0.0);
    pack<W> a1(b ? b[j + 1] : 0.0), b1(b ? b[j + 1] : 0.0);
    pack<W> a2(b ? b[j + 2] : 0.0), b2(b ? b[j + 2] : 0.0);
    pack<W> a3(b ? b[j + 3] : 0.0), b3(b ? b[j + 3] : 0.0);
    for (int i = 0; i < n_in; ++i) {
      const pack<W> xlo = x[i].lo;
      const pack<W> xhi = x[i].hi;
      const double* r = w + static_cast<std::ptrdiff_t>(i) * n_out + j;
      a0 += xlo * r[0];
      b0 += xhi * r[0];
      a1 += xlo * r[1];
      b1 += xhi * r[1];
      a2 += xlo * r[2];
      b2 += xhi * r[2];
      a3 += xlo * r[3];
      b3 += xhi * r[3];
    }
    y[j] = dual_pack<W>(a0, b0);
    y[j + 1] = dual_pack<W>(a1, b1);
    y[j + 2] = dual_pack<W>(a2, b2);
    y[j + 3] = dual_pack<W>(a3, b3);
  }
  for (; j < n_out; ++j) {
    pack<W> a(b ? b[j] : 0.0), c(b ? b[j] : 0.0);
    for (int i = 0; i < n_in; ++i) {
      const double wij = w[static_cast<std::ptrdiff_t>(i) * n_out + j];
      a += x[i].lo * wij;
      c += x[i].hi * wij;
    }
    y[j] = dual_pack<W>(a, c);
  }
}
#endif

}  // namespace math

#if SM_HAVE_SIMD
// Make the pack versions visible to unqualified calls such as exp(d) when d
// is a pack (argument-dependent lookup searches namespace simd).
namespace simd {
using math::ceil;
using math::cos;
using math::exp;
using math::expm1;
using math::fabs;
using math::floor;
using math::fmax;
using math::fmin;
using math::log;
using math::log10;
using math::log1p;
using math::log2;
using math::pow;
using math::round;
using math::sigmoid;
using math::sin;
using math::softplus;
using math::sqrt;
using math::tanh;
using math::trunc;
}  // namespace simd
#endif

}  // namespace smkov

#endif
