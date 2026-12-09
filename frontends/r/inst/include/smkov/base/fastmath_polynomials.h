// Scalar and SIMD approximation implementations.

#ifndef SMKOV_DETAIL_FASTMATH_POLYNOMIALS_H
#define SMKOV_DETAIL_FASTMATH_POLYNOMIALS_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <smkov/base/simd.h>
#include <smkov/base/fastmath_constants.h>

namespace smkov {
namespace math {

using simd::indicator;
using simd::select;

namespace detail {

using simd::detail::bit_mask;
using simd::detail::bits_to;
using simd::detail::to_bits;
using simd::detail::traits;

constexpr double kInf = std::numeric_limits<double>::infinity();

// round-to-nearest-integer of v (|v| < 2^51) without calls or conversions
template <class T>
SM_INLINE T rint(const T& v) {
  return (v + kShift) - kShift;
}

// Integer bits of an integral-valued k (|k| < 2^51): the low 52 bits of
// k + 1.5 * 2^52 hold 2^51 + k in two's complement.
template <class T>
SM_INLINE typename traits<T>::bits int_bits(const T& k) {
  return to_bits(k + kShift);
}

// 2^k for integral k in [-1022, 1023] given as a floating value.
template <class T>
SM_INLINE T pow2i(const T& k) {
  return bits_to<T>((int_bits(k) + static_cast<uint64_t>(1023)) << 52);
}

template <class T>
SM_INLINE T abs_impl(const T& x) {
  return bits_to<T>(to_bits(x) & kAbsMask);
}

// |a| with the sign bit of s
template <class T>
SM_INLINE T copysign_impl(const T& a, const T& s) {
  return bits_to<T>((to_bits(a) & kAbsMask) | (to_bits(s) & kSignMask));
}

// floor(x): rint() rounds to nearest; step down where that went above x. rint()
// drops the sign of a zero, which 1 / floor(x) shows, so take it from x. Values
// from 2^51 are returned as they are, at most half a unit too high; NaN passes
// through.
template <class T>
SM_INLINE T floor_impl(const T& x) {
  const T r = rint(x);
  const T f = r - select(r > x, T(1.0), T(0.0));
  const T signed_f = bits_to<T>(to_bits(f) | (to_bits(x) & kSignMask));
  return select(abs_impl(x) < kTwo51, signed_f, x);
}
template <class T>
SM_INLINE T ceil_impl(const T& x) {
  return -floor_impl(-x);
}
template <class T>
SM_INLINE T trunc_impl(const T& x) {
  return copysign_impl(floor_impl(abs_impl(x)), x);
}
// round(x): halves away from zero, like the C library
template <class T>
SM_INLINE T round_impl(const T& x) {
  const T ax = abs_impl(x);
  const T r = rint(ax);
  const T up = r + select(ax - r == 0.5, T(1.0), T(0.0));
  return select(ax < kTwo51, copysign_impl(up, x), x);
}

// x = k ln2 + r with |r| <= ln2 / 2 (Cody-Waite, two-part ln2)
template <class T>
SM_INLINE T reduce_ln2(const T& x, T& k) {
  k = rint(x * kInvLn2);
  const T r = x - k * kLn2Hi;
  return r - k * kLn2Lo;
}

// q(r) = 1/2! + r/3! + ... + r^12/14!, so that
// exp(r) = 1 + r + r^2 q(r) and expm1(r) = r + r^2 q(r); |r| <= ln2 / 2.
template <class T>
SM_INLINE T exp_tail(const T& r, const T& r2) {
  const T r4 = r2 * r2;
  const T r8 = r4 * r4;
  const T p01 = 1.0 / 2.0 + r * (1.0 / 6.0);
  const T p23 = 1.0 / 24.0 + r * (1.0 / 120.0);
  const T p45 = 1.0 / 720.0 + r * (1.0 / 5040.0);
  const T p67 = 1.0 / 40320.0 + r * (1.0 / 362880.0);
  const T p89 = 1.0 / 3628800.0 + r * (1.0 / 39916800.0);
  const T pab = 1.0 / 479001600.0 + r * (1.0 / 6227020800.0);
  const T q0 = p01 + r2 * p23;
  const T q1 = p45 + r2 * p67;
  const T q2 = (p89 + r2 * pab) + r4 * (1.0 / 87178291200.0);
  return (q0 + r4 * q1) + r8 * q2;
}

// 2^k p as exp(x), where p = exp(r) for the remainder r of x. Scaling by 2^k is
// split in two factors, 2^floor(k/2) and 2^ceil(k/2), to reach subnormal
// results; both exponents are taken from the integer bits of k (only their low
// 12 bits matter after the shift).
template <class T>
SM_INLINE T exp_finish(const T& p, const T& k, const T& x) {
  typedef typename traits<T>::bits B;
  const B n = int_bits(k);
  const B lo = n >> 1;
  const B hi = n - lo;
  T res = p * bits_to<T>((lo + static_cast<uint64_t>(1023)) << 52) *
          bits_to<T>((hi + static_cast<uint64_t>(1023)) << 52);
  // outside this range the scaling above is meaningless; NaN passes through
  // because r is then NaN
  res = select(x < kExpUnderflow, T(0.0), res);
  return select(x > kExpOverflow, T(kInf), res);
}

template <class T>
SM_INLINE T exp_impl(const T& x) {
  T k;
  const T r = reduce_ln2(x, k);
  const T r2 = r * r;
  return exp_finish((r + r2 * exp_tail(r, r2)) + 1.0, k, x);
}

// expm1(x) = 2^k (expm1(r) + 1) - 1, evaluated as
// 2 * (2^(k-1) * E + (2^(k-1) - 0.5)) with E = expm1(r).
template <class T>
SM_INLINE T expm1_impl(const T& x) {
  T k;
  const T r = reduce_ln2(x, k);
  const T r2 = r * r;
  const T e = r + r2 * exp_tail(r, r2);
  const T half = bits_to<T>((int_bits(k) + static_cast<uint64_t>(1022)) << 52);  // 2^(k-1)
  T res = 2.0 * (half * e + (half - 0.5));
  res = select(k == 0.0, e, res);
  res = select(x < -40.0, T(-1.0), res);
  res = select(x == 0.0, x, res);
  return select(x > kExpOverflow, T(kInf), res);
}

// tanh(x) = -e / (2 + e), e = expm1(-2 |x|), with the sign of x. The
// argument of expm1 is never positive, so its overflow branch is not needed;
// beyond |x| = 20 the result is 1 to the last bit.
template <class T>
SM_INLINE T tanh_impl(const T& x) {
  const T z = -2.0 * abs_impl(x);
  T k;
  const T r = reduce_ln2(z, k);
  const T r2 = r * r;
  const T em = r + r2 * exp_tail(r, r2);
  const T half = bits_to<T>((int_bits(k) + static_cast<uint64_t>(1022)) << 52);  // 2^(k-1)
  // u = e / 2 = 2^(k-1) * em + (2^(k-1) - 0.5), so -e / (2 + e) = u / (-1 - u)
  const T u = select(z < -40.0, T(-0.5), half * em + (half - 0.5));
  return copysign_impl(u / (-1.0 - u), x);
}

// logistic function 1 / (1 + exp(-x))
template <class T>
SM_INLINE T sigmoid_impl(const T& x) {
  return 1.0 / (1.0 + exp_impl(-x));
}

// log(x) for normal, positive, finite x.
// x = 2^k m with sqrt(2)/2 <= m < sqrt(2), f = m - 1, s = f / (2 + f):
// log(m) = f - hfsq + s (hfsq + R(s^2)); returns the pieces so that log1p
// can add its correction term.
template <class T>
SM_INLINE T log_core(const T& x, T& k, T& f) {
  typedef typename traits<T>::bits B;
  // Adding (1 - sqrt(2)/2) in the exponent/mantissa bits moves the split
  // point of the mantissa from 1 to sqrt(2)/2 with integer arithmetic only.
  const B u = to_bits(x) + kLogOffsetBits;
  // biased exponent as a floating value: (u >> 52) placed in the mantissa of 2^52
  k = bits_to<T>((u >> 52) | kTwo52Bits) - kTwo52PlusBias;
  const T m = bits_to<T>((u & kMantissaMask) + kSqrtHalfBits);
  f = m - 1.0;
  const T hfsq = 0.5 * f * f;
  const T s = f / (2.0 + f);
  const T z = s * s;
  const T w = z * z;
  const T t1 = w * (kLg2 + w * (kLg4 + w * kLg6));
  const T t2 = z * (kLg1 + w * (kLg3 + w * (kLg5 + w * kLg7)));
  const T R = t2 + t1;
  return k * kLn2Hi - ((hfsq - (s * (hfsq + R) + k * kLn2Lo)) - f);
}

SM_INLINE double log_impl(double x) {
  if (!(x >= kMinNormal && x <= kMaxFinite))
    return std::log(x);
  double k;
  double f;
  return log_core(x, k, f);
}

// log1p(x) = log(u) + (x - (u - 1)) / u with u = 1 + x. The correction is
// below one unit in the last place of u, so 1 / u = 2^-k / (1 + f) only
// needs a few digits: 1 / (1 + f) ~ (1 - f) (1 + f^2) for |f| < 0.42.
template <class T>
SM_INLINE T log1p_core(const T& x) {
  const T u = 1.0 + x;
  T k;
  T f;
  const T lu = log_core(u, k, f);
  const T c = x - (u - 1.0);
  const T res = lu + c * pow2i(-k) * ((1.0 - f) * (1.0 + f * f));
  return select(x == 0.0, x, res);
}

SM_INLINE double log1p_impl(double x) {
  const double u = 1.0 + x;
  if (!(u >= kMinNormal && u <= kLog1pMax))
    return std::log1p(x);
  return log1p_core(x);
}

// log(1 + exp(x)) without overflow
template <class T>
SM_INLINE T softplus_core(const T& x) {
  // exp(x) < 2^52 below 36, so 1 + exp(x) is a normal number
  const T ex = exp_impl(select(x > 36.0, T(36.0), x));
  return select(x > 36.0, x, log1p_core(ex));
}

SM_INLINE double softplus_impl(double x) {
  if (x != x)
    return x;
  return softplus_core(x);
}

// sin and cos on |r| <= pi/4 (fdlibm kernels with shortened chains)
template <class T>
SM_INLINE T kernel_sin(const T& x) {
  const T z = x * x;
  const T w = z * z;
  const T v = z * x;
  const T r = (kSin2 + z * kSin3) + w * ((kSin4 + z * kSin5) + w * kSin6);
  return x + v * (kSin1 + z * r);
}
template <class T>
SM_INLINE T kernel_cos(const T& x) {
  const T z = x * x;
  const T w = z * z;
  const T r = z * ((kCos1 + z * kCos2) + w * ((kCos3 + z * kCos4) + w * (kCos5 + z * kCos6)));
  const T hz = 0.5 * z;
  const T one_hz = 1.0 - hz;
  return one_hz + (((1.0 - one_hz) - hz) + z * r);
}

// sin (which = 0) or cos (which = 1) for |x| < kTrigFastMax:
// x = k pi/2 + r with a three-part pi/2.
template <class T>
SM_INLINE T sincos_fast(const T& x, int which) {
  typedef typename traits<T>::bits B;
  const T k = rint(x * kTwoOverPi);
  T r = x - k * kPi2Hi;
  r = r - k * kPi2Mid;
  r = r - k * kPi2Lo;
  const B q = int_bits(k);
  const T s = kernel_sin(r);
  const T c = kernel_cos(r);
  const typename traits<T>::mask odd = bit_mask<T>(q);
  if (which == 0) {
    const T v = select(odd, c, s);
    // negate in quadrants 2 and 3; preserve -0.0
    const T res = bits_to<T>(to_bits(v) ^ ((q & static_cast<uint64_t>(2)) << 62));
    return select(x == 0.0, x, res);
  }
  const T v = select(odd, s, c);
  // negate in quadrants 1 and 2
  return bits_to<T>(to_bits(v) ^ (((q ^ (q >> 1)) & static_cast<uint64_t>(1)) << 63));
}

SM_INLINE double sincos_impl(double x, int which) {
  if (!(std::fabs(x) < kTrigFastMax))
    return which == 0 ? std::sin(x) : std::cos(x);
  return sincos_fast(x, which);
}

// Double-double helpers for extended-precision pow(a, b) = exp(b * log(a)).
// Splitting the significand by bitwise masking (26 + 27 bits) is immune to
// FMA contraction and never overflows. Shared across scalar double and SIMD
// pack<W> so pow() is bit-identical across lane positions and widths.
template <class T>
SM_INLINE void two_sum(const T& a, const T& b, T& s, T& e) {
  s = a + b;
  const T bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

template <class T>
SM_INLINE void quick_two_sum(const T& a, const T& b, T& s, T& e) {
  s = a + b;
  e = b - (s - a);
}

template <class T>
SM_INLINE void split_f64(const T& a, T& hi, T& lo) {
  hi = bits_to<T>(to_bits(a) & static_cast<uint64_t>(0xfffffffff8000000ULL));
  lo = a - hi;
}

template <class T>
SM_INLINE void two_prod(const T& a, const T& b, T& p, T& e) {
  p = a * b;
  T ah;
  T al;
  T bh;
  T bl;
  split_f64(a, ah, al);
  split_f64(b, bh, bl);
  e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// Extended-precision log(x) = hi + lo for normal positive finite x.
template <class T>
SM_INLINE void log_dd(const T& x, T& hi, T& lo) {
  typedef typename traits<T>::bits B;
  const B u = to_bits(x) + kLogOffsetBits;
  const T k = bits_to<T>((u >> 52) | kTwo52Bits) - kTwo52PlusBias;
  const T m = bits_to<T>((u & kMantissaMask) + kSqrtHalfBits);
  const T f = m - 1.0;
  // s + s_lo = f / (2 + f) with a single division: the residual is O(1e-17), so
  // a 3-term reciprocal of (2 + f) preserves 58+ bits without a second divide.
  const T s = f / (2.0 + f);
  T sf_hi;
  T sf_lo;
  two_prod(s, f, sf_hi, sf_lo);
  const T u2 = 0.5 * f;
  const T s_lo = ((f - 2.0 * s) - sf_hi - sf_lo) * (0.5 * (1.0 - u2 + u2 * u2));
  const T z = s * s;
  const T w = z * z;
  const T t1 = w * (kLg2 + w * (kLg4 + w * kLg6));
  const T t2 = z * (kLg1 + w * (kLg3 + w * (kLg5 + w * kLg7)));
  const T poly = s * (t2 + t1);
  // k is an integer in [-1022, 1023] and kLn2Hi has 21 trailing zero bits, so
  // k * kLn2Hi is exact.
  const T kh_hi = k * kLn2Hi;
  const T kh_lo = k * kLn2Lo;
  T s1;
  T e1;
  T s2;
  T e2;
  two_sum(kh_hi, 2.0 * s, s1, e1);
  two_sum(s1, poly, s2, e2);
  quick_two_sum(s2, (e1 + e2) + (kh_lo + 2.0 * s_lo), hi, lo);
}

// exp(hi + lo) folding the low correction directly into the reduced remainder.
template <class T>
SM_INLINE T exp_dd(const T& hi, const T& lo) {
  const T k = rint(hi * kInvLn2);
  T r = hi - k * kLn2Hi;
  r = (r - k * kLn2Lo) + lo;
  const T r2 = r * r;
  return exp_finish((r + r2 * exp_tail(r, r2)) + 1.0, k, hi);
}

SM_INLINE double pow_impl(double a, double b) {
  double lhi;
  double llo;
  log_dd(a, lhi, llo);
  double phi;
  double plo;
  two_prod(b, lhi, phi, plo);
  plo = plo + b * llo;
  double shi;
  double slo;
  quick_two_sum(phi, plo, shi, slo);
  const bool ok = (a >= kMinNormal) && (a <= kMaxFinite) && (abs_impl(b) <= kMaxFinite) &&
                  (shi > -708.0) && (shi < 709.0);
  if (__builtin_expect(!ok, 0))
    return std::pow(a, b);
  return exp_dd(shi, slo);
}

#if SM_HAVE_SIMD
// Rare arguments: evaluate the flagged lanes out of line with the scalar
// function so the hot SIMD path keeps zero stack spills and low register use.
SM_COLD void fix_lanes_cold(double* ri, const double* xi, const uint64_t* ok_mask, int w,
                            double (*scalar)(double)) {
  for (int i = 0; i < w; ++i) {
    if (ok_mask[i] == 0)
      ri[i] = scalar(xi[i]);
  }
}

SM_COLD void fix_pow_cold(double* ri, const double* ai, const double* bi, const uint64_t* ok_mask,
                          int w) {
  for (int i = 0; i < w; ++i) {
    if (ok_mask[i] == 0)
      ri[i] = std::pow(ai[i], bi[i]);
  }
}

inline double scalar_log(double v) {
  return std::log(v);
}
inline double scalar_log1p(double v) {
  return std::log1p(v);
}
inline double scalar_sin(double v) {
  return std::sin(v);
}
inline double scalar_cos(double v) {
  return std::cos(v);
}

// Replace the lanes of `res` whose argument is outside the fast range.
template <int W>
SM_INLINE void replace_cold_lanes(simd::pack<W>& res, const simd::pack<W>& x,
                                  const simd::mask<W>& ok, double (*scalar)(double)) {
  if (__builtin_expect(!simd::all(ok), 0)) {
    double xi[W];
    double ri[W];
    uint64_t mi[W];
    x.store(xi);
    res.store(ri);
    std::memcpy(mi, &ok.m, sizeof(mi));
    fix_lanes_cold(ri, xi, mi, W, scalar);
    res = simd::pack<W>::load(ri);
  }
}

template <int W>
SM_INLINE simd::pack<W> log_impl(const simd::pack<W>& x) {
  simd::pack<W> k;
  simd::pack<W> f;
  simd::pack<W> res = log_core(x, k, f);
  const simd::mask<W> ok = (x >= kMinNormal) & (x <= kMaxFinite);
  replace_cold_lanes(res, x, ok, &scalar_log);
  return res;
}

template <int W>
SM_INLINE simd::pack<W> log1p_impl(const simd::pack<W>& x) {
  simd::pack<W> res = log1p_core(x);
  const simd::pack<W> u = 1.0 + x;
  const simd::mask<W> ok = (u >= kMinNormal) & (u <= kLog1pMax);
  replace_cold_lanes(res, x, ok, &scalar_log1p);
  return res;
}

template <int W>
SM_INLINE simd::pack<W> softplus_impl(const simd::pack<W>& x) {
  return select(x != x, x, softplus_core(x));
}

template <int W>
SM_INLINE simd::pack<W> sincos_impl(const simd::pack<W>& x, int which) {
  simd::pack<W> res = sincos_fast(x, which);
  const simd::mask<W> ok = abs_impl(x) < kTrigFastMax;
  // huge, infinite or NaN arguments
  replace_cold_lanes(res, x, ok, which == 0 ? &scalar_sin : &scalar_cos);
  return res;
}

template <int W>
SM_INLINE simd::pack<W> pow_impl(const simd::pack<W>& a, const simd::pack<W>& b) {
  typedef simd::pack<W> P;
  P lhi;
  P llo;
  log_dd(a, lhi, llo);
  P phi;
  P plo;
  two_prod(b, lhi, phi, plo);
  plo = plo + b * llo;
  P shi;
  P slo;
  quick_two_sum(phi, plo, shi, slo);
  P res = exp_dd(shi, slo);
  const simd::mask<W> ok = (a >= kMinNormal) & (a <= kMaxFinite) & (abs_impl(b) <= kMaxFinite) &
                           (shi > -708.0) & (shi < 709.0);
  if (__builtin_expect(!simd::all(ok), 0)) {
    double ai[W];
    double bi[W];
    double ri[W];
    uint64_t mi[W];
    a.store(ai);
    b.store(bi);
    res.store(ri);
    std::memcpy(mi, &ok.m, sizeof(mi));
    fix_pow_cold(ri, ai, bi, mi, W);
    res = P::load(ri);
  }
  return res;
}
#endif

}  // namespace detail

}  // namespace math
}  // namespace smkov

#endif  // SMKOV_DETAIL_FASTMATH_POLYNOMIALS_H
