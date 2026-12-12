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

#ifndef SMKOV_BASE_FASTMATH_H
#define SMKOV_BASE_FASTMATH_H

#include <smkov/base/simd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace smkov {
namespace math {
namespace detail {

constexpr std::uint64_t kAbsMask = 0x7fffffffffffffffULL;
constexpr std::uint64_t kSignMask = 0x8000000000000000ULL;
constexpr std::uint64_t kMantissaMask = 0x000fffffffffffffULL;

constexpr double kShift = 6755399441055744.0;  // 1.5 * 2^52
constexpr double kTwo51 = 2251799813685248.0;  // above this every double is an integer
constexpr double kMinNormal = 2.2250738585072014e-308;
constexpr double kMaxFinite = 1.7976931348623157e308;

// exp: the results outside this range are 0 and Inf
constexpr double kExpUnderflow = -745.1332191019412;
constexpr double kExpOverflow = 709.782712893384;
constexpr double kInvLn2 = 1.4426950408889634074;
// ln2 in two parts (Cody-Waite). The first has 21 trailing zero bits.
constexpr double kLn2Hi = 6.93147180369123816490e-01;
constexpr double kLn2Lo = 1.90821492927058770002e-10;

// log: split of the mantissa at sqrt(2) / 2 and the fdlibm coefficients
constexpr std::uint64_t kSqrtHalfBits = 0x3fe6a09e667f3bcdULL;
constexpr std::uint64_t kLogOffsetBits = 0x3ff0000000000000ULL - kSqrtHalfBits;
constexpr std::uint64_t kTwo52Bits = 0x4330000000000000ULL;
constexpr double kTwo52PlusBias = 4503599627370496.0 + 1023.0;
constexpr double kLg1 = 6.666666666666735130e-01;
constexpr double kLg2 = 3.999999999940941908e-01;
constexpr double kLg3 = 2.857142874366239149e-01;
constexpr double kLg4 = 2.222219843214978396e-01;
constexpr double kLg5 = 1.818357216161805012e-01;
constexpr double kLg6 = 1.531383769920937332e-01;
constexpr double kLg7 = 1.479819860511658591e-01;
constexpr double kLog1pMax = 1e300;  // above this 2^-k leaves the exponent range

// sin and cos: pi / 2 in three parts and the fdlibm coefficients. The middle part is
// short, so that its products are exact, and the last part is what is left of pi / 2.
constexpr double kTrigFastMax = 823549.6;  // 2^19 * pi / 2
constexpr double kTwoOverPi = 6.36619772367581382433e-01;
constexpr double kPi2Hi = 1.57079632673412561417e+00;
constexpr double kPi2Mid = 6.07710050630396597660e-11;
constexpr double kPi2Lo = 2.02226624879595063154e-21;
constexpr double kSin1 = -1.66666666666666324348e-01;
constexpr double kSin2 = 8.33333333332248946124e-03;
constexpr double kSin3 = -1.98412698298579493134e-04;
constexpr double kSin4 = 2.75573137070700676789e-06;
constexpr double kSin5 = -2.50507602534068634195e-08;
constexpr double kSin6 = 1.58969099521155010221e-10;
constexpr double kCos1 = 4.16666666666666019037e-02;
constexpr double kCos2 = -1.38888888888741095749e-03;
constexpr double kCos3 = 2.48015872894767294178e-05;
constexpr double kCos4 = -2.75573143513906633035e-07;
constexpr double kCos5 = 2.08757232129817482790e-09;
constexpr double kCos6 = -1.13596475577881948265e-11;

}  // namespace detail
}  // namespace math
}  // namespace smkov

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

enum IntervalFlag : int {
  kIntervalClosedEnd = 1,
  kIntervalInside = 2,
  kIntervalLowerBound = 4,
  kIntervalNanLast = 8,
  kIntervalFlagMask = kIntervalClosedEnd | kIntervalInside | kIntervalLowerBound | kIntervalNanLast
};

// Binary-search interval index with optional endpoint conventions. NaN propagates
// unless the caller uses total ordering and puts it after every finite entry.
SM_INLINE double sm_find_interval(const double* vec, double x, int n, int flags) {
  if (x != x)
    return (flags & kIntervalNanLast) ? static_cast<double>(n > 0 ? n : 0) : x;
  if (n <= 0)
    return 0.0;
  const bool rightmost_closed = (flags & kIntervalClosedEnd) != 0;
  const bool all_inside = (flags & kIntervalInside) != 0;
  const bool left_open = (flags & kIntervalLowerBound) != 0;
  int lo = 0;
  int hi = n;
  if (!left_open) {
    while (lo < hi) {
      const int mid = lo + ((hi - lo) >> 1);
      if (vec[mid] <= x)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (rightmost_closed && x == vec[n - 1])
      lo = n - 1;
  } else {
    while (lo < hi) {
      const int mid = lo + ((hi - lo) >> 1);
      if (vec[mid] < x)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (rightmost_closed && x == vec[0])
      lo = 1;
  }
  if (all_inside && n >= 2) {
    if (lo < 1)
      lo = 1;
    else if (lo > n - 1)
      lo = n - 1;
  }
  return static_cast<double>(lo);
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
SM_INLINE pack<W> sm_find_interval(const double* vec, const pack<W>& x, int n, int flags) {
  pack<W> r;
  for (int i = 0; i < W; ++i)
    r.v[i] = sm_find_interval(vec, static_cast<double>(x.v[i]), n, flags);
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
template <int W>
SM_INLINE dual_pack<W> sm_find_interval(const double* vec, const dual_pack<W>& x, int n,
                                        int flags) {
  return dual_pack<W>(sm_find_interval(vec, x.lo, n, flags), sm_find_interval(vec, x.hi, n, flags));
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

#endif  // SMKOV_BASE_FASTMATH_H
