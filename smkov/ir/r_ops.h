// smkov r_ops: R's arithmetic where C++ differs, for compiled IR sources.
//
// The C++ that smkov/ir.h emits (and the R package's syntax translator)
// calls these helpers so that compiled code computes what R computes: pmin()
// and pmax() give NaN when an argument is NaN, %% and %/% follow R's
// definitions for doubles, and whole powers are repeated multiplication as R
// does for x^2. They are templates over the value type R (`real`, the SIMD
// type of smkov/plugin.h, or `double`), passed by reference and forced
// inline, as SIMD types must be.

#ifndef SMKOV_R_OPS_H
#define SMKOV_R_OPS_H

#include <smkov/base/fastmath.h>

#include <cmath>
#include <limits>

namespace sm_r_ops {
using smkov::math::fabs;
using smkov::math::floor;
using smkov::math::fmax;
using smkov::math::fmin;
using smkov::math::select;
// pmin() and pmax() as in R: NaN where either argument is NaN, and the first of
// two equal arguments, so that pmin(-0, 0) is -0 and pmin(0, -0) is 0.
template <class R>
SM_INLINE R pmin(const R& a, const R& b) {
  return select(a != a || b != b, a + b, select(b < a, b, a));
}
template <class R>
SM_INLINE R pmax(const R& a, const R& b) {
  return select(a != a || b != b, a + b, select(b > a, b, a));
}
template <class R>
SM_INLINE R sq(const R& x) {
  return x * x;
}
template <int N, class R>
SM_INLINE R ipow(const R& x) {
  R r = x;
  for (int i = 1; i < N; ++i)
    r = r * x;
  return r;
}
// %% and %/% as R computes them for doubles. `times` multiplies a whole quotient
// back, so that a caller can keep the product rounded.
//
// The quotient times the divisor has no meaning for an infinite divisor and no
// digits left for a quotient beyond 2^52. R then uses the numbers themselves:
// 5 %% Inf is 5, -5 %% Inf is Inf and -5 %/% Inf is -1.
constexpr double kLargestFraction = 4503599627370496.0;  // 2^52, 1 / DBL_EPSILON
struct Times {
  template <class R>
  SM_INLINE R operator()(const R& a, const R& b) const {
    return a * b;
  }
};
template <class R, class Product>
SM_INLINE R mod(const R& a, const R& b, const Product& times) {
  const R size = fabs(a);
  const R limit = fabs(b);
  const R rest = a - times(floor(a / b), b);
  const R usual = rest - times(floor(rest / b), b);
  const R other = select((a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0), a + b, a);
  return select(
      limit > kLargestFraction && size <= limit && size < std::numeric_limits<double>::infinity(),
      select(size == limit, R(0.0), other), usual);
}
template <class R>
SM_INLINE R mod(const R& a, const R& b) {
  return mod(a, b, Times());
}
template <class R, class Product>
SM_INLINE R intdiv(const R& a, const R& b, const Product& times) {
  const R q = a / b;
  const R size = fabs(q);
  const R whole = floor(q);
  const R usual = whole + floor((a - times(whole, b)) / b);
  const R below_one = select((a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0), R(-1.0), R(0.0));
  return select(size < 1.0 && b != 0.0, below_one,
                select(b != 0.0 && size <= kLargestFraction, usual, q));
}
template <class R>
SM_INLINE R intdiv(const R& a, const R& b) {
  return intdiv(a, b, Times());
}
// Comparisons, logical operators and ifelse() as in R for doubles that hold
// TRUE as 1, FALSE as 0 and NA as NaN. All IR backends (JIT, bytecode,
// OpenCL and emitted C++) route through these helpers so missing values
// propagate identically everywhere.
template <class R>
SM_INLINE R missing() {
  return R(std::numeric_limits<double>::quiet_NaN());
}
// The comparison `holds` of a and b, or NaN where either is missing.
template <class R, class Mask>
SM_INLINE R compared(const R& a, const R& b, const Mask& holds) {
  return select(a != a || b != b, missing<R>(), select(holds, R(1.0), R(0.0)));
}
template <class R>
SM_INLINE R logical_not(const R& a) {
  return select(a != a, missing<R>(), select(a == 0.0, R(1.0), R(0.0)));
}
// FALSE when either operand is FALSE, even when the other one is missing.
template <class R>
SM_INLINE R logical_and(const R& a, const R& b) {
  return select(a == 0.0 || b == 0.0, R(0.0), select(a != a || b != b, missing<R>(), R(1.0)));
}
// TRUE when either operand is TRUE, even when the other one is missing.
template <class R>
SM_INLINE R logical_or(const R& a, const R& b) {
  return select((a == a && a != 0.0) || (b == b && b != 0.0), R(1.0),
                select(a != a || b != b, missing<R>(), R(0.0)));
}
template <class R>
SM_INLINE R ifelse(const R& test, const R& yes, const R& no) {
  return select(test != test, missing<R>(), select(test != 0.0, yes, no));
}
}  // namespace sm_r_ops

#endif  // SMKOV_R_OPS_H
