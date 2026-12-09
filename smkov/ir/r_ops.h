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

#include <smkov/cpu/plugin.h>

#include <cmath>
#include <limits>

namespace sm_r_ops {
using smkov::math::floor;
using smkov::math::fmax;
using smkov::math::fmin;
using smkov::math::select;
// pmin() and pmax() as in R: NaN where either argument is NaN
template <class R>
SM_INLINE R pmin(const R& a, const R& b) {
  return select(a != a || b != b, a + b, fmin(a, b));
}
template <class R>
SM_INLINE R pmax(const R& a, const R& b) {
  return select(a != a || b != b, a + b, fmax(a, b));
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
// %% and %/% as R computes them for doubles
template <class R>
SM_INLINE R mod(const R& a, const R& b) {
  const R tmp = a - floor(a / b) * b;
  return tmp - floor(tmp / b) * b;
}
template <class R>
SM_INLINE R intdiv(const R& a, const R& b) {
  const R q = a / b;
  const R tmp = a - floor(q) * b;
  return select(b == 0.0, q, floor(q) + floor(tmp / b));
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
