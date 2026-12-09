// Pointwise operations and the loop that applies them to arrays, shared by the
// table interpreter (ir_table.h) and the bytecode evaluator (jit/detail).

#ifndef SMKOV_DETAIL_LANE_OPS_H
#define SMKOV_DETAIL_LANE_OPS_H

#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cmath>

#include <smkov/ir/r_ops.h>

namespace smkov {
namespace lanes {

// Each operation takes one double per operand or one pack per operand.
#define SM_LANE_UNARY(Name, value)             \
  struct Name {                                \
    template <class R>                         \
    SM_INLINE R operator()(const R& a) const { \
      return value;                            \
    }                                          \
  }
#define SM_LANE_BINARY(Name, value)                        \
  struct Name {                                            \
    template <class R>                                     \
    SM_INLINE R operator()(const R& a, const R& b) const { \
      return value;                                        \
    }                                                      \
  }

SM_LANE_UNARY(Copy, a);
SM_LANE_UNARY(Neg, -a);
SM_LANE_UNARY(Abs, smkov::math::fabs(a));
SM_LANE_UNARY(Sqrt, smkov::math::sqrt(a));
SM_LANE_UNARY(Exp, smkov::math::exp(a));
SM_LANE_UNARY(Expm1, smkov::math::expm1(a));
SM_LANE_UNARY(Log, smkov::math::log(a));
SM_LANE_UNARY(Log1p, smkov::math::log1p(a));
SM_LANE_UNARY(Sin, smkov::math::sin(a));
SM_LANE_UNARY(Cos, smkov::math::cos(a));
SM_LANE_UNARY(Tanh, smkov::math::tanh(a));
SM_LANE_UNARY(Floor, smkov::math::floor(a));
SM_LANE_UNARY(Ceil, smkov::math::ceil(a));
SM_LANE_UNARY(Trunc, smkov::math::trunc(a));
SM_LANE_UNARY(Not, sm_r_ops::logical_not(a));

SM_LANE_BINARY(Add, a + b);
SM_LANE_BINARY(Sub, a - b);
SM_LANE_BINARY(Mul, a* b);
SM_LANE_BINARY(Div, a / b);
SM_LANE_BINARY(Pow, smkov::math::pow(a, b));
SM_LANE_BINARY(Min, sm_r_ops::pmin(a, b));
SM_LANE_BINARY(Max, sm_r_ops::pmax(a, b));
SM_LANE_BINARY(Mod, sm_r_ops::mod(a, b));
SM_LANE_BINARY(IntDiv, sm_r_ops::intdiv(a, b));
SM_LANE_BINARY(Less, sm_r_ops::compared(a, b, a < b));
SM_LANE_BINARY(LessEqual, sm_r_ops::compared(a, b, a <= b));
SM_LANE_BINARY(Greater, sm_r_ops::compared(a, b, a > b));
SM_LANE_BINARY(GreaterEqual, sm_r_ops::compared(a, b, a >= b));
SM_LANE_BINARY(Equal, sm_r_ops::compared(a, b, a == b));
SM_LANE_BINARY(NotEqual, sm_r_ops::compared(a, b, a != b));
SM_LANE_BINARY(And, sm_r_ops::logical_and(a, b));
SM_LANE_BINARY(Or, sm_r_ops::logical_or(a, b));

#undef SM_LANE_UNARY
#undef SM_LANE_BINARY

struct IfElse {
  template <class R>
  SM_INLINE R operator()(const R& test, const R& yes, const R& no) const {
    return sm_r_ops::ifelse(test, yes, no);
  }
};

// An operand with one value per element.
template <int W>
struct Each {
  const double* values;

#if SM_HAVE_SIMD
  SM_INLINE smkov::simd::pack<W> pack(int i) const {
    return smkov::simd::pack<W>::load(values + i);
  }
#endif
  SM_INLINE double value(int i) const {
    return values[i];
  }
};

// An operand with the same value for every element.
template <int W>
struct Same {
  double scalar;
#if SM_HAVE_SIMD
  smkov::simd::pack<W> all;

  explicit SM_INLINE Same(double v) : scalar(v), all(v) {}
  SM_INLINE const smkov::simd::pack<W>& pack(int) const {
    return all;
  }
#else
  explicit SM_INLINE Same(double v) : scalar(v) {}
#endif
  SM_INLINE double value(int) const {
    return scalar;
  }
};

// out[i] = f(operand values at i) for i < n, W elements at a time.
template <int W, class F, class... Operands>
SM_INLINE void map(double* __restrict__ out, int n, const F& f, const Operands&... in) {
  int i = 0;
#if SM_HAVE_SIMD
  for (; i + W <= n; i += W)
    f(in.pack(i)...).store(out + i);
#endif
  for (; i < n; ++i)
    out[i] = f(in.value(i)...);
}

// Pack by pack, so that a pack read back does not wait for single values.
template <int W>
SM_INLINE void fill(double* __restrict__ out, int n, double value) {
  map<W>(out, n, Copy(), Same<W>(value));
}

// The functions below take operands as a pointer and a step: 1 for one value
// per element and 0 for one value.
template <int W, class F>
SM_INLINE void map_unary(double* __restrict__ out, int n, const F& f, const double* a, int da) {
  if (da)
    map<W>(out, n, f, Each<W>{a});
  else
    fill<W>(out, n, f(a[0]));
}

template <int W, class F>
SM_INLINE void map_binary(double* __restrict__ out, int n, const F& f, const double* a, int da,
                          const double* b, int db) {
  if (da && db)
    map<W>(out, n, f, Each<W>{a}, Each<W>{b});
  else if (da)
    map<W>(out, n, f, Each<W>{a}, Same<W>(b[0]));
  else if (db)
    map<W>(out, n, f, Same<W>(a[0]), Each<W>{b});
  else
    fill<W>(out, n, f(a[0], b[0]));
}

template <int W, class F, class A, class B>
SM_INLINE void map_last(double* __restrict__ out, int n, const F& f, const A& a, const B& b,
                        const double* c, int dc) {
  if (dc)
    map<W>(out, n, f, a, b, Each<W>{c});
  else
    map<W>(out, n, f, a, b, Same<W>(c[0]));
}

template <int W, class F>
SM_INLINE void map_ternary(double* __restrict__ out, int n, const F& f, const double* a, int da,
                           const double* b, int db, const double* c, int dc) {
  if (da && db)
    map_last<W>(out, n, f, Each<W>{a}, Each<W>{b}, c, dc);
  else if (da)
    map_last<W>(out, n, f, Each<W>{a}, Same<W>(b[0]), c, dc);
  else if (db)
    map_last<W>(out, n, f, Same<W>(a[0]), Each<W>{b}, c, dc);
  else
    map_last<W>(out, n, f, Same<W>(a[0]), Same<W>(b[0]), c, dc);
}

}  // namespace lanes
}  // namespace smkov

#endif  // SMKOV_DETAIL_LANE_OPS_H
