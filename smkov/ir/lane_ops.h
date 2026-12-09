// Pointwise operations and the loop that applies them to arrays, shared by the
// table interpreter (ir_table.h) and the bytecode evaluator (jit/detail).

#ifndef SMKOV_IR_LANE_OPS_H
#define SMKOV_IR_LANE_OPS_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/ir/r_ops.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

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

namespace smkov {
namespace table {

// ---- elementary functions over an array ---------------------------------------

// The functions of vector_math(), by id.
enum MathFunction {
  MATH_EXP = 0,
  MATH_LOG = 1,
  MATH_LOG1P = 2,
  MATH_EXPM1 = 3,
  MATH_SIN = 4,
  MATH_COS = 5,
  MATH_TANH = 6
};

namespace detail {

namespace sm = smkov::math;

#if SM_HAVE_SIMD
// Apply f to in[0..n), W values at a time. The last partial group is padded,
// so every element goes through the same code path (results do not depend on
// the position of an element in the array).
template <int W, class F>
SM_INLINE void map_simd(const double* in, double* o, std::ptrdiff_t n, F f) {
  typedef smkov::simd::pack<W> P;
  std::ptrdiff_t i = 0;
  for (; i + W <= n; i += W)
    f(P::load(in + i)).store(o + i);
  if (i < n) {
    double ib[W];
    double ob[W];
    for (int j = 0; j < W; ++j)
      ib[j] = in[i + j < n ? i + j : n - 1];
    f(P::load(ib)).store(ob);
    for (int j = 0; i + j < n; ++j)
      o[i + j] = ob[j];
  }
}

template <int W>
SM_INLINE void math_apply(const double* in, double* o, std::ptrdiff_t n, int id) {
  typedef smkov::simd::pack<W> P;
  switch (id) {
    case MATH_EXP:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::exp(v); });
      break;
    case MATH_LOG:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::log(v); });
      break;
    case MATH_LOG1P:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::log1p(v); });
      break;
    case MATH_EXPM1:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::expm1(v); });
      break;
    case MATH_SIN:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::sin(v); });
      break;
    case MATH_COS:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::cos(v); });
      break;
    default:
      map_simd<W>(in, o, n, [](const P& v) __attribute__((always_inline)) { return sm::tanh(v); });
      break;
  }
}

SM_FLATTEN inline void math_base(const double* in, double* o, std::ptrdiff_t n, int id) {
  math_apply<SM_NATIVE_WIDTH>(in, o, n, id);
}
#if SM_X86_DISPATCH
__attribute__((target("avx2,fma"), flatten)) inline void math_avx2(const double* in, double* o,
                                                                   std::ptrdiff_t n, int id) {
  math_apply<4>(in, o, n, id);
}
#endif

#else

inline void math_base(const double* in, double* o, std::ptrdiff_t n, int id) {
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    const double v = in[i];
    o[i] = id == MATH_EXP     ? sm::exp(v)
           : id == MATH_LOG   ? sm::log(v)
           : id == MATH_LOG1P ? sm::log1p(v)
           : id == MATH_EXPM1 ? sm::expm1(v)
           : id == MATH_SIN   ? sm::sin(v)
           : id == MATH_COS   ? sm::cos(v)
                              : sm::tanh(v);
  }
}

#endif

}  // namespace detail

// out[i] = f(in[i]) for the function `id` (MathFunction), i < n. Returns the
// number of values computed together (the SIMD width used, 1 without SIMD).
// Parallelises across OpenMP threads when `threads > 1` and `n >= 32768`.
inline int vector_math(const double* in, double* out, std::ptrdiff_t n, int id, int threads = 1) {
  if (id < MATH_EXP || id > MATH_TANH)
    fail("internal: unknown math function %d", id);
  auto run_slice = [in, out, id](std::ptrdiff_t beg, std::ptrdiff_t len) -> int {
#if SM_X86_DISPATCH
    if (smkov::detail::cpu_has_avx2_fma()) {
      detail::math_avx2(in + beg, out + beg, len, id);
      return 4;
    }
#endif
    detail::math_base(in + beg, out + beg, len, id);
#if SM_HAVE_SIMD
    return SM_NATIVE_WIDTH;
#else
    return 1;
#endif
  };
  if (threads > 1 && n >= 32768) {
    const int team = std::max(1, std::min(threads, static_cast<int>(n / 16384)));
    if (team > 1) {
      int width = 1;
      smkov::threading::run_team(team, [n, &run_slice, &width](int tid, int nt) {
        // Align chunk boundaries to 8 doubles so every SIMD lane is identical.
        const std::ptrdiff_t chunks = (n + 7) / 8;
        const std::ptrdiff_t c_beg = chunks * tid / nt;
        const std::ptrdiff_t c_end = chunks * (tid + 1) / nt;
        const std::ptrdiff_t beg = std::min(n, c_beg * 8);
        const std::ptrdiff_t end = std::min(n, c_end * 8);
        if (end > beg) {
          const int w = run_slice(beg, end - beg);
          if (tid == 0)
            width = w;
        }
      });
      return width;
    }
  }
  return run_slice(0, n);
}

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_IR_LANE_OPS_H
