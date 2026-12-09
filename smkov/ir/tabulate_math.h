// Dispatch and vector evaluation of elementary functions.

#ifndef SMKOV_DETAIL_TABULATE_MATH_H
#define SMKOV_DETAIL_TABULATE_MATH_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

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

#endif  // SMKOV_DETAIL_TABULATE_MATH_H
