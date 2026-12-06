// smkov row-function interface: compiled intensities and payments.
//
// A row function gives the value of an intensity or payment for one
// individual at clock time t and n durations d[0..n), reading the
// individual's data columns x and the parameter values par. The solver calls
// it through a plain function pointer, so a row function can come from any
// shared library or language binding. This header has no dependency on any
// language runtime; each binding wraps the pointers for its own language (the
// R package in smkov_plugin.h).
//
// Two ways to write one:
//   * typed: void f(double t, const double* d, int n, const Inputs<D, P>& in,
//     double* out), turned into an sm_row_fn by detail::typed_trampoline;
//   * point: SM_POINT_FUNCTION(name, D, P) { ... return value at (t, d); },
//     evaluated several durations at a time with SIMD; point_functions<name>()
//     gives the row and point-list functions for the CPU in use.

#ifndef SMKOV_CORE_PLUGIN_H
#define SMKOV_CORE_PLUGIN_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "fastmath.h"

namespace smkov {

// Interface version; bump when sm_row_fn or the pointer tag changes.
constexpr int kPluginAbi = 2;
constexpr int kPluginMagic = 0x534D5250;  // "SMRP"

typedef void (*sm_row_fn)(double t, const double* d, int n, const double* x, const double* par,
                          double* out);

// Optional companion of a row function: values at n points (t[i], d[i]) of
// one individual. smkov uses it to tabulate along the initial point
// masses, where time and duration advance together.
typedef void (*sm_points_fn)(const double* t, const double* d, int n, const double* x,
                             const double* par, double* out);

// Fast, accurate elementary functions: smkov::exp(), and the full set
// in smkov::math (exp, log, log1p, expm1, sin, cos, tanh, sigmoid).
using math::exp;

template <int N_DATA, int N_PARAMS>
class Inputs {
  static_assert(N_DATA >= 0 && N_DATA <= 256, "smkov: N_DATA must be in 0..256");
  static_assert(N_PARAMS >= 0 && N_PARAMS <= 4096, "smkov: N_PARAMS must be in 0..4096");

 public:
  static constexpr int n_data = N_DATA;
  static constexpr int n_params = N_PARAMS;

  Inputs(const double* x, const double* par) : x_(x), par_(par) {}

  // Data column I of the individual (order as declared in sm_native(data =)).
  template <int I>
  double x() const {
    static_assert(I >= 0 && I < N_DATA, "smkov: data column index out of range");
    return x_[I];
  }

  // Parameter value I (order as declared in sm_native(params =)).
  template <int I>
  double par() const {
    static_assert(I >= 0 && I < N_PARAMS, "smkov: parameter index out of range");
    return par_[I];
  }

  // Pointer to parameter values I .. I + LEN - 1, for vector parameters such
  // as coefficient or weight blocks; the range is checked by the compiler.
  template <int I, int LEN>
  const double* par_block() const {
    static_assert(I >= 0 && LEN >= 1 && I + LEN <= N_PARAMS, "smkov: parameter block out of range");
    return par_ + I;
  }

 private:
  const double* x_;
  const double* par_;
};

template <int N_DATA, int N_PARAMS>
using typed_row_fn = void (*)(double t, const double* d, int n, const Inputs<N_DATA, N_PARAMS>& in,
                              double* out);

namespace detail {
template <int N_DATA, int N_PARAMS, typed_row_fn<N_DATA, N_PARAMS> F>
void typed_trampoline(double t, const double* d, int n, const double* x, const double* par,
                      double* out) {
  F(t, d, n, Inputs<N_DATA, N_PARAMS>(x, par), out);
}
}  // namespace detail

// ---------------------------------------------------------------------------
// Point interface: write the value at ONE point (t, d) as a function template
// over the number type `real`, and let smkov evaluate it for several
// durations at a time with SIMD.
//
//   SM_POINT_FUNCTION(disabled_mortality, 1, 3) {
//     SM_USING_MATH;                             // fast exp, log, tanh, ...
//     const double level = in.par<0>() * exp(in.par<1>() * (in.x<0>() - 20.0));
//     return level * exp(in.par<1>() * t) * (1.0 + in.par<2>() * exp(-d));
//   }
//
// Rules for the body: declare values that depend on t or d as `real` (or
// `auto`), everything else may be `double`. Comparisons of `real` values
// cannot be used in `if` or `?:`; write select(d >= w, a, b) instead of
// d >= w ? a : b. Loops with fixed bounds, local arrays of `real` and all
// functions from SM_USING_MATH are fine. Helper functions that take or
// return `real` must be marked SM_INLINE.
//
// The package is compiled with the default flags of R. On x86-64 the header
// additionally compiles an AVX2 + FMA version of each function and picks it
// when the CPU running the code supports it, so one binary package is both
// portable and fast.
// ---------------------------------------------------------------------------

#define SM_USING_MATH           \
  using smkov::math::exp;       \
  using smkov::math::expm1;     \
  using smkov::math::log;       \
  using smkov::math::log1p;     \
  using smkov::math::sin;       \
  using smkov::math::cos;       \
  using smkov::math::tanh;      \
  using smkov::math::sigmoid;   \
  using smkov::math::softplus;  \
  using smkov::math::sqrt;      \
  using smkov::math::fabs;      \
  using smkov::math::fmin;      \
  using smkov::math::fmax;      \
  using smkov::math::pow;       \
  using smkov::math::select;    \
  using smkov::math::sm_dot;    \
  using smkov::math::sm_affine; \
  using smkov::math::indicator; \
  using smkov::math::floor;     \
  using smkov::math::ceil;      \
  using smkov::math::round;     \
  using smkov::math::trunc;     \
  using smkov::math::log2;      \
  using smkov::math::log10;     \
  using smkov::math::sm_lookup; \
  using smkov::math::sm_interp

// Declares the point function object `name` reading N_DATA data columns and
// N_PARAMS parameter values; the function body follows the macro.
#define SM_POINT_FUNCTION(name, N_DATA, N_PARAMS)                                         \
  struct name {                                                                           \
    using In = smkov::Inputs<N_DATA, N_PARAMS>;                                           \
    template <class real>                                                                 \
    static SM_INLINE real eval(const real t, const real d, const In& in);                 \
  };                                                                                      \
  template <class real>                                                                   \
  SM_INLINE real name::eval([[maybe_unused]] const real t, [[maybe_unused]] const real d, \
                            [[maybe_unused]] const In& in)

// Declares a point function object that also carries its C++ source text so
// smkov can classify it as tier A-opaque and inspect or inline its body.
// Write the function body as the fourth argument (without outer braces):
//
//   SM_POINT_SOURCE(recovery, 0, 3,
//     SM_USING_MATH;
//     return in.par<0>() * exp(-in.par<1>() * d) + in.par<2>();
//   );
#define SM_POINT_SOURCE(name, N_DATA, N_PARAMS, ...)                                         \
  struct name {                                                                              \
    using In = smkov::Inputs<N_DATA, N_PARAMS>;                                              \
    static constexpr const char* sm_source = #__VA_ARGS__;                                   \
    template <class real>                                                                    \
    static SM_INLINE real eval([[maybe_unused]] const real t, [[maybe_unused]] const real d, \
                               [[maybe_unused]] const In& in) {                              \
      __VA_ARGS__                                                                            \
    }                                                                                        \
  }

#if SM_HAVE_SIMD
#if defined(__AVX512F__)
#define SM_NATIVE_WIDTH 8
#elif defined(__AVX__)
#define SM_NATIVE_WIDTH 4
#else
#define SM_NATIVE_WIDTH 2
#endif
#define SM_FLATTEN __attribute__((flatten))
#else
#define SM_NATIVE_WIDTH 1
#define SM_FLATTEN
#endif

// A second, AVX2 + FMA copy of each point function, chosen at run time.
// Not needed when the whole file is already compiled for AVX2. On Windows
// the GNU toolchain cannot keep the stack aligned for 256-bit values, so the
// copy is only built when the including package asks the assembler for
// unaligned moves (-DSMKOV_WIN_AVX2 -Wa,-muse-unaligned-vector-move on
// x86-64, in the lines smkov::sm_package_flags() prints for
// src/Makevars.win).
#if SM_HAVE_SIMD && defined(__x86_64__) && !defined(__AVX2__) && \
    (!defined(_WIN32) || defined(SMKOV_WIN_AVX2)) && !defined(SMKOV_NO_DISPATCH)
#define SM_X86_DISPATCH 1
#else
#define SM_X86_DISPATCH 0
#endif

// Runtime AVX-512 dispatch (Linux/macOS x86-64; Windows MinGW 16-byte stacks
// keep AVX2 dispatch unless compiled natively with -mavx512f).
#if SM_X86_DISPATCH && !defined(_WIN32) && !defined(__AVX512F__)
#define SM_X86_AVX512_DISPATCH 1
#else
#define SM_X86_AVX512_DISPATCH 0
#endif

namespace detail {

#if SM_HAVE_SIMD
// f(t, d) for the durations d[0..n), W at a time; the last partial group is
// padded with the final duration so no value outside the row is evaluated.
// When FixedWidth is false (the normal path), single-point calls run scalar
// directly instead of padding W copies through a full SIMD pack.
template <int W, bool FixedWidth = false, class Eval>
SM_INLINE void row_simd(const Eval& f, double t, const double* d, int n, double* out) {
  if constexpr (!FixedWidth) {
    if (n == 1) {
      out[0] = f(t, d[0]);
      return;
    }
  }
  int k = 0;
  if constexpr (!FixedWidth && W <= 4) {
    typedef simd::dual_pack<W> D;
    const D tp2(t);
    for (; k + 2 * W <= n; k += 2 * W)
      f(tp2, D::load(d + k)).store(out + k);
  }
  typedef simd::pack<W> P;
  const P tp(t);
  for (; k + W <= n; k += W)
    f(tp, P::load(d + k)).store(out + k);
  if (k < n) {
    double db[W];
    double ob[W];
    for (int i = 0; i < W; ++i)
      db[i] = d[k + i < n ? k + i : n - 1];
    f(tp, P::load(db)).store(ob);
    for (int i = 0; k + i < n; ++i)
      out[k + i] = ob[i];
  }
}

// Same as row_simd, but passes the row's constant clock time `t` as a scalar
// `double` instead of broadcasting it to a SIMD pack, allowing the compiler to
// hoist time- and covariate-only subexpressions out of the duration loop.
template <int W, bool FixedWidth = false, class Eval>
SM_INLINE void row_simd_t(const Eval& f, double t, const double* d, int n, double* out) {
  if constexpr (!FixedWidth) {
    if (n == 1) {
      out[0] = f(t, d[0]);
      return;
    }
  }
  int k = 0;
  if constexpr (!FixedWidth && W <= 4) {
    typedef simd::dual_pack<W> D;
    for (; k + 2 * W <= n; k += 2 * W)
      f(t, D::load(d + k)).store(out + k);
  }
  typedef simd::pack<W> P;
  for (; k + W <= n; k += W)
    f(t, P::load(d + k)).store(out + k);
  if (k < n) {
    double db[W];
    double ob[W];
    for (int i = 0; i < W; ++i)
      db[i] = d[k + i < n ? k + i : n - 1];
    f(t, P::load(db)).store(ob);
    for (int i = 0; k + i < n; ++i)
      out[k + i] = ob[i];
  }
}
#endif

template <class Eval>
SM_INLINE void row_scalar(const Eval& f, double t, const double* d, int n, double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = f(t, d[k]);
}

#if SM_HAVE_SIMD
// f(t[i], d[i]) for i < n, W points at a time (last group padded).
template <int W, bool FixedWidth = false, class Eval>
SM_INLINE void points_simd(const Eval& f, const double* t, const double* d, int n, double* out) {
  if constexpr (!FixedWidth) {
    if (n == 1) {
      out[0] = f(t[0], d[0]);
      return;
    }
  }
  int k = 0;
  if constexpr (!FixedWidth && W <= 4) {
    typedef simd::dual_pack<W> D;
    for (; k + 2 * W <= n; k += 2 * W)
      f(D::load(t + k), D::load(d + k)).store(out + k);
  }
  typedef simd::pack<W> P;
  for (; k + W <= n; k += W)
    f(P::load(t + k), P::load(d + k)).store(out + k);
  if (k < n) {
    double tb[W];
    double db[W];
    double ob[W];
    for (int i = 0; i < W; ++i) {
      const int j = k + i < n ? k + i : n - 1;
      tb[i] = t[j];
      db[i] = d[j];
    }
    f(P::load(tb), P::load(db)).store(ob);
    for (int i = 0; k + i < n; ++i)
      out[k + i] = ob[i];
  }
}
#endif

template <class Eval>
SM_INLINE void points_scalar(const Eval& f, const double* t, const double* d, int n, double* out) {
  for (int k = 0; k < n; ++k)
    out[k] = f(t[k], d[k]);
}

// A C++ exception must never travel from a compiled function into the solver
// (it would cross a shared-library boundary inside a parallel region). The
// wrappers below catch everything and report the failure as NaN results,
// which smkov turns into an ordinary R error.
inline void fail_row(double* out, int n) {
  for (int k = 0; k < n; ++k)
    out[k] = std::nan("");
}

template <class F>
SM_FLATTEN void point_row_base(double t, const double* d, int n, const double* x, const double* par,
                               double* out) {
  try {
    const typename F::In in(x, par);
#if SM_HAVE_SIMD
    row_simd<SM_NATIVE_WIDTH>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
#else
    row_scalar([&in](double tt, double dd) { return F::eval(tt, dd, in); }, t, d, n, out);
#endif
  } catch (...) {
    fail_row(out, n);
  }
}

#if SM_X86_DISPATCH
template <class F>
__attribute__((target("avx2,fma"), flatten)) void point_row_avx2(double t, const double* d, int n,
                                                                 const double* x, const double* par,
                                                                 double* out) {
  try {
    const typename F::In in(x, par);
    row_simd<4>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
  } catch (...) {
    fail_row(out, n);
  }
}
#endif

template <class F>
SM_FLATTEN void point_points_base(const double* t, const double* d, int n, const double* x,
                                  const double* par, double* out) {
  try {
    const typename F::In in(x, par);
#if SM_HAVE_SIMD
    points_simd<SM_NATIVE_WIDTH>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
#else
    points_scalar([&in](double tt, double dd) { return F::eval(tt, dd, in); }, t, d, n, out);
#endif
  } catch (...) {
    fail_row(out, n);
  }
}

#if SM_X86_DISPATCH
template <class F>
__attribute__((target("avx2,fma"), flatten)) void point_points_avx2(
    const double* t, const double* d, int n, const double* x, const double* par, double* out) {
  try {
    const typename F::In in(x, par);
    points_simd<4>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
  } catch (...) {
    fail_row(out, n);
  }
}
#endif

#if SM_X86_AVX512_DISPATCH
template <class F>
__attribute__((target("avx512f,avx512dq,avx512vl,fma"), flatten)) void point_row_avx512(
    double t, const double* d, int n, const double* x, const double* par, double* out) {
  try {
    const typename F::In in(x, par);
    row_simd<8>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
  } catch (...) {
    fail_row(out, n);
  }
}

template <class F>
__attribute__((target("avx512f,avx512dq,avx512vl,fma"), flatten)) void point_points_avx512(
    const double* t, const double* d, int n, const double* x, const double* par, double* out) {
  try {
    const typename F::In in(x, par);
    points_simd<8>(
        [&in](auto tt, auto dd) __attribute__((always_inline)) { return F::eval(tt, dd, in); }, t,
        d, n, out);
  } catch (...) {
    fail_row(out, n);
  }
}
#endif

// Also true in a file that is compiled for AVX2 as a whole and has no dispatch.
inline bool cpu_has_avx2_fma() {
#if SM_X86_DISPATCH || (SM_HAVE_SIMD && defined(__x86_64__) && defined(__AVX2__))
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

inline bool cpu_has_avx512() {
#if SM_X86_AVX512_DISPATCH
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

template <class F, class = void>
struct point_source_of {
  static constexpr const char* value() {
    return nullptr;
  }
};

template <class F>
struct point_source_of<F, std::void_t<decltype(F::sm_source)>> {
  static constexpr const char* value() {
    return F::sm_source;
  }
};

}  // namespace detail

// The row function and its point-list companion for the point function
// object `F`, in the fastest version the CPU running the code supports.
struct point_fns {
  sm_row_fn row;
  sm_points_fn points;
};

template <class F>
inline point_fns point_functions() {
  point_fns out{&detail::point_row_base<F>, &detail::point_points_base<F>};
#if SM_X86_AVX512_DISPATCH
  if (detail::cpu_has_avx512()) {
    out.row = &detail::point_row_avx512<F>;
    out.points = &detail::point_points_avx512<F>;
    return out;
  }
#endif
#if SM_X86_DISPATCH
  if (detail::cpu_has_avx2_fma()) {
    out.row = &detail::point_row_avx2<F>;
    out.points = &detail::point_points_avx2<F>;
  }
#endif
  return out;
}

}  // namespace smkov

#endif  // SMKOV_CORE_PLUGIN_H
