// Elementary steps of the midpoint quadrature scheme and row-group C layout.
//
// Every solver path (CPU, cohort, Markov, Volterra) computes survival and
// transfer factors with smkov::scheme so all paths agree to last-digit rounding.

#ifndef SMKOV_KERNEL_H
#define SMKOV_KERNEL_H

#include <smkov/base/fastmath.h>

#include <cstddef>
#include <cstring>

extern "C" {

// A compiled leaf (sm_cpp(), sm_native(), or IR JIT): values at clock time t
// for n durations d[0..n), covariates x and parameters par, written to out[0..n).
typedef void (*sm_kernel_row_fn)(double t, const double* d, int n, const double* x,
                                 const double* par, double* out);
// Several rows of one compiled module: row o goes to out[o * out_stride + k].
typedef void (*sm_kernel_multi_row_fn)(double t, const double* d, int n, const double* x,
                                       const double* par, double* out, int out_stride);

// value(b, n, k) = p[b * sb + n * sn + k * sk]
typedef struct {
  const double* p;
  long sb;
  long sn;
  long sk;
} sm_kernel_coord;

// Compiled leaves on one grid that one module evaluates in one call: output o
// of the call goes to out[o * out_stride + k].
typedef struct {
  sm_kernel_multi_row_fn fn;
  sm_kernel_coord t;
  sm_kernel_coord d;
  const double* x;  // covariates, nx per individual, individual-major
  long nx;
  const double* par;  // parameter block
  int outputs;
  int d_distinct;  // leading regular cells with distinct durations (duration limits)
} sm_kernel_group;

}  // extern "C"

// ---- the scheme's elementary steps ------------------------------------------

namespace smkov {
namespace scheme {

// The same native input, including the sign of zero.
SM_INLINE bool same_duration(double a, double b) {
  return a == b && (a != 0.0 || std::signbit(a) == std::signbit(b));
}

// Call native rows on the distinct regular durations and, when different, the
// tail. On the solver grids any tail equal to an active regular duration
// equals the last distinct one. `tail` is -1 when there is no tail cell.
// `row(d, n, out, stride)` writes `outputs` rows of n values, row o at
// out + o * stride; here `out` holds them `stride` cells apart. The packed
// buffers hold one more cell than the regular ones, times `outputs`.
// Return the number of input points sent to the native function.
template <class Row>
SM_INLINE int native_duration_rows(const Row& row, const double* d, int active, int distinct,
                                   int tail, int outputs, int stride, double* out, double* packed_d,
                                   double* packed_out) {
  const bool share_tail = tail >= 0 && same_duration(d[tail], d[distinct - 1]);
  const bool need_tail = tail >= 0 && !share_tail;
  const int points = distinct + need_tail;
  if (!need_tail || distinct == tail) {
    row(d, points, out, stride);
  } else {
    std::memcpy(packed_d, d, sizeof(double) * distinct);
    packed_d[distinct] = d[tail];
    row(packed_d, points, packed_out, points);
    for (int o = 0; o < outputs; ++o) {
      std::memcpy(out + o * stride, packed_out + o * points, sizeof(double) * distinct);
      out[o * stride + tail] = packed_out[o * points + distinct];
    }
  }
  for (int o = 0; o < outputs; ++o) {
    double* values = out + o * stride;
    const double last = values[distinct - 1];
    if (share_tail)
      values[tail] = last;
    for (int k = distinct; k < active; ++k)
      values[k] = last;
  }
  return points;
}

// One native row: native_duration_rows() with a single output.
SM_INLINE int native_duration_row(sm_kernel_row_fn fn, double t, const double* d, const double* x,
                                  const double* par, int active, int distinct, int tail,
                                  double* out, double* packed_d, double* packed_out) {
  const auto row = [&](const double* at, int n, double* values, int) {
    fn(t, at, n, x, par, values);
  };
  return native_duration_rows(row, d, active, distinct, tail, 1, 0, out, packed_d, packed_out);
}

// One thread's rows of a row group: `rows` holds the outputs `stride` cells
// apart, valid for cells [0, A) and the tail of individual b at step n.
struct RowGroupCache {
  double* rows = nullptr;
  long b = -1;
  long n = -1;
  int A = 0;
  int widest = 0;  // the widest A asked at the last (b, n)
};

// The rows of group g for individual b at step n, with at least the active
// cells [0, A). Every output is evaluated in the call that the first of them
// needs. `points` receives the number of input points evaluated (0 when the
// cached rows serve). `Kr` is the number of regular cells, `tail` the tail
// cell or -1, and the packed buffers hold `stride + 1` cells, times the outputs.
SM_INLINE const double* group_rows(const sm_kernel_group& g, long b, long n, int A, int Kr,
                                   int tail, int stride, RowGroupCache& cache, double* packed_d,
                                   double* packed_out, int& points) {
  const bool same = cache.b == b && cache.n == n;
  if (same && cache.A >= A) {
    cache.widest = cache.widest > A ? cache.widest : A;
    points = 0;
    return cache.rows;
  }
  // The members of a group ask with the active width of their own state, which grows by at
  // most one cell a step: one call as wide as the widest member of the last step, plus one,
  // serves them all; a wider request evaluates again.
  const int reach = n + 1 < Kr ? static_cast<int>(n + 1) : Kr;
  const int wanted = same ? A : cache.widest + 1;
  const int capped = wanted < reach ? wanted : reach;
  const int width = A > capped ? A : capped;
  cache.widest = same ? (cache.widest > A ? cache.widest : A) : A;
  const double* x = g.x + b * g.nx;
  const double* d = g.d.p + b * g.d.sb + n * g.d.sn;
  const double t = g.t.p[b * g.t.sb + n * g.t.sn];
  const auto row = [&](const double* at, int count, double* out, int out_stride) {
    g.fn(t, at, count, x, g.par, out, out_stride);
  };
  points = native_duration_rows(row, d, width, width < g.d_distinct ? width : g.d_distinct, tail,
                                g.outputs, stride, cache.rows, packed_d, packed_out);
  cache.b = b;
  cache.n = n;
  cache.A = width;
  return cache.rows;
}

// Small-argument threshold for the polynomial expm1. For 0 <= x < 0.25 the
// degree-11 Taylor series truncated after x^11 / 12! has relative error < 1.2e-17
// (< 0.06 ULP in IEEE-754 float64), while eliminating exp()/expm1() for all
// typical step hazards up to 0.25 per step (e.g. 3.0/yr at monthly steps).
constexpr double kPolyMax = 0.25;

// For x in [0, kPolyMax): -expm1(-x) / x = sum_j (-x)^j / (j + 1)!, evaluated
// branch-free with Estrin's scheme to shorten the dependency chain
// (truncation error < 1.2e-17 relative over [0, 0.25)).
template <class T>
SM_INLINE T transfer_poly(const T& x) {
  const T y = -x;
  const T y2 = y * y;
  const T y4 = y2 * y2;
  const T y8 = y4 * y4;
  const T p01 = T(1.0) + y * 0.5;
  const T p23 = T(1.0 / 6.0) + y * (1.0 / 24.0);
  const T p45 = T(1.0 / 120.0) + y * (1.0 / 720.0);
  const T p67 = T(1.0 / 5040.0) + y * (1.0 / 40320.0);
  const T p89 = T(1.0 / 362880.0) + y * (1.0 / 3628800.0);
  const T pab = T(1.0 / 39916800.0) + y * (1.0 / 479001600.0);
  const T q0 = p01 + y2 * p23;
  const T q1 = p45 + y2 * p67;
  const T q2 = p89 + y2 * pab;
  return (q0 + y4 * q1) + y8 * q2;
}

// Transfer factor (1 - exp(-x)) / x of a total hazard x over one step (1 at 0).
SM_INLINE double transfer_factor(double total) {
  if (total >= 0.0 && total < kPolyMax)
    return transfer_poly(total);
  if (total <= 0.0)
    return 1.0;
  return -math::expm1(-total) / total;
}

// em = expm1(-x) and tf = -em / x (1 at zero) for one total.
SM_INLINE void survival_one(double x, double& em, double& tf) {
  if (x >= 0.0 && x < kPolyMax) {
    tf = transfer_poly(x);
    em = -x * tf;
  } else {
    // outside the polynomial's range: large, negative or NaN
    em = math::expm1(-x);
    tf = x <= 0.0 ? 1.0 : -em / x;
  }
}

// exp(-tot / 2) reusing em = expm1(-tot) where that is accurate.
SM_INLINE double half_survival(double tot, double em) {
  if (tot >= 0.0 && tot < kPolyMax)
    return std::sqrt(1.0 + em);
  return math::exp(-0.5 * tot);
}

#if SM_HAVE_SIMD
// The row loops run for every duration cell of every state at every step.
// Whole groups of four cells are computed with the package's SIMD type
// instead of a plain loop: with R's default flags the compiler may not
// evaluate floating-point code speculatively (it could raise an exception
// flag) and must keep the C library's errno for sqrt(), so plain loops are
// compiled as scalar code with a branch per cell. A group of four is lowered
// to what the calling function is compiled for: one AVX2 register, or two
// SSE2/NEON ones. The arithmetic per cell is the same as in the scalar
// functions above, so a cell gets the same value in either.
constexpr int kQuad = 4;
typedef simd::pack<kQuad> quad;

SM_COLD void survival_fallback(const double* tot, double* em, double* tf, int n) {
  for (int i = 0; i < n; ++i)
    survival_one(tot[i], em[i], tf[i]);
}

SM_COLD void half_survival_fallback(const double* tot, const double* em, double* mf, int n) {
  for (int i = 0; i < n; ++i)
    mf[i] = half_survival(tot[i], em[i]);
}

// Square root of values that cannot be negative. Taking the absolute value
// first shows the compiler that the C library's error path is unreachable, so
// the four lanes become one vector instruction.
SM_INLINE quad sqrt_nonneg(const quad& a) {
  quad r;
  for (int i = 0; i < kQuad; ++i)
    r.v[i] = __builtin_sqrt(__builtin_fabs(a.v[i]));
  return r;
}

SM_INLINE simd::dual_pack<kQuad> sqrt_nonneg(const simd::dual_pack<kQuad>& a) {
  return simd::dual_pack<kQuad>(sqrt_nonneg(a.lo), sqrt_nonneg(a.hi));
}

#endif

// em[k] = expm1(-tot[k]) and tf[k] = -em / tot (1 at zero) for k in [0, n).
// Processes two groups of four cells per iteration when available to hide the
// polynomial latency, then one group at a time; a trailing partial group is
// covered by one group ending at the last cell (outputs never overlap inputs).
// Rows shorter than a group (a state tracked as one total, the tail cell, the
// first steps) take the scalar form.
SM_INLINE void survival_terms(const double* tot, double* em, double* tf, int n) {
  int k = 0;
#if SM_HAVE_SIMD
  if (n >= 2 * kQuad) {
    for (; k + 2 * kQuad <= n; k += 2 * kQuad) {
      const quad x0 = quad::load(tot + k);
      const quad x1 = quad::load(tot + k + kQuad);
      const auto f0 = (x0 >= 0.0) && (x0 < kPolyMax);
      const auto f1 = (x1 >= 0.0) && (x1 < kPolyMax);
      if (__builtin_expect(simd::all(f0 & f1), 1)) {
        const quad t0 = transfer_poly(x0);
        const quad t1 = transfer_poly(x1);
        (-x0 * t0).store(em + k);
        t0.store(tf + k);
        (-x1 * t1).store(em + k + kQuad);
        t1.store(tf + k + kQuad);
      } else {
        survival_fallback(tot + k, em + k, tf + k, 2 * kQuad);
      }
    }
  }
  if (n >= kQuad) {
    for (; k < n; k += kQuad) {
      if (k > n - kQuad)
        k = n - kQuad;
      const quad x = quad::load(tot + k);
      const auto fast = (x >= 0.0) && (x < kPolyMax);
      if (__builtin_expect(simd::all(fast), 1)) {
        const quad t = transfer_poly(x);
        (-x * t).store(em + k);
        t.store(tf + k);
      } else {
        survival_fallback(tot + k, em + k, tf + k, kQuad);
      }
    }
    return;
  }
#endif
  for (; k < n; ++k)
    survival_one(tot[k], em[k], tf[k]);
}

// mf[k] = exp(-tot[k] / 2) for k in [0, n), given em[k] = expm1(-tot[k]).
SM_INLINE void half_survival_terms(const double* tot, const double* em, double* mf, int n) {
  int k = 0;
#if SM_HAVE_SIMD
  if (n >= 2 * kQuad) {
    for (; k + 2 * kQuad <= n; k += 2 * kQuad) {
      const quad x0 = quad::load(tot + k);
      const quad x1 = quad::load(tot + k + kQuad);
      const auto f0 = (x0 >= 0.0) && (x0 < kPolyMax);
      const auto f1 = (x1 >= 0.0) && (x1 < kPolyMax);
      if (__builtin_expect(simd::all(f0 & f1), 1)) {
        sqrt_nonneg(1.0 + quad::load(em + k)).store(mf + k);
        sqrt_nonneg(1.0 + quad::load(em + k + kQuad)).store(mf + k + kQuad);
      } else {
        half_survival_fallback(tot + k, em + k, mf + k, 2 * kQuad);
      }
    }
  }
  if (n >= kQuad) {
    for (; k < n; k += kQuad) {
      if (k > n - kQuad)
        k = n - kQuad;
      const quad x = quad::load(tot + k);
      const auto fast = (x >= 0.0) && (x < kPolyMax);
      if (__builtin_expect(simd::all(fast), 1)) {
        sqrt_nonneg(1.0 + quad::load(em + k)).store(mf + k);
      } else {
        half_survival_fallback(tot + k, em + k, mf + k, kQuad);
      }
    }
    return;
  }
#endif
  for (; k < n; ++k)
    mf[k] = half_survival(tot[k], em[k]);
}

// Mass surviving one step, given em = expm1(-total hazard); never negative.
SM_INLINE double survive_em(double value, double em) {
  double s = value + value * em;
  return s < 0.0 ? 0.0 : s;
}

}  // namespace scheme
}  // namespace smkov

#endif
