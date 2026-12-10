// smkov kernel interface and the elementary steps of the scheme.
//
// Two things live here, because every solver kernel needs both and must agree
// on them to the last bit:
//
//   1. smkov::scheme: the survival and transfer factors of the midpoint
//      scheme. The package's generic kernel and
//      every kernel generated for one model compute them with these
//      functions, so all kernels give the same numbers (to 1e-12 relative;
//      in practice to the last bits, which fused multiply-add can move).
//   2. The kernel interface: the one function a kernel exports, and the
//      plain C layout of everything it reads and writes (sm_kernel_io).
//
// A kernel solves individuals over the whole horizon on plain arrays. It
// never calls R, never allocates, has no global state, starts no threads and
// lets no exception escape: threads, interrupts, error reporting and every
// check of the inputs belong to the host, which validates
// all arrays before the first kernel call. The header includes no R headers.

#ifndef SMKOV_KERNEL_H
#define SMKOV_KERNEL_H

#include <smkov/base/fastmath.h>

#include <cstddef>
#include <cstring>

// ---- the kernel interface (plain C layout) ----------------------------------

// Version of the layout below; part of the cache key of every generated kernel.
#define SM_KERNEL_ABI 7

extern "C" {

// A compiled leaf (sm_cpp(), sm_native()): values at clock time t for n
// durations d[0..n), covariates x and parameters par, written to out[0..n).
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

// One factor of a product: a table (fn == null) or a compiled leaf.
typedef struct {
  const double* p;  // table: value(b, n, k) = p[b * sb + n * sn + k * sk]; sk is 0 or 1
  long sb;
  long sn;
  long sk;
  sm_kernel_row_fn fn;  // compiled leaf, or null
  // its time and duration coordinates
  sm_kernel_coord t;
  sm_kernel_coord d;
  const double* x;  // covariates, nx per individual, individual-major
  long nx;
  const double* par;  // parameter block
  int d_distinct;     // leading regular cells with distinct durations (duration limits)
  // A compiled leaf that a row group evaluates with others: the group's index in
  // sm_kernel_io::groups and this leaf's output in it, or group -1.
  int group;
  int output;
} sm_kernel_factor;

// Compiled leaves on one grid that one module evaluates in one call: output o
// of the call goes to out[o * out_stride + k]. Run-time data, like the factors.
typedef struct {
  sm_kernel_multi_row_fn fn;
  sm_kernel_coord t;
  sm_kernel_coord d;
  const double* x;  // covariates, nx per individual, individual-major
  long nx;
  const double* par;  // parameter block
  int outputs;
  int d_distinct;  // as for a factor
} sm_kernel_group;

// Everything a kernel reads and writes for one batch of B individuals.
//
// factors[] holds the factors of the expressions in plan order: for each
// state its exits (grid, then point expression), then each task (grid, point,
// inflow, chain, value), then each attachment's weight, then each view's
// mid-step and left weights; within an expression, terms in order and the
// factors of a term in order. A table factor that reads the same values with
// the same strides as an earlier factor of an expression of the same kind is
// not repeated: the structure names it by the earlier one's index. A
// generated kernel knows the structure and indexes this array directly; the
// generic kernel reads its own parsed copy.
//
// Outputs (T = R + 1 recording times, r = 0 is the start):
//   rec[type][r + T * (b + B * s)]                 types 0-3, see rec_mask
//   rec[4][r + T * (b + B * s) + T * B * S * k]     regular density cells
//   stream[(b * R + r - 1) * n_stream + j]          streamed view leaves
//   terminal[b * n_terminal + j]                     terminal view leaves
typedef struct {
  int abi;  // SM_KERNEL_ABI
  int B;
  int S;
  int N;
  int Kr;
  int Wt;
  int has_tail;
  double h;
  int record_every;
  int R;
  int rec_mask;
  int n_stream;
  int n_terminal;
  int n_factors;
  const sm_kernel_factor* factors;
  int n_tasks;
  const int* const* ev_idx;    // per task: event step per individual (-1 none), or null
  const int* const* dur_cell;  // per task: density cell per individual (-1 none), or null
  const int* const* dur_trig;  // per task: point-mass trigger step (-1 none), or null
  // What does not read along individuals (stride 0, no covariates), so that a
  // kernel solving a group can compute it once. Run-time data, like the
  // strides it is read from: per task 1 if no factor of its expressions does,
  // and 1 if no attachment or view weight does.
  const unsigned char* task_b_free;
  int weights_b_free;
  const double* init;  // initial point masses, B x S, individual-major
  // Compiled rows shared within a step: the structure numbers the row slots
  // (nat<index, slot, ...>), and slot_cache[slot] is the cache slot it uses in
  // this batch. Rows whose grids are equal only by value (two equal duration
  // limits) map to one cache slot, so they are evaluated once.
  const int* slot_cache;
  double* rec[5];
  double* stream;
  double* terminal;
  // The model's structure as the host parsed it: everything that decides the
  // shape of a kernel and nothing that is run-time data. It is the key of a
  // generated kernel. Solver::build_io() supplies this key to the kernel.
  const char* structure;
  void* model;  // the generic kernel's parsed model; unused by generated kernels
  // Optional per-individual step count (length B, 1 <= stop_step[b] <= N), or null for uniform N.
  const int* stop_step;
  // Optional flat array of per-source scalar coefficients for weighted views (null when all 1.0).
  const double* view_coeff;
  // The row groups that factors name in sm_kernel_factor::group.
  int n_groups;
  const sm_kernel_group* groups;
} sm_kernel_io;

// Solve the `count` individuals members[0..count) over the whole horizon.
// The host passes several when they share everything that drives the states:
// every exit hazard of every state, on the grid and along the point masses, is the same for all of them, and so are their
// initial point masses. A kernel may then solve the states once and evaluate
// only the cashflows per member. A kernel whose sm_kernel_lanes_fn returns
// L > 1 also takes up to L individuals who share nothing and must then
// solve each as if it were alone. `work` is the calling thread's workspace of
// sm_kernel_work_fn(io) bytes, 64-byte aligned, and `slot` the calling
// thread's index. Writes only the members' places in the outputs, which the
// host has set to zero before the first call. Returns 0, or 1 if a compiled
// leaf threw (the outputs are then undefined).
typedef int (*sm_kernel_solve_fn)(const sm_kernel_io* io, const int* members, int count, int slot,
                                  void* work);
// Bytes of workspace per thread.
typedef std::size_t (*sm_kernel_work_fn)(const sm_kernel_io* io);
// How many individuals who share nothing the kernel solves together (one per
// SIMD lane); 1 if it solves them one at a time. Optional: a kernel without it
// gets one such individual per call.
typedef int (*sm_kernel_lanes_fn)(void);
// 0 if io has the structure the kernel was made for (ABI, states, factors and
// their kinds and axes, tasks, outputs); the host calls it once before
// solving and refuses the kernel otherwise.
typedef int (*sm_kernel_check_fn)(const sm_kernel_io* io);

}  // extern "C"

namespace smkov {

// ---- the layout of a generated kernel ------------------------------------------

// A kernel generated for a model (smkov/fused.h) unfolds its states, tasks,
// attachments and views. Up to kFusedInlineStates states it inlines all of
// them into one function per pass; above, the code of each state, task,
// attachment and view is compiled as a function of its own. The optimizer's
// cost grows faster than linearly in the size of one function (measured at
// R's optimization level: 36 states with payments 59 s, 72 states 184 s and
// 2.8 GB; as separate functions 20 s and 47 s), while separate functions
// cost one call each per step (measured: about 10 % of the warm solve at 16
// and 24 states, for a compile 2.2-2.6 times faster). Run time comes first,
// so only models whose compile runs into minutes and gigabytes switch. The
// host reads the same rule to report what was chosen.
constexpr int kFusedInlineStates = 32;
constexpr bool fused_outlined(int states) {
  return states > kFusedInlineStates;
}

}  // namespace smkov

// ---- the scheme's elementary steps ------------------------------------------

namespace smkov {
namespace scheme {

// Diagnostic workspace footer, with one value per state in each block.
// The two native-factor blocks follow these state counters.
enum KernelStateCounter {
  kPointUpdates,
  kDensityCells,
  kDensityOutputCells,
  kDensityFluxReads,
  kDensityPaymentReads,
  kDensityAdvanceReads,
  kDensityWrites,
  kDensityRepeatReads,
  kDensityRepeatWrites,
  kDensityFirstReadStep,
  kDensityFirstReadCell,
  kDensityFirstWriteStep,
  kDensityFirstWriteCell,
  kStateCounterCount
};

// One-based diagnostic coordinates. A zero step denotes no repeat yet.
SM_INLINE void first_density_repeat(double& step, double& cell, double n, double k) {
  if (n != 0 && (step == 0 || n < step || (n == step && k < cell))) {
    step = n;
    cell = k;
  }
}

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

// Small-argument threshold for the polynomial expm1. For 0 <= x < 0.5 the
// degree-13 Taylor series truncated after x^13 / 14! has relative error < 6e-17
// (< 0.3 ULP in IEEE-754 float64), while eliminating exp()/expm1() for all
// typical step hazards up to 0.5 per step.
constexpr double kPolyMax = 0.5;

// For x in [0, kPolyMax): -expm1(-x) / x = sum_j (-x)^j / (j + 1)!, evaluated
// branch-free with Estrin's scheme to shorten the dependency chain
// (truncation error < 6e-17 relative over [0, 0.5)).
template <class T>
SM_INLINE T transfer_poly(const T& x) {
  const T y = -x;
  const T y2 = y * y;
  const T y4 = y2 * y2;
  const T y8 = y4 * y4;
  const T y12 = y8 * y4;
  const T p01 = T(1.0) + y * 0.5;
  const T p23 = T(1.0 / 6.0) + y * (1.0 / 24.0);
  const T p45 = T(1.0 / 120.0) + y * (1.0 / 720.0);
  const T p67 = T(1.0 / 5040.0) + y * (1.0 / 40320.0);
  const T p89 = T(1.0 / 362880.0) + y * (1.0 / 3628800.0);
  const T pab = T(1.0 / 39916800.0) + y * (1.0 / 479001600.0);
  const T pcd = T(1.0 / 6227020800.0) + y * (1.0 / 87178291200.0);
  const T q0 = p01 + y2 * p23;
  const T q1 = p45 + y2 * p67;
  const T q2 = p89 + y2 * pab;
  return ((q0 + y4 * q1) + y8 * q2) + y12 * pcd;
}

// Transfer factor (1 - exp(-x)) / x of a total hazard x over one step (1 at 0).
SM_INLINE double transfer_factor(double total) {
  if (total >= 0.0 && total < kPolyMax)
    return transfer_poly(total);
  if (total > 0)
    return -math::expm1(-total) / total;
  return 1.0;
}

// em = expm1(-x) and tf = -em / x (1 at zero) for one total.
SM_INLINE void survival_one(double x, double& em, double& tf) {
  if (x >= 0.0 && x < kPolyMax) {
    tf = transfer_poly(x);
    em = -x * tf;
  } else {
    // outside the polynomial's range: large, negative or NaN
    em = math::expm1(-x);
    tf = x > 0 ? -em / x : 1.0;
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
  return s >= 0 ? s : 0.0;
}

}  // namespace scheme
}  // namespace smkov

#endif
