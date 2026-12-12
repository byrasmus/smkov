// Model specifications, validated runtime views, and solver workspace.

#ifndef SMKOV_DETAIL_SOLVER_MODEL_H
#define SMKOV_DETAIL_SOLVER_MODEL_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/cohort.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver_common.h>
#include <smkov/cpu/time_scan.h>
#include <smkov/cpu/volterra.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(_OPENMP) || defined(SMKOV_OPENMP_SIMD)
#define SM_SIMD _Pragma("omp simd")
#define SM_SIMD_SUM(v) _Pragma(SM_STR(omp simd reduction(+ : v)))
#else
#define SM_SIMD
#define SM_SIMD_SUM(v)
#endif
#define SM_STR(x) #x

namespace smkov {

// ---- the model description a binding fills in --------------------------------

// A strided array over (individual b, step n, duration cell k):
// value(b, n, k) = v[b * sb + n * sn + k * sk]; `len` values at v.
struct ArraySpec {
  const double* v = nullptr;
  std::size_t len = 0;
  long sb = 0;
  long sn = 0;
  long sk = 0;
};

// One factor of a product. Exactly one of:
//   * a table (fn == nullptr, dyn < 0): v/len/strides as in ArraySpec, with
//     duration stride sk 0 or 1;
//   * a per-step buffer (fn == nullptr, dyn >= 0): column `dyn` of the buffers
//     handed to run_steps();
//   * a compiled row function (fn != nullptr): evaluated at times t and
//     durations d, with the individual's data x[b * nx .. b * nx + nx) and the
//     parameters par. Rows with the same `cache` slot (0 .. n_cache - 1) are
//     evaluated once per individual and step; `slot` is the same row's index
//     in a compiled kernel's structure (-1 for neither). A row may also be
//     output `output` of row group `group`, which evaluates all its rows in
//     one call; a kernel that does not read groups calls `fn` instead.
struct FactorSpec {
  const double* v = nullptr;
  std::size_t len = 0;
  long sb = 0;
  long sn = 0;
  long sk = 0;
  int dyn = -1;
  sm_row_fn fn = nullptr;
  ArraySpec t;
  ArraySpec d;
  const double* x = nullptr;
  std::size_t x_len = 0;
  long nx = 0;
  const double* par = nullptr;
  std::size_t par_len = 0;
  int cache = -1;
  int slot = -1;
  int group = -1;
  int output = 0;
  int duration_prefix = 0;  // Positive when IR proves a constant suffix.
};

// Rows that one compiled module evaluates together, with the time and duration
// grids and the data and parameters of that module: output o of the call at
// time t goes to out[o * stride + k].
struct RowGroupSpec {
  sm_kernel_multi_row_fn fn = nullptr;
  ArraySpec t;
  ArraySpec d;
  const double* x = nullptr;
  std::size_t x_len = 0;
  long nx = 0;
  const double* par = nullptr;
  std::size_t par_len = 0;
  int outputs = 0;
  int duration_prefix = 0;
};

// A sum of products of factors; no terms means "absent".
struct ExprSpec {
  std::vector<std::vector<FactorSpec>> terms;
};

struct ExitSpec {
  int target = 0;
  // hazard on the duration grid, and of the point mass
  ExprSpec grid;
  ExprSpec point;
};

struct StateSpec {
  bool has_point = false;  // carries an initial point mass
  bool incoming = false;   // some transition leads into the state
  std::vector<ExitSpec> exits;
};

// kind: 0 payment rate in the state, 1 lump sum on a transition (exit), 2
// scheduled payment (step ev_idx[b] per individual, -1 none), 3 duration event
// (density cell dur_cell[b], point-mass trigger step dur_trig[b]).
struct TaskSpec {
  int kind = 0;
  int state = 0;
  int exit = -1;
  ExprSpec grid;
  ExprSpec point;
  ExprSpec inflow;
  ExprSpec chain;
  ExprSpec value;
  std::vector<int> ev_idx;
  std::vector<int> dur_cell;
  std::vector<int> dur_trig;
};

// A task's cashflow, optionally weighted, attached to a view; `event` when it
// is weighted at the start of the step (left) rather than at its midpoint.
struct AttachmentSpec {
  int task = 0;
  bool event = false;
  ExprSpec weight;
};

// One output: per source, the linear combination of its attachments' cashflows,
// streamed per recording interval or (terminal) summed over the horizon.
// `coeffs` is empty when all source coefficients are 1.0.
struct ViewSpec {
  ExprSpec w_mid;
  ExprSpec w_left;
  bool terminal = false;
  std::vector<std::vector<int>> sources;
  std::vector<std::vector<double>> coeffs{};
};

struct ModelSpec {
  int B = 0;   // individuals in the batch
  int S = 0;   // states
  int Wt = 0;  // duration cells including the tail cell
  int Kr = 0;  // regular duration cells
  int N = 0;   // steps
  bool has_tail = false;
  double h = 0;   // step size
  int n_dyn = 0;  // per-step buffers (step-major mode only)
  int n_cache = 0;
  int n_slots = 0;              // compiled-row slots in the structure
  std::vector<int> slot_cache;  // slot -> cache slot, n_slots values
  std::vector<RowGroupSpec> groups;
  bool need_density = false;  // keep every density cell (no scalar states)
  std::vector<StateSpec> states;
  std::vector<TaskSpec> tasks;
  std::vector<AttachmentSpec> atts;
  std::vector<ViewSpec> views;
  // Whole-horizon mode: every individual is solved over all N steps in one
  // go; probabilities of the types in rec_mask (bits 0..4, see probability())
  // and the streamed cashflows are recorded every `record_every` steps.
  bool whole = false;
  int slots = 1;
  int record_every = 1;
  int rec_mask = 0;
  // Track live non-zero density support [act_lo, act_hi) to skip empty states
  // and cells. Disabled only under diagnostic work-counting mode.
  bool track_active = true;
  // Optional caller-allocated whole-horizon output buffers (column-major, same
  // layout as recorded()); null allocates internally.
  double* rec_out[5] = {};
  // Optional per-individual step count (empty = uniform N for all individuals;
  // otherwise length B with 1 <= stop_step[b] <= N).
  std::vector<int> stop_step;
  // initial point masses: init(b, s) = point_init[b * init_sb + s * init_ss]
  const double* point_init = nullptr;
  std::size_t point_init_len = 0;
  long init_sb = 0;
  long init_ss = 0;
};

namespace engine {

using namespace smkov::scheme;

struct Coord {
  const double* p = nullptr;
  long sb = 0;
  long sn = 0;
  long sk = 0;
  inline double at(long b, long n, long k) const {
    return p[b * sb + n * sn + k * sk];
  }
};

struct Factor {
  const double* p = nullptr;
  long sb = 0;
  long sn = 0;
  long sk = 0;
  int dyn = -1;
  // native (compiled) factor
  sm_row_fn fn = nullptr;
  Coord t;
  Coord d;
  const double* x = nullptr;  // covariates, individual-major (nx per individual)
  long nx = 0;
  const double* par = nullptr;
  int cache = -1;  // shared evaluation slot for identical native rows
  int slot = -1;   // the same row's slot in a compiled kernel's structure (mapped to `cache`)
  int group = -1;  // the row group that evaluates this row with others, or -1
  int output = 0;  // this row's output in its group
  // Number of leading regular cells with distinct durations: with a duration
  // limit every cell from index d_distinct - 1 on shares one duration, so the
  // function is evaluated for d_distinct cells and the last value is repeated.
  int d_distinct = 1 << 30;
};

// A table factor that does not vary over duration cells.
inline bool flat_factor(const Factor& f) {
  return smkov::detail::is_table_factor(f) && f.sk == 0;
}

struct Expr {
  std::vector<std::vector<Factor>> terms;
  // Indices of the terms made of flat factors only, and of the other terms
  // (filled by parse_expr). fill_row adds the flat terms up to one number.
  std::vector<int> flat;
  std::vector<int> rows;
  bool present() const {
    return !terms.empty();
  }
  // True when the value does not vary over duration cells.
  bool kconst() const {
    for (const auto& term : terms)
      for (const auto& f : term) {
        if (f.dyn >= 0)
          return false;
        if (f.fn ? (f.d.sk != 0 || f.t.sk != 0) : f.sk != 0)
          return false;
      }
    return true;
  }
  bool tconst_tables() const {
    if (terms.empty())
      return false;
    for (const auto& t : terms)
      for (const Factor& f : t)
        if (f.fn != nullptr || f.dyn >= 0 || f.sn != 0)
          return false;
    return true;
  }
};

struct ExitDef {
  int source = 0;
  int target = 0;
  Expr grid;
  Expr point;
};

struct StateDef {
  std::vector<int> exits;  // indices into exits_
  bool has_point = false;
  bool incoming = false;
  bool empty = false;   // no incoming transition: the density is always zero
  bool kconst = false;  // all exit hazards are constant over duration
  bool tconst = false;  // all exit hazards are time-invariant pure tables (sn == 0)
  bool scalar = false;  // duration distribution irrelevant: track total mass only
};

enum TaskKind {
  STATE_RATE = model::STATE_RATE,
  TRANSITION_LUMP = model::TRANSITION_LUMP,
  SCHEDULED = model::SCHEDULED_EVENT,
  DURATION = model::DURATION_EVENT
};

struct Task {
  int kind = 0;
  int state = 0;
  int exit = -1;
  bool grid_kconst = false;
  Expr grid;
  Expr point;
  Expr inflow;
  Expr chain;
  Expr value;
  std::vector<int> ev_idx;    // scheduled: event step per individual (-1 = none)
  std::vector<int> dur_cell;  // duration: density cell per individual (-1 = none)
  std::vector<int> dur_trig;  // duration: point-mass trigger step (-1 = none)
};

struct Att {
  int task = 0;
  bool event = false;
  Expr weight;
};

struct ViewDef {
  Expr w_mid;
  Expr w_left;
  bool terminal = false;
  std::vector<std::vector<int>> sources;
  std::vector<std::vector<double>> coeffs;
  bool has_coeffs = false;
  int coeff_offset = 0;
  int offset = 0;
};

// All inputs are validated here so that no kernel access can go out of
// bounds: every strided array must cover (B-1, N-1, Wt-1).
struct Bounds {
  long B = 1;
  long N = 1;
  long W = 1;
  int regular_cells = 1;
  int n_cache = 0;
  int n_slots = 0;
  std::vector<int> group_outputs;  // outputs of each row group
};

inline bool strided_buffer_fits(std::size_t length,
                                std::initializer_list<std::pair<long, long>> axes) {
  if (length == 0)
    return false;
  // Runtime offset expressions use long. Validate both that range and the
  // supplied buffer without multiplying or adding any unchecked offsets.
  auto remaining = std::min<std::uintmax_t>(length - 1, std::numeric_limits<long>::max());
  for (const auto& [extent, stride] : axes) {
    if (extent <= 0 || stride < 0)
      return false;
    const auto steps = static_cast<std::uintmax_t>(extent - 1);
    const auto distance = static_cast<std::uintmax_t>(stride);
    if (distance != 0 && steps > remaining / distance)
      return false;
    remaining -= steps * distance;
  }
  return true;
}

inline void check_strided(const Bounds& bounds, const char* what, std::size_t length,
                          long stride_individual, long stride_step, long stride_duration) {
  if (!strided_buffer_fits(
          length,
          {{bounds.B, stride_individual}, {bounds.N, stride_step}, {bounds.W, stride_duration}})) {
    fail("internal: %s strides exceed the buffer or supported index range (%s values)", what,
         std::to_string(length).c_str());
  }
}

inline Coord make_coord(const ArraySpec& c, const Bounds& g) {
  Coord out;
  out.p = c.v;
  out.sb = c.sb;
  out.sn = c.sn;
  out.sk = c.sk;
  check_strided(g, "coordinate", c.v ? c.len : 0, out.sb, out.sn, out.sk);
  return out;
}

// The leading regular cells with distinct durations, on a duration grid shared by
// every individual and step; all cells otherwise.
inline int distinct_durations(const Coord& t, const Coord& d, const Bounds& g) {
  if (d.sk != 1 || d.sb != 0 || d.sn != 0 || t.sk != 0)
    return 1 << 30;
  int u = g.regular_cells - 1;
  while (u > 0 && smkov::scheme::same_duration(d.p[u - 1], d.p[g.regular_cells - 1]))
    --u;
  return u + 1;
}

// A row group as kernels read it (sm_kernel_group), from its checked specification.
inline sm_kernel_group make_group(const RowGroupSpec& f, const Bounds& g) {
  const Coord t = make_coord(f.t, g);
  const Coord d = make_coord(f.d, g);
  if (f.fn == nullptr || f.outputs < 1)
    fail("internal: empty row group");
  if (d.sk != 1 || t.sk != 0)
    fail("internal: a row group needs one duration per cell and one time per step");
  if (f.x == nullptr || !strided_buffer_fits(f.x_len, {{g.B, f.nx}, {std::max(1L, f.nx), 1}}))
    fail("internal: row group covariate block too short");
  if (f.par == nullptr || f.par_len < 1)
    fail("internal: row group parameter block empty");
  sm_kernel_group out{};
  out.fn = f.fn;
  out.t = {t.p, t.sb, t.sn, t.sk};
  out.d = {d.p, d.sb, d.sn, d.sk};
  out.x = f.x;
  out.nx = f.nx;
  out.par = f.par;
  out.outputs = f.outputs;
  out.d_distinct = distinct_durations(t, d, g);
  if (f.duration_prefix > 0)
    out.d_distinct = std::min(out.d_distinct, f.duration_prefix);
  return out;
}

inline Factor make_factor(const FactorSpec& f, const Bounds& g) {
  Factor out;
  out.sb = f.sb;
  out.sn = f.sn;
  out.sk = f.sk;
  out.dyn = f.dyn;
  if (f.fn != nullptr) {
    out.fn = f.fn;
    out.t = make_coord(f.t, g);
    out.d = make_coord(f.d, g);
    out.x = f.x;
    out.nx = f.nx;
    if (f.x == nullptr ||
        !strided_buffer_fits(f.x_len, {{g.B, out.nx}, {std::max(1L, out.nx), 1}})) {
      fail("internal: native covariate block too short");
    }
    if (f.par == nullptr || f.par_len < 1)
      fail("internal: native parameter block empty");
    out.par = f.par;
    out.dyn = -1;
    out.cache = f.cache;
    if (out.cache >= g.n_cache)
      fail("internal: native cache slot out of range");
    out.slot = f.slot;
    if (out.slot >= g.n_slots || (out.slot < 0) != (out.cache < 0))
      fail("internal: native slot out of range");
    out.group = f.group;
    out.output = f.output;
    if (out.group >= static_cast<int>(g.group_outputs.size()) ||
        (out.group >= 0 && (out.output < 0 || out.output >= g.group_outputs[out.group])))
      fail("internal: row group out of range");
    out.d_distinct = distinct_durations(out.t, out.d, g);
    if (f.duration_prefix > 0)
      out.d_distinct = std::min(out.d_distinct, f.duration_prefix);
    return out;
  }
  if (out.dyn < 0) {
    out.p = f.v;
    check_strided(g, "factor table", f.v ? f.len : 0, out.sb, out.sn, out.sk);
    if (out.sk != 0 && out.sk != 1)
      fail("internal: factor table is not duration-contiguous");
  }
  return out;
}

inline Expr make_expr(const ExprSpec& x, const Bounds& g) {
  Expr e;
  for (const auto& term : x.terms) {
    std::vector<Factor> fs;
    for (const FactorSpec& f : term)
      fs.push_back(make_factor(f, g));
    bool is_flat = true;
    for (const Factor& f : fs)
      is_flat = is_flat && flat_factor(f);
    (is_flat ? e.flat : e.rows).push_back(static_cast<int>(e.terms.size()));
    e.terms.push_back(fs);
  }
  return e;
}

// Allocator that gives every vector whole cache lines of its own (64-byte
// aligned, padded to a multiple of 64 bytes plus one spare line). Arrays
// written by different threads then never share a cache line, which would
// otherwise make the threads slow each other down ("false sharing").
template <class T>
struct LineAlloc {
  typedef T value_type;
  LineAlloc() = default;
  template <class U>
  LineAlloc(const LineAlloc<U>&) {}
  T* allocate(std::size_t n) {
    const std::size_t bytes = ((n * sizeof(T) + 63) / 64 + 1) * 64;
    return static_cast<T*>(::operator new(bytes, std::align_val_t(64)));
  }
  void deallocate(T* p, std::size_t) {
    ::operator delete(p, std::align_val_t(64));
  }
  template <class U>
  bool operator==(const LineAlloc<U>&) const {
    return true;
  }
  template <class U>
  bool operator!=(const LineAlloc<U>&) const {
    return false;
  }
};
typedef std::vector<double, LineAlloc<double>> dvec;
typedef std::vector<int, LineAlloc<int>> ivec;
typedef std::vector<char, LineAlloc<char>> cvec;

struct Scratch {
  dvec total;
  dvec tf;
  dvec mf;
  dvec em;
  dvec dh;
  dvec tmp;
  dvec tmp2;
  dvec nbuf;
  dvec dbuf;
  dvec vbuf;
  dvec ptotal;
  dvec ph;
  dvec ptf;
  dvec raw;
  dvec surv_in;
  dvec next0;
  dvec next1;
  dvec chained;
  dvec task_c;
  dvec att_c;
  dvec exit_sum;
  dvec mid_sum;
  cvec mf_done;
  cvec mid_done;
  // per-individual cache for time-invariant pure-table exit hazards (tconst)
  ivec tconst_hi;
  cvec tconst_tail;
  cvec tconst_entry;
  ivec tconst_mf_hi;
  cvec tconst_mf_tail;
  // native row cache: values for cells [0, A) of slot i, valid for (b, n, A)
  dvec ncache;
  ivec ncache_b;
  ivec ncache_n;
  ivec ncache_A;
  // row group cache: the rows of group i at gguard[i].rows, valid for its (b, n, A)
  dvec gcache;
  std::vector<scheme::RowGroupCache> gguard;
  dvec gpacked;
  // where the cashflows of the individual being solved are accumulated
  dvec stream_buf;
  dvec term_buf;
  double* acc_stream = nullptr;
  double* acc_term = nullptr;
};

}  // namespace engine

}  // namespace smkov

#endif  // SMKOV_DETAIL_SOLVER_MODEL_H
