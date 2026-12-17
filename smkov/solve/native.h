// Native row-function and IR/JIT tabulation and factor binding for smkov::model::solve().

#ifndef SMKOV_DETAIL_MODEL_SOLVE_NATIVE_H
#define SMKOV_DETAIL_MODEL_SOLVE_NATIVE_H

#include <smkov/base/error.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/types.h>
#include <smkov/table/table.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace smkov {
namespace model {
namespace detail {

// A compiled row function with its data block and parameter block.
struct NativeCall {
  sm_row_fn row_fn = nullptr;
  sm_points_fn points_fn = nullptr;
  sm_row_fn x_batch_fn = nullptr;
  const double* x = nullptr;
  std::size_t x_len = 0;
  int nx = 0;
  const double* par = nullptr;
  std::size_t par_len = 0;
};

inline bool same_bytes(const double* a, const double* b, std::size_t count) {
  return a == b || std::memcmp(a, b, count * sizeof(double)) == 0;
}

inline bool same_array(const ArraySpec& a, const ArraySpec& b) {
  return a.len == b.len && a.sb == b.sb && a.sn == b.sn && a.sk == b.sk &&
         same_bytes(a.v, b.v, a.len);
}

inline std::uint64_t sample_bytes_hash(const double* data, std::size_t count) {
  std::uint64_t h = static_cast<std::uint64_t>(count) * 0x9E3779B97F4A7C15ULL;
  if (count == 0u || data == nullptr) {
    return h;
  }
  const std::size_t idxs[3] = {0u, count / 2u, count - 1u};
  for (std::size_t idx : idxs) {
    std::uint64_t bits = 0u;
    std::memcpy(&bits, data + idx, sizeof(bits));
    h ^= bits + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  }
  return h;
}

// A finished table and everything it was computed from. The buffers behind the pointers live
// as long as the solve.
struct SharedTable {
  NativeCall call;
  std::size_t x_count = 0;
  int rows[3] = {1, 1, 1};
  ArraySpec t;
  ArraySpec d;
  std::uint64_t fingerprint = 0;
  const std::vector<double>* values = nullptr;

  void compute_fingerprint() {
    std::uint64_t h = reinterpret_cast<std::uintptr_t>(call.row_fn);
    auto mix = [&](std::uint64_t v) {
      h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::uint64_t>(call.nx));
    mix(static_cast<std::uint64_t>(rows[0]));
    mix(static_cast<std::uint64_t>(rows[1]));
    mix(static_cast<std::uint64_t>(rows[2]));
    mix(sample_bytes_hash(t.v, t.len));
    mix(sample_bytes_hash(d.v, d.len));
    mix(sample_bytes_hash(call.par, call.par_len));
    mix(sample_bytes_hash(call.x, x_count));
    fingerprint = h;
  }

  bool same_arguments(const SharedTable& other) const {
    return fingerprint == other.fingerprint && call.row_fn == other.call.row_fn &&
           call.nx == other.call.nx && call.par_len == other.call.par_len &&
           std::equal(rows, rows + 3, other.rows) && same_array(t, other.t) &&
           same_array(d, other.d) && same_bytes(call.par, other.call.par, call.par_len) &&
           same_bytes(call.x, other.call.x, x_count);
  }
};

struct ParBlockKey {
  bool is_jit = false;
  const void* bytecode = nullptr;
  std::vector<const double*> ptrs;
  std::vector<std::size_t> lengths;

  bool operator<(const ParBlockKey& o) const {
    return std::tie(is_jit, bytecode, ptrs, lengths) <
           std::tie(o.is_jit, o.bytecode, o.ptrs, o.lengths);
  }
};

struct ParBlockStore {
  std::deque<std::vector<double>> blocks;
  std::map<ParBlockKey, const std::vector<double>*> cache;
};

struct PendingTableJob {
  NativeCall call;
  smkov::table::TableCoord time;
  smkov::table::TableCoord duration;
  int rows[3] = {1, 1, 1};
  std::vector<double>* values = nullptr;
  bool check_finite = true;
};

struct SolveStorage {
  std::deque<std::vector<double>> tables;
  std::vector<SharedTable> shared;
  std::vector<PendingTableJob> pending_tables;
  bool defer_small_tables = false;
  ParBlockStore own_par_blocks;
  ParBlockStore* par_store = &own_par_blocks;
  std::vector<std::shared_ptr<const void>> owners;
  std::vector<RowFunction> row_functions;
  // Where the solved people are in the request, or null for everybody.
  const std::vector<int>* people = nullptr;
  int index_base = 0;
  double zero = 0.0;
  double dummy_x = 0.0;
};

[[noreturn]] inline void fail_non_finite(const SolveStorage& storage, int row, double t, double d,
                                         double value = std::numeric_limits<double>::quiet_NaN()) {
  const int who =
      (storage.people == nullptr ? row : (*storage.people)[static_cast<std::size_t>(row)]) +
      storage.index_base;
  if (storage.index_base == 0) {
    fail(
        "Model function returned a non-finite value at individual %d (t=%g, d=%g); the solve was "
        "not run.",
        who, t, d);
  }
  const char* kind =
      std::isnan(value)
          ? "NaN (NA or NaN, non-finite)"
          : (std::isinf(value) ? (value > 0 ? "Inf (non-finite values)" : "-Inf (non-finite values)")
                               : "non-finite values");
  fail("Model function returned %s (t=%g, d=%g) for individual %d; the solve was not run%s", kind,
       t, d, who,
       std::isnan(value) ? " (if a parameter vector was read past its end, check its length)."
                         : ".");
}

inline void check_table_finite_or_fail(const std::vector<double>& values, const int (&rows)[3],
                                       const smkov::table::TableCoord& time,
                                       const smkov::table::TableCoord& duration,
                                       const SolveStorage& storage, int threads) {
  if (smkov::all_finite(values.data(), values.size(), std::max(1, threads))) {
    return;
  }
  const auto bad = std::find_if(values.begin(), values.end(),
                                [](double value) { return !std::isfinite(value); });
  const auto cell = static_cast<long>(bad - values.begin());
  const long k = cell % rows[2];
  const long n = cell / rows[2] % rows[1];
  const long b = cell / rows[2] / rows[1];
  const auto at = [&](const smkov::table::TableCoord& c) {
    return c.p[static_cast<std::size_t>(b * c.sb + n * c.sn + k * c.sk)];
  };
  fail_non_finite(storage, static_cast<int>(b), at(time), at(duration), *bad);
}

// Execute queued independent small/medium native table jobs in parallel,
// reporting any non-finite value in deterministic job order.
inline void flush_pending_tables(SolveStorage& storage, int threads) {
  if (storage.pending_tables.empty()) {
    return;
  }
  auto jobs = std::move(storage.pending_tables);
  storage.pending_tables.clear();
  const std::size_t count = jobs.size();
  if (count == 1u || threads <= 1) {
    for (const PendingTableJob& job : jobs) {
      smkov::table::tabulate_rows(job.call.row_fn, job.call.points_fn, job.time, job.duration,
                                  job.call.x, job.call.x_len, job.call.nx, job.call.par,
                                  job.call.par_len, job.rows[0], job.rows[1], job.rows[2],
                                  std::max(1, threads), job.values->data(), nullptr, 0,
                                  job.call.x_batch_fn);
      if (job.check_finite) {
        check_table_finite_or_fail(*job.values, job.rows, job.time, job.duration, storage, threads);
      }
    }
    return;
  }
  std::vector<unsigned char> non_finite(count, 0);
  const int team = std::min<int>(threads, static_cast<int>(count));
  threading::for_static(team, count, [&](int, std::size_t beg, std::size_t end) {
    for (std::size_t i = beg; i < end; ++i) {
      const PendingTableJob& job = jobs[i];
      smkov::table::tabulate_rows(job.call.row_fn, job.call.points_fn, job.time, job.duration,
                                  job.call.x, job.call.x_len, job.call.nx, job.call.par,
                                  job.call.par_len, job.rows[0], job.rows[1], job.rows[2], 1,
                                  job.values->data(), nullptr, 0, job.call.x_batch_fn);
      if (job.check_finite && !smkov::all_finite(job.values->data(), job.values->size(), 1)) {
        non_finite[i] = 1;
      }
    }
  });
  for (std::size_t i = 0; i < count; ++i) {
    if (non_finite[i]) {
      const PendingTableJob& job = jobs[i];
      check_table_finite_or_fail(*job.values, job.rows, job.time, job.duration, storage, 1);
    }
  }
}

inline const std::vector<double>& get_or_pack_ir_params(
    SolveStorage& storage, bool is_jit, const std::vector<double>& bytecode,
    const std::vector<const double*>& groups, const std::vector<std::size_t>& lengths) {
  ParBlockStore& store = *storage.par_store;
  ParBlockKey key{is_jit, is_jit ? nullptr : static_cast<const void*>(bytecode.data()), groups,
                  lengths};
  auto it = store.cache.find(key);
  if (it != store.cache.end()) {
    return *it->second;
  }
  const auto& packed = store.blocks.emplace_back(runtime::pack_compiled_ir_params(
      is_jit, groups.data(), lengths.data(), groups.size(), bytecode));
  store.cache.emplace(std::move(key), &packed);
  return packed;
}

// Subsets of the batch axes retain the individual, step, duration order.
struct FactorLayout {
  int sizes[3];
  bool used[3];
  int rows[3];
};

inline FactorLayout resolve_factor_layout(const batch::Context& ctx, unsigned axes) {
  FactorLayout layout{
      {ctx.nb, ctx.nn, ctx.nk}, {bool(axes & Function::individual), false, false}, {}};
  if (axes & Function::time) {
    for (const auto& dim : ctx.t.dims) {
      layout.used[axis_index(dim)] = true;
    }
  }
  if (axes & Function::duration) {
    for (const auto& dim : ctx.d.dims) {
      layout.used[axis_index(dim)] = true;
    }
  }
  for (int axis = 0; axis < 3; ++axis) {
    layout.rows[axis] = layout.used[axis] ? layout.sizes[axis] : 1;
  }
  return layout;
}

inline long set_table_strides(FactorSpec& factor, const int (&rows)[3]) {
  long count = 1;
  long* strides[] = {&factor.sb, &factor.sn, &factor.sk};
  for (int axis = 2; axis >= 0; --axis) {
    if (rows[axis] < 1 || count > std::numeric_limits<long>::max() / rows[axis]) {
      fail("Model function table is too large. Reduce the number of individuals or grid steps.");
    }
    if (rows[axis] > 1) {
      *strides[axis] = count;
    }
    count *= rows[axis];
  }
  return count;
}

inline ArraySpec context_array(const batch::Coordinate& c, const int (&sizes)[3],
                               const double& zero) {
  ArraySpec out;
  if (!c.present || c.v.empty()) {
    out.v = &zero;
    out.len = 1;
    return out;
  }
  out.v = c.v.data();
  out.len = c.v.size();
  long stride = 1;
  for (int i = static_cast<int>(c.dims.size()) - 1; i >= 0; --i) {
    const int a = axis_index(c.dims[static_cast<std::size_t>(i)]);
    if (a == 0) {
      out.sb = stride;
    } else if (a == 1) {
      out.sn = stride;
    } else {
      out.sk = stride;
    }
    stride *= sizes[a];
  }
  return out;
}

inline smkov::table::TableCoord table_coord_from(const ArraySpec& a, const bool (&used)[3]) {
  smkov::table::TableCoord out;
  out.p = a.v;
  out.len = a.len;
  out.sb = used[0] ? static_cast<double>(a.sb) : 0.0;
  out.sn = used[1] ? static_cast<double>(a.sn) : 0.0;
  out.sk = used[2] ? static_cast<double>(a.sk) : 0.0;
  return out;
}

inline void coord_bounds(const batch::Coordinate& c, double& first, double& lo, double& hi) {
  if (!c.present || c.v.empty()) {
    first = 0.0;
    lo = 0.0;
    hi = 0.0;
    return;
  }
  first = c.v.front();
  lo = first;
  hi = first;
  for (double v : c.v) {
    if (v < lo) {
      lo = v;
    }
    if (v > hi) {
      hi = v;
    }
  }
}

inline void probe_native(const NativeCall& call, int individuals, const batch::Context& ctx,
                         const SolveStorage& storage) {
  double t_first = 0.0;
  double t_min = 0.0;
  double t_max = 0.0;
  double d_first = 0.0;
  double d_min = 0.0;
  double d_max = 0.0;
  coord_bounds(ctx.t, t_first, t_min, t_max);
  coord_bounds(ctx.d, d_first, d_min, d_max);
  const auto probe = smkov::runtime::probe_native_schedule(call.row_fn, individuals, t_first, t_min,
                                                           t_max, d_first, d_min, d_max, false,
                                                           call.x, call.nx, call.par);
  if (!probe.ok) {
    fail_non_finite(storage, probe.row, probe.t, probe.d, probe.value);
  }
}

inline FactorSpec constant_factor(double value, SolveStorage& storage) {
  FactorSpec factor;
  factor.v = storage.tables.emplace_back(1u, value).data();
  factor.len = 1;
  return factor;
}

// The values of a function on the axes it depends on. Equal functions of equal arguments
// share one table within a solve. When `allow_defer` is true and the table is small enough
// not to saturate all threads on its own, enqueue it into `storage.pending_tables` so
// `flush_pending_tables()` computes many independent tables concurrently across threads.
inline const std::vector<double>& tabulate_native(const NativeCall& call, unsigned axes,
                                                  const batch::Context& ctx,
                                                  const FactorLayout& layout, int threads,
                                                  SolveStorage& storage, bool check_finite = true,
                                                  bool allow_defer = false) {
  const auto [sizes, used, rows] = layout;
  SharedTable table;
  table.call = call;
  table.x_count = static_cast<std::size_t>(rows[0]) * static_cast<std::size_t>(call.nx);
  std::copy_n(rows, 3, table.rows);
  const ArraySpec nowhere{&storage.zero, 1};
  table.t = (axes & Function::time) ? context_array(ctx.t, sizes, storage.zero) : nowhere;
  table.d = (axes & Function::duration) ? context_array(ctx.d, sizes, storage.zero) : nowhere;
  table.compute_fingerprint();
  for (const SharedTable& other : storage.shared) {
    if (other.same_arguments(table)) {
      if (!allow_defer && !storage.pending_tables.empty()) {
        flush_pending_tables(storage, threads);
      }
      return *other.values;
    }
  }
  FactorSpec strides;
  const long count = set_table_strides(strides, rows);
  auto& values = storage.tables.emplace_back(static_cast<std::size_t>(count));
  const auto time = table_coord_from(table.t, used);
  const auto duration = table_coord_from(table.d, used);
  constexpr long kDeferMaxCells = 16384;
  if (allow_defer && storage.defer_small_tables && threads > 1 && count < kDeferMaxCells) {
    PendingTableJob job;
    job.call = call;
    job.time = time;
    job.duration = duration;
    std::copy_n(rows, 3, job.rows);
    job.values = &values;
    job.check_finite = check_finite;
    storage.pending_tables.push_back(job);
    table.values = &values;
    storage.shared.push_back(table);
    return values;
  }
  smkov::table::tabulate_rows(call.row_fn, call.points_fn, time, duration, call.x, call.x_len,
                              call.nx, call.par, call.par_len, rows[0], rows[1], rows[2],
                              std::max(1, threads), values.data(), nullptr, 0, call.x_batch_fn);
  if (check_finite) {
    check_table_finite_or_fail(values, rows, time, duration, storage, threads);
  }
  table.values = &values;
  storage.shared.push_back(table);
  return values;
}

inline FactorSpec bind_native_factor(NativeCall call, unsigned axes, double scale,
                                     std::shared_ptr<const void> owner, const batch::Context& ctx,
                                     int threads, SolveStorage& storage) {
  if (call.row_fn == nullptr) {
    fail("Invalid native row function pointer.");
  }
  const FactorLayout layout = resolve_factor_layout(ctx, axes);
  const auto& rows = layout.rows;
  if (call.x == nullptr || call.x_len == 0) {
    call.x = &storage.dummy_x;
    call.x_len = 1;
  }
  if (call.nx > 0 &&
      static_cast<std::size_t>(rows[0]) * static_cast<std::size_t>(call.nx) > call.x_len) {
    fail("Native covariate buffer is shorter than individuals * nx.");
  }
  if (call.par == nullptr || call.par_len == 0) {
    fail("Native parameter buffer must not be empty.");
  }
  if (owner) {
    storage.owners.push_back(std::move(owner));
  }

  FactorSpec factor;
  // When all three axes vary (> 1), pass the native function directly to the
  // solver kernel so rows evaluate on the fly with SIMD and zero 3D table RAM.
  if (rows[0] > 1 && rows[1] > 1 && rows[2] > 1) {
    if (scale != 1.0) {
      fail("internal: a scaled function of three axes");
    }
    probe_native(call, rows[0], ctx, storage);
    factor.fn = call.row_fn;
    factor.t = context_array(ctx.t, layout.sizes, storage.zero);
    factor.d = context_array(ctx.d, layout.sizes, storage.zero);
    factor.x = call.x;
    factor.x_len = call.x_len;
    factor.nx = call.nx;
    factor.par = call.par;
    factor.par_len = call.par_len;
    factor.cache = -1;
    return factor;
  }

  const bool can_defer = (scale == 1.0);
  const std::vector<double>* values =
      &tabulate_native(call, axes, ctx, layout, threads, storage, true, can_defer);
  if (scale != 1.0) {
    // Ensure a previously deferred shared table has been computed before scaling it.
    if (!storage.pending_tables.empty()) {
      flush_pending_tables(storage, threads);
    }
    const std::size_t sz = values->size();
    auto& scaled = storage.tables.emplace_back(sz);
    const double* src = values->data();
    double* dst = scaled.data();
    const int team = threading::memory_team(threads, sz);
    threading::for_static(team, sz, [src, dst, scale](int, std::size_t beg, std::size_t end) {
      for (std::size_t i = beg; i < end; ++i) {
        dst[i] = scale * src[i];
      }
    });
    if (!smkov::all_finite(dst, sz, team)) {
      fail("A model function times its factor %g is non-finite.", scale);
    }
    values = &scaled;
  }
  set_table_strides(factor, rows);
  factor.v = values->data();
  factor.len = values->size();
  return factor;
}

inline RowFunction describe_row_function(const IrFunction& function, const IrFunction::Factor& part,
                                         const std::shared_ptr<smkov::jit::CompiledIr>& module,
                                         const std::vector<double>& par_block,
                                         const ir::StageConfig& stage = ir::StageConfig{}) {
  RowFunction row;
  row.fn = module->row_fn();
  row.par = par_block.data();
  row.graph = part.graph;
  row.out = part.out;
  row.data_names = function.data_names();
  const auto& names = function.param_names();
  const auto layout = module->is_jit() ? runtime::ParLayout::Module : runtime::ParLayout::IrInterp;
  const auto offsets =
      runtime::extract_par_offsets(layout, par_block.data(), par_block.size(), names.size());
  const auto lengths =
      runtime::extract_par_lengths(layout, par_block.data(), par_block.size(), names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    row.par_offsets.emplace(names[i], offsets[i]);
    row.par_lengths.emplace(names[i], lengths[i]);
  }
  row.par_len = runtime::par_payload_length(par_block.size());
  row.stage = stage;
  row.par_head_base = runtime::par_header_base(layout);
  return row;
}

inline bool try_stage_ir_factor(const Function::IrBinding& irb, const IrFunction::Factor& part,
                                const NativeCall& whole_call,
                                const std::vector<const double*>& groups,
                                const std::vector<std::size_t>& lengths, const batch::Context& ctx,
                                int threads, SolveStorage& storage, FactorSpec& factor_out,
                                std::shared_ptr<smkov::jit::CompiledIr>& module_out,
                                const std::vector<double>*& par_out, ir::StageConfig& stage_out) {
  if (!part.stage || !ctx.t.present || !ctx.d.present || ctx.t.dims.size() != 1u ||
      ctx.t.dims[0] != "n" || ctx.d.dims.size() != 1u || ctx.d.dims[0] != "k") {
    return false;
  }
  const FactorLayout layout = resolve_factor_layout(ctx, part.axes);
  if (layout.rows[1] <= 1 || layout.rows[2] < runtime::kStagedMinCells) {
    return false;
  }
  const int nx = static_cast<int>(irb.function->data_names().size());
  const double* x_ptr = (irb.x_packed && !irb.x_packed->empty()) ? irb.x_packed->data() : nullptr;
  if (layout.rows[0] > 1 && nx > 0 &&
      runtime::covariates_all_identical(x_ptr, nx, layout.rows[0])) {
    return false;
  }

  const int n_time = static_cast<int>(ctx.t.v.size());
  const int n_dur = static_cast<int>(ctx.d.v.size());
  if (n_time != layout.rows[1] || n_dur != layout.rows[2]) {
    return false;
  }

  const bool any_dur_plan = part.stage->base.any_duration ||
                            (part.stage->extended != nullptr && part.stage->extended->any_duration);
  std::vector<double> dur_unique;
  std::vector<double> dur_index(static_cast<std::size_t>(n_dur), 0.0);
  batch::Context unique_ctx;
  if (any_dur_plan) {
    bool has_pos_zero = false;
    bool has_neg_zero = false;
    for (int i = 0; i < n_dur; ++i) {
      const double dv = ctx.d.v[static_cast<std::size_t>(i)];
      if (dv == 0.0) {
        if (std::signbit(dv))
          has_neg_zero = true;
        else
          has_pos_zero = true;
      }
      int pos = -1;
      for (std::size_t u = 0; u < dur_unique.size(); ++u) {
        if (dur_unique[u] == dv) {
          pos = static_cast<int>(u);
          break;
        }
      }
      if (pos < 0) {
        pos = static_cast<int>(dur_unique.size());
        dur_unique.push_back(dv);
      }
      dur_index[static_cast<std::size_t>(i)] = static_cast<double>(pos);
    }
    if (has_pos_zero && has_neg_zero) {
      return false;
    }
    if (static_cast<int>(dur_unique.size()) < n_dur) {
      unique_ctx = ctx;
      unique_ctx.d.v = dur_unique;
      unique_ctx.nk = static_cast<int>(dur_unique.size());
    }
  }
  const bool unique_durations = unique_ctx.nk != 0;
  const batch::Context& table_ctx = unique_durations ? unique_ctx : ctx;

  auto cut_counts = [&](const IrFunction::StageVariant& var) {
    std::vector<double> counts;
    counts.reserve(var.cuts.size());
    for (const auto& cut : var.cuts) {
      const FactorLayout cl = resolve_factor_layout(table_ctx, cut.axes);
      counts.push_back(static_cast<double>(cl.rows[0]) * static_cast<double>(cl.rows[1]) *
                       static_cast<double>(cl.rows[2]));
    }
    return counts;
  };
  const std::vector<double> base_counts = cut_counts(part.stage->base);
  const std::vector<double> ext_counts =
      part.stage->extended ? cut_counts(*part.stage->extended) : std::vector<double>{};
  const int decision = runtime::decide_staged_budget(
      layout.rows[0], n_time, dur_index.data(), n_dur, part.stage->base.any_duration,
      base_counts.data(), base_counts.size(), part.stage->extended != nullptr,
      ext_counts.empty() ? nullptr : ext_counts.data(), ext_counts.size());
  if (decision == 0) {
    return false;
  }
  const IrFunction::StageVariant& variant =
      (decision == 2 && part.stage->extended != nullptr) ? *part.stage->extended : part.stage->base;

  // Pack extra parameter groups: [time_table, cut_0, ..., cut_{m-1}, (dur_table)].
  std::deque<std::vector<double>> extra_vecs;
  {
    auto& tv = extra_vecs.emplace_back();
    tv.reserve(1u + ctx.t.v.size());
    tv.push_back(static_cast<double>(ctx.t.v.size()));
    tv.insert(tv.end(), ctx.t.v.begin(), ctx.t.v.end());
  }
  for (const auto& cut : variant.cuts) {
    const auto& cut_par = get_or_pack_ir_params(storage, cut.module->is_jit(),
                                                cut.module->bytecode(), groups, lengths);
    NativeCall cut_call;
    cut_call.row_fn = cut.module->row_fn();
    cut_call.points_fn = cut.module->points_fn();
    cut_call.x_batch_fn = cut.module->x_batch_fn();
    cut_call.x = whole_call.x;
    cut_call.x_len = whole_call.x_len;
    cut_call.nx = whole_call.nx;
    cut_call.par = cut_par.data();
    cut_call.par_len = cut_par.size();
    const FactorLayout cl = resolve_factor_layout(table_ctx, cut.axes);
    const std::vector<double>& vals =
        tabulate_native(cut_call, cut.axes, table_ctx, cl, threads, storage, false);
    FactorSpec strides;
    set_table_strides(strides, cl.rows);
    auto& cv = extra_vecs.emplace_back();
    cv.reserve(3u + vals.size());
    cv.push_back(static_cast<double>(vals.size()));
    cv.push_back(static_cast<double>(strides.sn));
    cv.push_back(static_cast<double>(strides.sb));
    cv.insert(cv.end(), vals.begin(), vals.end());
  }
  // SharedTable keeps views of the cut coordinates for reuse within the solve.
  if (unique_durations) {
    storage.tables.emplace_back(std::move(unique_ctx.t.v));
    storage.tables.emplace_back(std::move(unique_ctx.d.v));
  }
  if (variant.any_duration) {
    auto& dv = extra_vecs.emplace_back();
    dv.reserve(1u + dur_unique.size());
    dv.push_back(static_cast<double>(dur_unique.size()));
    dv.insert(dv.end(), dur_unique.begin(), dur_unique.end());
  }

  std::vector<const double*> all_groups = groups;
  std::vector<std::size_t> all_lengths = lengths;
  for (const auto& ev : extra_vecs) {
    all_groups.push_back(ev.data());
    all_lengths.push_back(ev.size());
  }
  const auto& staged_par = storage.own_par_blocks.blocks.emplace_back(
      runtime::pack_compiled_ir_params(variant.module->is_jit(), all_groups.data(),
                                       all_lengths.data(), all_groups.size(),
                                       variant.module->bytecode()));
  auto& staged_x = storage.tables.emplace_back(static_cast<std::size_t>(layout.rows[0]) *
                                               static_cast<std::size_t>(nx + 1));
  runtime::append_row_index_covariate(x_ptr, nx, layout.rows[0], staged_x.data());

  if (!runtime::probe_staged_parity(
          whole_call.row_fn, whole_call.x, whole_call.nx, whole_call.par, variant.module->row_fn(),
          staged_x.data(), nx + 1, staged_par.data(), ctx.t.v.data(), n_time, ctx.d.v.data(),
          variant.any_duration ? dur_index.data() : ctx.d.v.data(), n_dur, layout.rows[0])) {
    return false;
  }

  batch::Context staged_ctx = ctx;
  for (int i = 0; i < n_time; ++i) {
    staged_ctx.t.v[static_cast<std::size_t>(i)] = static_cast<double>(i);
  }
  if (variant.any_duration) {
    staged_ctx.d.v = std::move(dur_index);
  }
  NativeCall staged_call;
  staged_call.row_fn = variant.module->row_fn();
  staged_call.points_fn = variant.module->points_fn();
  staged_call.x_batch_fn = variant.module->x_batch_fn();
  staged_call.x = staged_x.data();
  staged_call.x_len = staged_x.size();
  staged_call.nx = nx + 1;
  staged_call.par = staged_par.data();
  staged_call.par_len = staged_par.size();

  factor_out = bind_native_factor(staged_call, part.axes, part.scale, variant.module, staged_ctx,
                                  threads, storage);
  // Move the buffers without invalidating the row or table views into them.
  storage.tables.emplace_back(std::move(staged_ctx.t.v));
  storage.tables.emplace_back(std::move(staged_ctx.d.v));
  module_out = variant.module;
  par_out = &staged_par;
  stage_out = variant.config;
  return true;
}

inline ExprSpec evaluate_ir_function(const Function::IrBinding& irb, const batch::Context& ctx,
                                     int threads, SolveStorage& storage) {
  std::vector<const double*> groups;
  std::vector<std::size_t> lengths;
  groups.reserve(irb.param_values.size());
  lengths.reserve(irb.param_values.size());
  for (const auto& values : irb.param_values) {
    groups.push_back(values->data());
    lengths.push_back(values->size());
  }
  ExprSpec expr;
  for (const auto& term : irb.function->terms()) {
    std::vector<FactorSpec> factors;
    factors.reserve(term.size());
    for (const auto& part : term) {
      if (part.module == nullptr) {
        factors.push_back(constant_factor(part.scale, storage));
        continue;
      }
      const auto& par_block = get_or_pack_ir_params(storage, part.module->is_jit(),
                                                    part.module->bytecode(), groups, lengths);
      NativeCall call;
      call.row_fn = part.module->row_fn();
      call.points_fn = part.module->points_fn();
      call.x_batch_fn = part.module->x_batch_fn();
      call.x = (irb.x_packed && !irb.x_packed->empty()) ? irb.x_packed->data() : nullptr;
      call.x_len = irb.x_packed ? irb.x_packed->size() : 0u;
      call.nx = static_cast<int>(irb.function->data_names().size());
      call.par = par_block.data();
      call.par_len = par_block.size();
      FactorSpec bound;
      std::shared_ptr<smkov::jit::CompiledIr> used_module = part.module;
      const std::vector<double>* used_par = &par_block;
      ir::StageConfig used_stage;
      if (!try_stage_ir_factor(irb, part, call, groups, lengths, ctx, threads, storage, bound,
                               used_module, used_par, used_stage)) {
        bound = bind_native_factor(call, part.axes, part.scale, part.module, ctx, threads, storage);
      }
      factors.push_back(bound);
      if (factors.back().fn != nullptr) {
        storage.row_functions.push_back(
            describe_row_function(*irb.function, part, used_module, *used_par, used_stage));
      }
    }
    expr.terms.push_back(std::move(factors));
  }
  return expr;
}

}  // namespace detail
}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_SOLVE_NATIVE_H
