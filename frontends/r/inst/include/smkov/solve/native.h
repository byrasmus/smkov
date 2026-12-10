// Native row-function and IR/JIT tabulation and factor binding for smkov::model::solve().

#ifndef SMKOV_DETAIL_MODEL_SOLVE_NATIVE_H
#define SMKOV_DETAIL_MODEL_SOLVE_NATIVE_H

#include <smkov/base/error.h>
#include <smkov/cpu/plugin.h>
#include <smkov/cpu/solver.h>
#include <smkov/solve/batch.h>
#include <smkov/solve/native_block.h>
#include <smkov/solve/types.h>
#include <smkov/table/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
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

// A finished table and everything it was computed from. The buffers behind the pointers live
// as long as the solve.
struct SharedTable {
  NativeCall call;
  std::size_t x_count = 0;
  int rows[3] = {1, 1, 1};
  ArraySpec t;
  ArraySpec d;
  const std::vector<double>* values = nullptr;

  bool same_arguments(const SharedTable& other) const {
    return call.row_fn == other.call.row_fn && call.nx == other.call.nx &&
           call.par_len == other.call.par_len && std::equal(rows, rows + 3, other.rows) &&
           same_array(t, other.t) && same_array(d, other.d) &&
           same_bytes(call.par, other.call.par, call.par_len) &&
           same_bytes(call.x, other.call.x, x_count);
  }
};

struct SolveStorage {
  std::deque<std::vector<double>> tables;
  std::vector<SharedTable> shared;
  std::deque<std::vector<double>> par_blocks;
  std::vector<std::shared_ptr<const void>> owners;
  std::vector<RowFunction> row_functions;
  // Where the solved people are in the request, or null for everybody.
  const std::vector<int>* people = nullptr;
  double zero = 0.0;
  double dummy_x = 0.0;
};

[[noreturn]] inline void fail_non_finite(const SolveStorage& storage, int row, double t, double d) {
  fail("Model function returned a non-finite value at individual %d (t=%g, d=%g).",
       storage.people == nullptr ? row : (*storage.people)[static_cast<std::size_t>(row)], t, d);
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
    fail_non_finite(storage, probe.row, probe.t, probe.d);
  }
}

inline FactorSpec constant_factor(double value, SolveStorage& storage) {
  FactorSpec factor;
  factor.v = storage.tables.emplace_back(1u, value).data();
  factor.len = 1;
  return factor;
}

// The values of a function on the axes it depends on. Equal functions of equal arguments
// share one table within a solve.
inline const std::vector<double>& tabulate_native(const NativeCall& call, unsigned axes,
                                                  const batch::Context& ctx,
                                                  const FactorLayout& layout, int threads,
                                                  SolveStorage& storage) {
  const auto [sizes, used, rows] = layout;
  SharedTable table;
  table.call = call;
  table.x_count = static_cast<std::size_t>(rows[0]) * static_cast<std::size_t>(call.nx);
  std::copy_n(rows, 3, table.rows);
  const ArraySpec nowhere{&storage.zero, 1};
  table.t = (axes & Function::time) ? context_array(ctx.t, sizes, storage.zero) : nowhere;
  table.d = (axes & Function::duration) ? context_array(ctx.d, sizes, storage.zero) : nowhere;
  for (const SharedTable& other : storage.shared) {
    if (other.same_arguments(table)) {
      return *other.values;
    }
  }
  FactorSpec strides;
  const long count = set_table_strides(strides, rows);
  auto& values = storage.tables.emplace_back(static_cast<std::size_t>(count));
  const auto time = table_coord_from(table.t, used);
  const auto duration = table_coord_from(table.d, used);
  smkov::table::tabulate_rows(call.row_fn, call.points_fn, time, duration, call.x, call.x_len,
                              call.nx, call.par, call.par_len, rows[0], rows[1], rows[2],
                              std::max(1, threads), values.data(), nullptr, 0, call.x_batch_fn);
  if (!smkov::all_finite(values.data(), values.size(), std::max(1, threads))) {
    const auto bad = std::find_if(values.begin(), values.end(),
                                  [](double value) { return !std::isfinite(value); });
    const auto cell = static_cast<long>(bad - values.begin());
    const long k = cell % rows[2];
    const long n = cell / rows[2] % rows[1];
    const long b = cell / rows[2] / rows[1];
    const auto at = [&](const smkov::table::TableCoord& c) {
      return c.p[static_cast<std::size_t>(b * c.sb + n * c.sn + k * c.sk)];
    };
    fail_non_finite(storage, static_cast<int>(b), at(time), at(duration));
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
    factor.slot = -1;
    return factor;
  }

  const std::vector<double>* values = &tabulate_native(call, axes, ctx, layout, threads, storage);
  if (scale != 1.0) {
    auto& scaled = storage.tables.emplace_back(values->size());
    std::transform(values->begin(), values->end(), scaled.begin(),
                   [scale](double value) { return scale * value; });
    if (!smkov::all_finite(scaled.data(), scaled.size(), 1)) {
      fail("A model function times its factor %g is not finite.", scale);
    }
    values = &scaled;
  }
  set_table_strides(factor, rows);
  factor.v = values->data();
  factor.len = values->size();
  return factor;
}

inline RowFunction describe_row_function(const IrFunction& function, const IrFunction::Factor& part,
                                         const std::vector<double>& par_block) {
  RowFunction row;
  row.fn = part.module->row_fn();
  row.par = par_block.data();
  row.graph = part.graph;
  row.out = part.out;
  row.data_names = function.data_names();
  const auto& names = function.param_names();
  const auto layout =
      part.module->is_jit() ? runtime::ParLayout::Module : runtime::ParLayout::IrInterp;
  const auto offsets =
      runtime::extract_par_offsets(layout, par_block.data(), par_block.size(), names.size());
  const auto lengths =
      runtime::extract_par_lengths(layout, par_block.data(), par_block.size(), names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    row.par_offsets.emplace(names[i], offsets[i]);
    row.par_lengths.emplace(names[i], lengths[i]);
  }
  row.par_len = runtime::par_payload_length(par_block.size());
  return row;
}

inline ExprSpec evaluate_ir_function(const Function::IrBinding& irb, const batch::Context& ctx,
                                     int threads, SolveStorage& storage) {
  std::vector<const double*> groups;
  std::vector<std::size_t> lengths;
  for (const auto& values : irb.param_values) {
    groups.push_back(values.data());
    lengths.push_back(values.size());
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
      const auto& par_block = storage.par_blocks.emplace_back(
          runtime::pack_compiled_ir_params(part.module->is_jit(), groups.data(), lengths.data(),
                                           groups.size(), part.module->bytecode()));
      NativeCall call;
      call.row_fn = part.module->row_fn();
      call.points_fn = part.module->points_fn();
      call.x_batch_fn = part.module->x_batch_fn();
      call.x = irb.x_packed.data();
      call.x_len = irb.x_packed.size();
      call.nx = static_cast<int>(irb.function->data_names().size());
      call.par = par_block.data();
      call.par_len = par_block.size();
      factors.push_back(
          bind_native_factor(call, part.axes, part.scale, part.module, ctx, threads, storage));
      if (factors.back().fn != nullptr) {
        storage.row_functions.push_back(describe_row_function(*irb.function, part, par_block));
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
