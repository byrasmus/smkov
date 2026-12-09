// GPU topology analysis, table packing, and fingerprints.

#ifndef SMKOV_GPU_DETAIL_KERNEL_PACK_H
#define SMKOV_GPU_DETAIL_KERNEL_PACK_H

#include <smkov/cpu/cohort_graph.h>

#include <smkov/gpu/kernel_types.h>
#include <smkov/table/opencl.h>
#include <smkov/xgboost/opencl.h>

namespace smkov {
namespace gpu {
namespace detail {

inline CohortTopology detect_cohort_topology(const smkov::Solver& s) {
  CohortTopology t;
  const int S = s.S;
  if (S <= 0 || s.Wt < 2 || s.N <= 0 || s.rec_every <= 0)
    return t;
  t.cohort_slot.assign(S, -1);
  t.down_slot.assign(S, -1);
  if (!smkov::detail::classify_cohort(
          s, t.is_cohort, t.is_downstream, t.is_upstream, [&](int) { ++t.n_cohort; },
          [](const auto&) { return true; }))
    return t;

  int cs = 0;
  int ds = 0;
  for (int i = 0; i < S; ++i) {
    if (t.is_cohort[i])
      t.cohort_slot[i] = cs++;
    if (t.is_downstream[i])
      t.down_slot[i] = ds++;
  }
  t.n_cohort = cs;
  t.n_down = ds;
  t.eligible = true;
  return t;
}

inline std::uint64_t fnv1a_64(const std::string& s) {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

template <class Strides>
inline std::size_t buffer_extent(const Strides& strides, const smkov::Solver& s) {
  return 1u + static_cast<std::size_t>(s.B - 1) * static_cast<std::size_t>(strides.sb) +
         static_cast<std::size_t>(s.N - 1) * static_cast<std::size_t>(strides.sn) +
         static_cast<std::size_t>(s.Wt - 1) * static_cast<std::size_t>(strides.sk);
}

inline std::size_t ir_par_extent(const GpuIrBinding& b) {
  if (b.par_len > 0)
    return b.par_len;
  std::size_t need = 1;
  const smkov::ir::Graph& g = b.graph;
  for (int id : smkov::ir::reachable(g, {b.out})) {
    if (g.op[id] != "leaf" && g.op[id] != "ext")
      continue;
    const std::string& nm = g.name[id];
    const bool idxed = smkov::ir::has_index(nm);
    const std::string base = idxed ? smkov::ir::leaf_base(nm) : nm;
    const int elem = idxed ? (smkov::ir::leaf_index(nm) - 1) : 0;
    auto it = b.par_off.find(base);
    if (it != b.par_off.end())
      need = std::max(need, static_cast<std::size_t>(it->second + elem + 1));
    auto it2 = b.par_off.find(nm);
    if (it2 != b.par_off.end())
      need = std::max(need, static_cast<std::size_t>(it2->second + 1));
  }
  return need;
}

// Traversal order fixes table offsets and IR function IDs across solves.
template <class Visit>
inline bool visit_model_expressions(const smkov::Solver& s, const Visit& visit) {
  for (const auto& exit : s.exits) {
    if (!visit(exit.grid) || !visit(exit.point))
      return false;
  }
  for (const auto& task : s.tasks) {
    if (!visit(task.grid) || !visit(task.point) || !visit(task.inflow) || !visit(task.chain) ||
        !visit(task.value))
      return false;
  }
  for (const auto& attachment : s.atts) {
    if (!visit(attachment.weight))
      return false;
  }
  for (const auto& view : s.views) {
    if (!visit(view.w_mid) || !visit(view.w_left))
      return false;
  }
  return true;
}

struct KernelIrFunction {
  IrKey key;
  std::string source;
  std::size_t parameter_extent;
};

struct KernelFactorData {
  std::vector<const double*> order;
  std::map<const double*, std::size_t> extents;
  std::vector<KernelIrFunction> ir_functions;
  std::vector<std::pair<const double*, std::size_t>> xgb_pars;
  std::map<const double*, std::size_t> xgb_par_lens;
  std::vector<std::pair<const double*, int>> xgb_xs;
  std::map<const double*, int> xgb_x_nxs;
  int ir_ops = 0;
  bool uses_table = false;
  bool uses_xgb = false;

  void add_xgb_par(const double* ptr, std::size_t par_len) {
    if (ptr == nullptr)
      return;
    auto it = xgb_par_lens.find(ptr);
    if (it == xgb_par_lens.end()) {
      xgb_pars.emplace_back(ptr, par_len);
      xgb_par_lens.emplace(ptr, par_len);
    } else if (par_len > it->second) {
      it->second = par_len;
    }
  }

  void add_xgb_x(const double* ptr, int nx) {
    auto it = xgb_x_nxs.find(ptr);
    if (it == xgb_x_nxs.end()) {
      xgb_xs.emplace_back(ptr, nx);
      xgb_x_nxs.emplace(ptr, nx);
    } else if (nx > it->second) {
      it->second = nx;
    }
  }

  void add_buffer(const double* data, std::size_t extent) {
    if (data == nullptr || extent == 0)
      return;
    const auto [entry, inserted] = extents.try_emplace(data, extent);
    if (inserted)
      order.push_back(data);
    else
      entry->second = std::max(entry->second, extent);
  }

  std::size_t double_count() const {
    std::size_t count = 0;
    for (const auto& entry : extents)
      count += entry.second;
    return count;
  }
};

// A successful lowering is both the eligibility check and the final kernel function.
inline std::size_t prepare_ir_function(const smkov::engine::Factor& factor, const IrRegistry* reg,
                                       KernelFactorData& layout, std::string& reason) {
  const IrKey key =
      reg != nullptr ? reg->resolve_key(factor.fn, factor.par) : IrKey{factor.fn, nullptr};
  for (const auto& function : layout.ir_functions) {
    if (function.key == key)
      return function.parameter_extent;
  }
  GpuIrBinding binding;
  if (reg == nullptr || !reg->find(key.first, binding, key.second)) {
    reason = "contains host-compiled native row function without GPU IR";
    return 0;
  }
  std::string source;
  std::string error;
  const std::string name = "sm_ir_fn_" + std::to_string(layout.ir_functions.size());
  if (!emit_opencl_ir_function(binding, name, source, error)) {
    reason = "IR function not lowerable to OpenCL: " + error;
    return 0;
  }
  const auto nodes = binding.stage.active
                         ? smkov::ir::part_order(binding.graph, {binding.out}, binding.stage.cuts)
                         : smkov::ir::reachable(binding.graph, {binding.out});
  layout.ir_ops += static_cast<int>(nodes.size());
  const auto extent = ir_par_extent(binding);
  layout.ir_functions.push_back({key, std::move(source), extent});
  return extent;
}

inline bool add_row_factor(const smkov::engine::Factor& factor, const smkov::Solver& s,
                           const IrRegistry* reg, KernelFactorData& layout, std::string& reason) {
  std::size_t extent;
  if (is_interp_table_fn(factor.fn)) {
    if (!smkov::interp_table::is_packed_table(factor.par)) {
      reason = "invalid packed table buffer";
      return false;
    }
    layout.uses_table = true;
    extent = interp_table_par_extent(factor.par);
  } else if (is_xgboost_forest_fn(factor.fn)) {
    if (!valid_xgboost_par(factor.par)) {
      reason = "invalid packed XGBoost forest buffer";
      return false;
    }
    layout.uses_xgb = true;
    layout.add_buffer(factor.t.p, buffer_extent(factor.t, s));
    layout.add_buffer(factor.d.p, buffer_extent(factor.d, s));
    layout.add_xgb_par(factor.par, 0u);
    layout.add_xgb_x(factor.x, factor.nx);
    return true;
  } else {
    extent = prepare_ir_function(factor, reg, layout, reason);
    if (extent == 0)
      return false;
  }

  const auto covariates = static_cast<std::size_t>(s.B) * static_cast<std::size_t>(factor.nx);
  layout.add_buffer(factor.t.p, buffer_extent(factor.t, s));
  layout.add_buffer(factor.d.p, buffer_extent(factor.d, s));
  layout.add_buffer(factor.x, std::max<std::size_t>(1, covariates));
  layout.add_buffer(factor.par, extent);
  return true;
}

inline bool collect_kernel_factors(const smkov::Solver& s, const IrRegistry* reg,
                                   KernelFactorData& layout, std::string& reason) {
  return visit_model_expressions(s, [&](const auto& expr) {
    for (const auto& term : expr.terms) {
      for (const auto& factor : term) {
        if (factor.fn != nullptr) {
          if (!add_row_factor(factor, s, reg, layout, reason))
            return false;
          continue;
        }
        if (factor.dyn >= 0) {
          reason = "uses step-major dynamic buffers";
          return false;
        }
        layout.add_buffer(factor.p, buffer_extent(factor, s));
      }
    }
    return true;
  });
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_KERNEL_PACK_H
