// GPU topology analysis, table packing, and fingerprints.

#ifndef SMKOV_GPU_KERNEL_PACK_H
#define SMKOV_GPU_KERNEL_PACK_H

#include <smkov/cpu/cohort.h>
#include <smkov/cpu/kernel.h>
#include <smkov/cpu/volterra.h>
#include <smkov/gpu/kernel_types.h>
#include <smkov/ir/row_graph.h>
#include <smkov/table/opencl.h>
#include <smkov/xgboost/opencl.h>

#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>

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
  auto find_par = [](const std::map<std::string, int>& m, const std::string& name, bool is_ext) {
    if (is_ext) {
      const auto it = m.find("ext:" + name);
      if (it != m.end())
        return it;
    }
    return m.find(name);
  };
  for (int id : smkov::ir::reachable(g, {b.out})) {
    if (g.op[id] == "table" || g.op[id] == "ext_table") {
      const bool is_ext_tab = (g.op[id] == "ext_table");
      auto it = find_par(b.par_off, g.name[id], is_ext_tab);
      auto pl = find_par(b.par_len_map, g.name[id], is_ext_tab);
      if (it != b.par_off.end() && pl != b.par_len_map.end()) {
        need = std::max(need, static_cast<std::size_t>(it->second + std::max(0, pl->second)));
      }
      continue;
    }
    if (g.op[id] != "leaf" && g.op[id] != "ext")
      continue;
    const bool is_ext = (g.op[id] == "ext");
    const std::string& nm = g.name[id];
    const bool idxed = smkov::ir::has_index(nm);
    const std::string base = idxed ? smkov::ir::leaf_base(nm) : nm;
    const int elem = idxed ? (smkov::ir::leaf_index(nm) - 1) : 0;
    auto it = find_par(b.par_off, base, is_ext);
    if (it != b.par_off.end())
      need = std::max(need, static_cast<std::size_t>(it->second + elem + 1));
    auto it2 = find_par(b.par_off, nm, is_ext);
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

struct KernelIrGroup {
  int state = -1;
  int fn_id = -1;
  smkov::engine::Coord t;
  smkov::engine::Coord d;
  const double* x = nullptr;
  int nx = 0;
  const double* par = nullptr;
  std::size_t par_len = 0;
  int outputs = 0;
  std::vector<std::pair<const smkov::engine::Factor*, int>> members;
};

struct KernelFactorData {
  std::vector<const double*> order;
  std::map<const double*, std::size_t> extents;
  std::vector<KernelIrFunction> ir_functions;
  std::vector<std::string> ir_group_sources;
  std::map<std::string, int> ir_group_fn_ids;
  std::vector<KernelIrGroup> ir_groups;
  std::deque<std::vector<double>> owned_buffers;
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

inline bool same_coord(const smkov::engine::Coord& a, const smkov::engine::Coord& b,
                       const smkov::Solver& s) {
  if (a.sb != b.sb || a.sn != b.sn || a.sk != b.sk)
    return false;
  if (a.p == b.p)
    return true;
  if (a.p == nullptr || b.p == nullptr)
    return false;
  return std::memcmp(a.p, b.p, buffer_extent(a, s) * sizeof(double)) == 0;
}

inline bool columns_match_buffer(const std::vector<std::vector<double>>& cols, const double* x,
                                 long nx, int individuals) {
  if (x == nullptr || nx <= 0 || cols.size() != static_cast<std::size_t>(nx))
    return false;
  const auto nx_u = static_cast<std::size_t>(nx);
  const auto ind = static_cast<std::size_t>(std::max(0, individuals));
  for (std::size_t j = 0; j < nx_u; ++j) {
    for (std::size_t b = 0; b < ind; ++b) {
      if (std::memcmp(&cols[j][b], &x[b * nx_u + j], sizeof(double)) != 0)
        return false;
    }
  }
  return true;
}

// Merge per-state 3-axis IR row factors that share a costly subexpression into multi-output
// OpenCL helpers evaluated once per active density cell.
inline void collect_gpu_row_groups(const smkov::Solver& s, const IrRegistry* reg,
                                   KernelFactorData& layout) {
  if (reg == nullptr || layout.ir_functions.empty())
    return;
  std::vector<std::vector<int>> state_tasks(static_cast<std::size_t>(std::max(0, s.S)));
  for (int ti = 0; ti < static_cast<int>(s.tasks.size()); ++ti) {
    const auto& tk = s.tasks[ti];
    if (tk.kind == smkov::engine::STATE_RATE || tk.kind == smkov::engine::TRANSITION_LUMP) {
      state_tasks[static_cast<std::size_t>(tk.state)].push_back(ti);
    }
  }
  auto collect_expr = [&](const smkov::engine::Expr& expr,
                          std::vector<const smkov::engine::Factor*>& out) {
    for (const auto& term : expr.terms) {
      for (const auto& factor : term) {
        if (factor.fn != nullptr && factor.d.sk == 1 && factor.t.sk == 0 &&
            !is_interp_table_fn(factor.fn) && !is_xgboost_forest_fn(factor.fn)) {
          out.push_back(&factor);
        }
      }
    }
  };
  for (int state = 0; state < s.S; ++state) {
    if (s.st[state].empty || s.st[state].scalar)
      continue;
    std::vector<const smkov::engine::Factor*> candidates;
    for (int e : s.st[state].exits) {
      collect_expr(s.exits[e].grid, candidates);
    }
    for (int ti : state_tasks[static_cast<std::size_t>(state)]) {
      collect_expr(s.tasks[ti].grid, candidates);
    }
    if (candidates.size() < 2u)
      continue;
    std::vector<std::vector<const smkov::engine::Factor*>> grids;
    std::vector<std::vector<GpuIrBinding>> grid_irs;
    for (const smkov::engine::Factor* factor : candidates) {
      GpuIrBinding binding;
      if (!reg->find(factor->fn, binding, factor->par) || binding.stage.active)
        continue;
      auto grid = std::find_if(grids.begin(), grids.end(), [&](const auto& rows) {
        return same_coord(rows[0]->t, factor->t, s) && same_coord(rows[0]->d, factor->d, s);
      });
      if (grid == grids.end()) {
        grids.push_back({factor});
        grid_irs.push_back({std::move(binding)});
      } else {
        grid->push_back(factor);
        grid_irs[static_cast<std::size_t>(grid - grids.begin())].push_back(std::move(binding));
      }
    }
    for (std::size_t gi = 0; gi < grids.size(); ++gi) {
      const auto& rows = grids[gi];
      if (rows.size() < 2u)
        continue;
      std::vector<smkov::ir::RowInput> inputs;
      inputs.reserve(rows.size());
      for (const smkov::engine::Factor* row : rows) {
        inputs.push_back({row->x, 0u, row->nx, row->par, 0u});
      }
      const smkov::ir::SharedRowGroups shared =
          smkov::ir::group_shared_rows(s.B, inputs, grid_irs[gi]);
      if (shared.groups.empty())
        continue;
      GpuIrBinding base_binding;
      base_binding.graph = shared.graph;
      for (std::size_t j = 0; j < shared.data_names.size(); ++j) {
        base_binding.data_col.emplace(shared.data_names[j], static_cast<int>(j));
      }
      std::vector<double> flat_par;
      std::size_t total = 0;
      constexpr auto max_offset = static_cast<std::size_t>(std::numeric_limits<int>::max());
      for (const auto& param : shared.params) {
        if (param.length > max_offset - total) {
          total = max_offset + 1;
          break;
        }
        total += param.length;
      }
      if (total > max_offset)
        continue;
      flat_par.reserve(total);
      for (std::size_t p = 0; p < shared.params.size(); ++p) {
        const auto& param = shared.params[p];
        base_binding.par_off.emplace(shared.param_names[p], static_cast<int>(flat_par.size()));
        base_binding.par_len_map.emplace(shared.param_names[p], static_cast<int>(param.length));
        flat_par.insert(flat_par.end(), param.values, param.values + param.length);
      }
      if (flat_par.empty())
        flat_par.push_back(0.0);
      const auto& stored_par = layout.owned_buffers.emplace_back(std::move(flat_par));
      const std::size_t nx = shared.columns.size();
      const double* x_ptr = nullptr;
      for (const smkov::engine::Factor* row : rows) {
        if (columns_match_buffer(shared.columns, row->x, row->nx, s.B)) {
          x_ptr = row->x;
          break;
        }
      }
      if (x_ptr == nullptr) {
        const auto individuals = static_cast<std::size_t>(std::max(0, s.B));
        auto& packed_x =
            layout.owned_buffers.emplace_back(std::max<std::size_t>(1u, nx * individuals));
        for (std::size_t j = 0; j < nx; ++j) {
          for (std::size_t b = 0; b < individuals; ++b) {
            packed_x[b * nx + j] = shared.columns[j][b];
          }
        }
        x_ptr = packed_x.data();
      }
      for (const auto& grp : shared.groups) {
        std::string template_src;
        std::string err;
        if (!emit_opencl_ir_multi_function(base_binding, grp.outs, "SM_IR_GRP_FN", template_src,
                                           err)) {
          continue;
        }
        auto fn_it = layout.ir_group_fn_ids.find(template_src);
        int fn_id = -1;
        if (fn_it != layout.ir_group_fn_ids.end()) {
          fn_id = fn_it->second;
        } else {
          fn_id = static_cast<int>(layout.ir_group_sources.size());
          std::string named_src = template_src;
          const std::string placeholder = "SM_IR_GRP_FN";
          const std::size_t pos = named_src.find(placeholder);
          if (pos != std::string::npos) {
            named_src.replace(pos, placeholder.size(), "sm_ir_grp_" + std::to_string(fn_id));
          }
          layout.ir_group_sources.push_back(std::move(named_src));
          layout.ir_group_fn_ids.emplace(std::move(template_src), fn_id);
        }
        const auto covariates = static_cast<std::size_t>(s.B) * nx;
        const smkov::engine::Factor* first = rows[grp.members[0]];
        layout.add_buffer(first->t.p, buffer_extent(first->t, s));
        layout.add_buffer(first->d.p, buffer_extent(first->d, s));
        layout.add_buffer(x_ptr, std::max<std::size_t>(1u, covariates));
        layout.add_buffer(stored_par.data(), stored_par.size());
        KernelIrGroup entry;
        entry.state = state;
        entry.fn_id = fn_id;
        entry.t = first->t;
        entry.d = first->d;
        entry.x = x_ptr;
        entry.nx = static_cast<int>(nx);
        entry.par = stored_par.data();
        entry.par_len = stored_par.size();
        entry.outputs = static_cast<int>(grp.outs.size());
        entry.members.reserve(grp.members.size());
        for (std::size_t i = 0; i < grp.members.size(); ++i) {
          entry.members.emplace_back(rows[grp.members[i]], grp.output_of[i]);
        }
        layout.ir_groups.push_back(std::move(entry));
      }
    }
  }
}

inline bool collect_kernel_factors(const smkov::Solver& s, const IrRegistry* reg,
                                   KernelFactorData& layout, std::string& reason) {
  const bool ok = visit_model_expressions(s, [&](const auto& expr) {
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
  if (ok) {
    collect_gpu_row_groups(s, reg, layout);
  }
  return ok;
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {
namespace detail {

inline std::string emit_coord(const smkov::engine::Coord& c, const PackedModelData& pd,
                              const char* b_var, const char* n_var, const char* k_var) {
  const std::size_t id = pd.factor_meta_id.at(SoaTableKey{c.p, c.sb, c.sn, c.sk});
  std::ostringstream os;
  os << "tables[meta[" << id << "]";
  if (c.sb == 1)
    os << " + (size_t)(" << b_var << ")";
  else if (c.sb != 0)
    os << " + (size_t)(" << b_var << ") * meta[" << (id + 1u) << "]";
  if (c.sn == 1)
    os << " + (size_t)(" << n_var << ")";
  else if (c.sn != 0)
    os << " + (size_t)(" << n_var << ") * meta[" << (id + 2u) << "]";
  if (c.sk == 1)
    os << " + (size_t)(" << k_var << ")";
  else if (c.sk != 0)
    os << " + (size_t)(" << k_var << ") * meta[" << (id + 3u) << "]";
  os << "]";
  return os.str();
}

using FactorOverrides = std::map<const smkov::engine::Factor*, std::string>;

inline std::string emit_factor(const smkov::engine::Factor& f, const PackedModelData& pd,
                               const char* b_var, const char* n_var, const char* k_var,
                               const FactorOverrides* overrides = nullptr) {
  if (overrides != nullptr) {
    const auto ov = overrides->find(&f);
    if (ov != overrides->end())
      return ov->second;
  }
  if (f.fn != nullptr) {
    std::ostringstream os;
    if (is_xgboost_forest_fn(f.fn)) {
      const std::size_t xp_id = pd.xgb_par_meta_id.at(f.par);
      const std::size_t xx_id = pd.xgb_x_meta_id.at(f.x);
      os << "sm_xgb_eval_cl(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
         << emit_coord(f.d, pd, b_var, n_var, k_var) << ", ints + meta[" << xx_id << "], (size_t)("
         << b_var << "), ints + meta[" << xp_id << "])";
      return os.str();
    }
    const std::size_t par_id = pd.table_meta_id.at(f.par);
    if (is_interp_table_fn(f.fn)) {
      const std::size_t x_id = pd.table_meta_id.at(f.x);
      os << "sm_table_eval_cl(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
         << emit_coord(f.d, pd, b_var, n_var, k_var) << ", tables + meta[" << x_id << "]";
      if (f.nx != 0)
        os << " + (size_t)(" << b_var << ") * " << f.nx << "UL";
      os << ", tables + meta[" << par_id << "])";
      return os.str();
    }
    auto it = pd.fn_id.find(IrKey{f.fn, f.par});
    const int fid = (it != pd.fn_id.end()) ? it->second : pd.fn_id.at(IrKey{f.fn, nullptr});
    const std::size_t ir_x_id = pd.ir_x_meta_id.at({f.x, f.nx});
    os << "sm_ir_fn_" << fid << "(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
       << emit_coord(f.d, pd, b_var, n_var, k_var) << ", tables + meta[" << ir_x_id << "]";
    if (f.nx != 0) {
      os << " + (size_t)(" << b_var << ") * meta[" << (ir_x_id + 1u) << "]";
    }
    os << ", (int)meta[" << (ir_x_id + 2u) << "], tables + meta[" << par_id << "])";
    return os.str();
  }
  const std::size_t id = pd.factor_meta_id.at(SoaTableKey{f.p, f.sb, f.sn, f.sk});
  // Only non-B-varying tables (f.sb == 0) have invariant unit sn/sk strides;
  // B-varying tables may be transposed to SoA where sn_soa = B and sk_soa = B * N.
  const bool fixed_layout = (f.sb == 0);
  std::ostringstream os;
  os << "tables[meta[" << id << "]";
  if (f.sb == 1)
    os << " + (size_t)(" << b_var << ")";
  else if (f.sb != 0)
    os << " + (size_t)(" << b_var << ") * meta[" << (id + 1u) << "]";
  if (fixed_layout && f.sn == 1)
    os << " + (size_t)(" << n_var << ")";
  else if (f.sn != 0)
    os << " + (size_t)(" << n_var << ") * meta[" << (id + 2u) << "]";
  if (fixed_layout && f.sk == 1)
    os << " + (size_t)(" << k_var << ")";
  else if (f.sk != 0)
    os << " + (size_t)(" << k_var << ") * meta[" << (id + 3u) << "]";
  os << "]";
  return os.str();
}

inline bool factor_varies_k(const smkov::engine::Factor& f) {
  if (f.fn != nullptr) {
    return f.d.sk != 0 || f.t.sk != 0;
  }
  return f.sk != 0;
}

// Deduplicated hoisting of k-invariant factors out of inner duration loops.
struct HoistScope {
  std::map<std::string, std::string> vars;
  std::ostringstream decls;
  int next_id = 0;

  std::string hoist(const std::string& expr_str, const char* ind) {
    auto it = vars.find(expr_str);
    if (it != vars.end())
      return it->second;
    const std::string name = "hv_" + std::to_string(next_id++);
    vars.emplace(expr_str, name);
    decls << ind << "const sm_real " << name << " = " << expr_str << ";\n";
    return name;
  }
};

inline std::string emit_expr_hoisted(const smkov::engine::Expr& e, const PackedModelData& pd,
                                     const char* b_var, const char* n_var, const char* k_var,
                                     HoistScope& scope, const char* ind,
                                     const FactorOverrides* overrides = nullptr) {
  if (e.terms.empty())
    return "SM_C(0.0)";
  std::ostringstream os;
  os << "(";
  for (std::size_t ti = 0; ti < e.terms.size(); ++ti) {
    if (ti > 0)
      os << " + ";
    const auto& term = e.terms[ti];
    os << "(";
    for (std::size_t fi = 0; fi < term.size(); ++fi) {
      if (fi > 0)
        os << " * ";
      if (!factor_varies_k(term[fi])) {
        const std::string raw = emit_factor(term[fi], pd, b_var, n_var, "0", overrides);
        os << scope.hoist(raw, ind);
      } else {
        os << emit_factor(term[fi], pd, b_var, n_var, k_var, overrides);
      }
    }
    os << ")";
  }
  os << ")";
  return os.str();
}

inline std::string emit_expr(const smkov::engine::Expr& e, const PackedModelData& pd,
                             const char* b_var, const char* n_var, const char* k_var,
                             const FactorOverrides* overrides = nullptr) {
  if (e.terms.empty())
    return "SM_C(0.0)";
  std::ostringstream os;
  os << "(";
  for (std::size_t ti = 0; ti < e.terms.size(); ++ti) {
    if (ti > 0)
      os << " + ";
    const auto& term = e.terms[ti];
    os << "(";
    for (std::size_t fi = 0; fi < term.size(); ++fi) {
      if (fi > 0)
        os << " * ";
      os << emit_factor(term[fi], pd, b_var, n_var, k_var, overrides);
    }
    os << ")";
  }
  os << ")";
  return os.str();
}

inline std::string math_preamble(Precision prec) {
  std::string out;
  if (prec == Precision::Float64) {
    out +=
        "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
        "typedef double sm_real;\n"
        "#define SM_C(x) (x)\n"
        "typedef double sm_eval;\n"
        "#define SM_EC(x) (x)\n\n"
        "static sm_real sm_transfer_poly(sm_real x) {\n"
        "  const sm_real y = -x;\n"
        "  const sm_real y2 = y * y;\n"
        "  const sm_real y4 = y2 * y2;\n"
        "  const sm_real y8 = y4 * y4;\n"
        "  const sm_real p01 = SM_C(1.0) + y * SM_C(0.5);\n"
        "  const sm_real p23 = SM_C(1.0 / 6.0) + y * SM_C(1.0 / 24.0);\n"
        "  const sm_real p45 = SM_C(1.0 / 120.0) + y * SM_C(1.0 / 720.0);\n"
        "  const sm_real p67 = SM_C(1.0 / 5040.0) + y * SM_C(1.0 / 40320.0);\n"
        "  const sm_real p89 = SM_C(1.0 / 362880.0) + y * SM_C(1.0 / 3628800.0);\n"
        "  const sm_real pab = SM_C(1.0 / 39916800.0) + y * SM_C(1.0 / 479001600.0);\n"
        "  const sm_real q0 = p01 + y2 * p23;\n"
        "  const sm_real q1 = p45 + y2 * p67;\n"
        "  const sm_real q2 = p89 + y2 * pab;\n"
        "  return (q0 + y4 * q1) + y8 * q2;\n"
        "}\n\n";
  } else if (prec == Precision::Mixed) {
    out +=
        "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
        "typedef double sm_real;\n"
        "#define SM_C(x) (x)\n"
        "#define SM_EVAL_IS_F32 1\n"
        "typedef float sm_eval;\n"
        "#define SM_EC(x) ((float)(x))\n\n"
        "static float sm_transfer_poly_f32(float x) {\n"
        "  const float y = -x;\n"
        "  const float y2 = y * y;\n"
        "  const float y4 = y2 * y2;\n"
        "  const float p01 = 1.0f + y * 0.5f;\n"
        "  const float p23 = (1.0f / 6.0f) + y * (1.0f / 24.0f);\n"
        "  const float p45 = (1.0f / 120.0f) + y * (1.0f / 720.0f);\n"
        "  return (p01 + y2 * p23) + y4 * (p45 + y2 * (1.0f / 5040.0f));\n"
        "}\n"
        "static sm_real sm_transfer_poly(sm_real x) {\n"
        "  return (sm_real)sm_transfer_poly_f32((float)x);\n"
        "}\n\n";
  } else {
    out +=
        "#define SM_REAL_IS_F32 1\n"
        "#define SM_EVAL_IS_F32 1\n"
        "typedef float sm_real;\n"
        "#define SM_C(x) ((float)(x))\n"
        "typedef float sm_eval;\n"
        "#define SM_EC(x) ((float)(x))\n\n"
        "// Degree-6 Estrin polynomial: max truncation error < 1.6e-9 on [0, 0.25), well below "
        "float32 eps.\n"
        "static sm_real sm_transfer_poly(sm_real x) {\n"
        "  const sm_real y = -x;\n"
        "  const sm_real y2 = y * y;\n"
        "  const sm_real y4 = y2 * y2;\n"
        "  const sm_real p01 = SM_C(1.0) + y * SM_C(0.5);\n"
        "  const sm_real p23 = SM_C(1.0 / 6.0) + y * SM_C(1.0 / 24.0);\n"
        "  const sm_real p45 = SM_C(1.0 / 120.0) + y * SM_C(1.0 / 720.0);\n"
        "  return (p01 + y2 * p23) + y4 * (p45 + y2 * SM_C(1.0 / 5040.0));\n"
        "}\n\n";
  }
  char poly_buf[64];
  std::snprintf(poly_buf, sizeof(poly_buf), "%.17g", smkov::scheme::kPolyMax);
  out += std::string("#define SM_POLY_MAX ") + poly_buf + "\n";
  out +=
      "static sm_real sm_clip(sm_real x) { return x < SM_C(0.0) ? SM_C(0.0) : x; }\n\n"
      "static sm_real sm_transfer_factor(sm_real x) {\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) return sm_transfer_poly(x);\n"
      "  return x <= SM_C(0.0) ? SM_C(1.0) : -expm1(-x) / x;\n"
      "}\n\n"
      "static void sm_survival_one(sm_real x, sm_real* em, sm_real* tf) {\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) {\n"
      "    const sm_real t = sm_transfer_poly(x);\n"
      "    *tf = t;\n"
      "    *em = -x * t;\n"
      "    return;\n"
      "  }\n"
      "  const sm_real e = expm1(-x);\n"
      "  *em = e;\n"
      "  *tf = (x <= SM_C(0.0)) ? SM_C(1.0) : (-e / x);\n"
      "}\n\n"
      "static sm_real sm_half_survival(sm_real x, sm_real em) {\n"
      "  (void)em;\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) {\n"
      "    const sm_real hx = SM_C(0.5) * x;\n"
      "    return SM_C(1.0) - hx * sm_transfer_poly(hx);\n"
      "  }\n"
      "  return exp(SM_C(-0.5) * x);\n"
      "}\n\n"
      "static sm_real sm_survive_em(sm_real d, sm_real em) {\n"
      "  const sm_real v = d + d * em;\n"
      "  return v < SM_C(0.0) ? SM_C(0.0) : v;\n"
      "}\n";
  return out;
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {
namespace detail {

inline WorkloadShape inspect_workload(const smkov::Solver& s, const IrRegistry* reg,
                                      KernelFactorData& tables) {
  WorkloadShape w;
  w.B = s.B;
  w.S = s.S;
  w.Kr = s.Kr;
  w.Wt = s.Wt;
  w.N = s.N;
  w.rec_every = s.rec_every;
  w.rec_mask = s.rec_mask;
  w.n_exits = static_cast<int>(s.exits.size());
  w.n_tasks = static_cast<int>(s.tasks.size());
  w.n_stream = s.n_stream;
  w.n_terminal = s.n_terminal;
  w.has_tail = s.has_tail;
  w.shared_states = s.shared_states && s.B > 1;
  w.cpu_fft_volterra = smkov::fft_volterra::eligible(s);

  if (!s.whole) {
    w.gpu_eligible = false;
    w.ineligible_reason = "only whole-horizon solves execute on GPU";
    return w;
  }

  for (int i = 0; i < s.S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar)
      ++w.n_dens_states;
  }
  std::vector<int> non_dur_tasks(static_cast<std::size_t>(std::max(0, s.S)), 0);
  for (const auto& tk : s.tasks) {
    if (tk.kind == smkov::engine::DURATION) {
      w.has_dur_tasks = true;
    } else if (tk.state >= 0 && tk.state < s.S) {
      ++non_dur_tasks[static_cast<std::size_t>(tk.state)];
    }
  }
  int max_red_ch = 1;
  for (int i = 0; i < s.S; ++i) {
    if (s.st[i].empty || s.st[i].scalar)
      continue;
    const int ch =
        static_cast<int>(s.st[i].exits.size()) + non_dur_tasks[static_cast<std::size_t>(i)];
    if (ch > max_red_ch)
      max_red_ch = ch;
  }
  w.max_red_channels_2d = std::min(8, max_red_ch);
  const CohortTopology topo = detect_cohort_topology(s);
  w.cohort_eligible = topo.eligible;
  w.n_cohort_states = topo.n_cohort;
  w.n_down_states = topo.n_down;

  w.gpu_eligible = collect_kernel_factors(s, reg, tables, w.ineligible_reason);
  if (!w.gpu_eligible)
    return w;

  // Estimate unique table bytes, inline IR complexity, and per-individual output bytes.
  w.table_bytes = tables.double_count() * sizeof(double);
  w.ir_ops = tables.ir_ops;

  const std::size_t T = static_cast<std::size_t>(s.R) + 1u;
  std::size_t out_doubles = 0;
  for (int type = 0; type < 5; ++type) {
    if (!(s.rec_mask & (1 << type)))
      continue;
    out_doubles +=
        T * static_cast<std::size_t>(s.S) * (type == 4 ? static_cast<std::size_t>(s.Kr) : 1u);
  }
  out_doubles += static_cast<std::size_t>(s.R) * static_cast<std::size_t>(s.n_stream);
  out_doubles += static_cast<std::size_t>(s.n_terminal);
  w.per_ind_output_bytes = out_doubles * sizeof(double);

  auto bucket_u64 = [](std::uint64_t v) -> std::uint64_t {
    if (v == 0)
      return 0;
    std::uint64_t b = 16;
    while (b < v && b < (1ULL << 40))
      b <<= 1;
    return b;
  };
  std::ostringstream sig;
  sig << s.S << ":" << s.Wt << ":" << s.Kr << ":" << s.has_tail << ":" << w.shared_states << ":"
      << s.rec_mask << ":" << s.exits.size() << ":" << s.tasks.size() << ":" << s.n_stream << ":"
      << s.n_terminal << ":ir" << bucket_u64(static_cast<std::uint64_t>(std::max(0, w.ir_ops)))
      << ":tb" << bucket_u64(static_cast<std::uint64_t>(w.table_bytes / 1024u)) << ":x"
      << tables.uses_xgb << ":u" << tables.uses_table << ":f" << w.cpu_fft_volterra << ":c"
      << w.cohort_eligible;
  for (int i = 0; i < s.S; ++i) {
    sig << "," << s.st[i].empty << s.st[i].scalar << s.st[i].has_point << s.st[i].incoming
        << s.st[i].exits.size();
  }
  for (const auto& vw : s.views) {
    sig << ";v" << vw.has_coeffs;
  }
  w.structure_hash = fnv1a_64(sig.str());
  return w;
}

}  // namespace detail

// Inspect a Solver and produce its WorkloadShape for the automatic planner.
inline WorkloadShape inspect_workload(const smkov::Solver& s,
                                      const IrRegistry* reg = &global_ir_registry()) {
  detail::KernelFactorData tables;
  return detail::inspect_workload(s, reg, tables);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_KERNEL_PACK_H
