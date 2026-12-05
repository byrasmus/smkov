// Rows of time, duration and person that several functions of a model share, evaluated together.
//
// Every frontend hands the solver compiled rows together with the IR graph each row was compiled
// from (the same description the OpenCL backend inlines). group_rows() merges the graphs of the
// rows on one grid, so that equal data columns, parameter values and subexpressions become one
// node, and compiles each set of rows that shares a costly node into one module with several
// outputs. The solver then evaluates such a set once per individual and step.

#ifndef SMKOV_RUNTIME_ROW_GROUPS_H
#define SMKOV_RUNTIME_ROW_GROUPS_H

#include <smkov/gpu/ir_opencl.h>
#include <smkov/ir.h>
#include <smkov/ir_opt.h>
#include <smkov/jit.h>
#include <smkov/runtime/ir_cache.h>
#include <smkov/runtime/native_block.h>
#include <smkov/solver.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace smkov {
namespace runtime {

// The modules and buffers behind the groups of a ModelSpec; it must outlive the solver.
struct RowGroupStore {
  std::vector<std::shared_ptr<const smkov::jit::CompiledMultiIr>> modules;
  std::deque<std::vector<double>> blocks;
};

namespace detail {

// One graph of the rows on one grid: every row's graph imported with its leaves renamed, so that
// equal data columns and equal parameter values are one leaf and equal subexpressions one node.
class RowGraph {
 public:
  explicit RowGraph(int individuals) : individuals_(individuals) {}

  // The node of `row`'s value in this graph, or -1 when its graph has a leaf that is neither
  // time, duration, a data column of `row` nor a parameter in `row`'s parameter block.
  int add(const FactorSpec& row, const gpu::GpuIrBinding& ir) {
    const ir::Graph& from = ir.graph;
    const std::vector<int> nodes = ir::reachable(from, {ir.out});
    // The highest element of each indexed leaf this row reads.
    std::map<std::string, int> highest;
    for (const int id : nodes) {
      if (from.op[id] == "ext") {
        return -1;
      }
      if (from.op[id] == "leaf") {
        int& top = highest[ir::leaf_base(from.name[id])];
        top = std::max(top, ir::leaf_index(from.name[id]));
      }
    }
    std::map<int, int> to;
    for (const int id : nodes) {
      if (from.op[id] != "leaf") {
        std::vector<int> args;
        for (const int arg : from.args[id]) {
          args.push_back(to.at(arg));
        }
        to[id] = graph_.add(from.op[id], args, from.val[id],
                            from.named[id] ? from.name[id].c_str() : nullptr);
        continue;
      }
      const std::string renamed = rename(row, ir, highest, from.name[id]);
      if (renamed.empty()) {
        return -1;
      }
      to[id] = graph_.add("leaf", {}, from.val[id], renamed.c_str());
    }
    return to.at(ir.out);
  }

  const ir::Graph& graph() const {
    return graph_;
  }
  const std::vector<std::vector<double>>& columns() const {
    return columns_;
  }
  const std::vector<std::vector<double>>& params() const {
    return params_;
  }
  std::vector<std::string> data_names() const {
    return names("x", columns_.size());
  }
  std::vector<std::string> param_names() const {
    return names("p", params_.size());
  }

 private:
  // The leaf's name in the merged graph: "t" and "d" stay, a data column becomes "x<i>" and a
  // parameter "p<i>" with its index, where i numbers distinct values.
  std::string rename(const FactorSpec& row, const gpu::GpuIrBinding& ir,
                     const std::map<std::string, int>& highest, const std::string& name) {
    if (name == "t" || name == "d") {
      return name;
    }
    const auto column = ir.data_col.find(name);
    if (column != ir.data_col.end()) {
      const auto nx = static_cast<std::size_t>(row.nx);
      const auto j = static_cast<std::size_t>(column->second);
      if (j >= nx || row.x_len < static_cast<std::size_t>(individuals_) * nx) {
        return {};
      }
      std::vector<double> values(static_cast<std::size_t>(individuals_));
      for (std::size_t b = 0; b < values.size(); ++b) {
        values[b] = row.x[b * nx + j];
      }
      return "x" + std::to_string(find_or_add(columns_, std::move(values)));
    }
    const std::string base = ir::leaf_base(name);
    const auto param = ir.par_off.find(base);
    if (param == ir.par_off.end()) {
      return {};
    }
    // The parameter's elements up to the highest one this row reads.
    const int length = std::max(1, highest.at(base));
    const auto first = static_cast<std::size_t>(param->second);
    if (param->second < 0 || first + static_cast<std::size_t>(length) > row.par_len) {
      return {};
    }
    std::vector<double> values(row.par + first, row.par + first + length);
    return "p" + std::to_string(find_or_add(params_, std::move(values))) + name.substr(base.size());
  }

  static std::size_t find_or_add(std::vector<std::vector<double>>& known,
                                 std::vector<double> values) {
    for (std::size_t i = 0; i < known.size(); ++i) {
      if (known[i].size() == values.size() &&
          std::memcmp(known[i].data(), values.data(), values.size() * sizeof(double)) == 0) {
        return i;
      }
    }
    known.push_back(std::move(values));
    return known.size() - 1;
  }

  static std::vector<std::string> names(const char* prefix, std::size_t count) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < count; ++i) {
      out.push_back(prefix + std::to_string(i));
    }
    return out;
  }

  int individuals_;
  ir::Graph graph_;
  std::vector<std::vector<double>> columns_;
  std::vector<std::vector<double>> params_;
};

inline bool same_values(const ArraySpec& a, const ArraySpec& b) {
  return a.len == b.len && a.sb == b.sb && a.sn == b.sn && a.sk == b.sk &&
         (a.v == b.v || std::memcmp(a.v, b.v, a.len * sizeof(double)) == 0);
}

inline void collect_rows(ExprSpec& expression, std::vector<FactorSpec*>& rows) {
  for (auto& term : expression.terms) {
    for (auto& factor : term) {
      if (factor.fn != nullptr) {
        rows.push_back(&factor);
      }
    }
  }
}

inline std::vector<FactorSpec*> compiled_rows(ModelSpec& spec) {
  std::vector<FactorSpec*> rows;
  for (auto& state : spec.states) {
    for (auto& exit : state.exits) {
      collect_rows(exit.grid, rows);
      collect_rows(exit.point, rows);
    }
  }
  for (auto& task : spec.tasks) {
    for (ExprSpec* expression : {&task.grid, &task.point, &task.inflow, &task.chain, &task.value}) {
      collect_rows(*expression, rows);
    }
  }
  for (auto& attachment : spec.atts) {
    collect_rows(attachment.weight, rows);
  }
  for (auto& view : spec.views) {
    collect_rows(view.w_mid, rows);
    collect_rows(view.w_left, rows);
  }
  return rows;
}

inline std::shared_ptr<smkov::jit::CompiledMultiIr> compile_rows(
    const ir::Graph& graph, const std::vector<int>& outs, const std::vector<std::string>& data,
    const std::vector<std::string>& params) {
  const std::string key = ir_compile_cache_key(graph, outs, data, params, true);
  if (auto hit = global_ir_multi_jit_cache().get(key)) {
    return hit;
  }
  auto module = smkov::jit::compile_multi(graph, outs, data, params, true);
  global_ir_multi_jit_cache().put(key, module);
  return module;
}

// Groups the rows of one grid that share a costly node; adds them to spec.groups.
inline void group_grid(ModelSpec& spec, const std::vector<FactorSpec*>& rows,
                       const std::vector<gpu::GpuIrBinding>& irs, RowGroupStore& store) {
  RowGraph merged(spec.B);
  std::vector<FactorSpec*> members;
  std::vector<int> roots;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const int root = merged.add(*rows[r], irs[r]);
    if (root >= 0) {
      members.push_back(rows[r]);
      roots.push_back(root);
    }
  }
  if (members.size() < 2u) {
    return;
  }
  const ir::OptimizedGraph optimized = ir::optimize(merged.graph(), roots);
  const ir::Graph& graph = optimized.g;
  std::map<std::string, ir::Axes> leaf_axes{{"t", {"n"}}, {"d", {"k"}}};
  for (const auto& name : merged.data_names()) {
    leaf_axes.emplace(name, ir::Axes{"b"});
  }
  const std::vector<ir::Axes> axes = ir::axes(graph, leaf_axes);
  // Rows that share a node of all three axes, other than a leaf, belong to one group: a node of
  // fewer axes is cheap next to the row, and the row cache already shares equal rows.
  std::vector<int> owner(static_cast<std::size_t>(graph.size()), -1);
  std::vector<std::size_t> parent(members.size());
  std::iota(parent.begin(), parent.end(), 0u);
  const auto find = [&](std::size_t i) {
    while (parent[i] != i) {
      i = parent[i] = parent[parent[i]];
    }
    return i;
  };
  for (std::size_t r = 0; r < members.size(); ++r) {
    for (const int id : ir::reachable(graph, {optimized.outs[r]})) {
      if (graph.op[id] == "leaf" || graph.op[id] == "const" || axes[id].size() != 3u) {
        continue;
      }
      int& seen = owner[static_cast<std::size_t>(id)];
      if (seen < 0) {
        seen = static_cast<int>(r);
      } else {
        parent[find(r)] = find(static_cast<std::size_t>(seen));
      }
    }
  }
  std::map<std::size_t, std::vector<std::size_t>> components;
  for (std::size_t r = 0; r < members.size(); ++r) {
    components[find(r)].push_back(r);
  }
  const auto data = merged.data_names();
  const auto params = merged.param_names();
  for (const auto& component : components) {
    const auto& in_group = component.second;
    if (in_group.size() < 2u) {
      continue;
    }
    std::vector<int> outs;
    std::vector<int> output_of;
    for (const std::size_t r : in_group) {
      const int out = optimized.outs[r];
      auto at = std::find(outs.begin(), outs.end(), out);
      if (at == outs.end()) {
        outs.push_back(out);
        at = outs.end() - 1;
      }
      output_of.push_back(static_cast<int>(at - outs.begin()));
    }
    const auto module = compile_rows(graph, outs, data, params);
    // The portable evaluator has no entry for several outputs: such rows stay apart.
    if (!module || !module->ok() || !module->is_jit()) {
      continue;
    }
    std::vector<const double*> values;
    std::vector<std::size_t> lengths;
    for (const auto& param : merged.params()) {
      values.push_back(param.data());
      lengths.push_back(param.size());
    }
    const auto& par = store.blocks.emplace_back(
        pack_compiled_ir_params(true, values.data(), lengths.data(), values.size(), {}));
    const std::size_t nx = merged.columns().size();
    const auto individuals = static_cast<std::size_t>(spec.B);
    auto& x = store.blocks.emplace_back(std::max<std::size_t>(1u, nx * individuals));
    for (std::size_t j = 0; j < nx; ++j) {
      for (std::size_t b = 0; b < individuals; ++b) {
        x[b * nx + j] = merged.columns()[j][b];
      }
    }
    store.modules.push_back(module);
    RowGroupSpec group;
    group.fn = module->multi_row_fn();
    group.t = members[in_group[0]]->t;
    group.d = members[in_group[0]]->d;
    group.x = x.data();
    group.x_len = x.size();
    group.nx = static_cast<long>(nx);
    group.par = par.data();
    group.par_len = par.size();
    group.outputs = static_cast<int>(outs.size());
    for (std::size_t i = 0; i < in_group.size(); ++i) {
      members[in_group[i]]->group = static_cast<int>(spec.groups.size());
      members[in_group[i]]->output = output_of[i];
    }
    spec.groups.push_back(group);
  }
}

}  // namespace detail

// Puts the compiled rows of `spec` that share a subexpression of time, duration and person into
// row groups (spec.groups, FactorSpec::group and ::output). `functions` gives the IR graph of a
// row by its function and parameter pointers; rows it does not know, and rows of staged
// functions, are left as they are. Returns the number of groups.
inline int group_rows(ModelSpec& spec, const gpu::IrRegistry& functions, RowGroupStore& store) {
  std::vector<std::vector<FactorSpec*>> grids;
  std::vector<std::vector<gpu::GpuIrBinding>> irs;
  for (FactorSpec* row : detail::compiled_rows(spec)) {
    // Rows are evaluated a duration row at a time: time constant and durations contiguous.
    if (row->d.sk != 1 || row->t.sk != 0 || row->group >= 0) {
      continue;
    }
    gpu::GpuIrBinding ir;
    if (!functions.find(row->fn, ir, row->par) || ir.stage.active) {
      continue;
    }
    auto grid = std::find_if(grids.begin(), grids.end(), [&](const auto& rows) {
      return detail::same_values(rows[0]->t, row->t) && detail::same_values(rows[0]->d, row->d);
    });
    if (grid == grids.end()) {
      grids.push_back({row});
      irs.push_back({std::move(ir)});
    } else {
      grid->push_back(row);
      irs[static_cast<std::size_t>(grid - grids.begin())].push_back(std::move(ir));
    }
  }
  const auto before = spec.groups.size();
  for (std::size_t g = 0; g < grids.size(); ++g) {
    if (grids[g].size() >= 2u) {
      detail::group_grid(spec, grids[g], irs[g], store);
    }
  }
  return static_cast<int>(spec.groups.size() - before);
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_ROW_GROUPS_H
