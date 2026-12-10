// Rows of time, duration and person that several functions of a model share, evaluated together.
//
// Every frontend hands the solver compiled rows together with the IR graph each row was compiled
// from (the same description the OpenCL backend inlines). group_rows() merges the graphs of the
// rows on one grid, so that equal data columns, parameter values and subexpressions become one
// node, and compiles each set of rows that shares a costly node into one module with several
// outputs. The solver then evaluates such a set once per individual and step.

#ifndef SMKOV_RUNTIME_ROW_GROUPS_H
#define SMKOV_RUNTIME_ROW_GROUPS_H

#include <smkov/cpu/solver.h>
#include <smkov/ir/emit_opencl.h>
#include <smkov/ir/row_graph.h>
#include <smkov/jit/jit.h>
#include <smkov/module/ir_cache.h>
#include <smkov/solve/native_block.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <deque>
#include <memory>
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
    const std::vector<std::string>& params, bool allow_jit) {
  const std::string key = ir_compile_cache_key(graph, outs, data, params, allow_jit);
  return global_ir_multi_jit_cache().get_or_compile(
      key, [&] { return smkov::jit::compile_multi(graph, outs, data, params, allow_jit); });
}

// Groups the rows of one grid that share a costly node; adds them to spec.groups.
inline void group_grid(ModelSpec& spec, const std::vector<FactorSpec*>& rows,
                       const std::vector<gpu::GpuIrBinding>& irs, RowGroupStore& store) {
  std::vector<ir::RowInput> inputs;
  inputs.reserve(rows.size());
  for (const FactorSpec* row : rows) {
    inputs.push_back({row->x, row->x_len, row->nx, row->par, row->par_len});
  }
  const ir::SharedRowGroups shared = ir::group_shared_rows(spec.B, inputs, irs);
  if (shared.groups.empty()) {
    return;
  }
  std::vector<const double*> values;
  std::vector<std::size_t> lengths;
  values.reserve(shared.params.size());
  lengths.reserve(shared.params.size());
  for (const auto& param : shared.params) {
    values.push_back(param.data());
    lengths.push_back(param.size());
  }
  const std::size_t nx = shared.columns.size();
  const auto individuals = static_cast<std::size_t>(spec.B);
  for (const auto& grp : shared.groups) {
    // Respect the members' compilation mode: if any row fell back to the portable bytecode
    // interpreter (e.g. allow_jit = false or no JIT on this platform), keep the group in bytecode.
    bool allow_jit = true;
    for (const std::size_t r : grp.members) {
      if (rows[r]->fn == &smkov::jit::ir_row_eval) {
        allow_jit = false;
        break;
      }
    }
    const auto module =
        compile_rows(shared.graph, grp.outs, shared.data_names, shared.param_names, allow_jit);
    if (!module || !module->ok() || module->multi_row_fn() == nullptr) {
      continue;
    }
    const auto& par = store.blocks.emplace_back(pack_compiled_ir_params(
        module->is_jit(), values.data(), lengths.data(), values.size(), module->bytecode()));
    auto& x = store.blocks.emplace_back(std::max<std::size_t>(1u, nx * individuals));
    for (std::size_t j = 0; j < nx; ++j) {
      for (std::size_t b = 0; b < individuals; ++b) {
        x[b * nx + j] = shared.columns[j][b];
      }
    }
    store.modules.push_back(module);
    RowGroupSpec group;
    group.fn = module->multi_row_fn();
    group.t = rows[grp.members[0]]->t;
    group.d = rows[grp.members[0]]->d;
    group.x = x.data();
    group.x_len = x.size();
    group.nx = static_cast<long>(nx);
    group.par = par.data();
    group.par_len = par.size();
    group.outputs = static_cast<int>(grp.outs.size());
    for (std::size_t i = 0; i < grp.members.size(); ++i) {
      rows[grp.members[i]]->group = static_cast<int>(spec.groups.size());
      rows[grp.members[i]]->output = grp.output_of[i];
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
