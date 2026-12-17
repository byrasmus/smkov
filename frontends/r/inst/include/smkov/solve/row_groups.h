// Rows of time, duration and person that several functions of a model share, evaluated together.
//
// Every frontend hands the solver compiled rows together with the IR graph each row was compiled
// from (the same description the OpenCL backend inlines). group_rows() merges the graphs of the
// rows on one grid, so that equal data columns, parameter values and subexpressions become one
// node, and compiles each set of rows that shares a costly node into one module with several
// outputs. The solver then evaluates such a set once per individual and step.

#ifndef SMKOV_RUNTIME_ROW_GROUPS_H
#define SMKOV_RUNTIME_ROW_GROUPS_H

#include <smkov/base/parallel.h>
#include <smkov/cpu/solver.h>
#include <smkov/ir/duration_prefix.h>
#include <smkov/ir/row_graph.h>
#include <smkov/jit/jit.h>
#include <smkov/module/ir_cache.h>
#include <smkov/solve/native_block.h>

#include <algorithm>
#include <cmath>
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
  std::vector<std::shared_ptr<const smkov::jit::CompiledIr>> single_modules;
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

// The merged graph numbers parameters by first use. When all rows already
// share a module block, bind the merged names to its slots instead of copying
// the tables for every batch. Require the exact span for dynamic table lengths.
inline std::vector<std::string> shared_module_order(const std::vector<ir::RowInput>& inputs,
                                                    std::size_t slots,
                                                    const ir::SharedRowGroups& shared) {
  if (inputs.empty() || shared.params.empty() || slots < shared.params.size())
    return {};
  const auto& first = inputs.front();
  const double* par = first.par;
  if (!par || slots >= first.par_len || par[0] != static_cast<double>(slots + 1))
    return {};
  for (const auto& input : inputs) {
    if (input.par != par || input.par_len != first.par_len)
      return {};
  }
  std::vector<std::string> names(slots);
  std::size_t matched = 0;
  for (std::size_t j = 0; j < slots; ++j) {
    const double end = par[j + 1];
    if (!(end > par[j] && end <= static_cast<double>(first.par_len)) || std::floor(end) != end)
      return {};
    const auto offset = static_cast<std::size_t>(par[j]);
    names[j] = "unused" + std::to_string(j);
    for (std::size_t i = 0; i < shared.params.size(); ++i) {
      const auto& param = shared.params[i];
      if (param.values == par + offset && param.length == static_cast<std::size_t>(end) - offset) {
        names[j] = shared.param_names[i];
        ++matched;
        break;
      }
    }
  }
  if (matched != shared.params.size())
    return {};
  return names;
}

// The grouped kernel reads d and its precomputed columns with the same vector
// index. Shared duration-only cuts use sb = 0 (one stripe for all individuals);
// per-policy (b, k) cuts use sb = (1 + cuts) * stride with one stripe per
// individual (reusing consecutive bit-equal rows), bounded by kStagedMaxTableValues.
// Values live in the solve's RowGroupStore, never in the machine-code cache.
inline bool precompute_grid(const ModelSpec& spec, const ir::SharedRowGroups& shared,
                            const std::vector<int>& outs, const std::vector<std::string>& params,
                            RowGroupSpec& group, RowGroupStore& store, int threads = 1) {
  const int n = group.duration_prefix > 0 ? group.duration_prefix : spec.Kr;
  if (spec.has_tail || spec.Wt != spec.Kr || group.d.sb || group.d.sn || !group.d.v ||
      n < kStagedMinCells || static_cast<std::size_t>(spec.Kr) > group.d.len || spec.B < 1)
    return false;
  ir::SharedCuts picked = ir::shared_staged_cuts(shared, outs, /*include_policy=*/true);
  if (picked.cuts.empty())
    return false;
  const int tiles = 1 + (spec.Kr - 1) / jit::kXBatchTile;
  const std::size_t stride = static_cast<std::size_t>(tiles) * jit::kXBatchTile;
  std::size_t per_row = (1u + picked.cuts.size()) * stride;
  if (picked.per_policy) {
    const double total_vals = static_cast<double>(spec.B) * static_cast<double>(per_row);
    if (total_vals > kStagedMaxTableValues) {
      // Fall back to duration-only cuts when per-policy stripes exceed budget.
      picked = ir::shared_staged_cuts(shared, outs, /*include_policy=*/false);
      if (picked.cuts.empty())
        return false;
      per_row = (1u + picked.cuts.size()) * stride;
    }
  }
  ir::StageConfig stage;
  stage.active = true;
  stage.cuts = picked.cuts;
  stage.cut_varies_d.assign(stage.cuts.size(), 1);
  const std::string key =
      ir_compile_cache_key(shared.graph, outs, shared.data_names, params, true, stage, tiles);
  auto row = global_ir_multi_jit_cache().get_or_compile(key, [&] {
    return jit::CompiledMultiIr::build(shared.graph, outs, shared.data_names, params, true, stage,
                                       tiles);
  });
  if (!row || !row->is_jit())
    return false;
  auto grid = compile_rows(shared.graph, stage.cuts, shared.data_names, params, true);
  if (!grid || !grid->is_jit())
    return false;
  if (!picked.per_policy) {
    auto& block = store.blocks.emplace_back(per_row);
    std::copy_n(group.d.v, spec.Kr, block.data());
    grid->eval(0, block.data(), n, group.x, group.par, block.data() + stride,
               static_cast<int>(stride));
    group.d.v = block.data();
    group.d.len = block.size();
    group.d.sb = 0;
  } else {
    const auto B = static_cast<std::size_t>(spec.B);
    auto& block = store.blocks.emplace_back(B * per_row);
    const std::size_t nx = static_cast<std::size_t>(std::max<long>(0L, group.nx));
    const int team = (threads > 1 && B >= 64u) ? std::min<int>(threads, static_cast<int>(B)) : 1;
    threading::for_static(team, B, [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t b = beg; b < end; ++b) {
        double* dst = block.data() + b * per_row;
        const double* xb = group.x + b * nx;
        if (b > beg &&
            (nx == 0 || std::memcmp(xb, group.x + (b - 1) * nx, nx * sizeof(double)) == 0)) {
          std::memcpy(dst, block.data() + (b - 1) * per_row, per_row * sizeof(double));
          continue;
        }
        std::copy_n(group.d.v, spec.Kr, dst);
        grid->eval(0, dst, n, xb, group.par, dst + stride, static_cast<int>(stride));
      }
    });
    group.d.v = block.data();
    group.d.len = block.size();
    group.d.sb = static_cast<long>(per_row);
  }
  group.fn = row->multi_row_fn();
  store.modules.push_back(std::move(row));
  return true;
}

// Groups the rows of one grid that share a costly node; adds them to spec.groups.
inline void group_grid(ModelSpec& spec, const std::vector<FactorSpec*>& rows,
                       const std::vector<ir::IrBinding>& irs, RowGroupStore& store,
                       int threads = 1) {
  std::vector<ir::RowInput> inputs;
  inputs.reserve(rows.size());
  for (const FactorSpec* row : rows) {
    inputs.push_back({row->x, row->x_len, row->nx, row->par, row->par_len});
  }
  const ir::SharedRowGroups shared = ir::group_shared_rows(spec.B, inputs, irs);
  if (shared.groups.empty()) {
    return;
  }
  const auto order = shared_module_order(inputs, irs.front().par_off.size(), shared);
  std::vector<const double*> values;
  std::vector<std::size_t> lengths;
  values.reserve(shared.params.size());
  lengths.reserve(shared.params.size());
  for (const auto& param : shared.params) {
    values.push_back(param.values);
    lengths.push_back(param.length);
  }
  const std::size_t nx = shared.columns.size();
  const auto individuals = static_cast<std::size_t>(spec.B);
  const std::size_t n_groups = shared.groups.size();
  std::vector<std::shared_ptr<smkov::jit::CompiledMultiIr>> modules(n_groups);
  std::vector<unsigned char> reuse_flags(n_groups, 0);
  const int compile_team =
      (threads > 1 && n_groups >= 2u) ? std::min<int>(threads, static_cast<int>(n_groups)) : 1;
  threading::for_static(compile_team, n_groups, [&](int, std::size_t beg, std::size_t end) {
    for (std::size_t gi = beg; gi < end; ++gi) {
      const auto& grp = shared.groups[gi];
      bool allow_jit = true;
      for (const std::size_t r : grp.members) {
        if (rows[r]->fn == &smkov::jit::ir_row_eval) {
          allow_jit = false;
          break;
        }
      }
      bool reuse = allow_jit && !order.empty();
      auto module = compile_rows(shared.graph, grp.outs, shared.data_names,
                                 reuse ? order : shared.param_names, allow_jit);
      if (reuse && (!module || !module->is_jit())) {
        reuse = false;
        module =
            compile_rows(shared.graph, grp.outs, shared.data_names, shared.param_names, allow_jit);
      }
      modules[gi] = std::move(module);
      reuse_flags[gi] = reuse ? 1 : 0;
    }
  });

  // Every group on this grid uses the same columns and parameter numbering.
  // Only interpreted blocks have a module-specific bytecode suffix.
  const std::vector<double>* columns = nullptr;
  const std::vector<double>* jit_params = nullptr;
  for (std::size_t gi = 0; gi < n_groups; ++gi) {
    const auto& grp = shared.groups[gi];
    auto& module = modules[gi];
    const bool reuse = reuse_flags[gi] != 0;
    if (!module || !module->ok() || module->multi_row_fn() == nullptr) {
      continue;
    }
    const auto* par = module->is_jit() ? jit_params : nullptr;
    if (!reuse && !par) {
      par = &store.blocks.emplace_back(pack_compiled_ir_params(
          module->is_jit(), values.data(), lengths.data(), values.size(), module->bytecode()));
      if (module->is_jit())
        jit_params = par;
    }
    if (!columns) {
      auto& x = store.blocks.emplace_back(std::max<std::size_t>(1u, nx * individuals));
      const int x_team = threading::memory_team(threads, nx * individuals);
      threading::for_static(x_team, individuals, [&](int, std::size_t b_beg, std::size_t b_end) {
        for (std::size_t b = b_beg; b < b_end; ++b) {
          for (std::size_t j = 0; j < nx; ++j) {
            x[b * nx + j] = shared.columns[j][b];
          }
        }
      });
      columns = &x;
    }
    store.modules.push_back(module);
    RowGroupSpec group;
    group.fn = module->multi_row_fn();
    group.t = rows[grp.members[0]]->t;
    group.d = rows[grp.members[0]]->d;
    group.x = columns->data();
    group.x_len = columns->size();
    group.nx = static_cast<long>(nx);
    group.par = reuse ? inputs.front().par : par->data();
    group.par_len = reuse ? inputs.front().par_len : par->size();
    group.outputs = static_cast<int>(grp.outs.size());
    group.duration_prefix = rows[grp.members[0]]->duration_prefix;
    if (module->is_jit())
      precompute_grid(spec, shared, grp.outs, reuse ? order : shared.param_names, group, store,
                      threads);
    for (std::size_t i = 0; i < grp.members.size(); ++i) {
      rows[grp.members[i]]->group = static_cast<int>(spec.groups.size());
      rows[grp.members[i]]->output = grp.output_of[i];
    }
    spec.groups.push_back(group);
  }
}

struct PreparedSingleRow {
  bool ok = false;
  ir::SharedRowGroups shared;
  std::vector<std::string> order;
  std::shared_ptr<smkov::jit::CompiledIr> mod;
  std::shared_ptr<smkov::jit::CompiledMultiIr> grid;
  std::size_t stride = 0;
  std::size_t per_row = 0;
  int n = 0;
};

inline PreparedSingleRow prepare_single_row(const ModelSpec& spec, const FactorSpec* row,
                                            const ir::IrBinding& ir) {
  PreparedSingleRow out;
  const int n = row->duration_prefix > 0 ? row->duration_prefix : spec.Kr;
  if (row->group >= 0 || row->fn == nullptr || row->fn == &smkov::jit::ir_row_eval ||
      spec.has_tail || spec.Wt != spec.Kr || row->d.sb || row->d.sn || !row->d.v ||
      n < kStagedMinCells || static_cast<std::size_t>(spec.Kr) > row->d.len || spec.B < 1)
    return out;
  ir::RowInput input{row->x, row->x_len, row->nx, row->par, row->par_len};
  ir::RowGraph merged(spec.B);
  const int root = merged.add(input, ir);
  if (root < 0)
    return out;
  ir::OptimizedGraph opt = ir::optimize(merged.graph(), {root});
  out.shared.graph = std::move(opt.g);
  out.shared.data_names = merged.data_names();
  out.shared.param_names = merged.param_names();
  out.shared.columns = merged.take_columns();
  out.shared.params = merged.take_params();
  const int root_out = opt.outs[0];
  const ir::SharedCuts picked = ir::shared_staged_cuts(out.shared, {root_out}, false);
  if (picked.cuts.empty())
    return out;
  const int tiles = 1 + (spec.Kr - 1) / jit::kXBatchTile;
  out.stride = static_cast<std::size_t>(tiles) * jit::kXBatchTile;
  out.per_row = (1u + picked.cuts.size()) * out.stride;
  out.order = shared_module_order({input}, ir.par_off.size(), out.shared);
  const std::vector<std::string>& pnames = out.order.empty() ? out.shared.param_names : out.order;
  ir::StageConfig stage;
  stage.active = true;
  stage.cuts = picked.cuts;
  stage.cut_varies_d.assign(stage.cuts.size(), 1);
  const std::string key =
      ir_compile_cache_key(out.shared.graph, root_out, out.shared.data_names, pnames, true, stage,
                           tiles);
  out.mod = global_ir_jit_cache().get_or_compile(key, [&] {
    return jit::CompiledIr::build(out.shared.graph, root_out, out.shared.data_names, pnames, true,
                                  stage, jit::kEntryRow, tiles);
  });
  if (!out.mod || !out.mod->is_jit())
    return out;
  out.grid = compile_rows(out.shared.graph, stage.cuts, out.shared.data_names, pnames, true);
  if (!out.grid || !out.grid->is_jit())
    return out;
  out.n = n;
  out.ok = true;
  return out;
}

inline void attach_single_row(const ModelSpec& spec, FactorSpec* row, PreparedSingleRow& prep,
                              RowGroupStore& store, int threads = 1) {
  if (!prep.ok)
    return;
  const double* par_ptr = row->par;
  std::size_t par_len = row->par_len;
  if (prep.order.empty()) {
    std::vector<const double*> vals;
    std::vector<std::size_t> lens;
    vals.reserve(prep.shared.params.size());
    lens.reserve(prep.shared.params.size());
    for (const auto& p : prep.shared.params) {
      vals.push_back(p.values);
      lens.push_back(p.length);
    }
    auto& packed = store.blocks.emplace_back(
        pack_compiled_ir_params(true, vals.data(), lens.data(), vals.size(), {}));
    par_ptr = packed.data();
    par_len = packed.size();
  }
  const std::size_t nx = prep.shared.columns.size();
  const auto individuals = static_cast<std::size_t>(spec.B);
  auto& x = store.blocks.emplace_back(std::max<std::size_t>(1u, nx * individuals));
  const int x_team = threading::memory_team(threads, nx * individuals);
  threading::for_static(x_team, individuals, [&](int, std::size_t b_beg, std::size_t b_end) {
    for (std::size_t b = b_beg; b < b_end; ++b) {
      for (std::size_t j = 0; j < nx; ++j)
        x[b * nx + j] = prep.shared.columns[j][b];
    }
  });
  auto& block = store.blocks.emplace_back(prep.per_row);
  std::copy_n(row->d.v, spec.Kr, block.data());
  prep.grid->eval(0, block.data(), prep.n, x.data(), par_ptr, block.data() + prep.stride,
                  static_cast<int>(prep.stride));
  row->fn = prep.mod->row_fn();
  row->d.v = block.data();
  row->d.len = block.size();
  row->d.sb = 0;
  row->x = x.data();
  row->x_len = x.size();
  row->nx = static_cast<long>(nx);
  row->par = par_ptr;
  row->par_len = par_len;
  store.single_modules.push_back(std::move(prep.mod));
}

inline bool same_compiled_row(const FactorSpec& a, const FactorSpec& b) {
  if (a.fn != b.fn || a.duration_prefix != b.duration_prefix || a.nx != b.nx ||
      a.x_len != b.x_len || a.par_len != b.par_len) {
    return false;
  }
  if (!same_values(a.t, b.t) || !same_values(a.d, b.d)) {
    return false;
  }
  if (a.x != b.x &&
      (a.x == nullptr || b.x == nullptr ||
       std::memcmp(a.x, b.x, a.x_len * sizeof(double)) != 0)) {
    return false;
  }
  if (a.par != b.par &&
      (a.par == nullptr || b.par == nullptr ||
       std::memcmp(a.par, b.par, a.par_len * sizeof(double)) != 0)) {
    return false;
  }
  return true;
}

}  // namespace detail

// Puts compiled rows of `spec` that share a subexpression of time, duration and person into
// row groups (spec.groups, FactorSpec::group and ::output), then deduplicates remaining
// bit-identical ungrouped compiled rows (including staged rows) into shared per-thread cache
// slots (spec.n_cache). Returns the number of groups.
inline int group_rows(ModelSpec& spec, const ir::IrRegistry& functions, RowGroupStore& store,
                      int threads = 1) {
  const std::vector<FactorSpec*> all_rows = detail::compiled_rows(spec);
  struct BoundRow {
    FactorSpec* row = nullptr;
    ir::IrBinding ir;
    bool compute_prefix = false;
  };
  std::vector<BoundRow> bound;
  bound.reserve(all_rows.size());
  for (FactorSpec* row : all_rows) {
    if (row->d.sk != 1 || row->t.sk != 0 || row->group >= 0) {
      continue;
    }
    ir::IrBinding ir;
    if (!functions.find(row->fn, ir, row->par)) {
      continue;
    }
    const bool do_prefix = row->d.sn == 0 && row->d.sb == 0 && spec.Kr > 1 &&
                           static_cast<std::size_t>(spec.Kr) <= row->d.len;
    bound.push_back({row, std::move(ir), do_prefix});
  }
  std::vector<std::size_t> prefix_idx;
  prefix_idx.reserve(bound.size());
  for (std::size_t i = 0; i < bound.size(); ++i) {
    if (bound[i].compute_prefix) {
      prefix_idx.push_back(i);
    }
  }
  if (!prefix_idx.empty()) {
    std::vector<int> prefixes(prefix_idx.size(), 0);
    const int pteam = (threads > 1 && prefix_idx.size() >= 4u)
                          ? std::min<int>(threads, static_cast<int>(prefix_idx.size()))
                          : 1;
    threading::for_static(pteam, prefix_idx.size(), [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t j = beg; j < end; ++j) {
        const auto& item = bound[prefix_idx[j]];
        const ir::DurationData data{item.row->x, item.row->x_len, item.row->nx, spec.B};
        const int prefix = ir::duration_prefix(item.ir, item.row->par, item.row->par_len,
                                               item.row->d.v, spec.Kr, data);
        prefixes[j] = prefix < spec.Kr ? prefix : 0;
      }
    });
    for (std::size_t j = 0; j < prefix_idx.size(); ++j) {
      bound[prefix_idx[j]].row->duration_prefix = prefixes[j];
    }
  }

  std::vector<std::vector<FactorSpec*>> grids;
  std::vector<std::vector<ir::IrBinding>> irs;
  for (auto& item : bound) {
    if (item.ir.stage.active)
      continue;
    auto grid = std::find_if(grids.begin(), grids.end(), [&](const auto& rows) {
      return rows[0]->duration_prefix == item.row->duration_prefix &&
             detail::same_values(rows[0]->t, item.row->t) &&
             detail::same_values(rows[0]->d, item.row->d);
    });
    if (grid == grids.end()) {
      grids.push_back({item.row});
      irs.push_back({std::move(item.ir)});
    } else {
      grid->push_back(item.row);
      irs[static_cast<std::size_t>(grid - grids.begin())].push_back(std::move(item.ir));
    }
  }
  const auto before = spec.groups.size();
  std::vector<std::pair<std::size_t, std::size_t>> single_targets;
  for (std::size_t g = 0; g < grids.size(); ++g) {
    if (grids[g].size() >= 2u) {
      detail::group_grid(spec, grids[g], irs[g], store, threads);
    }
    for (std::size_t r = 0; r < grids[g].size(); ++r) {
      if (grids[g][r]->group < 0)
        single_targets.emplace_back(g, r);
    }
  }
  if (!single_targets.empty()) {
    std::vector<detail::PreparedSingleRow> prepped(single_targets.size());
    const int steam = (threads > 1 && single_targets.size() >= 2u)
                          ? std::min<int>(threads, static_cast<int>(single_targets.size()))
                          : 1;
    threading::for_static(steam, single_targets.size(), [&](int, std::size_t beg, std::size_t end) {
      for (std::size_t i = beg; i < end; ++i) {
        const auto [g, r] = single_targets[i];
        prepped[i] = detail::prepare_single_row(spec, grids[g][r], irs[g][r]);
      }
    });
    for (std::size_t i = 0; i < single_targets.size(); ++i) {
      const auto [g, r] = single_targets[i];
      detail::attach_single_row(spec, grids[g][r], prepped[i], store, threads);
    }
  }

  // Deduplicate remaining ungrouped bit-identical compiled rows into spec.n_cache.
  std::vector<std::vector<FactorSpec*>> classes;
  for (FactorSpec* row : all_rows) {
    if (row->group >= 0)
      continue;
    auto it = std::find_if(classes.begin(), classes.end(), [&](const auto& cls) {
      return detail::same_compiled_row(*cls[0], *row);
    });
    if (it == classes.end()) {
      classes.push_back({row});
    } else {
      it->push_back(row);
    }
  }
  for (const auto& cls : classes) {
    if (cls.size() >= 2u) {
      int slot = cls[0]->cache;
      if (slot < 0)
        slot = spec.n_cache++;
      for (FactorSpec* r : cls)
        r->cache = slot;
    }
  }
  return static_cast<int>(spec.groups.size() - before);
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_ROW_GROUPS_H
