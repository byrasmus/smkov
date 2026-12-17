// An IR expression of a model, split into factors and compiled once for all solves.

#ifndef SMKOV_DETAIL_MODEL_IR_FUNCTION_H
#define SMKOV_DETAIL_MODEL_IR_FUNCTION_H

#include <smkov/base/error.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/opt.h>
#include <smkov/module/ir_cache.h>
#include <smkov/solve/native_block.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace model {

// Bits for the axes that an expression depends on.
enum AxisMask : unsigned { kTimeAxis = 1, kDurationAxis = 2, kIndividualAxis = 4, kAllAxes = 7 };

// The structure of an expression: its graph and the names of its data columns and
// parameters, without their values. It is immutable after construction and can be used by
// several solves at once. The first solve that needs the machine code compiles it.
class IrFunction {
 public:
  // A staged subexpression cut below a 3-axis output, tabulated once on fewer axes.
  struct StageCut {
    int node = -1;
    unsigned axes = 0;
    bool uses_d = false;
    std::shared_ptr<smkov::jit::CompiledIr> module;
  };
  struct StageVariant {
    std::vector<StageCut> cuts;
    smkov::jit::StageConfig config;
    std::shared_ptr<smkov::jit::CompiledIr> module;
    bool any_duration = false;
  };
  struct StagePlan {
    StageVariant base;
    std::shared_ptr<StageVariant> extended;
  };

  // One factor of a product: `scale`, times the value of `module` unless that is null.
  // The module evaluates node `out` of the graph.
  struct Factor {
    unsigned axes = 0;
    double scale = 1.0;
    std::shared_ptr<smkov::jit::CompiledIr> module;
    std::shared_ptr<const ir::Graph> graph;
    int out = -1;
    std::shared_ptr<StagePlan> stage;
  };
  using Terms = std::vector<std::vector<Factor>>;

  IrFunction(ir::Graph graph, int out, std::vector<std::string> data_names,
             std::vector<std::string> param_names, bool allow_jit, bool split_axes)
      : graph_(std::move(graph)),
        out_(out),
        data_names_(std::move(data_names)),
        param_names_(std::move(param_names)),
        allow_jit_(allow_jit),
        split_axes_(split_axes) {
    if (out_ < 0 || out_ >= graph_.size()) {
      fail("IR output node %d is out of range.", out_);
    }
    axes_ = mask(ir::axes(graph_, leaf_axes(), {"b", "n", "k"}).at(static_cast<std::size_t>(out_)));
  }
  IrFunction(const IrFunction&) = delete;
  IrFunction& operator=(const IrFunction&) = delete;

  const std::vector<std::string>& data_names() const {
    return data_names_;
  }
  const std::vector<std::string>& param_names() const {
    return param_names_;
  }
  unsigned axes() const {
    return axes_;
  }

  bool is_compiled() const {
    return compiled_.load(std::memory_order_acquire);
  }

  bool is_jit() const {
    for (const auto& term : terms()) {
      for (const auto& factor : term) {
        if (factor.module != nullptr && !factor.module->is_jit()) {
          return false;
        }
      }
    }
    return true;
  }

  struct Inspection {
    unsigned axes = 0;
    bool is_jit = true;
    int n_terms = 0;
    std::vector<int> factor_axes;
    std::vector<std::string> factor_keys;
    int stage_decision = 0;
    std::vector<int> stage_axes;
    std::vector<std::string> stage_keys;
    int stage_k = 1;
    int stage_recompute = 0;
    int row_recompute = 0;
  };

  Inspection inspect(int n_ind = 1, int n_time = 1, int n_dur = 1, bool same_covs = false,
                     double dur_step = 1.0, bool has_dur_limit = false,
                     double dur_limit = 0.0) const {
    const auto& ts = terms();
    Inspection out;
    out.axes = axes_;
    out.n_terms = static_cast<int>(ts.size());
    out.stage_k = n_dur;
    std::vector<double> dur_index(static_cast<std::size_t>(std::max(1, n_dur)), 0.0);
    if (n_dur > 0) {
      int unique_d = n_dur;
      if (has_dur_limit && dur_step > 0.0) {
        const int cap = static_cast<int>(std::floor(dur_limit / dur_step + 1e-9)) + 1;
        if (cap > 0 && cap < n_dur) {
          unique_d = cap;
        }
      }
      out.stage_k = unique_d;
      for (int i = 0; i < n_dur; ++i) {
        dur_index[static_cast<std::size_t>(i)] = static_cast<double>(std::min(i, unique_d - 1));
      }
    }
    auto ptr_key = [](const std::shared_ptr<smkov::jit::CompiledIr>& mod, unsigned axes) {
      return std::to_string(reinterpret_cast<std::uintptr_t>(mod->row_fn())) + ":" +
             std::to_string(axes);
    };
    auto cut_eval_count = [&](unsigned axes, int nk_use) -> double {
      double c = 1.0;
      if (axes & kIndividualAxis) c *= static_cast<double>(n_ind);
      if (axes & kTimeAxis) c *= static_cast<double>(n_time);
      if (axes & kDurationAxis) c *= static_cast<double>(nk_use);
      return c;
    };
    const auto la = leaf_axes();
    for (const auto& term : ts) {
      for (const auto& factor : term) {
        if (factor.module == nullptr) {
          continue;
        }
        if (!factor.module->is_jit()) {
          out.is_jit = false;
        }
        out.factor_axes.push_back(static_cast<int>(factor.axes));
        out.factor_keys.push_back(ptr_key(factor.module, factor.axes));
        if (factor.axes == kAllAxes && factor.graph != nullptr && factor.out >= 0) {
          out.row_recompute |= smkov::ir::recompute_reasons(*factor.graph, factor.out, la, {});
          if (factor.stage != nullptr) {
            if (n_time > 1 && n_dur >= smkov::runtime::kStagedMinCells && !same_covs) {
              const bool any_d = factor.stage->base.any_duration ||
                                 (factor.stage->extended != nullptr &&
                                  factor.stage->extended->any_duration);
              const int nk_use = any_d ? out.stage_k : n_dur;
              std::vector<double> base_counts;
              for (const auto& cut : factor.stage->base.cuts) {
                base_counts.push_back(cut_eval_count(cut.axes, nk_use));
              }
              std::vector<double> ext_counts;
              if (factor.stage->extended != nullptr) {
                for (const auto& cut : factor.stage->extended->cuts) {
                  ext_counts.push_back(cut_eval_count(cut.axes, nk_use));
                }
              }
              out.stage_decision = smkov::runtime::decide_staged_budget(
                  n_ind, n_time, dur_index.data(), n_dur, factor.stage->base.any_duration,
                  base_counts.data(), base_counts.size(), factor.stage->extended != nullptr,
                  ext_counts.empty() ? nullptr : ext_counts.data(), ext_counts.size());
              if (out.stage_decision > 0) {
                const auto& var =
                    (out.stage_decision == 2 && factor.stage->extended != nullptr)
                        ? *factor.stage->extended
                        : factor.stage->base;
                for (const auto& cut : var.cuts) {
                  out.stage_axes.push_back(static_cast<int>(cut.axes));
                  out.stage_keys.push_back(ptr_key(cut.module, cut.axes));
                }
                out.stage_recompute |=
                    smkov::ir::recompute_reasons(*factor.graph, factor.out, la, var.config.cuts);
              }
            } else if (n_dur < smkov::runtime::kStagedMinCells) {
              out.row_recompute |= 16;  // RECOMPUTE_ROW_SMALL
            }
          }
        }
      }
    }
    return out;
  }

  // Evaluate the compiled sum-of-products at `count` sample points (t[i], d[i], data_cols[c][i]).
  std::vector<double> eval_points(const double* t, const double* d, std::size_t count,
                                  const double* const* data_cols, int nx,
                                  const double* const* param_ptrs, const std::size_t* param_lens,
                                  std::size_t n_params) const {
    std::vector<double> out(count, 0.0);
    if (count == 0u) {
      return out;
    }
    std::vector<double> x_row(static_cast<std::size_t>(std::max(1, nx)), 0.0);
    std::vector<double> prod(count);
    for (const auto& term : terms()) {
      std::fill(prod.begin(), prod.end(), 1.0);
      for (const auto& factor : term) {
        if (factor.module == nullptr) {
          for (std::size_t i = 0; i < count; ++i) {
            prod[i] *= factor.scale;
          }
          continue;
        }
        const auto par_block = smkov::runtime::pack_compiled_ir_params(
            factor.module->is_jit(), param_ptrs, param_lens, n_params, factor.module->bytecode());
        for (std::size_t i = 0; i < count; ++i) {
          for (int c = 0; c < nx; ++c) {
            x_row[static_cast<std::size_t>(c)] = data_cols[c][i];
          }
          double val = 0.0;
          const double dv = d[i];
          factor.module->row_fn()(t[i], &dv, 1, x_row.data(), par_block.data(), &val);
          prod[i] *= factor.scale * val;
        }
      }
      for (std::size_t i = 0; i < count; ++i) {
        out[i] += prod[i];
      }
    }
    return out;
  }

  // The expression as a sum of products.
  const Terms& terms() const {
    if (compiled_.load(std::memory_order_acquire)) {
      return terms_;
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!compiled_.load(std::memory_order_relaxed)) {
      terms_ = build_terms();
      compiled_.store(true, std::memory_order_release);
    }
    return terms_;
  }

 private:
  static unsigned mask(const ir::Axes& axes) {
    unsigned result = 0;
    for (const auto& axis : axes) {
      result |= axis == "b" ? kIndividualAxis : axis == "n" ? kTimeAxis : kDurationAxis;
    }
    return result;
  }

  std::map<std::string, ir::Axes> leaf_axes() const {
    std::map<std::string, ir::Axes> axes{{"t", {"n"}}, {"d", {"k"}}};
    for (const auto& column : data_names_) {
      axes.emplace(column, ir::Axes{"b"});
    }
    return axes;
  }

  Terms build_terms() const {
    const ir::OptimizedGraph optimized = ir::optimize(graph_, {out_});
    ir::Graph graph = optimized.g;
    const int out = optimized.outs[0];
    const auto la = leaf_axes();
    if (split_axes_) {
      const auto parts = ir::split(graph, out, la);
      const bool smaller = !parts.empty() && std::all_of(parts.begin(), parts.end(), [](auto& t) {
        return !t.empty() &&
               std::all_of(t.begin(), t.end(), [](auto& part) { return part.axes.size() < 3u; });
      });
      // An exact sum of products saves work when tables of fewer axes replace one that has the
      // duration. Any other function keeps its single table.
      const bool worthwhile = (axes_ & kDurationAxis) && (axes_ & (kTimeAxis | kIndividualAxis));
      const bool one_table = parts.size() == 1u && parts[0].size() == 1u;
      if (smaller && (worthwhile || one_table)) {
        Terms terms;
        terms.reserve(parts.size());
        for (const auto& part_term : parts) {
          std::vector<Factor> factors;
          factors.reserve(part_term.size());
          for (const auto& part : part_term) {
            factors.push_back(compile(graph, part));
          }
          terms.push_back(std::move(factors));
        }
        return share_graph(std::move(terms), std::move(graph));
      }
      // Fallback: axis-aware table splitting for separable exp(a + b), nested products,
      // and ifelse(cond, c, 0) constant hoisting that ir::split() does not rewrite.
      ir::Graph split_graph = graph;
      const auto table_roots = ir::split_table_roots(split_graph, out, la);
      if (!table_roots.empty()) {
        const auto ax = ir::axes(split_graph, la, {"b", "n", "k"});
        Terms terms;
        terms.reserve(table_roots.size());
        for (const auto& root_term : table_roots) {
          std::vector<Factor> factors;
          factors.reserve(root_term.size());
          for (int id : root_term) {
            if (split_graph.op[id] == "const" && std::isfinite(split_graph.val[id])) {
              factors.push_back(constant(split_graph.val[id]));
            } else {
              factors.push_back(compile(split_graph, id, mask(ax[static_cast<std::size_t>(id)])));
            }
          }
          terms.push_back(std::move(factors));
        }
        return share_graph(std::move(terms), std::move(split_graph));
      }
    }
    Factor single = compile(graph, out, axes_);
    if (axes_ == kAllAxes && single.module != nullptr) {
      single.stage = build_stage(graph, out, la);
    }
    Terms terms{{std::move(single)}};
    return share_graph(std::move(terms), std::move(graph));
  }

  std::shared_ptr<StageVariant> compile_stage_variant(const ir::Graph& graph, int out,
                                                      const std::vector<int>& cut_ids,
                                                      const std::vector<ir::Axes>& ax) const {
    if (cut_ids.empty()) {
      return nullptr;
    }
    auto variant = std::make_shared<StageVariant>();
    variant->config.active = true;
    variant->config.stage_par_start = static_cast<int>(param_names_.size());
    variant->config.b_data_col = static_cast<int>(data_names_.size());
    for (int id : cut_ids) {
      if (graph.op[id] == "const") {
        return nullptr;
      }
      const unsigned cut_axes = mask(ax[static_cast<std::size_t>(id)]);
      const Factor compiled = compile(graph, id, cut_axes);
      if (!compiled.module || !compiled.module->ok()) {
        return nullptr;
      }
      StageCut cut;
      cut.node = id;
      cut.axes = cut_axes;
      cut.uses_d = (cut_axes & kDurationAxis) != 0;
      cut.module = compiled.module;
      variant->any_duration = variant->any_duration || cut.uses_d;
      variant->config.cuts.push_back(id);
      variant->config.cut_varies_d.push_back(cut.uses_d ? 1 : 0);
      variant->cuts.push_back(std::move(cut));
    }
    const std::string key = runtime::ir_compile_cache_key(graph, out, data_names_, param_names_,
                                                          allow_jit_, variant->config);
    variant->module = runtime::compile_ir_cached(graph, out, data_names_, param_names_, allow_jit_,
                                                 variant->config, key);
    if (!variant->module || !variant->module->ok()) {
      return nullptr;
    }
    return variant;
  }

  std::shared_ptr<StagePlan> build_stage(const ir::Graph& graph, int out,
                                         const std::map<std::string, ir::Axes>& la) const {
    const ir::StageRoots cuts = ir::stage_roots(graph, out, la);
    if (cuts.roots.empty()) {
      return nullptr;
    }
    const auto ax = ir::axes(graph, la, {"b", "n", "k"});
    std::vector<int> required;
    for (int id : cuts.roots) {
      if (std::find(cuts.optional.begin(), cuts.optional.end(), id) == cuts.optional.end()) {
        required.push_back(id);
      }
    }
    const auto base = compile_stage_variant(graph, out, required, ax);
    if (!base) {
      return nullptr;
    }
    auto plan = std::make_shared<StagePlan>();
    plan->base = std::move(*base);
    if (!cuts.optional.empty()) {
      plan->extended = compile_stage_variant(graph, out, cuts.roots, ax);
    }
    return plan;
  }

  static Terms share_graph(Terms terms, ir::Graph graph) {
    const auto shared = std::make_shared<const ir::Graph>(std::move(graph));
    for (auto& term : terms) {
      for (auto& factor : term) {
        factor.graph = shared;
      }
    }
    return terms;
  }

  // The product of the factors of one axis set. Its constants are applied to the table, so that
  // functions which differ in them only share the table.
  Factor compile(ir::Graph& graph, const ir::SplitPart& part) const {
    double scale = 1.0;
    bool underflow = false;
    for (std::size_t i = 0; i < part.ids.size(); ++i) {
      const double value = graph.val[part.ids[i]];
      if (graph.op[part.ids[i]] == "const") {
        scale = part.inverse[i] ? scale / value : scale * value;
        underflow |= std::fabs(scale) < std::numeric_limits<double>::min() && value != 0.0;
      }
    }
    // Constants whose product is out of range can still cancel against the function.
    const bool collect = std::isfinite(scale) && !underflow;
    int product = -1;
    for (std::size_t i = 0; i < part.ids.size(); ++i) {
      int id = part.ids[i];
      if (collect && graph.op[id] == "const") {
        continue;
      }
      if (part.inverse[i]) {
        const int one = graph.add("const", {}, 1.0);
        id = graph.add("/", {one, id});
      }
      product = product < 0 ? id : graph.add("*", {product, id});
    }
    if (product < 0) {
      return constant(scale);
    }
    Factor factor = compile(graph, product, mask(part.axes));
    factor.scale = collect ? scale : 1.0;
    return factor;
  }

  static Factor constant(double value) {
    if (!std::isfinite(value)) {
      fail("IR model expression has a non-finite constant.");
    }
    Factor factor;
    factor.scale = value;
    return factor;
  }

  Factor compile(const ir::Graph& graph, int out, unsigned axes) const {
    if (graph.op[out] == "const") {
      return constant(graph.val[out]);
    }
    Factor factor;
    factor.axes = axes;
    factor.out = out;
    const std::string key =
        runtime::ir_compile_cache_key(graph, out, data_names_, param_names_, allow_jit_);
    factor.module = runtime::compile_ir_cached(graph, out, data_names_, param_names_, allow_jit_,
                                               smkov::jit::StageConfig{}, key);
    if (!factor.module || !factor.module->ok()) {
      fail("Failed to compile IR model expression.");
    }
    return factor;
  }

  ir::Graph graph_;
  int out_;
  std::vector<std::string> data_names_;
  std::vector<std::string> param_names_;
  bool allow_jit_;
  bool split_axes_;
  unsigned axes_ = 0;
  mutable std::mutex mutex_;
  mutable std::atomic<bool> compiled_{false};
  mutable Terms terms_;
};

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_IR_FUNCTION_H
