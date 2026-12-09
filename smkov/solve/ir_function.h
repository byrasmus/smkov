// An IR expression of a model, split into factors and compiled once for all solves.

#ifndef SMKOV_DETAIL_MODEL_IR_FUNCTION_H
#define SMKOV_DETAIL_MODEL_IR_FUNCTION_H

#include <smkov/base/error.h>
#include <smkov/ir/lowering.h>
#include <smkov/ir/opt.h>
#include <smkov/module/ir_cache.h>

#include <algorithm>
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
  // One factor of a product: `scale`, times the value of `module` unless that is null.
  // The module evaluates node `out` of the graph.
  struct Factor {
    unsigned axes = 0;
    double scale = 1.0;
    std::shared_ptr<smkov::jit::CompiledIr> module;
    std::shared_ptr<const ir::Graph> graph;
    int out = -1;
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

  // The expression as a sum of products.
  const Terms& terms() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (terms_.empty()) {
      terms_ = build_terms();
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
    if (split_axes_) {
      const auto parts = ir::split(graph, out, leaf_axes());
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
    }
    Terms terms{{compile(graph, out, axes_)}};
    return share_graph(std::move(terms), std::move(graph));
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
  mutable Terms terms_;
};

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_IR_FUNCTION_H
