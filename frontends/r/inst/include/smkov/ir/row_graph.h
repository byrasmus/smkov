// Shared row-graph merging and 3-axis subexpression grouping for CPU and OpenCL GPU.
//
// Imports multiple row IR graphs on the same (t, d) grid into one graph with data columns and
// parameter blocks unified by content, optimizes across all outputs, and partitions rows that
// share a costly 3-axis (time, duration, individual) node into connected components.

#ifndef SMKOV_IR_ROW_GRAPH_H
#define SMKOV_IR_ROW_GRAPH_H

#include <smkov/ir/axes.h>
#include <smkov/ir/emit_opencl.h>
#include <smkov/ir/graph.h>
#include <smkov/ir/opt.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace ir {

// Host data and parameter views of one compiled row factor.
// Zero `x_len` / `par_len` means the caller already validated buffer bounds.
struct RowInput {
  const double* x = nullptr;
  std::size_t x_len = 0;
  long nx = 0;
  const double* par = nullptr;
  std::size_t par_len = 0;
};

// Borrowed until group packing finishes. A table can span the whole portfolio.
struct RowParameter {
  const double* values;
  std::size_t length;
};

// One graph of the rows on one grid: every row's graph imported with its leaves renamed, so that
// equal data columns and equal parameter values are one leaf and equal subexpressions one node.
class RowGraph {
 public:
  explicit RowGraph(int individuals) : individuals_(individuals) {}

  // The node of `row`'s value in this graph, or -1 when its graph has a leaf that is neither
  // time, duration, a data column of `row` nor a parameter in `row`'s parameter block.
  int add(const RowInput& row, const gpu::GpuIrBinding& ir) {
    const Graph& from = ir.graph;
    const std::vector<int> nodes = reachable(from, {ir.out});
    // The highest element of each indexed leaf this row reads.
    std::map<std::string, int> highest;
    for (const int id : nodes) {
      if (from.op[id] == "leaf" || from.op[id] == "ext") {
        int& top = highest[leaf_base(from.name[id])];
        top = std::max(top, leaf_index(from.name[id]));
      }
    }
    std::map<int, int> to;
    for (const int id : nodes) {
      const auto& op = from.op[id];
      const bool table = op == "table" || op == "ext_table";
      if (!table && op != "leaf" && op != "ext") {
        std::vector<int> args;
        for (const int arg : from.args[id]) {
          args.push_back(to.at(arg));
        }
        to[id] = graph_.add(from.op[id], args, from.val[id],
                            from.named[id] ? from.name[id].c_str() : nullptr);
        continue;
      }
      const std::string renamed = rename(row, ir, highest, from.name[id], op == "leaf", table);
      if (renamed.empty()) {
        return -1;
      }
      // Captures are parameters in the merged module, never literal constants.
      to[id] = graph_.add(table ? "table" : "leaf", {}, from.val[id], renamed.c_str());
    }
    return to.at(ir.out);
  }

  const Graph& graph() const {
    return graph_;
  }
  std::vector<std::vector<double>> take_columns() {
    return std::move(columns_);
  }
  std::vector<RowParameter> take_params() {
    return std::move(params_);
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
  std::string rename(const RowInput& row, const gpu::GpuIrBinding& ir,
                     const std::map<std::string, int>& highest, const std::string& name, bool leaf,
                     bool table) {
    if (leaf && (name == "t" || name == "d")) {
      return name;
    }
    const auto column = ir.data_col.find(name);
    if (leaf && column != ir.data_col.end()) {
      if (row.nx < 0 || column->second < 0) {
        return {};
      }
      const auto nx = static_cast<std::size_t>(row.nx);
      const auto j = static_cast<std::size_t>(column->second);
      const auto ind = static_cast<std::size_t>(std::max(0, individuals_));
      if (j >= nx || (ind > 0 && row.x == nullptr) || (row.x_len > 0 && row.x_len < ind * nx)) {
        return {};
      }
      std::vector<double> values(ind);
      for (std::size_t b = 0; b < values.size(); ++b) {
        values[b] = row.x[b * nx + j];
      }
      return "x" + std::to_string(find_or_add(columns_, std::move(values)));
    }
    const std::string base = table ? name : leaf_base(name);
    const auto param = ir.par_off.find(base);
    if (param == ir.par_off.end()) {
      return {};
    }
    // Dynamic lookups can reach every knot. Never infer the end from the
    // next offset, which may include padding or another module's bytecode.
    const auto bound = ir.par_len_map.find(base);
    if (table && bound == ir.par_len_map.end())
      return {};
    const int length = table ? bound->second : std::max(1, highest.at(base));
    if (length <= 0 || (bound != ir.par_len_map.end() && length > bound->second))
      return {};
    const auto first = static_cast<std::size_t>(param->second);
    if (param->second < 0 || row.par == nullptr ||
        (row.par_len > 0 && first + static_cast<std::size_t>(length) > row.par_len)) {
      return {};
    }
    const auto* start = row.par + first;
    const auto count = static_cast<std::size_t>(length);
    std::size_t i = 0;
    for (; i < params_.size(); ++i) {
      if (params_[i].length == count &&
          (params_[i].values == start ||
           std::memcmp(params_[i].values, start, count * sizeof(double)) == 0))
        break;
    }
    if (i == params_.size())
      params_.push_back({start, count});
    return "p" + std::to_string(i) + name.substr(base.size());
  }

  static std::size_t find_or_add(std::vector<std::vector<double>>& known,
                                 std::vector<double> values) {
    for (std::size_t i = 0; i < known.size(); ++i) {
      if (known[i].size() == values.size() &&
          (values.empty() ||
           std::memcmp(known[i].data(), values.data(), values.size() * sizeof(double)) == 0)) {
        return i;
      }
    }
    known.push_back(std::move(values));
    return known.size() - 1;
  }

  static std::vector<std::string> names(const char* prefix, std::size_t count) {
    std::vector<std::string> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      out.push_back(prefix + std::to_string(i));
    }
    return out;
  }

  int individuals_;
  Graph graph_;
  std::vector<std::vector<double>> columns_;
  std::vector<RowParameter> params_;
};

struct SharedRowGroup {
  std::vector<std::size_t> members;  // original indices into `rows`
  std::vector<int> outs;             // deduplicated output nodes in `SharedRowGroups::graph`
  std::vector<int> output_of;        // per-member index into `outs`
};

struct SharedRowGroups {
  Graph graph;
  std::vector<std::vector<double>> columns;
  std::vector<RowParameter> params;  // borrow the buffers in RowInput
  std::vector<std::string> data_names;
  std::vector<std::string> param_names;
  std::vector<SharedRowGroup> groups;
};

// A constant data column (including a scalar capture) adds no individual
// axis. Check bits, since a signed zero can change the expression's value.
inline std::vector<int> shared_duration_cuts(const SharedRowGroups& rows,
                                             const std::vector<int>& outs) {
  std::map<std::string, Axes> leaves{{"t", {"n"}}, {"d", {"k"}}};
  for (std::size_t j = 0; j < rows.columns.size(); ++j) {
    const auto& col = rows.columns[j];
    if (col.size() > 1 &&
        std::memcmp(col.data(), col.data() + 1, (col.size() - 1) * sizeof(double)) != 0)
      leaves.emplace(rows.data_names[j], Axes{"b"});
  }
  detail::StageScores s;
  s.ax = axes(rows.graph, leaves);
  s.nodes = reachable(rows.graph, outs);
  detail::mark_duration_branches(rows.graph, s);
  std::vector<int> cuts;
  for (int i : s.nodes) {
    if (s.ax[i].size() == 1 && s.ax[i][0] == "k" && !s.branch_blocked[i] &&
        detail::costly_scalar(rows.graph.op[i])) {
      cuts.push_back(i);
      if (cuts.size() == kMaxStageRoots)
        break;
    }
  }
  return cuts;
}

// Merges rows on one grid and returns connected components of rows sharing a 3-axis non-leaf node.
inline SharedRowGroups group_shared_rows(int individuals, const std::vector<RowInput>& rows,
                                         const std::vector<gpu::GpuIrBinding>& irs) {
  SharedRowGroups result;
  RowGraph merged(individuals);
  std::vector<std::size_t> input_idx;
  std::vector<int> roots;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const int root = merged.add(rows[r], irs[r]);
    if (root >= 0) {
      input_idx.push_back(r);
      roots.push_back(root);
    }
  }
  if (input_idx.size() < 2u) {
    return result;
  }
  OptimizedGraph optimized = optimize(merged.graph(), roots);
  const Graph& graph = optimized.g;
  std::map<std::string, Axes> leaf_axes{{"t", {"n"}}, {"d", {"k"}}};
  result.data_names = merged.data_names();
  result.param_names = merged.param_names();
  for (const auto& name : result.data_names) {
    leaf_axes.emplace(name, Axes{"b"});
  }
  const std::vector<Axes> node_axes = axes(graph, leaf_axes);
  // Rows that share a node of all three axes, other than a leaf, belong to one group: a node of
  // fewer axes is cheap next to the row, and the row cache already shares equal rows.
  std::vector<int> owner(static_cast<std::size_t>(graph.size()), -1);
  std::vector<std::size_t> parent(input_idx.size());
  std::iota(parent.begin(), parent.end(), 0u);
  const auto find = [&](std::size_t i) {
    while (parent[i] != i) {
      i = parent[i] = parent[parent[i]];
    }
    return i;
  };
  for (std::size_t r = 0; r < input_idx.size(); ++r) {
    for (const int id : reachable(graph, {optimized.outs[r]})) {
      if (graph.op[id] == "leaf" || graph.op[id] == "const" || node_axes[id].size() != 3u) {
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
  for (std::size_t r = 0; r < input_idx.size(); ++r) {
    components[find(r)].push_back(r);
  }
  result.graph = std::move(optimized.g);
  result.columns = merged.take_columns();
  result.params = merged.take_params();
  for (const auto& component : components) {
    const auto& in_group = component.second;
    if (in_group.size() < 2u) {
      continue;
    }
    SharedRowGroup grp;
    grp.members.reserve(in_group.size());
    grp.output_of.reserve(in_group.size());
    for (const std::size_t r : in_group) {
      grp.members.push_back(input_idx[r]);
      const int out = optimized.outs[r];
      auto at = std::find(grp.outs.begin(), grp.outs.end(), out);
      if (at == grp.outs.end()) {
        grp.outs.push_back(out);
        at = grp.outs.end() - 1;
      }
      grp.output_of.push_back(static_cast<int>(at - grp.outs.begin()));
    }
    result.groups.push_back(std::move(grp));
  }
  return result;
}

}  // namespace ir
}  // namespace smkov

#endif  // SMKOV_IR_ROW_GRAPH_H
