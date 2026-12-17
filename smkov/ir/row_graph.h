// Shared row-graph merging and 3-axis subexpression grouping for CPU and OpenCL GPU.
//
// Imports multiple row IR graphs on the same (t, d) grid into one graph with data columns and
// parameter blocks unified by content, optimizes across all outputs, and partitions rows that
// share a costly 3-axis (time, duration, individual) node into connected components.

#ifndef SMKOV_IR_ROW_GRAPH_H
#define SMKOV_IR_ROW_GRAPH_H

#include <smkov/ir/axes.h>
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
  int add(const RowInput& row, const IrBinding& ir) {
    const Graph& from = ir.graph;
    const std::vector<int> nodes = reachable(from, {ir.out});
    // The highest element of each indexed leaf this row reads.
    std::map<std::string, int> highest;
    for (const int id : nodes) {
      if (from.op[id] == "leaf" || from.op[id] == "ext") {
        const std::string base = leaf_base(from.name[id]);
        const std::string key = (from.op[id] == "ext") ? ("ext:" + base) : base;
        int& top = highest[key];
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
      const bool is_ext = op == "ext" || op == "ext_table";
      const std::string renamed =
          rename(row, ir, highest, from.name[id], op == "leaf", table, is_ext);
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
  std::string rename(const RowInput& row, const IrBinding& ir,
                     const std::map<std::string, int>& highest, const std::string& name, bool leaf,
                     bool table, bool is_ext) {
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
    const std::string ext_key = "ext:" + base;
    std::string key = is_ext ? ext_key : base;
    auto param = ir.par_off.find(key);
    if (param == ir.par_off.end() && is_ext) {
      key = base;
      param = ir.par_off.find(key);
    }
    if (param == ir.par_off.end()) {
      return {};
    }
    // Dynamic lookups can reach every knot. Never infer the end from the
    // next offset, which may include padding or another module's bytecode.
    const auto bound = ir.par_len_map.find(key);
    if (table && bound == ir.par_len_map.end())
      return {};
    const std::string& hi_key = is_ext ? ext_key : base;
    const int length = table ? bound->second : std::max(1, highest.at(hi_key));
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

struct SharedCuts {
  std::vector<int> cuts;
  bool per_policy = false;  // true if any cut depends on individual axis "b"
};

// Selects duration-dependent subexpressions on fewer axes than (b, n, k) worth
// precomputing into a direct padded-grid stripe. A constant data column (bit-equal
// across all individuals) adds no individual axis. When `include_policy` is true,
// substantial (b, k) subexpressions (such as multi-exp fractions) are also cut,
// peeling cheap wrappers above a single costly value so consumers like g and 0.25*g
// share one stored cut.
inline SharedCuts shared_staged_cuts(const SharedRowGroups& rows, const std::vector<int>& outs,
                                     bool include_policy) {
  SharedCuts result;
  std::map<std::string, Axes> leaves{{"t", {"n"}}, {"d", {"k"}}};
  for (std::size_t j = 0; j < rows.columns.size(); ++j) {
    const auto& col = rows.columns[j];
    if (col.size() > 1 &&
        std::memcmp(col.data(), col.data() + 1, (col.size() - 1) * sizeof(double)) != 0)
      leaves.emplace(rows.data_names[j], Axes{"b"});
  }
  const Graph& g = rows.graph;
  const int gn = g.size();
  detail::StageScores s;
  s.ax = axes(g, leaves);
  s.nodes = reachable(g, outs);
  detail::mark_duration_branches(g, s);

  const auto has_axis = [&](int i, const char* a) {
    return std::find(s.ax[i].begin(), s.ax[i].end(), a) != s.ax[i].end();
  };

  std::vector<char> costly_below(static_cast<std::size_t>(gn), 0);
  std::vector<int> costly_count(static_cast<std::size_t>(gn), 0);
  for (int i : s.nodes) {
    const bool own_costly = detail::is_costly_op(g.op[i]);
    int cnt = detail::costly_op_weight(g.op[i], g.args[i].size());
    if (own_costly && cnt == 0)
      cnt = 1;
    for (int a : g.args[i]) {
      costly_below[i] |= costly_below[a];
      cnt += costly_count[a];
    }
    if (own_costly)
      costly_below[i] = 1;
    costly_count[i] = std::min(cnt, 4);
  }

  // Peel cheap unary/binary wrappers above a single costly subexpression so that
  // consumers like g and 0.25 * g share one producer cut.
  const auto peel_cheap = [&](int i) {
    while (!detail::is_costly_op(g.op[i])) {
      int next = -1;
      int n_costly = 0;
      for (int a : g.args[i]) {
        if (costly_below[a] && a != next) {
          next = a;
          ++n_costly;
        }
      }
      if (n_costly != 1)
        break;
      i = next;
    }
    return i;
  };

  std::vector<char> chosen(static_cast<std::size_t>(gn), 0);
  auto try_choose = [&](int raw_id) {
    const int id = peel_cheap(raw_id);
    if (s.branch_blocked[id] || !has_axis(id, "k") || has_axis(id, "n"))
      return;
    const bool has_b = has_axis(id, "b");
    if (!has_b) {
      if (detail::is_costly_op(g.op[id]) || costly_count[id] >= 2)
        chosen[id] = 1;
    } else if (include_policy && costly_count[id] >= 2) {
      chosen[id] = 1;
    }
  };

  // Pick cuts at the boundary between time-varying consumers and time-invariant
  // duration producers (plus duration-only/policy-duration roots directly).
  for (int i : s.nodes) {
    if (!has_axis(i, "n"))
      continue;
    for (int a : g.args[i]) {
      if (!has_axis(a, "n") && has_axis(a, "k") && costly_below[a])
        try_choose(a);
    }
  }
  for (int out : outs) {
    if (!has_axis(out, "n") && has_axis(out, "k") && costly_below[out])
      try_choose(out);
  }
  // Keep direct duration-only costly leaves when no outer cut already covered them.
  std::vector<int> selected;
  for (int i : s.nodes) {
    if (chosen[i]) {
      selected.push_back(i);
      if (selected.size() == kMaxStageRoots)
        break;
    }
  }
  // Every chosen node sits on a time-varying boundary (or root), so each is read directly.
  result.cuts = std::move(selected);
  for (int id : result.cuts) {
    if (has_axis(id, "b"))
      result.per_policy = true;
  }
  return result;
}

// A constant data column (including a scalar capture) adds no individual
// axis. Check bits, since a signed zero can change the expression's value.
inline std::vector<int> shared_duration_cuts(const SharedRowGroups& rows,
                                             const std::vector<int>& outs) {
  return shared_staged_cuts(rows, outs, /*include_policy=*/false).cuts;
}

// Merges rows on one grid and returns connected components of rows sharing a
// 3-axis (b, n, k) non-leaf node or a substantial costly (b, k) subexpression.
inline SharedRowGroups group_shared_rows(int individuals, const std::vector<RowInput>& rows,
                                         const std::vector<IrBinding>& irs) {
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
  if (input_idx.empty()) {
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
  std::vector<int> costly_count(static_cast<std::size_t>(graph.size()), 0);
  for (int i = 0; i < graph.size(); ++i) {
    int cnt = detail::costly_op_weight(graph.op[i], graph.args[i].size());
    if (cnt == 0 && detail::is_costly_op(graph.op[i]))
      cnt = 1;
    for (int a : graph.args[i])
      cnt += costly_count[a];
    costly_count[i] = std::min(cnt, 4);
  }
  // Rows that share a 3-axis non-leaf node, or two 3-axis rows that share a
  // substantial costly (b, k) subexpression (e.g. a multi-exp fraction), belong
  // to one group so the shared producer runs once per (b, k).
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
    const bool root_3d = node_axes[optimized.outs[r]].size() == 3u;
    for (const int id : reachable(graph, {optimized.outs[r]})) {
      if (graph.op[id] == "leaf" || graph.op[id] == "const") {
        continue;
      }
      const auto& ax = node_axes[id];
      const bool shareable_3d = ax.size() == 3u;
      const bool shareable_bk =
          root_3d && ax.size() == 2u && costly_count[id] >= 1 &&
          std::find(ax.begin(), ax.end(), "b") != ax.end() &&
          std::find(ax.begin(), ax.end(), "k") != ax.end();
      if (!shareable_3d && !shareable_bk) {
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
