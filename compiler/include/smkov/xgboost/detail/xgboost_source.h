// Specialized C++ DAG code generation for packed XGBoost forests.

#ifndef SMKOV_DETAIL_XGBOOST_SOURCE_H
#define SMKOV_DETAIL_XGBOOST_SOURCE_H

#include <smkov/xgboost/detail/xgboost_forest_pack.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace smkov {
namespace xgboost {

// Emit a specialized C++ evaluator (`struct sm_user`) for a packed forest's
// pruned DAG. Static covariate subtrees are entered through their per-person
// jump slots, so they need no split code. Returns an empty string when the
// forest exceeds the compile-time footprint limits (256 trees or 512 emitted
// nodes) so callers fall back to the bundled runtime evaluator.
inline std::string specialized_source(const std::vector<Node>& nodes, const std::vector<int>& roots,
                                      const std::vector<int>& slots, bool log_link) {
  if (nodes.size() != slots.size() || roots.size() > 256) {
    return {};
  }
  std::vector<int> dynamic_ids;
  std::vector<int> leaf_ids;
  std::vector<int> static_ids;
  const int n_nodes = static_cast<int>(nodes.size());
  for (int i = 0; i < n_nodes; ++i) {
    const int feat = nodes[static_cast<std::size_t>(i)].feature;
    if (feat == kTime || feat == kDuration) {
      dynamic_ids.push_back(i);
    } else if (feat == kLeaf) {
      leaf_ids.push_back(i);
    }
    if (slots[static_cast<std::size_t>(i)] >= 0) {
      static_ids.push_back(i);
    }
  }
  if (dynamic_ids.size() + leaf_ids.size() + static_ids.size() > 512) {
    return {};
  }

  const auto node_name = [](int id) { return "node_" + std::to_string(id); };
  const auto node_call = [&](int id) { return node_name(id) + "(t, d, x)"; };
  const auto float_lit = [](float v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%af", static_cast<double>(v));
    return std::string(buf);
  };

  std::vector<std::string> bodies(nodes.size());
  for (int id : leaf_ids) {
    bodies[static_cast<std::size_t>(id)] =
        "return " + float_lit(nodes[static_cast<std::size_t>(id)].value) + ";";
  }
  for (int id : dynamic_ids) {
    const Node& nd = nodes[static_cast<std::size_t>(id)];
    const char* axis = nd.feature == kTime ? "t" : "d";
    const char* miss_left = nd.missing == nd.left ? "true" : "false";
    bodies[static_cast<std::size_t>(id)] = std::string("return ") + axis + ".left(" +
                                           float_lit(nd.value) + ", " + miss_left + ") ? " +
                                           node_call(nd.left) + " : " + node_call(nd.right) + ";";
  }
  for (int id : static_ids) {
    bodies[static_cast<std::size_t>(id)] = "return jump(static_cast<int>(x[" +
                                           std::to_string(slots[static_cast<std::size_t>(id)]) +
                                           "]), t, d, x);";
  }

  std::vector<int> emit;
  emit.reserve(dynamic_ids.size() + leaf_ids.size() + static_ids.size());
  emit.insert(emit.end(), dynamic_ids.begin(), dynamic_ids.end());
  emit.insert(emit.end(), leaf_ids.begin(), leaf_ids.end());
  emit.insert(emit.end(), static_ids.begin(), static_ids.end());
  std::sort(emit.begin(), emit.end());

  const std::string initial =
      std::string(log_link ? "std::log" : "") + "(smkov::detail::xgb_float(par[1]))";

  std::string out;
  out.reserve(emit.size() * 96 + 1024);
  out += "namespace {\nstruct sm_user {\n";
  for (int id : emit) {
    out += "  template<class T, class D> static float ";
    out += node_name(id);
    out += "(T& t, D& d, const double* x) { ";
    out += bodies[static_cast<std::size_t>(id)];
    out += " }\n";
  }
  if (!static_ids.empty()) {
    out += "  template<class T, class D>\n";
    out += "  static float jump(int node, T& t, D& d, const double* x) {\n";
    out += "    switch (node) {\n";
    for (int id : dynamic_ids) {
      out += "      case " + std::to_string(id) + ": return " + node_call(id) + ";\n";
    }
    for (int id : leaf_ids) {
      out += "      case " + std::to_string(id) + ": return " + node_call(id) + ";\n";
    }
    out += "      default: return std::numeric_limits<float>::quiet_NaN();\n";
    out += "    }\n  }\n";
  }
  out += "  template<class T, class D>\n";
  out += "  static double predict(T& t, D& d, const double* x, float margin) {\n";
  for (int root : roots) {
    out += "    margin += " + node_call(root) + ";\n";
  }
  out += log_link ? "    return std::exp(static_cast<double>(margin));\n"
                  : "    return static_cast<double>(margin);\n";
  out += "  }\n";
  out += "  static void row(double t, const double* d, int n, const double* x,\n";
  out += "                  const double* par, double* out) {\n";
  out += "    const float initial = " + initial + ";\n";
  out += "    smkov::detail::xgb_row(t, d, n, out, [&](auto& time, auto& duration) {\n";
  out += "      return predict(time, duration, x, initial);\n";
  out += "    });\n  }\n";
  out += "  static void points(const double* t, const double* d, int n, const double* x,\n";
  out += "                     const double* par, double* out) {\n";
  out += "    const float initial = " + initial + ";\n";
  out += "    smkov::detail::xgb_points(t, d, n, out, [&](auto& time, auto& duration) {\n";
  out += "      return predict(time, duration, x, initial);\n";
  out += "    });\n  }\n";
  out += "};\n}";
  return out;
}

inline constexpr std::size_t kParHeaderLen = 4u;
inline constexpr double kMaxPathsCells = 2e9;

// Single-pass validated forest builder: packs trees, maps feature names to
// solver input codes (time, duration, covariate columns), builds the parameter
// block, and emits specialized C++ source when duration interacts with another
// input.
struct BuiltForest {
  std::vector<double> params;
  std::vector<std::string> data_names;
  bool uses_t = false;
  bool uses_d = false;
  int n_jumps = 0;
  std::string code;
};

inline BuiltForest build_forest(const std::vector<Tree>& trees,
                                const std::vector<std::string>& features, double base,
                                bool log_link, const char* label) {
  check_base_score(base, log_link, label);
  const int n_features = static_cast<int>(features.size());
  std::vector<int> first_idx(static_cast<std::size_t>(n_features), 0);
  std::unordered_map<std::string, int> seen_name;
  for (int i = 0; i < n_features; ++i) {
    const auto it = seen_name.find(features[static_cast<std::size_t>(i)]);
    if (it != seen_name.end()) {
      first_idx[static_cast<std::size_t>(i)] = it->second;
    } else {
      seen_name.emplace(features[static_cast<std::size_t>(i)], i);
      first_idx[static_cast<std::size_t>(i)] = i;
    }
  }

  const Packed packed = pack(trees, first_idx.data(), n_features, label);

  std::vector<int> used;
  for (const Node& node : packed.nodes) {
    if (node.feature >= 0) {
      used.push_back(node.feature);
    }
  }
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());

  BuiltForest out;
  std::vector<std::string> inputs;
  std::unordered_map<std::string, int> data_map;
  for (int idx : used) {
    const std::string& nm = features[static_cast<std::size_t>(idx)];
    if (std::find(inputs.begin(), inputs.end(), nm) == inputs.end()) {
      inputs.push_back(nm);
      if (nm == "t") {
        out.uses_t = true;
      } else if (nm == "d") {
        out.uses_d = true;
      } else {
        const int col = static_cast<int>(out.data_names.size());
        data_map.emplace(nm, col);
        out.data_names.push_back(nm);
      }
    }
  }

  std::vector<int> codes(static_cast<std::size_t>(n_features), kLeaf);
  for (int i = 0; i < n_features; ++i) {
    const std::string& nm = features[static_cast<std::size_t>(i)];
    if (nm == "t") {
      codes[static_cast<std::size_t>(i)] = kTime;
    } else if (nm == "d") {
      codes[static_cast<std::size_t>(i)] = kDuration;
    } else {
      const auto it = data_map.find(nm);
      if (it != data_map.end()) {
        codes[static_cast<std::size_t>(i)] = it->second;
      }
    }
  }

  const Forest built = forest(packed, codes, base, log_link);
  out.params = built.params;
  out.n_jumps = built.n_jumps;
  if (out.uses_d && inputs.size() > 1u) {
    out.code = specialized_source(built.nodes, packed.roots, built.slots, log_link);
  }
  return out;
}

}  // namespace xgboost
}  // namespace smkov

#endif  // SMKOV_DETAIL_XGBOOST_SOURCE_H
