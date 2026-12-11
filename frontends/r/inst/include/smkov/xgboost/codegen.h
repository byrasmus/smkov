// smkov XGBoost forests: validate, pack and evaluate saved boosters.
//
// A binding reads the JSON of a single-output numeric gbtree booster in its
// own language and hands each tree's arrays to pack(). pack() checks the tree
// graph, removes splits whose children are equal and interns identical
// subtrees, so a forest is a DAG of distinct nodes. forest() turns the DAG
// into the parameter block the row functions read, with a jump slot for every
// subtree that splits on individual data only: such a subtree is followed
// once per individual (prepare_paths()) rather than at every grid point.
// forest_row() and forest_points() are row functions (smkov/plugin.h) of the
// parameter block. Precision rule: feature comparisons and leaf-weight margin
// summation run in IEEE-754 float32 (matching XGBoost's JSON tree storage),
// and the final log-link exp() promotes the float32 margin to IEEE-754 double
// so runtime CPU, specialized C++, and OpenCL FP64 evaluators agree to 1e-12.
// No language runtime is included.

#ifndef SMKOV_XGBOOST_CODEGEN_H
#define SMKOV_XGBOOST_CODEGEN_H

#include <smkov/xgboost/forest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace smkov {
namespace xgboost {
namespace detail {

// Compact node code encoding shared by CPU compact traversal and OpenCL packing.
// Non-negative codes index the per-individual covariate jump table directly.
inline constexpr std::int32_t kCodeLeaf = kLeaf;
inline constexpr std::int32_t kCodeTimeMissLeft = -1;
inline constexpr std::int32_t kCodeTimeMissRight = -4;
inline constexpr std::int32_t kCodeDurMissLeft = -2;
inline constexpr std::int32_t kCodeDurMissRight = -5;

// Compact 16-byte node (vs 48-byte double layout) for L1/L2-friendly CPU traversal.
struct CompactNode {
  std::int32_t code;
  std::int32_t left;
  std::int32_t right;
  float val;
};

struct CompactForest {
  bool valid = false;
  double hash_lo = 0.0;
  double hash_hi = 0.0;
  std::size_t trees = 0;
  std::size_t jumps = 0;
  std::uint64_t base_bits = 0;
  bool log_link = false;
  float intercept = 0.0f;
  std::vector<std::int32_t> roots;
  std::vector<CompactNode> nodes;
};

inline std::int32_t encode_compact_node_code(int feat, int left, int miss, int jslot) {
  if (feat == kLeaf)
    return kCodeLeaf;
  if (feat >= 0)
    return static_cast<std::int32_t>(jslot);
  if (feat == kTime)
    return (miss == left) ? kCodeTimeMissLeft : kCodeTimeMissRight;
  return (miss == left) ? kCodeDurMissLeft : kCodeDurMissRight;
}

inline std::size_t count_forest_nodes(const double* par, std::size_t par_len = 0u) {
  const std::size_t trees = static_cast<std::size_t>(par[0]);
  const std::size_t jumps = static_cast<std::size_t>(par[3]);
  const std::size_t head = kParHeaderLen + trees + jumps;
  if (par_len >= head) {
    return (par_len - head) / 6u;
  }
  const double* roots = par + kParHeaderLen;
  const double* starts = roots + trees;
  const double* nodes = starts + jumps;
  std::vector<std::size_t> stack;
  stack.reserve(trees + jumps);
  std::size_t max_id = 0;
  bool any_node = false;
  std::vector<unsigned char> seen;
  auto push_id = [&](double raw) {
    if (!std::isfinite(raw) || raw < 0.0)
      return;
    const std::size_t id = static_cast<std::size_t>(raw);
    if (!any_node || id > max_id) {
      max_id = id;
      any_node = true;
    }
    if (id >= seen.size())
      seen.resize(id + 1u, 0);
    if (!seen[id]) {
      seen[id] = 1;
      stack.push_back(id);
    }
  };
  for (std::size_t i = 0; i < trees; ++i)
    push_id(roots[i]);
  for (std::size_t i = 0; i < jumps; ++i)
    push_id(starts[i]);
  while (!stack.empty()) {
    const std::size_t id = stack.back();
    stack.pop_back();
    const double* nd = nodes + id * 6u;
    if (static_cast<int>(nd[0]) != kLeaf) {
      push_id(nd[1]);
      push_id(nd[2]);
      push_id(nd[3]);
    }
  }
  return any_node ? (max_id + 1u) : 0u;
}

inline const CompactForest& get_compact_forest(const double* par) {
  thread_local CompactForest cache;
  const std::size_t trees = static_cast<std::size_t>(par[0]);
  const double base = par[1];
  const bool log_link = (par[2] != 0.0);
  const std::size_t jumps = static_cast<std::size_t>(par[3]);
  const double hash_lo = par[4];
  const double hash_hi = par[5];
  std::uint64_t base_bits = 0;
  std::memcpy(&base_bits, &base, sizeof(base_bits));
  if (cache.valid && cache.hash_lo == hash_lo && cache.hash_hi == hash_hi && cache.trees == trees &&
      cache.jumps == jumps && cache.base_bits == base_bits && cache.log_link == log_link) {
    return cache;
  }

  const double* roots = par + kParHeaderLen;
  const double* starts = roots + trees;
  const double* nodes = starts + jumps;
  const std::size_t n_nodes = count_forest_nodes(par);
  cache.valid = true;
  cache.hash_lo = hash_lo;
  cache.hash_hi = hash_hi;
  cache.trees = trees;
  cache.jumps = jumps;
  cache.base_bits = base_bits;
  cache.log_link = log_link;
  cache.intercept = initial_score(base, log_link);
  cache.roots.resize(trees);
  for (std::size_t i = 0; i < trees; ++i)
    cache.roots[i] = static_cast<std::int32_t>(roots[i]);
  cache.nodes.resize(n_nodes);
  for (std::size_t i = 0; i < n_nodes; ++i) {
    const double* nd = nodes + i * 6u;
    const int feat = static_cast<int>(nd[0]);
    const int left = static_cast<int>(nd[1]);
    const int right = static_cast<int>(nd[2]);
    const int miss = static_cast<int>(nd[3]);
    const std::int32_t code = encode_compact_node_code(feat, left, miss, static_cast<int>(nd[5]));
    cache.nodes[i] = {code, left, right, static_cast<float>(nd[4])};
  }
  return cache;
}

SM_INLINE const CompactNode* compact_advance_xt(const CompactNode* nodes, std::int32_t idx,
                                                float tf, bool t_nan, const double* x) {
  const CompactNode* node = nodes + idx;
  int code = node->code;
  while (code != kCodeLeaf && code != kCodeDurMissLeft && code != kCodeDurMissRight) {
    if (code >= 0) {
      node = nodes + static_cast<std::size_t>(x[code]);
    } else {
      const bool left = t_nan ? (code == kCodeTimeMissLeft) : (tf < node->val);
      node = nodes + (left ? node->left : node->right);
    }
    code = node->code;
  }
  return node;
}

SM_INLINE float compact_leaf_d(const CompactNode* nodes, const CompactNode* node, float tf,
                               float df, const double* x, float& lo, float& hi) {
  smkov::detail::XgbCoordinate<false> t(tf);
  smkov::detail::XgbCoordinate<true> d(df);
  int code = node->code;
  while (code != kCodeLeaf) {
    if (code >= 0) {
      node = nodes + static_cast<std::size_t>(x[code]);
    } else {
      const bool is_t = (code == kCodeTimeMissLeft || code == kCodeTimeMissRight);
      const bool miss_left = (code == kCodeTimeMissLeft || code == kCodeDurMissLeft);
      const bool left = is_t ? t.left(node->val, miss_left) : d.left(node->val, miss_left);
      node = nodes + (left ? node->left : node->right);
    }
    code = node->code;
  }
  lo = d.low;
  hi = d.high;
  return node->val;
}

}  // namespace detail
}  // namespace xgboost
}  // namespace smkov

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

inline BuiltForest build_forest(const Packed& packed, const std::vector<std::string>& features,
                                double base, bool log_link, bool generate_source = true) {
  const int n_features = static_cast<int>(features.size());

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
  if (generate_source && out.uses_d && inputs.size() > 1u) {
    out.code = specialized_source(built.nodes, packed.roots, built.slots, log_link);
  }
  return out;
}

inline BuiltForest build_forest(const std::vector<Tree>& trees,
                                const std::vector<std::string>& features, double base,
                                bool log_link, const char* label) {
  check_base_score(base, log_link, label);
  return build_forest(pack(trees, features, label), features, base, log_link);
}

}  // namespace xgboost
}  // namespace smkov

namespace smkov {
namespace xgboost {

// Evaluates a parameter block made by forest().
class Evaluator {
  static constexpr int kNodeSize = 6;
  const std::size_t trees_;
  const bool log_link_;
  const float intercept_;
  const std::size_t jumps_;
  const double* roots_;
  const double* starts_;
  const double* nodes_;

  const double* node_at(double index) const {
    return nodes_ + kNodeSize * static_cast<std::size_t>(index);
  }

  static double next_node(const double* node, double value) {
    const float feature = smkov::detail::xgb_float(value);
    if (std::isnan(feature))
      return node[3];
    return node[feature < static_cast<float>(node[4]) ? 1 : 2];
  }

  template <class Time, class Duration>
  float leaf(const double* node, Time& t, Duration& d, const double* x) const {
    int feature = static_cast<int>(node[0]);
    while (feature != kLeaf) {
      // Every covariate subtree reached from a root or a dynamic split has
      // a precomputed jump to its next dynamic split or leaf.
      if (feature >= 0) {
        node = node_at(x[static_cast<std::size_t>(node[5])]);
      } else {
        const float threshold = static_cast<float>(node[4]);
        const bool missing_left = node[3] == node[1];
        const bool left =
            feature == kTime ? t.left(threshold, missing_left) : d.left(threshold, missing_left);
        node = node_at(node[left ? 1 : 2]);
      }
      feature = static_cast<int>(node[0]);
    }
    return static_cast<float>(node[4]);
  }

  const double* advance_x(const double* node, const double* x) const {
    while (static_cast<int>(node[0]) >= 0) {
      node = node_at(x[static_cast<std::size_t>(node[5])]);
    }
    return node;
  }

  // Follow covariate jumps and time splits (constant across a duration row).
  const double* advance_xt(const double* node, float tf, bool t_nan, const double* x) const {
    int feature = static_cast<int>(node[0]);
    while (feature != kLeaf && feature != kDuration) {
      if (feature >= 0) {
        node = node_at(x[static_cast<std::size_t>(node[5])]);
      } else {
        const float threshold = static_cast<float>(node[4]);
        const bool left = t_nan ? (node[3] == node[1]) : (tf < threshold);
        node = node_at(node[left ? 1 : 2]);
      }
      feature = static_cast<int>(node[0]);
    }
    return node;
  }

  // leaf() from a duration split node, with [lo, hi) the durations that
  // follow the same duration branches (time is held fixed).
  float leaf_d(const double* node, float tf, float df, const double* x, float& lo,
               float& hi) const {
    smkov::detail::XgbCoordinate<false> t(tf);
    smkov::detail::XgbCoordinate<true> d(df);
    const float value = leaf(node, t, d, x);
    lo = d.low;
    hi = d.high;
    return value;
  }

  // leaf() with [t_lo, t_hi) and [d_lo, d_hi), the times and durations that
  // follow the same branches.
  float leaf_td(const double* node, float tf, float df, const double* x, float& t_lo, float& t_hi,
                float& d_lo, float& d_hi) const {
    smkov::detail::XgbCoordinate<true> t(tf);
    smkov::detail::XgbCoordinate<true> d(df);
    const float value = leaf(node, t, d, x);
    t_lo = t.low;
    t_hi = t.high;
    d_lo = d.low;
    d_hi = d.high;
    return value;
  }

  static inline bool interval_contains(float v, bool v_nan, float lo, float hi, bool cached_nan) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (cached_nan)
      return v_nan;
    if (v_nan)
      return false;
    return lo <= v && (v < hi || hi == kInf);
  }

 public:
  explicit Evaluator(const double* par)
      : trees_(static_cast<std::size_t>(par[0])),
        log_link_(par[2] != 0),
        intercept_(log_link_ ? std::log(smkov::detail::xgb_float(par[1]))
                             : smkov::detail::xgb_float(par[1])),
        jumps_(static_cast<std::size_t>(par[3])),
        roots_(par + kParHeaderLen),
        starts_(roots_ + trees_),
        nodes_(starts_ + jumps_) {}

  std::size_t jump_count() const {
    return jumps_;
  }

  // The jump targets of one individual with data `data` (jump_count() values).
  void prepare(const double* data, double* out) const {
    // The starts are ordered by node id, with children before their parents.
    for (std::size_t i = 0; i < jumps_; ++i) {
      const double* node = node_at(starts_[i]);
      double target;
      do {
        target = next_node(node, data[static_cast<int>(node[0])]);
        node = node_at(target);
        if (node[0] >= 0 && node[5] >= 0) {
          target = out[static_cast<std::size_t>(node[5])];
          break;
        }
      } while (node[0] >= 0);
      out[i] = target;
    }
  }

  template <class Time, class Duration>
  double predict(Time& t, Duration& d, const double* x) const {
    float margin = intercept_;
    for (std::size_t tree = 0; tree < trees_; ++tree) {
      margin += leaf(node_at(roots_[tree]), t, d, x);
    }
    return log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
  }

  // Row evaluation: hoist covariate and time splits once per row, fold the
  // fixed prefix in tree order, and maintain per-tree duration
  // intervals using compact 16B nodes so only crossed trees re-traverse.
  void predict_row(double t, const double* d, int n, const double* x, double* out) const {
    if (n <= 0)
      return;
    const detail::CompactForest& cf = detail::get_compact_forest(roots_ - kParHeaderLen);
    const detail::CompactNode* cnodes = cf.nodes.data();
    const std::int32_t* croots = cf.roots.data();
    const std::size_t n_trees = cf.trees;
    const float tf = smkov::detail::xgb_float(t);
    const bool t_nan = std::isnan(tf);
    if (n == 1) {
      const float df = smkov::detail::xgb_float(d[0]);
      float margin = cf.intercept;
      for (std::size_t tree = 0; tree < n_trees; ++tree) {
        const detail::CompactNode* node =
            detail::compact_advance_xt(cnodes, croots[tree], tf, t_nan, x);
        if (node->code == kLeaf) {
          margin += node->val;
        } else {
          float lo;
          float hi;
          margin += detail::compact_leaf_d(cnodes, node, tf, df, x, lo, hi);
        }
      }
      out[0] =
          cf.log_link ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
      return;
    }

    struct VaryingD {
      const detail::CompactNode* root;
      std::size_t idx;
      float lo;
      float hi;
      bool is_nan;
    };
    constexpr std::size_t kStackCap = 256;
    VaryingD var_stack[kStackCap];
    float val_stack[kStackCap];
    float pre_stack[kStackCap + 1];
    std::vector<VaryingD> var_heap;
    std::vector<float> val_heap;
    std::vector<float> pre_heap;
    VaryingD* varying = var_stack;
    float* vals = val_stack;
    float* prefix = pre_stack;
    if (n_trees > kStackCap) {
      var_heap.resize(n_trees);
      val_heap.resize(n_trees);
      pre_heap.resize(n_trees + 1);
      varying = var_heap.data();
      vals = val_heap.data();
      prefix = pre_heap.data();
    }

    float base_margin = cf.intercept;
    std::size_t n_active = 0;
    std::size_t n_var = 0;
    for (std::size_t tree = 0; tree < n_trees; ++tree) {
      const detail::CompactNode* node =
          detail::compact_advance_xt(cnodes, croots[tree], tf, t_nan, x);
      if (node->code == kLeaf) {
        if (n_active == 0) {
          base_margin += node->val;
        } else {
          vals[n_active++] = node->val;
        }
      } else {
        varying[n_var++] = {node, n_active, 0.0f, 0.0f, false};
        vals[n_active++] = 0.0f;
      }
    }

    if (n_var == 0) {
      const double v = cf.log_link ? smkov::math::exp(static_cast<double>(base_margin))
                                   : static_cast<double>(base_margin);
      std::fill_n(out, n, v);
      return;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    float df = smkov::detail::xgb_float(d[0]);
    bool d_nan = std::isnan(df);
    float g_lo = -kInf;
    float g_hi = kInf;
    bool g_nan = d_nan;
    for (std::size_t j = 0; j < n_var; ++j) {
      VaryingD& v = varying[j];
      vals[v.idx] = detail::compact_leaf_d(cnodes, v.root, tf, df, x, v.lo, v.hi);
      v.is_nan = d_nan;
      if (!d_nan) {
        if (v.lo > g_lo)
          g_lo = v.lo;
        if (v.hi < g_hi)
          g_hi = v.hi;
      }
    }
    prefix[0] = base_margin;
    float margin = base_margin;
    for (std::size_t i = 0; i < n_active; ++i) {
      margin += vals[i];
      prefix[i + 1] = margin;
    }
    double cur_out =
        cf.log_link ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
    out[0] = cur_out;

    for (int k = 1; k < n; ++k) {
      df = smkov::detail::xgb_float(d[k]);
      d_nan = std::isnan(df);
      if (interval_contains(df, d_nan, g_lo, g_hi, g_nan)) {
        out[k] = cur_out;
        continue;
      }
      g_lo = -kInf;
      g_hi = kInf;
      g_nan = d_nan;
      std::size_t first_dirty = n_active;
      for (std::size_t j = 0; j < n_var; ++j) {
        VaryingD& v = varying[j];
        if (!interval_contains(df, d_nan, v.lo, v.hi, v.is_nan)) {
          const float nv = detail::compact_leaf_d(cnodes, v.root, tf, df, x, v.lo, v.hi);
          v.is_nan = d_nan;
          if (std::memcmp(&nv, &vals[v.idx], sizeof(float)) != 0) {
            vals[v.idx] = nv;
            if (v.idx < first_dirty)
              first_dirty = v.idx;
          }
        }
        if (!d_nan) {
          if (v.lo > g_lo)
            g_lo = v.lo;
          if (v.hi < g_hi)
            g_hi = v.hi;
        }
      }
      if (first_dirty < n_active) {
        margin = prefix[first_dirty];
        for (std::size_t i = first_dirty; i < n_active; ++i) {
          margin += vals[i];
          prefix[i + 1] = margin;
        }
        cur_out = cf.log_link ? smkov::math::exp(static_cast<double>(margin))
                              : static_cast<double>(margin);
      }
      out[k] = cur_out;
    }
  }

  // Point-list evaluation (along initial point masses): hoist covariate jumps
  // once, fold the fixed prefix in tree order, and maintain per-tree
  // (t, d) validity boxes.
  void predict_points(const double* t, const double* d, int n, const double* x, double* out) const {
    if (n <= 0)
      return;
    struct VaryingTD {
      const double* root;
      std::size_t idx;
      float t_lo;
      float t_hi;
      float d_lo;
      float d_hi;
      bool t_nan;
      bool d_nan;
    };
    constexpr std::size_t kStackCap = 256;
    VaryingTD var_stack[kStackCap];
    float val_stack[kStackCap];
    float pre_stack[kStackCap + 1];
    std::vector<VaryingTD> var_heap;
    std::vector<float> val_heap;
    std::vector<float> pre_heap;
    VaryingTD* varying = var_stack;
    float* vals = val_stack;
    float* prefix = pre_stack;
    if (trees_ > kStackCap) {
      var_heap.resize(trees_);
      val_heap.resize(trees_);
      pre_heap.resize(trees_ + 1);
      varying = var_heap.data();
      vals = val_heap.data();
      prefix = pre_heap.data();
    }

    float base_margin = intercept_;
    std::size_t n_active = 0;
    std::size_t n_var = 0;
    for (std::size_t tree = 0; tree < trees_; ++tree) {
      const double* node = advance_x(node_at(roots_[tree]), x);
      if (static_cast<int>(node[0]) == kLeaf) {
        const float lv = static_cast<float>(node[4]);
        if (n_active == 0) {
          base_margin += lv;
        } else {
          vals[n_active++] = lv;
        }
      } else {
        varying[n_var++] = {node, n_active, 0.0f, 0.0f, 0.0f, 0.0f, false, false};
        vals[n_active++] = 0.0f;
      }
    }

    if (n_var == 0) {
      const double v = log_link_ ? smkov::math::exp(static_cast<double>(base_margin))
                                 : static_cast<double>(base_margin);
      std::fill_n(out, n, v);
      return;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    float tf = smkov::detail::xgb_float(t[0]);
    float df = smkov::detail::xgb_float(d[0]);
    bool t_nan = std::isnan(tf);
    bool d_nan = std::isnan(df);
    float gt_lo = -kInf;
    float gt_hi = kInf;
    float gd_lo = -kInf;
    float gd_hi = kInf;
    bool gt_nan = t_nan;
    bool gd_nan = d_nan;
    for (std::size_t j = 0; j < n_var; ++j) {
      VaryingTD& v = varying[j];
      vals[v.idx] = leaf_td(v.root, tf, df, x, v.t_lo, v.t_hi, v.d_lo, v.d_hi);
      v.t_nan = t_nan;
      v.d_nan = d_nan;
      if (!t_nan) {
        if (v.t_lo > gt_lo)
          gt_lo = v.t_lo;
        if (v.t_hi < gt_hi)
          gt_hi = v.t_hi;
      }
      if (!d_nan) {
        if (v.d_lo > gd_lo)
          gd_lo = v.d_lo;
        if (v.d_hi < gd_hi)
          gd_hi = v.d_hi;
      }
    }
    prefix[0] = base_margin;
    float margin = base_margin;
    for (std::size_t i = 0; i < n_active; ++i) {
      margin += vals[i];
      prefix[i + 1] = margin;
    }
    double cur_out =
        log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
    out[0] = cur_out;

    for (int k = 1; k < n; ++k) {
      tf = smkov::detail::xgb_float(t[k]);
      df = smkov::detail::xgb_float(d[k]);
      t_nan = std::isnan(tf);
      d_nan = std::isnan(df);
      if (interval_contains(tf, t_nan, gt_lo, gt_hi, gt_nan) &&
          interval_contains(df, d_nan, gd_lo, gd_hi, gd_nan)) {
        out[k] = cur_out;
        continue;
      }
      gt_lo = gd_lo = -kInf;
      gt_hi = gd_hi = kInf;
      gt_nan = t_nan;
      gd_nan = d_nan;
      std::size_t first_dirty = n_active;
      for (std::size_t j = 0; j < n_var; ++j) {
        VaryingTD& v = varying[j];
        if (!interval_contains(tf, t_nan, v.t_lo, v.t_hi, v.t_nan) ||
            !interval_contains(df, d_nan, v.d_lo, v.d_hi, v.d_nan)) {
          const float nv = leaf_td(v.root, tf, df, x, v.t_lo, v.t_hi, v.d_lo, v.d_hi);
          v.t_nan = t_nan;
          v.d_nan = d_nan;
          if (std::memcmp(&nv, &vals[v.idx], sizeof(float)) != 0) {
            vals[v.idx] = nv;
            if (v.idx < first_dirty)
              first_dirty = v.idx;
          }
        }
        if (!t_nan) {
          if (v.t_lo > gt_lo)
            gt_lo = v.t_lo;
          if (v.t_hi < gt_hi)
            gt_hi = v.t_hi;
        }
        if (!d_nan) {
          if (v.d_lo > gd_lo)
            gd_lo = v.d_lo;
          if (v.d_hi < gd_hi)
            gd_hi = v.d_hi;
        }
      }
      if (first_dirty < n_active) {
        margin = prefix[first_dirty];
        for (std::size_t i = first_dirty; i < n_active; ++i) {
          margin += vals[i];
          prefix[i + 1] = margin;
        }
        cur_out =
            log_link_ ? smkov::math::exp(static_cast<double>(margin)) : static_cast<double>(margin);
      }
      out[k] = cur_out;
    }
  }
};

// Row functions (smkov/plugin.h) of a parameter block `par`; x holds an
// individual's jump targets from prepare_paths().
inline void forest_row(double t, const double* d, int n, const double* x, const double* par,
                       double* out) {
  const Evaluator forest(par);
  forest.predict_row(t, d, n, x, out);
}

inline void forest_points(const double* t, const double* d, int n, const double* x,
                          const double* par, double* out) {
  const Evaluator forest(par);
  forest.predict_points(t, d, n, x, out);
}

// Validated output size (nb * jump_count()) for prepare_paths().
inline std::size_t paths_output_size(const double* par, std::size_t par_len, int nb) {
  if (par == nullptr || par_len < kParHeaderLen)
    fail("internal: invalid XGBoost parameter block");
  const Evaluator forest(par);
  const double cells = static_cast<double>(nb) * static_cast<double>(forest.jump_count());
  if (cells > kMaxPathsCells)
    fail("XGBoost paths need %.0f values; use a smaller `batch_size`.", cells);
  return cells > 0.0 ? static_cast<std::size_t>(cells) : 0u;
}

inline void prepare_paths(const double* par, const double* x, std::size_t x_len, int nb, int nx,
                          int threads, double* out) {
  const Evaluator forest(par);
  const std::size_t jumps = forest.jump_count();
  const double cells = static_cast<double>(nb) * jumps;
  if (cells > kMaxPathsCells)
    fail("XGBoost paths need %.0f values; use a smaller `batch_size`.", cells);
  if (nb < 1 || nx < 1 || x_len < static_cast<std::size_t>(nb) * nx)
    fail("internal: invalid XGBoost input block");
  threads = std::max(1, std::min(threads, nb));
  smkov::threading::for_static(threads, nb, [&](int, int b_beg, int b_end) {
    for (int b = b_beg; b < b_end; ++b) {
      forest.prepare(x + static_cast<std::size_t>(b) * nx,
                     out + static_cast<std::size_t>(b) * jumps);
    }
  });
}

}  // namespace xgboost
}  // namespace smkov

#endif  // SMKOV_XGBOOST_CODEGEN_H
