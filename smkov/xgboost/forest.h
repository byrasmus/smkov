// Tree validation, interning, and packed forest layout.

#ifndef SMKOV_XGBOOST_FOREST_H
#define SMKOV_XGBOOST_FOREST_H

#include <smkov/base/error.h>
#include <smkov/base/fastmath.h>
#include <smkov/base/parallel.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace smkov::detail {

inline constexpr double kXgbFloatMax = std::numeric_limits<float>::max();
inline constexpr double kXgbOverflowLimit = kXgbFloatMax + 0x1p103;

// XGBoost compares features and accumulates scores in single precision.
inline float xgb_float(double value) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  if (value >= kXgbOverflowLimit) {
    return kInf;
  }
  if (value <= -kXgbOverflowLimit) {
    return -kInf;
  }
  if (value > kXgbFloatMax) {
    return static_cast<float>(kXgbFloatMax);
  }
  if (value < -kXgbFloatMax) {
    return static_cast<float>(-kXgbFloatMax);
  }
  return static_cast<float>(value);
}

// The smallest double that rounds to `threshold` or above in single precision. A feature is
// below the threshold of a split exactly when its double is below this number.
inline double xgb_double_threshold(float threshold) {
  const float below = std::nextafter(threshold, -std::numeric_limits<float>::infinity());
  const double middle = 0.5 * (static_cast<double>(below) + static_cast<double>(threshold));
  return xgb_float(middle) == threshold
             ? middle
             : std::nextafter(middle, std::numeric_limits<double>::infinity());
}

// Following the same branch at every visited split is sufficient to
// reproduce a score. Intersect those branch ranges in float precision.
template <bool Track>
struct XgbCoordinate {
  static constexpr float kInf = std::numeric_limits<float>::infinity();
  float value;
  float low = -kInf;
  float high = kInf;

  explicit XgbCoordinate(double value) : value(xgb_float(value)) {}

  bool left(float threshold, bool missing_left) {
    if (std::isnan(value))
      return missing_left;
    const bool below = value < threshold;
    if constexpr (Track) {
      if (below)
        high = std::min(high, threshold);
      else
        low = std::max(low, threshold);
    }
    return below;
  }

  bool contains(const XgbCoordinate& other) const {
    if (std::isnan(value))
      return std::isnan(other.value);
    return low <= other.value && (other.value < high || high == kInf);
  }
};

template <class Predict>
void xgb_row(double t, const double* d, int n, double* out, const Predict& predict) {
  XgbCoordinate<false> time(t);
  if (n == 1) {
    XgbCoordinate<false> duration(d[0]);
    out[0] = predict(time, duration);
  } else if (n > 1) {
    XgbCoordinate<true> duration(d[0]);
    double value = out[0] = predict(time, duration);
    for (int k = 1; k < n; ++k) {
      XgbCoordinate<true> next(d[k]);
      if (!duration.contains(next)) {
        duration = next;
        value = predict(time, duration);
      }
      out[k] = value;
    }
  }
}

template <class Predict>
void xgb_points(const double* t, const double* d, int n, double* out, const Predict& predict) {
  if (n <= 0)
    return;
  XgbCoordinate<true> time(t[0]), duration(d[0]);
  double value = out[0] = predict(time, duration);
  for (int k = 1; k < n; ++k) {
    XgbCoordinate<true> next_time(t[k]), next_duration(d[k]);
    if (!time.contains(next_time) || !duration.contains(next_duration)) {
      time = next_time;
      duration = next_duration;
      value = predict(time, duration);
    }
    out[k] = value;
  }
}

}  // namespace smkov::detail

namespace smkov {
namespace xgboost {

// One tree as saved: node j splits on feature[j] at value[j] with children
// left[j] and right[j] (-1 for a leaf, whose score is value[j]), and sends a
// missing feature left when default_left[j] is not 0. `deleted` nodes are
// unreachable.
struct Tree {
  const double* left = nullptr;
  const double* right = nullptr;
  const double* feature = nullptr;
  const double* default_left = nullptr;
  const double* value = nullptr;
  int size = 0;
  int deleted = 0;
};

// A packed node: `feature` -3 for a leaf; left, right and missing are node
// ids. In a forest() the feature is an input code: -1 time, -2 duration,
// >= 0 an offset into the individual's data.
struct Node {
  int feature;
  int left;
  int right;
  int missing;
  float value;

  bool operator==(const Node& other) const {
    return feature == other.feature && left == other.left && right == other.right &&
           missing == other.missing && value == other.value;
  }
};

constexpr int kLeaf = -3;
inline constexpr double kFloatLimit = static_cast<double>(std::numeric_limits<float>::max());
constexpr int kTime = -1;
constexpr int kDuration = -2;
inline constexpr std::size_t kParHeaderLen = 6u;

// The distinct nodes of a forest and each tree's root, in tree order.
struct Packed {
  std::vector<int> roots;
  std::vector<Node> nodes;
};

namespace detail {

struct NodeHash {
  std::size_t operator()(const Node& node) const {
    std::size_t key = std::hash<float>{}(node.value);
    for (int index : {node.feature, node.left, node.right, node.missing}) {
      key ^= std::hash<int>{}(index) + 0x9e3779b9U + (key << 6) + (key >> 2);
    }
    return key;
  }
};

using NodeMap = std::unordered_map<Node, int, NodeHash>;

inline bool valid_index(double index, std::size_t size) {
  return index >= 0 && index < static_cast<double>(size) && std::floor(index) == index;
}

// Check reachability, then intern from children to parents. The root id does
// not depend on the order of the hash map.
inline int pack_tree(const Tree& tree, const int* features, int n_features, const char* label,
                     int id, NodeMap& seen, std::vector<Node>& nodes) {
  const int size = tree.size;
  if (size < 1 || tree.deleted < 0 || tree.deleted >= size)
    fail("%s: tree %d: invalid node count.", label, id);
  std::vector<int> order;
  std::vector<int> stack{0};
  std::vector<bool> visited(size);
  order.reserve(size - tree.deleted);
  while (!stack.empty()) {
    const int j = stack.back();
    stack.pop_back();
    if (visited[j])
      fail("%s: tree %d: a node is visited twice (cycle or shared child).", label, id);
    visited[j] = true;
    order.push_back(j);
    if (tree.left[j] != -1) {
      if (!valid_index(tree.left[j], size) || !valid_index(tree.right[j], size) ||
          !valid_index(tree.feature[j], n_features)) {
        fail("%s: tree %d: invalid child or feature index.", label, id);
      }
      stack.push_back(static_cast<int>(tree.left[j]));
      stack.push_back(static_cast<int>(tree.right[j]));
    } else if (tree.right[j] != -1) {
      fail("%s: tree %d: invalid right child of a leaf.", label, id);
    }
  }
  if (order.size() != static_cast<std::size_t>(size - tree.deleted)) {
    fail("%s: tree %d: unreachable node count disagrees with num_deleted.", label, id);
  }

  std::vector<int> remap(size);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const int j = *it;
    Node node{kLeaf, -1, -1, -1, smkov::detail::xgb_float(tree.value[j])};
    if (tree.left[j] != -1) {
      node.left = remap[static_cast<int>(tree.left[j])];
      node.right = remap[static_cast<int>(tree.right[j])];
      if (node.left == node.right) {
        remap[j] = node.left;
        continue;
      }
      node.feature = features[static_cast<int>(tree.feature[j])];
      node.missing = tree.default_left[j] != 0 ? node.left : node.right;
    }
    if (nodes.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      fail("%s: too many distinct nodes.", label);
    }
    const auto entry = seen.emplace(node, static_cast<int>(nodes.size()));
    if (entry.second)
      nodes.push_back(node);
    remap[j] = entry.first->second;
  }
  return remap[0];
}

inline std::uint64_t hash_mix_u64(std::uint64_t h, std::uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}

inline std::uint64_t forest_content_hash(const std::vector<int>& roots,
                                         const std::vector<int>& jumps,
                                         const std::vector<Node>& nodes,
                                         const std::vector<int>& slots, double base,
                                         bool log_link) {
  std::uint64_t h = 0x517cc1b727220a95ULL;
  std::uint64_t base_bits = 0;
  std::memcpy(&base_bits, &base, sizeof(base_bits));
  h = hash_mix_u64(h, static_cast<std::uint64_t>(roots.size()));
  h = hash_mix_u64(h, base_bits);
  h = hash_mix_u64(h, log_link ? 1ULL : 0ULL);
  h = hash_mix_u64(h, static_cast<std::uint64_t>(jumps.size()));
  for (int r : roots) {
    h = hash_mix_u64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)));
  }
  for (int j : jumps) {
    h = hash_mix_u64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(j)));
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const Node& node = nodes[i];
    std::uint32_t val_bits = 0;
    std::memcpy(&val_bits, &node.value, sizeof(val_bits));
    const std::uint64_t w0 =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(node.feature)) << 32) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(node.left));
    const std::uint64_t w1 =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(node.right)) << 32) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(node.missing));
    const std::uint64_t w2 = (static_cast<std::uint64_t>(val_bits) << 32) |
                             static_cast<std::uint64_t>(static_cast<std::uint32_t>(slots[i]));
    h = hash_mix_u64(h, w0);
    h = hash_mix_u64(h, w1);
    h = hash_mix_u64(h, w2);
  }
  return h;
}

}  // namespace detail

// The base_score of a model must be a finite float, and positive with a log link.
inline void check_base_score(double base, bool log_link, const char* label) {
  if (!std::isfinite(base) || std::fabs(base) >= kFloatLimit ||
      (log_link && base <= std::ldexp(1.0, -150))) {
    fail("%s: invalid scalar base_score.", label);
  }
}

// The score of a forest before its first tree.
inline float initial_score(double base, bool log_link) {
  const float value = smkov::detail::xgb_float(base);
  return log_link ? std::log(value) : value;
}

// Pack the trees of a forest. features[f] is the feature a split on feature f
// reads (n_features values): f itself, or the first feature of the same name.
inline Packed pack(const std::vector<Tree>& trees, const int* features, int n_features,
                   const char* label) {
  for (int f = 0; f < n_features; ++f) {
    if (features[f] < 0 || features[f] >= n_features)
      fail("internal: %s: invalid feature map", label);
  }
  detail::NodeMap seen;
  Packed p;
  for (std::size_t i = 0; i < trees.size(); ++i) {
    p.roots.push_back(detail::pack_tree(trees[i], features, n_features, label, static_cast<int>(i),
                                        seen, p.nodes));
  }
  return p;
}

inline Packed pack(const std::vector<Tree>& trees, const std::vector<std::string>& features,
                   const char* label) {
  std::vector<int> first;
  first.reserve(features.size());
  std::unordered_map<std::string, int> names;
  for (const auto& name : features)
    first.push_back(names.emplace(name, static_cast<int>(first.size())).first->second);
  return pack(trees, first.data(), static_cast<int>(first.size()), label);
}

// The parameter block of a forest: tree count, intercept, log-link flag, jump
// count, low/high 32-bit halves of the 64-bit content hash, roots, jump starts,
// then per node its input code, left, right and missing ids, value and jump slot
// (six values).
struct Forest {
  std::vector<Node> nodes;  // with input codes
  std::vector<int> slots;   // per node: its jump slot, -1 for none
  int n_jumps = 0;
  std::vector<double> params;
};

// codes[f]: the input code of feature f (kTime, kDuration or a data offset)
// for every feature a split reads; `base` the intercept (log scale when
// log_link).
inline Forest forest(const Packed& packed, const std::vector<int>& codes, double base,
                     bool log_link) {
  Forest out;
  out.nodes = packed.nodes;
  const int n = static_cast<int>(out.nodes.size());
  for (Node& node : out.nodes) {
    if (node.feature == kLeaf)
      continue;
    if (node.feature < 0 || node.feature >= static_cast<int>(codes.size()))
      fail("internal: invalid XGBoost feature");
    node.feature = codes[node.feature];
    if (node.feature < kDuration)
      fail("internal: invalid XGBoost input code");
  }
  // A jump starts at a root or at a child of a time or duration split, when
  // that node splits on individual data.
  std::vector<char> start(n, 0);
  for (int r : packed.roots)
    start[r] = 1;
  for (const Node& node : out.nodes) {
    if (node.feature == kTime || node.feature == kDuration)
      start[node.left] = start[node.right] = 1;
  }
  std::vector<int> jumps;
  out.slots.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    if (start[i] && out.nodes[i].feature >= 0) {
      out.slots[i] = static_cast<int>(jumps.size());
      jumps.push_back(i);
    }
  }
  out.n_jumps = static_cast<int>(jumps.size());
  const std::uint64_t content_hash =
      detail::forest_content_hash(packed.roots, jumps, out.nodes, out.slots, base, log_link);
  std::vector<double>& p = out.params;
  p.reserve(kParHeaderLen + packed.roots.size() + jumps.size() + 6 * static_cast<std::size_t>(n));
  p.push_back(static_cast<double>(packed.roots.size()));
  p.push_back(base);
  p.push_back(log_link ? 1.0 : 0.0);
  p.push_back(static_cast<double>(jumps.size()));
  p.push_back(static_cast<double>(content_hash & 0xffffffffULL));
  p.push_back(static_cast<double>(content_hash >> 32));
  for (int r : packed.roots)
    p.push_back(r);
  for (int j : jumps)
    p.push_back(j);
  for (int i = 0; i < n; ++i) {
    const Node& node = out.nodes[i];
    p.push_back(node.feature);
    p.push_back(node.left);
    p.push_back(node.right);
    p.push_back(node.missing);
    p.push_back(node.value);
    p.push_back(out.slots[i]);
  }
  return out;
}

}  // namespace xgboost
}  // namespace smkov

#endif  // SMKOV_XGBOOST_FOREST_H
