// Compact 16-byte XGBoost node cache for L1/L2-friendly CPU row traversal.
// Included by smkov/xgboost_forest.h; not a standalone public header.

#ifndef SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H
#define SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace smkov {
namespace xgboost {
namespace detail {

// Compact 16-byte node (vs 48-byte double layout) for L1/L2-friendly CPU traversal.
// code: -3 leaf, -1 time (miss left), -4 time (miss right),
//       -2 dur (miss left), -5 dur (miss right), >= 0 covariate jump slot.
struct CompactNode {
  std::int32_t code;
  std::int32_t left;
  std::int32_t right;
  float val;
};

struct CompactForest {
  const double* key_ptr = nullptr;
  std::size_t trees = 0;
  std::size_t jumps = 0;
  double base = 0.0;
  bool log_link = false;
  float intercept = 0.0f;
  double sig_first = 0.0;
  double sig_last = 0.0;
  std::vector<std::int32_t> roots;
  std::vector<CompactNode> nodes;
};

inline const CompactForest& get_compact_forest(const double* par) {
  thread_local CompactForest cache;
  const std::size_t trees = static_cast<std::size_t>(par[0]);
  const double base = par[1];
  const bool log_link = (par[2] != 0.0);
  const std::size_t jumps = static_cast<std::size_t>(par[3]);
  const double* roots = par + 4;
  const double* starts = roots + trees;
  const double* nodes = starts + jumps;
  const double sig_first = (trees > 0) ? roots[0] : 0.0;
  const double sig_last = (trees > 0) ? roots[trees - 1] : 0.0;
  if (cache.key_ptr == par && cache.trees == trees && cache.jumps == jumps && cache.base == base &&
      cache.log_link == log_link && cache.sig_first == sig_first && cache.sig_last == sig_last &&
      !cache.nodes.empty()) {
    return cache;
  }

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
  const std::size_t n_nodes = any_node ? (max_id + 1u) : 0u;
  cache.key_ptr = par;
  cache.trees = trees;
  cache.jumps = jumps;
  cache.base = base;
  cache.log_link = log_link;
  cache.intercept = initial_score(base, log_link);
  cache.sig_first = sig_first;
  cache.sig_last = sig_last;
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
    int code = kLeaf;
    if (feat == kLeaf) {
      code = kLeaf;
    } else if (feat >= 0) {
      code = static_cast<int>(nd[5]);
    } else if (feat == kTime) {
      code = (miss == left) ? -1 : -4;
    } else {
      code = (miss == left) ? -2 : -5;
    }
    cache.nodes[i] = {code, left, right, static_cast<float>(nd[4])};
  }
  return cache;
}

SM_INLINE const CompactNode* compact_advance_xt(const CompactNode* nodes, std::int32_t idx,
                                                float tf, bool t_nan, const double* x) {
  const CompactNode* node = nodes + idx;
  int code = node->code;
  while (code != kLeaf && code != -2 && code != -5) {
    if (code >= 0) {
      node = nodes + static_cast<std::size_t>(x[code]);
    } else {
      const bool left = t_nan ? (code == -1) : (tf < node->val);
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
  while (code != kLeaf) {
    if (code >= 0) {
      node = nodes + static_cast<std::size_t>(x[code]);
    } else {
      const bool is_t = (code == -1 || code == -4);
      const bool miss_left = (code == -1 || code == -2);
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

#endif  // SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H
