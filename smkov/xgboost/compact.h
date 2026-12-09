// Compact 16-byte XGBoost node cache for L1/L2-friendly CPU row traversal.
// Included by smkov/xgboost_forest.h; not a standalone public header.

#ifndef SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H
#define SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
    const std::int32_t code =
        encode_compact_node_code(feat, left, miss, static_cast<int>(nd[5]));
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

#endif  // SMKOV_XGBOOST_DETAIL_XGBOOST_COMPACT_H
