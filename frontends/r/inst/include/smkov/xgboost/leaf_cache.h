// Bounded persistent factor-table cache for prepared handles (sm_prepare()).
// Caches read-only evaluated IrTable input factors keyed by exact input byte
// hashes so repeated calibration/optim solves skip re-tabulating unchanged
// leaves (e.g. parameter-invariant data/time/duration tables). Never caches
// solve outputs (probabilities or cashflows).

#ifndef SMKOV_RUNTIME_DETAIL_LEAF_TABLE_CACHE_H
#define SMKOV_RUNTIME_DETAIL_LEAF_TABLE_CACHE_H

#include <smkov/table/tabulate.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace smkov {
namespace answer {
namespace detail {

struct LeafCacheKey {
  int leaf = 0;
  int context = 0;
  int rows = 0;
  int width = 0;
  std::uint64_t hash_lo = 0;
  std::uint64_t hash_hi = 0;

  bool operator==(const LeafCacheKey& o) const {
    return leaf == o.leaf && context == o.context && rows == o.rows && width == o.width &&
           hash_lo == o.hash_lo && hash_hi == o.hash_hi;
  }
};

struct LeafCacheKeyHash {
  std::size_t operator()(const LeafCacheKey& k) const {
    std::uint64_t h = k.hash_lo ^ (k.hash_hi * 0x9e3779b97f4a7c15ULL);
    h ^= static_cast<std::uint64_t>(k.leaf) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<std::uint64_t>(k.context) * 0x94d049bb133111ebULL;
    return static_cast<std::size_t>(h);
  }
};

struct LeafCacheEntry {
  std::shared_ptr<double[]> data;
  std::size_t len = 0;
  std::list<LeafCacheKey>::iterator lru_it;
};

class LeafTableCache {
 public:
  static constexpr std::size_t kMaxEntries = 128u;
  static constexpr std::size_t kMaxTotalBytes = 32u << 20;
  static constexpr std::size_t kMaxInputBytes = 512u << 10;
  static constexpr std::size_t kMaxOutputBytes = 4u << 20;

  static bool make_key(int leaf, int context, int rows, int width,
                       const std::vector<table::IrInput>& in, LeafCacheKey& out) {
    std::size_t total_in_bytes = 0;
    for (const auto& x : in) {
      total_in_bytes += x.len * sizeof(double);
      if (total_in_bytes > kMaxInputBytes)
        return false;
    }
    std::uint64_t h1 = 14695981039346656037ULL;
    std::uint64_t h2 = 0xcbf29ce484222325ULL ^ 0x517cc1b727220a95ULL;
    auto mix = [&](std::uint64_t w) {
      h1 ^= w;
      h1 *= 1099511628211ULL;
      h2 ^= (w + 0x9e3779b97f4a7c15ULL);
      h2 *= 0x100000001b3ULL;
      h2 ^= (h2 >> 29);
    };
    mix(static_cast<std::uint64_t>(in.size()));
    for (const auto& x : in) {
      mix(static_cast<std::uint64_t>(x.len));
      mix(static_cast<std::uint64_t>(x.axes));
      for (std::size_t i = 0; i < x.len; ++i) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, x.v + i, sizeof(bits));
        mix(bits);
      }
    }
    out = LeafCacheKey{leaf, context, rows, width, h1, h2};
    return true;
  }

  bool find(const LeafCacheKey& key, std::shared_ptr<double[]>& out_data, std::size_t& out_len) {
    auto it = map_.find(key);
    if (it == map_.end())
      return false;
    lru_.splice(lru_.end(), lru_, it->second.lru_it);
    out_data = it->second.data;
    out_len = it->second.len;
    return true;
  }

  void put(const LeafCacheKey& key, const std::shared_ptr<double[]>& data, std::size_t len) {
    const std::size_t bytes = len * sizeof(double);
    if (bytes > kMaxOutputBytes)
      return;
    auto existing = map_.find(key);
    if (existing != map_.end()) {
      lru_.splice(lru_.end(), lru_, existing->second.lru_it);
      return;
    }
    while (!lru_.empty() && (map_.size() >= kMaxEntries || total_bytes_ + bytes > kMaxTotalBytes)) {
      const LeafCacheKey& old = lru_.front();
      auto it = map_.find(old);
      if (it != map_.end()) {
        total_bytes_ -= it->second.len * sizeof(double);
        map_.erase(it);
      }
      lru_.pop_front();
    }
    lru_.push_back(key);
    map_.emplace(key, LeafCacheEntry{data, len, std::prev(lru_.end())});
    total_bytes_ += bytes;
  }

 private:
  std::unordered_map<LeafCacheKey, LeafCacheEntry, LeafCacheKeyHash> map_;
  std::list<LeafCacheKey> lru_;
  std::size_t total_bytes_ = 0;
};

}  // namespace detail
}  // namespace answer
}  // namespace smkov

#endif  // SMKOV_RUNTIME_DETAIL_LEAF_TABLE_CACHE_H
