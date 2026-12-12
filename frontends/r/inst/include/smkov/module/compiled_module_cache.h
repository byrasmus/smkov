// Size limit and eviction order for cached compiled modules.

#ifndef SMKOV_DETAIL_COMPILED_MODULE_CACHE_H
#define SMKOV_DETAIL_COMPILED_MODULE_CACHE_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov {
namespace cache {

constexpr std::size_t kSessionModuleCount = 64;
constexpr double kSessionModuleBytes = 64.0 * 1024 * 1024;

// Keep the newest insertions within both limits. A borrowed symbol can still
// keep its module alive after the session index drops its reference.
inline std::size_t retained_module_count(const double* costs, std::size_t count,
                                         std::size_t entry_limit = kSessionModuleCount,
                                         double byte_limit = kSessionModuleBytes) {
  const std::size_t limit = std::min(count, entry_limit);
  std::size_t kept = 0;
  double remaining = byte_limit;
  while (kept < limit) {
    const double cost = costs[count - kept - 1];
    if (!(cost >= 0.0 && cost <= remaining))
      break;
    remaining -= cost;
    ++kept;
  }
  return kept;
}

// The caller collects metadata and removes files using its own filesystem and
// loaded-module registry. A failed or refused removal keeps the occupied bytes.
template <class Remove>
void prune_compiled_modules(const double* sizes, const double* modified, std::size_t count,
                            double byte_limit, Remove remove) {
  double occupied = 0.0;
  for (std::size_t index = 0; index < count; ++index) {
    if (std::isfinite(sizes[index]) && sizes[index] >= 0.0) {
      occupied += sizes[index];
    }
  }
  if (occupied <= byte_limit) {
    return;
  }

  std::vector<std::size_t> candidates;
  candidates.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    if (std::isfinite(sizes[index]) && sizes[index] >= 0.0) {
      candidates.push_back(index);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](std::size_t left, std::size_t right) {
    if (std::isnan(modified[right])) {
      return !std::isnan(modified[left]);
    }
    return modified[left] < modified[right];
  });
  const double target = byte_limit * 0.75;
  for (std::size_t index : candidates) {
    if (occupied <= target) {
      return;
    }
    if (remove(index)) {
      occupied -= sizes[index];
    }
  }
}

// Prune matching regular files in `dir` down to 75% of `byte_limit` (oldest
// mtime first), skipping any path where `is_protected(path)` returns true.
// When `stale_tmp_age_sec > 0`, also sweeps orphaned `*.tmp` files older than
// that threshold (best-effort; ignores concurrent ENOENT).
template <class MatchFn, class ProtectedFn>
inline void prune_directory_by_bytes(const std::filesystem::path& dir, double byte_limit,
                                     MatchFn&& is_artifact, ProtectedFn&& is_protected,
                                     double stale_tmp_age_sec = 0.0) {
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) {
    return;
  }
  const auto now = std::filesystem::file_time_type::clock::now();
  std::vector<std::filesystem::path> files;
  std::vector<double> sizes;
  std::vector<double> modified;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_regular_file(ec) || ec) {
      ec.clear();
      continue;
    }
    const std::string fname = entry.path().filename().u8string();
    if (stale_tmp_age_sec > 0.0 && fname.size() > 4u && fname.substr(fname.size() - 4u) == ".tmp") {
      const auto mt = entry.last_write_time(ec);
      if (!ec) {
        const double age_sec = std::chrono::duration<double>(now - mt).count();
        if (age_sec >= stale_tmp_age_sec) {
          std::filesystem::remove(entry.path(), ec);
        }
      }
      ec.clear();
      continue;
    }
    if (!is_artifact(fname)) {
      continue;
    }
    const auto sz = entry.file_size(ec);
    if (ec) {
      ec.clear();
      continue;
    }
    const auto mt = entry.last_write_time(ec);
    const double mt_sec = ec ? std::numeric_limits<double>::quiet_NaN()
                             : std::chrono::duration<double>(mt.time_since_epoch()).count();
    ec.clear();
    files.push_back(entry.path());
    sizes.push_back(static_cast<double>(sz));
    modified.push_back(mt_sec);
  }
  if (files.empty()) {
    return;
  }
  prune_compiled_modules(sizes.data(), modified.data(), files.size(), byte_limit,
                         [&](std::size_t index) {
                           const auto& path = files[index];
                           if (is_protected(path)) {
                             return false;
                           }
                           std::error_code rec;
                           // False without an error: another process removed the file first.
                           std::filesystem::remove(path, rec);
                           return !rec;
                         });
}

}  // namespace cache

namespace runtime {

// Unified thread-safe bounded LRU cache with O(1) running byte-cap eviction
// and per-key single-flight compilation (`get_or_compile`). Evicted entries
// remain safely callable while external callers hold their `std::shared_ptr<T>`.
template <class T>
class BoundedLruCache {
 public:
  explicit BoundedLruCache(std::size_t max_entries,
                           double max_bytes = std::numeric_limits<double>::infinity())
      : max_entries_(max_entries), max_bytes_(max_bytes) {}

  std::shared_ptr<T> get(const std::string& key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = map_.find(key);
    if (it == map_.end()) {
      return nullptr;
    }
    order_.splice(order_.begin(), order_, it->second);
    return it->second->value;
  }

  void put(const std::string& key, std::shared_ptr<T> value, double bytes = 0.0) {
    if (!value || max_entries_ == 0 || !(max_bytes_ > 0.0)) {
      return;
    }
    const double cost = (std::isfinite(bytes) && bytes > 0.0) ? bytes : 0.0;
    std::lock_guard<std::mutex> lock(mu_);
    put_locked(key, std::move(value), cost);
  }

  template <class BuildFn, class ValidFn, class CostFn>
  std::shared_ptr<T> get_or_compile(const std::string& key, BuildFn&& build_fn, ValidFn&& is_valid,
                                    CostFn&& cost_fn) {
    std::shared_future<std::shared_ptr<T>> wait_future;
    std::shared_ptr<std::promise<std::shared_ptr<T>>> own_promise;
    {
      std::lock_guard<std::mutex> lock(mu_);
      const auto hit = map_.find(key);
      if (hit != map_.end()) {
        order_.splice(order_.begin(), order_, hit->second);
        return hit->second->value;
      }
      const auto fly = inflight_.find(key);
      if (fly != inflight_.end()) {
        wait_future = fly->second;
      } else {
        own_promise = std::make_shared<std::promise<std::shared_ptr<T>>>();
        inflight_.emplace(key, own_promise->get_future().share());
      }
    }
    if (!own_promise) {
      return wait_future.get();
    }

    try {
      std::shared_ptr<T> mod = build_fn();
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (is_valid(mod) && max_entries_ > 0 && max_bytes_ > 0.0) {
          const double raw_cost = cost_fn(mod);
          const double cost = (std::isfinite(raw_cost) && raw_cost > 0.0) ? raw_cost : 0.0;
          put_locked(key, mod, cost);
        }
        inflight_.erase(key);
      }
      own_promise->set_value(mod);
      return mod;
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        inflight_.erase(key);
      }
      own_promise->set_exception(std::current_exception());
      throw;
    }
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    map_.clear();
    order_.clear();
    total_bytes_ = 0.0;
  }

  std::size_t size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return map_.size();
  }

  double total_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return total_bytes_;
  }

 private:
  struct Node {
    std::string key;
    std::shared_ptr<T> value;
    double cost = 0.0;
  };

  void put_locked(const std::string& key, std::shared_ptr<T> value, double cost) {
    const auto it = map_.find(key);
    if (it != map_.end()) {
      total_bytes_ -= it->second->cost;
      order_.erase(it->second);
      map_.erase(it);
      if (order_.empty()) {
        total_bytes_ = 0.0;
      }
    }
    // An oversized entry cannot fit within the byte budget and is not pinned.
    if (cost > max_bytes_) {
      return;
    }
    order_.push_front(Node{key, std::move(value), cost});
    map_.emplace(order_.front().key, order_.begin());
    total_bytes_ += cost;
    while (order_.size() > max_entries_ || total_bytes_ > max_bytes_) {
      total_bytes_ -= order_.back().cost;
      map_.erase(order_.back().key);
      order_.pop_back();
      if (order_.empty()) {
        total_bytes_ = 0.0;
        break;
      }
    }
  }

  std::size_t max_entries_;
  double max_bytes_;
  double total_bytes_ = 0.0;
  mutable std::mutex mu_;
  std::list<Node> order_;
  std::unordered_map<std::string, typename std::list<Node>::iterator> map_;
  std::unordered_map<std::string, std::shared_future<std::shared_ptr<T>>> inflight_;
};

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_DETAIL_COMPILED_MODULE_CACHE_H
