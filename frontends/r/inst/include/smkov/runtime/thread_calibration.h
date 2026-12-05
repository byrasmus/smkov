// CPU thread calibration for grouped solves. Store budgets and timings only.

#ifndef SMKOV_DETAIL_THREAD_CALIBRATION_H
#define SMKOV_DETAIL_THREAD_CALIBRATION_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>

namespace smkov {
namespace threading {

struct ThreadTrial {
  int threads = 1;
  int samples = 0;
  double minimum = std::numeric_limits<double>::infinity();
};

class GroupThreadCalibration {
 public:
  explicit GroupThreadCalibration(int budget, double saved_threads = 0) {
    constexpr int divisors[] = {1, 2, 3, 4, 6};
    for (int divisor : divisors) {
      add_candidate(std::max(1, budget / divisor), saved_threads);
    }
    // On high-core-count servers (e.g. 64-192 cores), also sample L3-local
    // small-team counts that divisors {1..6} would otherwise skip.
    if (budget >= 24) {
      constexpr int l3_local[] = {16, 8, 4};
      for (int c : l3_local) {
        if (c < budget) {
          add_candidate(c, saved_threads);
        }
      }
    }
    add_candidate(1, saved_threads);
  }

  int choice() const {
    if (best_ != 0) {
      return best_;
    }
    const auto least_sampled =
        std::min_element(trials_.begin(), trials_.begin() + size_,
                         [](const ThreadTrial& first, const ThreadTrial& second) {
                           return first.samples < second.samples;
                         });
    return least_sampled->threads;
  }

  // Returns true exactly when the choice first becomes ready to persist.
  bool record(int threads, double seconds) {
    if (best_ != 0 || !std::isfinite(seconds)) {
      return false;
    }
    auto end = trials_.begin() + size_;
    auto trial = std::find_if(trials_.begin(), end,
                              [threads](const ThreadTrial& x) { return x.threads == threads; });
    if (trial == end) {
      return false;
    }
    trial->minimum = std::min(trial->minimum, seconds);
    trial->samples = std::min(trial->samples + 1, 2);
    if (std::any_of(trials_.begin(), end, [](const ThreadTrial& x) { return x.samples < 2; })) {
      return false;
    }
    const auto fastest = std::min_element(trials_.begin(), end,
                                          [](const ThreadTrial& first, const ThreadTrial& second) {
                                            return first.minimum < second.minimum;
                                          });
    best_ = fastest->threads;
    return true;
  }

  std::size_t size() const {
    return size_;
  }
  const ThreadTrial& trial(std::size_t index) const {
    return trials_[index];
  }

 private:
  void add_candidate(int threads, double saved_threads) {
    for (std::size_t i = 0; i < size_; ++i) {
      if (trials_[i].threads == threads) {
        return;
      }
    }
    if (size_ < trials_.size()) {
      trials_[size_++].threads = threads;
      if (saved_threads == threads) {
        best_ = threads;
      }
    }
  }

  std::array<ThreadTrial, 10> trials_{};
  std::size_t size_ = 0;
  int best_ = 0;
};

// One registry per caller session. Callers update it between solver runs.
class GroupThreadCalibrations {
 public:
  static constexpr std::size_t kCapacity = 256;

  GroupThreadCalibrations() = default;
  GroupThreadCalibrations(const GroupThreadCalibrations&) = delete;
  GroupThreadCalibrations& operator=(const GroupThreadCalibrations&) = delete;

  GroupThreadCalibration* find(std::string_view key) {
    const auto entry = entries_.find(key);
    return entry == entries_.end() ? nullptr : &entry->second;
  }

  GroupThreadCalibration& start(std::string_view key, int budget, double saved_threads) {
    const auto [entry, inserted] = entries_.try_emplace(std::string(key), budget, saved_threads);
    if (inserted) {
      if (entries_.size() > kCapacity) {
        entries_.erase(oldest_[next_]);
      }
      oldest_[next_] = entry;
      next_ = (next_ + 1) % kCapacity;
    }
    return entry->second;
  }

 private:
  using Entries = std::map<std::string, GroupThreadCalibration, std::less<>>;
  Entries entries_;
  std::array<Entries::iterator, kCapacity> oldest_{};
  std::size_t next_ = 0;
};

// Power-of-two portfolio-size bucket key shared across language bindings.
inline std::string thread_calibration_key(std::string_view structure, double individuals,
                                          int threads) {
  const double clamped = individuals < 1.0 ? 1.0 : individuals;
  const double bucket = std::pow(2.0, std::floor(std::log2(clamped)));
  std::string out(structure);
  out.push_back('|');
  if (bucket < 9007199254740992.0) {
    out.append(std::to_string(static_cast<long long>(bucket)));
  } else {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", bucket);
    out.append(buf);
  }
  out.push_back('|');
  out.append(std::to_string(threads));
  return out;
}

// Runs `solve(threads)`, which returns its seconds, with at most `budget` threads. The first
// runs of a key try several numbers, and later runs use the fastest. The choices belong to
// the process and are safe to use from several threads.
template <class Solve>
double run_calibrated(const std::string& key, int budget, Solve&& solve) {
  static std::mutex mutex;
  static GroupThreadCalibrations calibrations;
  int threads = budget;
  {
    const std::lock_guard<std::mutex> lock(mutex);
    const GroupThreadCalibration* known = calibrations.find(key);
    threads = (known ? *known : calibrations.start(key, budget, 0)).choice();
  }
  const double seconds = solve(threads);
  const std::lock_guard<std::mutex> lock(mutex);
  if (GroupThreadCalibration* known = calibrations.find(key)) {
    known->record(threads, seconds);
  }
  return seconds;
}

}  // namespace threading
}  // namespace smkov

#endif  // SMKOV_DETAIL_THREAD_CALIBRATION_H
