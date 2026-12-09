// CPU thread calibration for grouped solves. Store budgets and timings only.

#ifndef SMKOV_DETAIL_THREAD_CALIBRATION_H
#define SMKOV_DETAIL_THREAD_CALIBRATION_H

#include <smkov/base/parallel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <smkov/module/calibration.h>
#include <smkov/base/md5.h>

namespace smkov {
namespace threading {

struct ThreadTrial {
  int threads = 1;
  int samples = 0;
  double minimum = std::numeric_limits<double>::infinity();
  bool pruned = false;
};

class GroupThreadCalibration {
 public:
  static constexpr double kPruneRatio = 1.5;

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
    // Keep candidates in strictly descending thread order so exploration
    // walks top-down and can prune slower smaller thread counts early.
    std::sort(trials_.begin(), trials_.begin() + size_,
              [](const ThreadTrial& a, const ThreadTrial& b) { return a.threads > b.threads; });
  }

  int choice() const {
    if (best_ != 0) {
      return best_;
    }
    const ThreadTrial* pick = nullptr;
    for (std::size_t i = 0; i < size_; ++i) {
      if (trials_[i].pruned) {
        continue;
      }
      if (pick == nullptr || trials_[i].samples < pick->samples) {
        pick = &trials_[i];
      }
    }
    return pick ? pick->threads : trials_[0].threads;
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
    const std::size_t idx = static_cast<std::size_t>(trial - trials_.begin());
    trial->minimum = std::min(trial->minimum, seconds);
    trial->samples = std::min(trial->samples + 1, 2);

    double best_min = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < size_; ++i) {
      if (trials_[i].samples > 0 && trials_[i].minimum < best_min) {
        best_min = trials_[i].minimum;
      }
    }
    if (std::isfinite(best_min)) {
      const double cutoff = kPruneRatio * best_min;
      // Skip the second sample for any candidate already >1.5x slower than the
      // current best, keeping at least the fastest candidate active.
      for (std::size_t i = 0; i < size_; ++i) {
        if (trials_[i].samples == 1 && trials_[i].minimum > cutoff) {
          trials_[i].pruned = true;
        }
      }
      // Stop exploring smaller thread counts once stepping down hurts timing
      // monotonically by >1.5x relative to the current best.
      if (trial->samples == 1 && idx > 0 && trial->minimum > cutoff &&
          trials_[idx - 1].samples > 0 && trial->minimum > trials_[idx - 1].minimum) {
        for (std::size_t j = idx + 1; j < size_; ++j) {
          if (trials_[j].samples == 0) {
            trials_[j].pruned = true;
          }
        }
      }
    }

    for (std::size_t i = 0; i < size_; ++i) {
      if (!trials_[i].pruned && trials_[i].samples < 2) {
        return false;
      }
    }

    const ThreadTrial* fastest = nullptr;
    for (std::size_t i = 0; i < size_; ++i) {
      if (trials_[i].samples > 0 && (fastest == nullptr || trials_[i].minimum < fastest->minimum)) {
        fastest = &trials_[i];
      }
    }
    best_ = fastest ? fastest->threads : trials_[0].threads;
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

namespace detail {

inline std::mutex& thread_calibration_path_mutex() {
  static std::mutex m;
  return m;
}

inline std::string& thread_calibration_path_storage() {
  static std::string path;
  return path;
}

}  // namespace detail

// Optional process-wide path to `threads.tsv` for persisting group thread
// calibration choices across sessions (empty disables disk I/O).
inline void set_thread_calibration_file(std::string path) {
  const std::lock_guard<std::mutex> lock(detail::thread_calibration_path_mutex());
  detail::thread_calibration_path_storage() = std::move(path);
}

inline std::string get_thread_calibration_file() {
  const std::lock_guard<std::mutex> lock(detail::thread_calibration_path_mutex());
  return detail::thread_calibration_path_storage();
}

// Runs `solve(threads)` using `calibrations` protected by `mutex`, optionally
// loading/saving winners in `cache_path` (silently ignoring unwritable paths).
template <class Solve>
double run_calibrated_in(GroupThreadCalibrations& calibrations, std::mutex& mutex,
                         const std::string& key, int budget, const std::string& cache_path,
                         Solve&& solve) {
  int threads = budget;
  bool need_lookup = false;
  {
    const std::lock_guard<std::mutex> lock(mutex);
    if (const GroupThreadCalibration* known = calibrations.find(key)) {
      threads = known->choice();
    } else if (cache_path.empty()) {
      threads = calibrations.start(key, budget, 0).choice();
    } else {
      need_lookup = true;
    }
  }
  const std::string machine =
      cache_path.empty() ? std::string() : runtime::machine_fingerprint(max_threads());
  std::string hash;
  if (!cache_path.empty()) {
    runtime::detail::Md5 md5;
    md5.update(key.data(), key.size());
    hash = md5.finalize_hex();
  }
  if (need_lookup) {
    double saved = 0.0;
    const auto records = runtime::load_thread_calibrations(cache_path, machine);
    for (const auto& rec : records) {
      if (rec.hash == hash) {
        saved = static_cast<double>(rec.best);
        break;
      }
    }
    const std::lock_guard<std::mutex> lock(mutex);
    const GroupThreadCalibration* known = calibrations.find(key);
    threads = (known ? *known : calibrations.start(key, budget, saved)).choice();
  }

  const double seconds = solve(threads);

  runtime::ThreadCalibrationRecord to_save;
  bool should_save = false;
  {
    const std::lock_guard<std::mutex> lock(mutex);
    if (GroupThreadCalibration* known = calibrations.find(key)) {
      if (known->record(threads, seconds) && !cache_path.empty()) {
        to_save.hash = hash;
        to_save.best = known->choice();
        to_save.candidates.reserve(known->size());
        to_save.times.reserve(known->size());
        for (std::size_t i = 0; i < known->size(); ++i) {
          const auto& trial = known->trial(i);
          if (trial.samples > 0 && std::isfinite(trial.minimum)) {
            to_save.candidates.push_back(trial.threads);
            to_save.times.push_back(trial.minimum);
          }
        }
        to_save.at =
            std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        should_save = true;
      }
    }
  }
  if (should_save) {
    (void)runtime::save_thread_calibration(cache_path, machine, to_save);
  }
  return seconds;
}

// Runs `solve(threads)`, which returns its seconds, with at most `budget` threads. The first
// runs of a key try several numbers, and later runs use the fastest. The choices belong to
// the process and are safe to use from several threads.
template <class Solve>
double run_calibrated(const std::string& key, int budget, Solve&& solve) {
  static std::mutex mutex;
  static GroupThreadCalibrations calibrations;
  return run_calibrated_in(calibrations, mutex, key, budget, get_thread_calibration_file(),
                           std::forward<Solve>(solve));
}

}  // namespace threading
}  // namespace smkov

#endif  // SMKOV_DETAIL_THREAD_CALIBRATION_H
