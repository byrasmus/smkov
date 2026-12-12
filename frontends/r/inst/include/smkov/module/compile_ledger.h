// When a model structure is worth a compiled kernel: the rule that every frontend follows.

#ifndef SMKOV_MODULE_COMPILE_LEDGER_H
#define SMKOV_MODULE_COMPILE_LEDGER_H

#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smkov::runtime {

// A structure is compiled once its solves with the generic kernel have taken this many
// seconds. Short sessions, examples and test suites then compile no kernel they would not
// gain from, while a structure that is solved for longer gets its kernel soon. A kernel that
// is already on disk or built in is used at once.
inline constexpr double kCompileAfterSeconds = 0.5;

// The seconds that the solves of each structure have taken with the generic kernel. It keeps
// at most kMaxStructures of them; one that is dropped starts over.
class CompileLedger {
 public:
  static constexpr std::size_t kMaxStructures = 1024;

  // Adds the seconds of a solve and returns the total of the structure.
  double add(const std::string& structure, double seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = seconds_.find(structure);
    if (found == seconds_.end()) {
      if (order_.size() >= kMaxStructures) {
        seconds_.erase(order_.front());
        order_.pop_front();
      }
      order_.push_back(structure);
      found = seconds_.emplace(structure, 0.0).first;
    }
    if (seconds > 0.0) {
      found->second += seconds;
    }
    return found->second;
  }

  double seconds(const std::string& structure) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = seconds_.find(structure);
    return found == seconds_.end() ? 0.0 : found->second;
  }

  // Whether the structure's solves have taken long enough for a compiled kernel.
  bool due(const std::string& structure) const {
    return seconds(structure) >= kCompileAfterSeconds;
  }

  // Every structure with its seconds, in the order of its first solve.
  std::vector<std::pair<std::string, double>> entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<std::string, double>> out;
    out.reserve(order_.size());
    for (const auto& structure : order_) {
      out.emplace_back(structure, seconds_.at(structure));
    }
    return out;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    seconds_.clear();
    order_.clear();
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_map<std::string, double> seconds_;
  std::deque<std::string> order_;
};

// The ledger of this process.
inline CompileLedger& compile_ledger() {
  static CompileLedger ledger;
  return ledger;
}

}  // namespace smkov::runtime

#endif  // SMKOV_MODULE_COMPILE_LEDGER_H
