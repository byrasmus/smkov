// Shared classification of an execution report.

#ifndef SMKOV_DETAIL_REPORT_CLASSIFICATION_H
#define SMKOV_DETAIL_REPORT_CLASSIFICATION_H

#include <cstddef>

namespace smkov {
namespace report {

enum class Status { Ready, Limited, Unknown };

struct Classification {
  Status status;
  std::size_t first_limitation;
};

// Bindings supply facts about each leaf. They own the wording and shape of
// the result and any diagnostics specific to their host language.
template <class ReadStatus>
inline Classification classify(bool all_fused, std::size_t count, ReadStatus read_status) {
  Status overall = all_fused ? Status::Ready : Status::Limited;
  for (std::size_t leaf = 0; leaf < count; ++leaf) {
    const Status status = read_status(leaf);
    if (status == Status::Limited) {
      return {status, leaf};
    }
    if (status == Status::Unknown && overall == Status::Ready) {
      overall = status;
    }
  }
  return {overall, count};
}

}  // namespace report
}  // namespace smkov

#endif  // SMKOV_DETAIL_REPORT_CLASSIFICATION_H
