// Cashflow kind codes shared across model planning, bindings, and CPU kernels.

#ifndef SMKOV_MODEL_CASHFLOW_KIND_H
#define SMKOV_MODEL_CASHFLOW_KIND_H

namespace smkov {
namespace model {

enum Kind { STATE_RATE = 0, TRANSITION_LUMP = 1, SCHEDULED_EVENT = 2, DURATION_EVENT = 3 };

constexpr bool is_event(int kind) {
  return kind == SCHEDULED_EVENT || kind == DURATION_EVENT;
}

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_MODEL_CASHFLOW_KIND_H
