#ifndef SMKOV_SOLVER_DETAIL_VIEW_FOLD_H
#define SMKOV_SOLVER_DETAIL_VIEW_FOLD_H

#include <cstddef>

#include <smkov/cpu/plugin.h>

namespace smkov::detail {

// Fold one step of task values into the view leaves. Events and midpoint
// payments retain separate totals because they use different time weights.
template <class Value, class Solver, class TaskValue, class EvalWeight>
SM_INLINE void fold_views(const Solver& solver, const TaskValue& task_value,
                          const EvalWeight& eval_weight, Value* attachment_values, Value* stream,
                          Value* terminal) {
  for (std::size_t i = 0; i < solver.atts.size(); ++i) {
    const auto& attachment = solver.atts[i];
    Value value = task_value(attachment.task);
    if (attachment.weight.present())
      value = value * eval_weight(attachment.weight);
    attachment_values[i] = value;
  }
  for (const auto& view : solver.views) {
    const Value midpoint_weight = view.w_mid.present() ? eval_weight(view.w_mid) : Value(1.0);
    const Value event_weight = view.w_left.present() ? eval_weight(view.w_left) : Value(1.0);
    Value* out = (view.terminal ? terminal : stream) + view.offset;
    for (std::size_t leaf = 0; leaf < view.sources.size(); ++leaf) {
      const auto& sources = view.sources[leaf];
      Value midpoint(0.0);
      Value event(0.0);
      if (!view.has_coeffs) {
        for (const int source : sources) {
          if (solver.atts[source].event)
            event = event + attachment_values[source];
          else
            midpoint = midpoint + attachment_values[source];
        }
      } else {
        const auto& coefficients = view.coeffs[leaf];
        for (std::size_t i = 0; i < sources.size(); ++i) {
          const int source = sources[i];
          const Value value = Value(coefficients[i]) * attachment_values[source];
          if (solver.atts[source].event)
            event = event + value;
          else
            midpoint = midpoint + value;
        }
      }
      // The step's total is formed before it is added, so every solver path rounds alike.
      out[leaf] = out[leaf] + (midpoint * midpoint_weight + event * event_weight);
    }
  }
}

}  // namespace smkov::detail

#endif  // SMKOV_SOLVER_DETAIL_VIEW_FOLD_H
