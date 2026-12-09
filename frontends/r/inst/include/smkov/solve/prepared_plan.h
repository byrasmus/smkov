// Structural state and factor binding for repeated solves.

#ifndef SMKOV_DETAIL_PREPARED_PLAN_H
#define SMKOV_DETAIL_PREPARED_PLAN_H

#include <smkov/solve/batch.h>
#include <smkov/base/error.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <smkov/solve/answer.h>

namespace smkov {
namespace prepared {

// The expression root of every place a request can name (0 for none), by the
// model's topology indices.
struct Roots {
  std::vector<std::vector<int>> exits;
  std::vector<int> tasks;
  std::vector<int> attachments;
  std::vector<int> views;

  int of(const batch::Request& request) const {
    switch (request.slot) {
      case batch::EXIT_GRID:
      case batch::EXIT_POINT:
        return at(at(exits, request.owner), request.index);
      case batch::ATT_WEIGHT:
        return at(attachments, request.owner);
      case batch::VIEW_MID:
      case batch::VIEW_LEFT:
        return at(views, request.owner);
      default:
        return at(tasks, request.owner);
    }
  }

 private:
  template <class T>
  static const T& at(const std::vector<T>& roots, int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= roots.size()) {
      fail("internal: no expression root for a request");
    }
    return roots[static_cast<std::size_t>(index)];
  }
};

struct Plan {
  plan::Grid grid;
  batch::Model model;
  Roots roots;
  bool need_density = false;
  int record_mask = 0;
  bool reuse = true;
};

namespace detail {

struct NeedsHostEvaluation {};

class EngineHost : public answer::Host {
 public:
  bool ready(int) override {
    return true;
  }

  bool check(int, const std::vector<table::IrInput>&, const double*, std::size_t, int, int,
             int) override {
    return true;
  }

  void reject(int, int) override {}

  bool table(int, int, const std::vector<std::string>&, const double*&, std::size_t&,
             bool) override {
    throw NeedsHostEvaluation{};
  }

  FactorSpec factor(int, int, int) override {
    throw NeedsHostEvaluation{};
  }
};

}  // namespace detail

// The assembled specification borrows its values from this batch. Keep the
// batch, graph and input buffers alive until the solver has finished.
class BoundBatch {
 public:
  BoundBatch(const Plan& structure, batch::Model model, const answer::Graph& graph,
             const answer::Inputs& inputs, int individuals)
      : batch_(structure.grid, std::move(model), individuals, structure.reuse), answers_(graph) {
    batch_.place_events({});
    answers_.begin_batch(batch_, structure.reuse, &inputs);
    detail::EngineHost host;
    state_answers_ = bind_requests(structure, batch_.state_requests(), host);
    task_answers_ = bind_requests(structure, batch_.task_requests(), host);
  }

  ModelSpec assemble(const Plan& structure, int threads) const {
    batch::Options options;
    options.need_density = structure.need_density;
    options.whole = true;
    options.slots = std::max(1, threads);
    options.rec_mask = structure.record_mask;
    return batch_.assemble(state_answers_, task_answers_, options);
  }

 private:
  std::vector<ExprSpec> bind_requests(const Plan& structure,
                                      const std::vector<batch::Request>& requests,
                                      detail::EngineHost& host) {
    std::vector<ExprSpec> factors;
    factors.reserve(requests.size());
    for (const auto& request : requests) {
      const int root = structure.roots.of(request);
      factors.push_back(
          answers_.answer(root > 0 ? root : -1, request.context, request.dynamic, host));
    }
    return factors;
  }

  batch::Batch batch_;
  answer::Answers answers_;
  std::vector<ExprSpec> state_answers_;
  std::vector<ExprSpec> task_answers_;
};

inline std::unique_ptr<BoundBatch> bind(const Plan& structure, batch::Model model,
                                        const answer::Graph& graph, const answer::Inputs& inputs,
                                        int individuals) {
  try {
    return std::make_unique<BoundBatch>(structure, std::move(model), graph, inputs, individuals);
  } catch (const detail::NeedsHostEvaluation&) {
    return nullptr;
  }
}

}  // namespace prepared
}  // namespace smkov

#endif  // SMKOV_DETAIL_PREPARED_PLAN_H
