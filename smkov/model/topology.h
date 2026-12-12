// Named state spaces and cashflow retention.

#ifndef SMKOV_DETAIL_MODEL_TOPOLOGY_H
#define SMKOV_DETAIL_MODEL_TOPOLOGY_H

#include <smkov/base/error.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace smkov {
namespace model {

// The exits (transitions from[i] -> to[i] between reduced states) in solver
// order: by source state, then target state, ties in their given order.
inline std::vector<int> exit_order(const std::vector<int>& from, const std::vector<int>& to) {
  if (from.size() != to.size())
    fail("internal: exit sources and targets differ in length");
  std::vector<int> ord(from.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return std::tie(from[a], to[a]) < std::tie(from[b], to[b]);
  });
  return ord;
}

// ---- the state space ---------------------------------------------------------

struct Transition {
  std::string from;
  std::string to;

  bool operator<(const Transition& other) const {
    return std::tie(from, to) < std::tie(other.from, other.to);
  }
  bool operator==(const Transition& other) const {
    return from == other.from && to == other.to;
  }
};

// States and transitions between them: the transitions ordered by source
// state, then target state.
struct StateSpace {
  std::vector<std::string> states;
  std::vector<int> from;
  std::vector<int> to;

  bool operator==(const StateSpace& other) const {
    return states == other.states && from == other.from && to == other.to;
  }
};

// The errors name the first offending state or transition.
inline StateSpace make_state_space(const std::vector<std::string>& states,
                                   const std::vector<Transition>& transitions) {
  if (states.empty() ||
      std::any_of(states.begin(), states.end(), [](const std::string& s) { return s.empty(); })) {
    fail("`states` must be a non-empty character vector of state names.");
  }
  std::map<std::string, int> index;
  for (std::size_t i = 0; i < states.size(); ++i) {
    if (!index.emplace(states[i], static_cast<int>(i)).second)
      fail("Duplicate state name '%s'.", states[i].c_str());
  }
  // sources first, then targets, as the first unknown name is reported
  for (auto endpoint : {&Transition::from, &Transition::to}) {
    for (const Transition& edge : transitions) {
      const std::string& s = edge.*endpoint;
      if (!index.count(s))
        fail("Transition refers to unknown state '%s'.", s.c_str());
    }
  }
  for (const Transition& edge : transitions) {
    if (edge.from == edge.to)
      fail("Self-transitions are not allowed ('%s').", edge.from.c_str());
  }
  std::vector<int> f;
  std::vector<int> t;
  f.reserve(transitions.size());
  t.reserve(transitions.size());
  std::set<std::pair<int, int>> seen;
  for (const Transition& edge : transitions) {
    const int from = index.at(edge.from);
    const int to = index.at(edge.to);
    if (!seen.emplace(from, to).second) {
      fail("Duplicate transition '%s -> %s'.", edge.from.c_str(), edge.to.c_str());
    }
    f.push_back(from);
    t.push_back(to);
  }
  StateSpace ss;
  ss.states = states;
  for (int i : exit_order(f, t)) {
    ss.from.push_back(f[i]);
    ss.to.push_back(t[i]);
  }
  return ss;
}

inline int find_transition(const StateSpace& ss, int from, int to) {
  const auto sources = std::equal_range(ss.from.begin(), ss.from.end(), from);
  const auto first = ss.to.begin() + (sources.first - ss.from.begin());
  const auto last = ss.to.begin() + (sources.second - ss.from.begin());
  const auto target = std::lower_bound(first, last, to);
  return target != last && *target == to ? static_cast<int>(target - ss.to.begin()) : -1;
}

// One payment of a component: where it is paid (a reduced state, or for a
// transition lump an exit in solver order; -1 when it lies outside the
// reduced model), the shared core it scales (-1 for a payment of its own),
// whether its scaling weight is not 1, and its event key (the identity of
// a scheduled time or duration target; empty for rates and lumps).
struct Payment {
  int place = -1;
  int core = -1;
  bool weighted = false;
  std::string event_key;
};

struct Component {
  int kind = STATE_RATE;
  std::vector<Payment> payments;
};

// A task: one integrated cashflow per step. `component` and `payment` name
// the payment whose function it integrates (for a shared core, the first
// payment that uses it in this place and context).
struct Task {
  int kind = STATE_RATE;
  int state = 0;
  int exit = -1;
  int component = 0;
  int payment = 0;
  int core = -1;
};

// A payment attached to its task: `weighted` when the payment scales a
// shared core by a weight other than 1.
struct Attachment {
  int task = 0;
  int component = 0;
  int payment = 0;
  int state = 0;
  int kind = STATE_RATE;
  bool event = false;
  bool weighted = false;
};

struct CashflowPlan {
  std::vector<Task> tasks;
  std::vector<Attachment> atts;
};

// The tasks and attachments of the components, in component and payment
// order; exit_source[e] is the source state of exit e (solver order).
inline CashflowPlan plan_cashflows(const std::vector<Component>& components, int n_states,
                                   const std::vector<int>& exit_source) {
  CashflowPlan plan;
  std::map<std::tuple<int, int, int, std::string>, int>
      shared;  // (core, kind, place, event) -> task
  for (std::size_t ci = 0; ci < components.size(); ++ci) {
    const Component& comp = components[ci];
    if (comp.kind < STATE_RATE || comp.kind > DURATION_EVENT)
      fail("internal: unknown cashflow kind %d", comp.kind);
    const bool transition = comp.kind == TRANSITION_LUMP;
    for (std::size_t pi = 0; pi < comp.payments.size(); ++pi) {
      const Payment& p = comp.payments[pi];
      if (p.place < 0)
        continue;
      int state = p.place;
      if (transition) {
        if (p.place >= static_cast<int>(exit_source.size()))
          fail("internal: payment exit out of range");
        state = exit_source[p.place];
      } else if (p.place >= n_states) {
        fail("internal: payment state out of range");
      }
      int task = -1;
      if (p.core >= 0) {
        const auto key = std::make_tuple(p.core, comp.kind, p.place, p.event_key);
        const auto hit = shared.find(key);
        if (hit != shared.end())
          task = hit->second;
        else
          shared.emplace(key, task = static_cast<int>(plan.tasks.size()));
      }
      if (task < 0 || task == static_cast<int>(plan.tasks.size())) {
        if (task < 0)
          task = static_cast<int>(plan.tasks.size());
        Task t;
        t.kind = comp.kind;
        t.state = state;
        t.exit = transition ? p.place : -1;
        t.component = static_cast<int>(ci);
        t.payment = static_cast<int>(pi);
        t.core = p.core;
        plan.tasks.push_back(t);
      }
      Attachment a;
      a.task = task;
      a.component = static_cast<int>(ci);
      a.payment = static_cast<int>(pi);
      a.state = state;
      a.kind = comp.kind;
      a.event = is_event(comp.kind);
      a.weighted = p.core >= 0 && p.weighted;
      plan.atts.push_back(a);
    }
  }
  return plan;
}

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_DETAIL_MODEL_TOPOLOGY_H
