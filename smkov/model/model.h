// smkov model: the parts of a model description that are indices and names.
//
// A binding describes states, transitions, intensities and cashflow
// components in its own language and resolves names to indices; what
// follows from those indices alone lives here:
//
//   * make_state_space(): a checked state space from named endpoint pairs,
//     with transitions in state order;
//   * exit_order(): the exits of a reduced model in solver order (by source
//     state, then target);
//   * plan_cashflows(): the tasks a model's cashflow components make (one
//     per payment, payments of one shared core in one place and context
//     sharing a task), and the attachment of every payment to its task;
//     smkov/plan.h's group_by() and select_in() then give each view its
//     attachments, and retain_attachments() prunes them.
//
// Payments are named by handles the binding keeps: a component and the
// payment's position in it, or a shared core. Indices are zero-based. No
// language runtime is included.

#ifndef SMKOV_MODEL_H
#define SMKOV_MODEL_H

#include <smkov/model/topology.h>
#include <smkov/model/view_frame.h>

#include <cmath>

namespace smkov {
namespace model {

// ---- a model by name --------------------------------------------------------------

// The names of the cashflow kinds, in Kind order (the leaves of a view by
// kind).
inline const std::vector<std::string>& kind_names() {
  static const std::vector<std::string> names{"state_rate", "transition_lump", "scheduled_event",
                                              "duration_event"};
  return names;
}

// A payment attaches to a state or to a named transition for a transition
// lump. `core`, `weighted` and `event_key` are as in Payment.
struct NamedPayment {
  std::variant<std::string, Transition> where;
  int core = -1;
  bool weighted = false;
  std::string event_key;

  bool operator==(const NamedPayment& other) const {
    return std::tie(where, core, weighted, event_key) ==
           std::tie(other.where, other.core, other.weighted, other.event_key);
  }
};

struct NamedComponent {
  std::string name;
  int kind = STATE_RATE;
  std::vector<NamedPayment> payments;

  bool operator==(const NamedComponent& other) const {
    return name == other.name && kind == other.kind && payments == other.payments;
  }
};

// The kinds of view: every component as a leaf, one component, a group of
// components summed, all payments summed, by state, by kind of cashflow, a
// table of named sums (which may share components).
enum ViewType {
  VIEW_RAW_ALL = 0,
  VIEW_RAW_ONE = 1,
  VIEW_GROUP = 2,
  VIEW_TOTAL = 3,
  VIEW_BY_STATE = 4,
  VIEW_BY_KIND = 5,
  VIEW_TABLE = 6
};

inline bool same_coefficients(const std::vector<double>& left, const std::vector<double>& right) {
  return std::equal(left.begin(), left.end(), right.begin(), right.end(), [](double a, double b) {
    return a == b && std::signbit(a) == std::signbit(b);
  });
}

// One leaf of a table view: a linear combination of the named components
// (empty `coeffs` means all coefficients are 1.0).
struct NamedColumn {
  std::string name;
  std::vector<std::string> members;
  std::vector<double> coeffs{};

  bool operator==(const NamedColumn& other) const {
    return name == other.name && members == other.members &&
           same_coefficients(coeffs, other.coeffs);
  }
};

struct NamedView {
  std::string name;
  int type = VIEW_TOTAL;
  std::vector<std::string> members;  // the component of VIEW_RAW_ONE, the components of VIEW_GROUP
  bool weighted = false;
  bool terminal = false;
  std::vector<NamedColumn> columns{};  // the leaves of VIEW_TABLE
  bool frame = false;                  // also returned as a view frame (view_frame.h)
  std::vector<double> coeffs{};  // optional per-member coefficients for VIEW_GROUP (empty = 1)

  bool operator==(const NamedView& other) const {
    return std::tie(name, type, members, weighted, terminal, columns, frame) ==
               std::tie(other.name, other.type, other.members, other.weighted, other.terminal,
                        other.columns, other.frame) &&
           same_coefficients(coeffs, other.coeffs);
  }
};

// A model by name: its state space, the states individuals start in, the
// cashflow components and views (none without cashflows), and whether
// probabilities are recorded.
struct Description {
  StateSpace ss;
  std::vector<std::string> initial;
  std::vector<NamedComponent> components;
  std::vector<NamedView> views;
  bool record = true;

  bool operator==(const Description& other) const {
    return record == other.record && ss == other.ss && initial == other.initial &&
           components == other.components && views == other.views;
  }
};

struct PlannedExit {
  // reduced states
  int source = 0;
  int target = 0;
  int transition = 0;  // in the state space
};

// One output of the views: its leaves (names), the attachments combined into
// each, and optional per-source scalar coefficients (empty when all are 1.0);
// `single` when the view has one leaf.
struct PlannedView {
  std::string name;
  std::vector<std::string> leaves;
  std::vector<std::vector<int>> sources;
  std::vector<std::vector<double>> coeffs;
  bool single = false;
  bool terminal = false;
  bool weighted = false;
};

// The plan of a model: the reduced states (indices into the state space;
// the initial states first, then the others, each in state order), whether
// each starts with a point mass and can be entered, the exits the outputs
// need in solver order, and the cashflow tasks, attachments and views those
// outputs read.
struct Planned {
  std::vector<int> states;
  std::vector<char> has_point;
  std::vector<char> incoming;
  std::vector<PlannedExit> exits;
  CashflowPlan cf;
  std::vector<PlannedView> views;
};

inline Planned plan_model(const Description& d) {
  const StateSpace& ss = d.ss;
  const int S0 = static_cast<int>(ss.states.size());
  std::map<std::string, int> state_index;
  for (int s = 0; s < S0; ++s)
    state_index[ss.states[s]] = s;
  std::vector<int> start;
  for (const std::string& s : d.initial) {
    const auto it = state_index.find(s);
    if (it == state_index.end()) {
      std::string all;
      for (std::size_t i = 0; i < ss.states.size(); ++i)
        all += (i ? ", " : "") + ss.states[i];
      fail("Unknown state '%s'. The states are: %s.", s.c_str(), all.c_str());
    }
    start.push_back(it->second);
  }
  if (start.empty())
    fail("`initial_states` must be a non-empty character vector.");
  for (std::size_t i = 0; i < start.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (start[i] == start[j])
        fail("The initial state set must not contain duplicates.");
    }
  }
  Planned p;
  const plan::Reduction red = plan::reduce(S0, ss.from, ss.to, start);
  p.states = red.states;
  const int S = static_cast<int>(red.states.size());
  std::vector<int> pos(S0, -1);
  for (int s = 0; s < S; ++s)
    pos[red.states[s]] = s;
  std::vector<int> from;
  std::vector<int> to;
  for (int tr : red.transitions) {
    from.push_back(pos[ss.from[tr]]);
    to.push_back(pos[ss.to[tr]]);
  }
  const std::vector<int> ord = exit_order(from, to);
  std::vector<PlannedExit> exits;
  std::vector<int> exit_of_transition(ss.from.size(), -1), exit_source, exit_target;
  for (int i : ord) {
    exit_of_transition[red.transitions[i]] = static_cast<int>(exits.size());
    exits.push_back({from[i], to[i], red.transitions[i]});
    exit_source.push_back(from[i]);
    exit_target.push_back(to[i]);
  }
  // the cashflows
  std::vector<Component> components;
  std::vector<std::string> component_names;
  for (const NamedComponent& nc : d.components) {
    Component c;
    c.kind = nc.kind;
    component_names.push_back(nc.name);
    for (const NamedPayment& np : nc.payments) {
      Payment pay;
      pay.core = np.core;
      pay.weighted = np.weighted;
      pay.event_key = np.event_key;
      if (nc.kind == TRANSITION_LUMP) {
        const auto* edge = std::get_if<Transition>(&np.where);
        if (!edge)
          fail("Cashflow '%s' must attach to a transition.", nc.name.c_str());
        const auto from = state_index.find(edge->from);
        const auto to = state_index.find(edge->to);
        const int transition = from == state_index.end() || to == state_index.end()
                                   ? -1
                                   : find_transition(ss, from->second, to->second);
        if (transition < 0) {
          fail("Cashflow '%s': unknown transition '%s -> %s'.", nc.name.c_str(), edge->from.c_str(),
               edge->to.c_str());
        }
        pay.place = exit_of_transition[transition];
      } else {
        const auto* state = std::get_if<std::string>(&np.where);
        if (!state)
          fail("Cashflow '%s' must attach to a state.", nc.name.c_str());
        const auto it = state_index.find(*state);
        if (it == state_index.end())
          fail("Cashflow '%s': unknown state '%s'.", nc.name.c_str(), state->c_str());
        pay.place = pos[it->second];
      }
      c.payments.push_back(pay);
    }
    components.push_back(c);
  }
  p.cf = plan_cashflows(components, S, exit_source);
  const int A = static_cast<int>(p.cf.atts.size());
  std::vector<int> att_comp(A), att_state(A), att_kind(A);
  for (int a = 0; a < A; ++a) {
    att_comp[a] = p.cf.atts[a].component;
    att_state[a] = p.cf.atts[a].state;
    att_kind[a] = p.cf.atts[a].kind;
  }
  const int C = static_cast<int>(component_names.size());
  const auto component_mask = [&](const std::vector<std::string>& names) {
    std::vector<char> mask(C, 0);
    for (const std::string& n : names) {
      const auto it = std::find(component_names.begin(), component_names.end(), n);
      if (it != component_names.end())
        mask[it - component_names.begin()] = 1;
    }
    return mask;
  };
  const auto select_weighted = [&](const std::string& view_name,
                                   const std::vector<std::string>& members,
                                   const std::vector<double>& coeffs, std::vector<int>& out_sources,
                                   std::vector<double>& out_coeffs) -> bool {
    if (!coeffs.empty() && coeffs.size() != members.size()) {
      fail("internal: view '%s' coefficients length (%d) must match members length (%d)",
           view_name.c_str(), static_cast<int>(coeffs.size()), static_cast<int>(members.size()));
    }
    std::vector<double> comp_coeff(C, 0.0);
    std::vector<char> seen(C, 0);
    for (std::size_t i = 0; i < members.size(); ++i) {
      const auto it = std::find(component_names.begin(), component_names.end(), members[i]);
      if (it == component_names.end()) {
        fail("View '%s' references unknown component '%s'.", view_name.c_str(), members[i].c_str());
      }
      const double w = coeffs.empty() ? 1.0 : coeffs[i];
      if (!std::isfinite(w)) {
        fail("View '%s' has a non-finite coefficient for component '%s'.", view_name.c_str(),
             members[i].c_str());
      }
      const int ci = static_cast<int>(it - component_names.begin());
      comp_coeff[ci] = seen[ci] ? (comp_coeff[ci] + w) : w;
      if (!std::isfinite(comp_coeff[ci])) {
        fail("The coefficients of component '%s' in view '%s' add up to a non-finite number.",
             members[i].c_str(), view_name.c_str());
      }
      seen[ci] = 1;
    }
    out_sources.clear();
    out_coeffs.clear();
    bool non_unit = false;
    for (int a = 0; a < A; ++a) {
      const int ci = att_comp[a];
      if (seen[ci] && comp_coeff[ci] != 0.0) {
        out_sources.push_back(a);
        out_coeffs.push_back(comp_coeff[ci]);
        if (comp_coeff[ci] != 1.0)
          non_unit = true;
      }
    }
    return non_unit;
  };
  for (const NamedView& v : d.views) {
    PlannedView pv;
    pv.name = v.name;
    pv.terminal = v.terminal;
    pv.weighted = v.weighted;
    const auto known = [&](const std::string& n) {
      if (std::find(component_names.begin(), component_names.end(), n) == component_names.end()) {
        fail("View '%s' references unknown component '%s'.", v.name.c_str(), n.c_str());
      }
    };
    switch (v.type) {
      case VIEW_RAW_ALL:
        pv.leaves = component_names;
        pv.sources = plan::group_by(att_comp, C);
        break;
      case VIEW_RAW_ONE:
        if (v.members.size() != 1)
          fail("internal: a raw view of one component needs its name");
        known(v.members[0]);
        pv.leaves = v.members;
        pv.sources = {plan::select_in(att_comp, component_mask(v.members))};
        pv.single = true;
        break;
      case VIEW_GROUP: {
        std::vector<int> src;
        std::vector<double> cf;
        const bool non_unit = select_weighted(v.name, v.members, v.coeffs, src, cf);
        pv.leaves = {v.name};
        pv.sources = {std::move(src)};
        if (non_unit)
          pv.coeffs = {std::move(cf)};
        pv.single = true;
        break;
      }
      case VIEW_TOTAL: {
        std::vector<int> all(A);
        std::iota(all.begin(), all.end(), 0);
        pv.leaves = {v.name};
        pv.sources = {all};
        pv.single = true;
        break;
      }
      case VIEW_BY_STATE:
        for (int s = 0; s < S; ++s)
          pv.leaves.push_back(ss.states[red.states[s]]);
        pv.sources = plan::group_by(att_state, S);
        break;
      case VIEW_BY_KIND:
        pv.leaves = kind_names();
        pv.sources = plan::group_by(att_kind, static_cast<int>(kind_names().size()));
        break;
      case VIEW_TABLE: {
        if (v.columns.empty())
          fail("View '%s' needs at least one column.", v.name.c_str());
        std::set<std::string> names;
        std::vector<std::vector<double>> col_coeffs;
        bool any_non_unit = false;
        for (const NamedColumn& column : v.columns) {
          if (column.name.empty() || !names.insert(column.name).second) {
            fail("View '%s': column names must be unique and non-empty ('%s').", v.name.c_str(),
                 column.name.c_str());
          }
          std::vector<int> src;
          std::vector<double> cf;
          if (select_weighted(v.name, column.members, column.coeffs, src, cf))
            any_non_unit = true;
          pv.leaves.push_back(column.name);
          pv.sources.push_back(std::move(src));
          col_coeffs.push_back(std::move(cf));
        }
        if (any_non_unit)
          pv.coeffs = std::move(col_coeffs);
        break;
      }
      default:
        fail("internal: unknown view type %d", v.type);
    }
    if (v.frame) {
      // A view of one leaf has one value column, named after the view.
      const std::vector<std::string> columns =
          pv.single ? std::vector<std::string>{v.name} : pv.leaves;
      for (const std::string& column : columns) {
        if (view_frame::is_key(column, v.terminal)) {
          fail(
              "Output '%s' would have two columns named '%s', as every data frame of a view has "
              "that one. Rename yours, or return the view without a data frame.",
              v.name.c_str(), column.c_str());
        }
      }
    }
    p.views.push_back(std::move(pv));
  }
  // what the views read
  bool any_weighted = false;
  std::vector<std::vector<std::vector<int>>> sources;
  for (const PlannedView& v : p.views) {
    any_weighted = any_weighted || v.weighted;
    sources.push_back(v.sources);
  }
  std::vector<int> att_task(A);
  for (int a = 0; a < A; ++a)
    att_task[a] = p.cf.atts[a].task;
  const plan::AttachmentRetention ar = plan::retain_attachments(static_cast<int>(p.cf.tasks.size()),
                                                                att_task, sources, any_weighted);
  if (ar.changed) {
    CashflowPlan kept;
    for (int t : ar.tasks)
      kept.tasks.push_back(p.cf.tasks[t]);
    for (std::size_t i = 0; i < ar.atts.size(); ++i) {
      Attachment a = p.cf.atts[ar.atts[i]];
      a.task = ar.att_task[i];
      kept.atts.push_back(a);
    }
    p.cf = std::move(kept);
    for (std::size_t v = 0; v < p.views.size(); ++v)
      p.views[v].sources = ar.sources[v];
  }
  // the exits the outputs need
  std::vector<int> task_states;
  for (const Task& t : p.cf.tasks)
    task_states.push_back(t.state);
  const plan::ExitRetention er =
      plan::retain_exits(S, exit_source, exit_target, task_states, d.record);
  for (std::size_t e = 0; e < exits.size(); ++e)
    if (er.keep[e])
      p.exits.push_back(exits[e]);
  for (Task& t : p.cf.tasks)
    if (t.exit >= 0)
      t.exit = er.index[t.exit];
  p.incoming = er.incoming;
  p.has_point.assign(S, 0);
  for (int s : start)
    p.has_point[pos[s]] = 1;
  return p;
}

}  // namespace model
}  // namespace smkov

#endif  // SMKOV_MODEL_H
