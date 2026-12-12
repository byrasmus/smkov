// smkov plan: the language-neutral planning between a model description and
// a Solver.
//
// A binding parses its model (states, transitions, intensities, cashflows,
// views) in its own language. What follows from that description by
// arithmetic and graph search alone lives here, so that every binding gets
// the same grid, the same event steps and the same pruning:
//
//   * the time and duration grid of the scheme (make_grid());
//   * scheduled and duration events placed on that grid (scheduled_steps(),
//     duration_targets(), duration_triggers());
//   * which probability records a requested output needs (record_mask());
//   * the states reachable from the initial ones (reachable(), reduce());
//   * the exits, tasks and attachments a requested output depends on
//     (retain_exits(), retain_attachments()) and the attachments behind each
//     view (group_by(), select_in()).
//
// The grid and the event steps reproduce the arithmetic of the R package's
// former R code to the last bit (every product rounded before it is used),
// so results do not depend on the binding. Indices are zero-based. Invalid
// input throws smkov::error. No language runtime is included.

#ifndef SMKOV_MODEL_PLAN_H
#define SMKOV_MODEL_PLAN_H

#include <smkov/base/error.h>
#include <smkov/model/cashflow_kind.h>
#include <smkov/model/grid.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace smkov {
namespace plan {

// Axis IDs are batch, time, duration in canonical order. The last supplied
// axis varies fastest. Scalar factors broadcast over every axis.
inline std::array<long, 3> factor_strides(std::size_t values, const std::array<int, 3>& axes,
                                          std::size_t count,
                                          const std::array<std::size_t, 3>& sizes) {
  std::array<long, 3> strides{};
  if (values <= 1) {
    return strides;
  }
  if (count > axes.size()) {
    fail("internal: too many factor axes");
  }
  std::size_t span = 1;
  for (std::size_t i = count; i > 0; --i) {
    const int axis = axes[i - 1];
    if (axis < 0 || axis >= static_cast<int>(sizes.size()) || strides[axis] != 0) {
      fail("internal: invalid or repeated factor axis");
    }
    const auto size = sizes[axis];
    if (size == 0 || span > values / size ||
        span > static_cast<std::size_t>(std::numeric_limits<long>::max())) {
      fail("internal: factor dimensions exceed the available values or stride range");
    }
    strides[axis] = static_cast<long>(span);
    span *= size;
  }
  if (span != values) {
    fail("internal: a factor has more values than its dimensions");
  }
  return strides;
}

}  // namespace plan
}  // namespace smkov

namespace smkov {
namespace plan {

template <class Value>
struct InitialMassColumn {
  Value* values = nullptr;
  std::size_t length = 0;
};

inline void validate_initial_indices(const int* indices, std::size_t individuals, int states) {
  if (indices == nullptr || individuals == 0 || states < 1 ||
      !std::all_of(indices, indices + individuals,
                   [states](int index) { return index >= 0 && index < states; })) {
    fail("Invalid per-individual starting state. Check the initial distribution.");
  }
}

// Solver setup uses one column at a time from the validated zero-based indices.
inline void write_indexed_initial_mass(const int* indices, std::size_t individuals, int state,
                                       double* output) {
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    output[individual] = static_cast<double>(indices[individual] == state);
  }
}

// A scalar input broadcasts over individuals. An all-zero row retains zero
// mass. Each output column has a distinct caller-owned buffer.
inline void normalise_initial_masses(const std::vector<InitialMassColumn<const double>>& masses,
                                     const std::vector<InitialMassColumn<double>>& output,
                                     std::size_t individuals) {
  if (masses.empty() || output.size() != masses.size() || individuals == 0) {
    fail("internal: invalid initial-mass dimensions");
  }
  for (std::size_t state = 0; state < masses.size(); ++state) {
    const auto& mass = masses[state];
    if (mass.values == nullptr || (mass.length != 1 && mass.length != individuals) ||
        output[state].values == nullptr || output[state].length != individuals) {
      fail("internal: invalid initial-mass column");
    }
    const auto valid = [](double value) { return std::isfinite(value) && value >= 0; };
    if (!std::all_of(mass.values, mass.values + mass.length, valid)) {
      fail("internal: initial masses must be finite and non-negative");
    }
  }
  for (std::size_t individual = 0; individual < individuals; ++individual) {
    const auto value_at = [individual](const InitialMassColumn<const double>& column) {
      return column.values[column.length == 1 ? 0 : individual];
    };
    long double total = 0.0L;
    for (const auto& column : masses) {
      total += value_at(column);
    }
    if (total <= std::numeric_limits<double>::max()) {
      const double denominator = static_cast<double>(total);
      const double divisor = denominator == 0.0 ? 1.0 : denominator;
      for (std::size_t state = 0; state < masses.size(); ++state) {
        output[state].values[individual] = value_at(masses[state]) / divisor;
      }
      continue;
    }

    // Scaling before summing keeps the total finite even on targets where
    // long double has the same range as double.
    double maximum = 0.0;
    for (const auto& column : masses) {
      maximum = std::max(maximum, value_at(column));
    }
    total = 0.0L;
    for (const auto& column : masses) {
      total += static_cast<long double>(value_at(column)) / maximum;
    }
    for (std::size_t state = 0; state < masses.size(); ++state) {
      const auto scaled = static_cast<long double>(value_at(masses[state])) / maximum;
      output[state].values[individual] = static_cast<double>(scaled / total);
    }
  }
}

}  // namespace plan
}  // namespace smkov

namespace smkov::detail {

// Both providers supply valid indices into the initially clear mask.
template <class Mask, class Seed, class VisitTargets>
inline void mark_reachable(Mask& seen, const Seed& seed, const VisitTargets& visit_targets) {
  std::vector<int> queue;
  const auto mark = [&](int state) {
    if (!seen[state]) {
      seen[state] = true;
      queue.push_back(state);
    }
  };
  seed(mark);
  for (std::size_t position = 0; position < queue.size(); ++position) {
    visit_targets(queue[position], mark);
  }
}

}  // namespace smkov::detail

namespace smkov {
namespace plan {

// ---- probability records ---------------------------------------------------------

// The probability outputs a binding can request.
enum Output {
  OUTPUT_STATE = 0,             // occupancy per state
  OUTPUT_DENSITY_MARGINAL = 1,  // density mass per state, tail included
  OUTPUT_DENSITY = 2,           // density per state and regular cell
  OUTPUT_POINT_MASS = 3,        // initial point masses
  OUTPUT_COMPONENTS = 4,        // density marginal and point masses
  OUTPUT_TAIL = 5,              // tail mass
  OUTPUT_FULL = 6               // density, point masses and, under a limit, the tail
};

// The record types of smkov::probability() and ModelSpec::rec_out.
enum Record {
  RECORD_STATE = 0,             // occupancy per state
  RECORD_DENSITY_MARGINAL = 1,  // density mass per state, tail included
  RECORD_POINT = 2,             // point values
  RECORD_TAIL = 3,              // tail mass
  RECORD_DENSITY = 4            // density per state and regular cell
};
inline constexpr int kRecordCount = 5;

// The record types an output needs, as the bit mask of ModelSpec::rec_mask.
// `limit`: a probability duration limit was given.
inline int record_mask(int output, bool limit) {
  switch (output) {
    case OUTPUT_STATE:
      return 1 << RECORD_STATE;
    case OUTPUT_DENSITY_MARGINAL:
      return 1 << RECORD_DENSITY_MARGINAL;
    case OUTPUT_DENSITY:
      return 1 << RECORD_DENSITY;
    case OUTPUT_POINT_MASS:
      return 1 << RECORD_POINT;
    case OUTPUT_COMPONENTS:
      return (1 << RECORD_DENSITY_MARGINAL) | (1 << RECORD_POINT);
    case OUTPUT_TAIL:
      return 1 << RECORD_TAIL;
    case OUTPUT_FULL:
      return (1 << RECORD_DENSITY) | (1 << RECORD_POINT) | (limit ? 1 << RECORD_TAIL : 0);
    default:
      fail("internal: unknown probability output %d", output);
  }
}

// Whether an output keeps every density cell (ModelSpec::need_density).
inline bool needs_density(int output) {
  if (output < OUTPUT_STATE || output > OUTPUT_FULL)
    fail("internal: unknown probability output %d", output);
  return output == OUTPUT_DENSITY || output == OUTPUT_TAIL || output == OUTPUT_FULL;
}

// The values the record types in `mask` (record_mask()) return over `times`
// recorded times: a time x individual x state array per occupancy, density
// marginal and tail record (the tail returns its mass and its duration), the
// initial point masses per point state, and the density per regular cell.
// Counted in double precision so a preflight estimate cannot overflow.
inline double record_values(int mask, double times, double individuals, int states, int points,
                            int duration_cells) {
  if (!(times >= 0) || !(individuals >= 0) || states < 0 || points < 0 || duration_cells < 0)
    fail("internal: negative probability record size");
  const double state_values = times * individuals * states;
  double values = 0.0;
  if (mask & (1 << RECORD_STATE))
    values += state_values;
  if (mask & (1 << RECORD_DENSITY_MARGINAL))
    values += state_values;
  if (mask & (1 << RECORD_POINT))
    values += times * individuals * points;
  if (mask & (1 << RECORD_TAIL))
    values += 2.0 * state_values;
  if (mask & (1 << RECORD_DENSITY))
    values += state_values * duration_cells;
  return values;
}

// ---- the state graph ---------------------------------------------------------------

namespace detail {

using StateGraph = std::vector<std::vector<int>>;

inline StateGraph make_state_graph(int state_count, const std::vector<int>& from,
                                   const std::vector<int>& to) {
  if (state_count < 0)
    fail("internal: negative state count");
  if (from.size() != to.size())
    fail("internal: transition sources and targets differ in length");
  StateGraph graph(state_count);
  for (std::size_t i = 0; i < from.size(); ++i) {
    check_index(from[i], state_count, "transition source");
    check_index(to[i], state_count, "transition target");
    graph[from[i]].push_back(to[i]);
  }
  return graph;
}

inline std::vector<char> reachable_states(const StateGraph& graph, const int* start,
                                          std::size_t start_count) {
  const int state_count = static_cast<int>(graph.size());
  std::vector<char> seen(state_count, 0);
  const auto seed = [&](const auto& mark) {
    for (std::size_t i = 0; i < start_count; ++i) {
      const int state = start[i];
      check_index(state, state_count, "start state");
      mark(state);
    }
  };
  const auto visit_targets = [&](int state, const auto& mark) {
    for (int target : graph[state])
      mark(target);
  };
  smkov::detail::mark_reachable(seen, seed, visit_targets);
  return seen;
}

inline std::vector<int> ordered_states(const std::vector<char>& seen,
                                       const std::vector<int>& start) {
  const int state_count = static_cast<int>(seen.size());
  std::vector<char> initial(state_count, 0);
  for (int state : start)
    initial[state] = 1;
  std::vector<int> states;
  for (int state = 0; state < state_count; ++state)
    if (initial[state])
      states.push_back(state);
  for (int state = 0; state < state_count; ++state)
    if (seen[state] && !initial[state])
      states.push_back(state);
  return states;
}

}  // namespace detail

// States reachable from `start` along transitions from[i] -> to[i] (S states).
inline std::vector<char> reachable(int S, const std::vector<int>& from, const std::vector<int>& to,
                                   const std::vector<int>& start) {
  return detail::reachable_states(detail::make_state_graph(S, from, to), start.data(),
                                  start.size());
}

// A model reduced to what initial states in `start` can reach: the states
// (those in `start` first, then the others, each in state order) and the
// transitions leaving them, in their original order.
struct Reduction {
  std::vector<int> states;
  std::vector<int> transitions;
};

inline Reduction reduce(int S, const std::vector<int>& from, const std::vector<int>& to,
                        const std::vector<int>& start) {
  const std::vector<char> seen = reachable(S, from, to, start);
  Reduction r;
  r.states = detail::ordered_states(seen, start);
  for (std::size_t i = 0; i < from.size(); ++i)
    if (seen[from[i]])
      r.transitions.push_back(static_cast<int>(i));
  return r;
}

// Which exits a solve needs. Exit i leaves source[i] for target[i]. Without
// recorded probabilities, only states that pay (task_states) and the states
// that can lead into them matter, and every exit of such a state is kept,
// competing exits into states that pay nothing included. keep[i] says whether
// exit i is kept, index[i] is its number among the kept exits (-1 if
// dropped), and incoming[s] whether a kept exit leads into state s.
struct ExitRetention {
  std::vector<char> keep;
  std::vector<char> incoming;
  std::vector<int> index;
};

inline ExitRetention retain_exits(int S, const std::vector<int>& source,
                                  const std::vector<int>& target,
                                  const std::vector<int>& task_states, bool record) {
  if (source.size() != target.size())
    fail("internal: exit sources and targets differ in length");
  const std::size_t E = source.size();
  ExitRetention r;
  r.keep.assign(E, 1);
  if (!record && E > 0) {
    // Reverse reachability from the paying states.
    const std::vector<char> live = reachable(S, target, source, task_states);
    for (std::size_t i = 0; i < E; ++i)
      r.keep[i] = live[source[i]];
  }
  r.index.assign(E, -1);
  r.incoming.assign(S, 0);
  int next = 0;
  for (std::size_t i = 0; i < E; ++i) {
    detail::check_index(source[i], S, "exit source");
    detail::check_index(target[i], S, "exit target");
    if (!r.keep[i])
      continue;
    r.index[i] = next++;
    r.incoming[target[i]] = 1;
  }
  return r;
}

// Which attachments and tasks the views read. att_task[a] is the task of
// attachment a; sources[v][j] lists the attachments summed into leaf j of
// view v. When some attachment is unread, the result keeps only the read
// ones (`atts`, ascending) and the tasks they use (`tasks`, ascending), with
// att_task and sources renumbered. A weighted view with no attachment at all
// keeps everything: its weight is still evaluated, so that an infinite
// weight times a zero amount is still reported. `changed` is false when
// everything is kept; the other fields are then the identity.
struct AttachmentRetention {
  bool changed = false;
  std::vector<int> atts;
  std::vector<int> tasks;
  std::vector<int> att_task;
  std::vector<std::vector<std::vector<int>>> sources;
};

inline AttachmentRetention retain_attachments(
    int n_tasks, const std::vector<int>& att_task,
    const std::vector<std::vector<std::vector<int>>>& sources, bool any_weighted) {
  const int A = static_cast<int>(att_task.size());
  for (int t : att_task)
    detail::check_index(t, n_tasks, "attachment task");
  std::vector<char> read(A, 0);
  int n_read = 0;
  for (const auto& view : sources) {
    for (const auto& leaf : view) {
      for (int a : leaf) {
        detail::check_index(a, A, "view source");
        if (!read[a]) {
          read[a] = 1;
          ++n_read;
        }
      }
    }
  }
  AttachmentRetention r;
  r.sources = sources;
  r.att_task = att_task;
  r.changed = n_read < A && (n_read > 0 || !any_weighted);
  if (!r.changed) {
    for (int a = 0; a < A; ++a)
      r.atts.push_back(a);
    for (int t = 0; t < n_tasks; ++t)
      r.tasks.push_back(t);
    return r;
  }
  std::vector<int> att_index(A, -1);
  for (int a = 0; a < A; ++a) {
    if (!read[a])
      continue;
    att_index[a] = static_cast<int>(r.atts.size());
    r.atts.push_back(a);
  }
  std::vector<char> task_used(n_tasks, 0);
  for (int a : r.atts)
    task_used[att_task[a]] = 1;
  std::vector<int> task_index(n_tasks, -1);
  for (int t = 0; t < n_tasks; ++t) {
    if (!task_used[t])
      continue;
    task_index[t] = static_cast<int>(r.tasks.size());
    r.tasks.push_back(t);
  }
  r.att_task.clear();
  for (int a : r.atts)
    r.att_task.push_back(task_index[att_task[a]]);
  for (auto& view : r.sources) {
    for (auto& leaf : view) {
      for (int& a : leaf)
        a = att_index[a];
    }
  }
  return r;
}

// The positions i with key[i] == l, for each level l in 0 .. levels - 1.
inline std::vector<std::vector<int>> group_by(const std::vector<int>& key, int levels) {
  std::vector<std::vector<int>> out(levels < 0 ? 0 : levels);
  for (std::size_t i = 0; i < key.size(); ++i) {
    detail::check_index(key[i], levels, "group key");
    out[key[i]].push_back(static_cast<int>(i));
  }
  return out;
}

// The positions i whose key[i] is marked in `members`.
inline std::vector<int> select_in(const std::vector<int>& key, const std::vector<char>& members) {
  std::vector<int> out;
  const int levels = static_cast<int>(members.size());
  for (std::size_t i = 0; i < key.size(); ++i) {
    detail::check_index(key[i], levels, "group key");
    if (members[key[i]])
      out.push_back(static_cast<int>(i));
  }
  return out;
}

}  // namespace plan
}  // namespace smkov

#endif  // SMKOV_MODEL_PLAN_H
