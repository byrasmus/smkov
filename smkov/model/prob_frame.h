#ifndef SMKOV_MODEL_PROB_FRAME_H
#define SMKOV_MODEL_PROB_FRAME_H

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace smkov {
namespace prob_frame {

struct Source;
struct StateSource;

namespace detail {

inline void check_indices(const std::vector<std::size_t>& indices, std::size_t limit,
                          const char* what) {
  for (std::size_t index : indices) {
    if (index >= limit)
      fail("internal: a probability frame %s is out of range", what);
  }
}

// False for zero and for NaN.
inline bool has_probability(double value) {
  return value > 0.0 || value < 0.0;
}

// A time or duration in steps, whole where it is on the grid as the solver
// places times.
inline double in_steps(double x, double steps_per_unit) {
  const double steps = x * steps_per_unit;
  const double whole = std::nearbyint(steps);
  return std::fabs(steps - whole) <= plan::detail::snap_tolerance() ? whole : steps;
}

inline bool same_steps(double a, double b) {
  return std::fabs(a - b) <= plan::detail::snap_tolerance();
}

// The sum of two parts at one duration, a part without probability left out.
inline double combined(double a, double b) {
  if (!has_probability(b))
    return a;
  return has_probability(a) ? a + b : b;
}

// Sorted, deduplicated wanted durations in grid steps.
inline std::vector<double> prepare_wanted_durations(const std::vector<double>& durations,
                                                    double steps_per_unit) {
  std::vector<double> wanted;
  wanted.reserve(durations.size());
  for (double duration : durations)
    wanted.push_back(in_steps(duration, steps_per_unit));
  std::sort(wanted.begin(), wanted.end());
  std::vector<double> unique;
  unique.reserve(wanted.size());
  for (double steps : wanted) {
    if (unique.empty() || !same_steps(unique.back(), steps))
      unique.push_back(steps);
  }
  return unique;
}

struct PointMass {
  double value = 0.0;
  double steps = 0.0;
  double duration = 0.0;
  bool present = false;
};

struct AxisSelection {
  bool all_t = true;
  bool all_b = true;
  bool all_s = true;
  std::size_t n_t = 0;
  std::size_t n_b = 0;
  std::size_t n_s = 0;
};

template <class S>
inline AxisSelection select_axes(const S& source) {
  AxisSelection ax;
  ax.all_t = source.recordings.empty();
  ax.all_b = source.individuals_sel.empty();
  ax.all_s = source.states_sel.empty();
  ax.n_t = ax.all_t ? source.times : source.recordings.size();
  ax.n_b = ax.all_b ? source.individuals : source.individuals_sel.size();
  ax.n_s = ax.all_s ? source.states : source.states_sel.size();
  return ax;
}

}  // namespace detail
}  // namespace prob_frame
}  // namespace smkov

// Probability tables (occupancy, components, and probabilities by duration) as
// column-oriented frames: select times, states, individuals, and durations
// directly from the recorded column-major arrays in O(selected rows).
//
// For duration tables (`Source`): a row is a recording time, an individual, a
// state and a duration with a probability other than zero. Density cell k holds
// the mass at duration k / steps_per_unit, the tail the density beyond the
// cells at its duration limit, and an initial point mass sits at its starting
// duration plus the time. Parts at the same duration are added (a limit on the
// grid is also a cell's duration), so a duration occurs once. Zero
// probabilities, and the NaN a solve records after an individual's horizon,
// give no row.
//
// Times and durations are compared in steps (x * steps_per_unit, a whole number
// where x is on the grid), so a time or duration selects the same rows however
// it was computed, and a whole one is reported as steps / steps_per_unit.

namespace smkov {
namespace prob_frame {

// The recorded arrays, column-major. Parts a solve did not record stay null.
struct Source {
  std::size_t times = 0;
  std::size_t individuals = 0;
  std::size_t states = 0;
  std::size_t cells = 0;            // duration cells of `density`
  const double* time = nullptr;     // the `times` recording times
  double steps_per_unit = 0.0;      // cell k is at duration k / steps_per_unit
  const double* density = nullptr;  // times x individuals x states x cells
  const double* tail = nullptr;     // times x individuals x states
  double tail_duration = 0.0;
  // Per state, empty without point masses. A state that carries one has
  // times x individuals values in `point` and its starting durations in
  // `start`, one for all individuals or one each.
  std::vector<const double*> point;
  std::vector<const double*> start;
  std::vector<std::size_t> start_count;
  // The rows asked for: recordings (from recordings_at()), individuals, states,
  // and durations; every one where empty.
  std::vector<std::size_t> recordings;
  std::vector<std::size_t> individuals_sel;
  std::vector<std::size_t> states_sel;
  std::vector<double> durations;
};

// State-level probability array (occupancy, marginal density, or components).
struct StateSource {
  std::size_t times = 0;
  std::size_t individuals = 0;
  std::size_t states = 0;
  const double* time = nullptr;     // length `times`
  const double* values = nullptr;   // times x individuals x states, column-major
  const double* weights = nullptr;  // optional: nullptr, length 1, or length `individuals`
  std::size_t weight_count = 0;
  // Optional per-state point masses (times x individuals), empty unless components.
  std::vector<const double*> point;
  // Selected indices in order (empty = all).
  std::vector<std::size_t> recordings;
  std::vector<std::size_t> individuals_sel;
  std::vector<std::size_t> states_sel;
};

namespace detail {

inline void check(const Source& source) {
  if (source.times != 0 && source.time == nullptr)
    fail("internal: a probability frame needs its recording times");
  if ((source.density == nullptr) != (source.cells == 0))
    fail("internal: probability frame density and cell count disagree");
  if (!(source.steps_per_unit > 0.0))
    fail("internal: a probability frame needs a positive number of steps per unit");
  check_indices(source.recordings, source.times, "recording");
  check_indices(source.individuals_sel, source.individuals, "individual");
  check_indices(source.states_sel, source.states, "state");
  const std::size_t points = source.point.size();
  if ((points != 0 && points != source.states) || source.start.size() != points ||
      source.start_count.size() != points)
    fail("internal: probability frame point masses must be given per state");
  for (std::size_t s = 0; s < points; ++s) {
    if (source.point[s] == nullptr)
      continue;
    if (source.start[s] == nullptr ||
        (source.start_count[s] != 1 && source.start_count[s] != source.individuals))
      fail("internal: a probability frame needs one starting duration, or one per individual");
  }
}

inline void check_state(const StateSource& source) {
  if (source.times != 0 && source.time == nullptr)
    fail("internal: a state probability frame needs its recording times");
  if (source.times != 0 && source.individuals != 0 && source.states != 0 &&
      source.values == nullptr)
    fail("internal: a state probability frame needs its recorded values");
  if (source.weights != nullptr && source.weight_count != 1 &&
      source.weight_count != source.individuals)
    fail("internal: probability frame weights must have length 1 or individual count");
  if (!source.point.empty() && source.point.size() != source.states)
    fail("internal: probability frame point masses must be given per state");
  check_indices(source.recordings, source.times, "recording");
  check_indices(source.individuals_sel, source.individuals, "individual");
  check_indices(source.states_sel, source.states, "state");
}

inline PointMass read_point(const Source& source, std::size_t t, std::size_t b, std::size_t s) {
  PointMass out;
  if (source.point.empty() || source.point[s] == nullptr)
    return out;
  out.value = source.point[s][t + source.times * b];
  out.present = has_probability(out.value);
  if (!out.present)
    return out;
  out.duration = source.start[s][source.start_count[s] == 1 ? 0 : b] + source.time[t];
  out.steps = in_steps(out.duration, source.steps_per_unit);
  if (out.steps == std::nearbyint(out.steps))
    out.duration = out.steps / source.steps_per_unit;
  return out;
}

template <class Visit>
inline void visit_durations(const Source& source, std::size_t t, std::size_t b, std::size_t s,
                            Visit& visit) {
  const std::size_t at = t + source.times * (b + source.individuals * s);
  const std::size_t stride = source.times * source.individuals * source.states;
  const PointMass pm = read_point(source, t, b, s);
  bool pending = pm.present;
  const auto emit = [&](double steps, double duration, double value) {
    if (pending && same_steps(pm.steps, steps)) {
      value = combined(value, pm.value);
      pending = false;
    } else if (pending && pm.steps < steps) {
      visit(t, b, s, pm.duration, pm.value);
      pending = false;
    }
    if (has_probability(value))
      visit(t, b, s, duration, value);
  };
  bool tail_pending = source.tail != nullptr;
  const double tail_steps =
      tail_pending ? in_steps(source.tail_duration, source.steps_per_unit) : 0.0;
  for (std::size_t k = 0; k < source.cells; ++k) {
    const double steps = static_cast<double>(k);
    double value = source.density[at + stride * k];
    if (tail_pending && same_steps(steps, tail_steps)) {
      value = combined(value, source.tail[at]);
      tail_pending = false;
    }
    emit(steps, steps / source.steps_per_unit, value);
  }
  if (tail_pending)
    emit(tail_steps, source.tail_duration, source.tail[at]);
  if (pending)
    visit(t, b, s, pm.duration, pm.value);
}

// Selected rows of one time, individual and state in O(|wanted|) time.
// `wanted` holds sorted, deduplicated durations in grid steps.
template <class Visit>
inline void visit_selected_durations(const Source& source, const std::vector<double>& wanted,
                                     std::size_t t, std::size_t b, std::size_t s, Visit& visit) {
  const std::size_t at = t + source.times * (b + source.individuals * s);
  const std::size_t stride = source.times * source.individuals * source.states;
  const PointMass pm = read_point(source, t, b, s);
  const bool has_tail = source.tail != nullptr;
  const double tail_steps = has_tail ? in_steps(source.tail_duration, source.steps_per_unit) : 0.0;
  for (double steps : wanted) {
    double value = 0.0;
    double duration = 0.0;
    bool have_duration = false;
    const double whole = std::nearbyint(steps);
    if (steps == whole && whole >= 0.0 && whole < static_cast<double>(source.cells)) {
      value = source.density[at + stride * static_cast<std::size_t>(whole)];
      duration = whole / source.steps_per_unit;
      have_duration = true;
    }
    if (has_tail && same_steps(tail_steps, steps)) {
      value = combined(value, source.tail[at]);
      if (!have_duration) {
        duration = source.tail_duration;
        have_duration = true;
      }
    }
    if (pm.present && same_steps(pm.steps, steps)) {
      value = combined(value, pm.value);
      if (!have_duration)
        duration = pm.duration;
    }
    if (has_probability(value))
      visit(t, b, s, duration, value);
  }
}

}  // namespace detail

// Recording grid scale inferred from recording times when steps_per_unit is not stored.
inline double infer_steps_per_unit(const double* time, std::size_t times) {
  if (time != nullptr && times > 1 && time[1] > time[0])
    return 1.0 / (time[1] - time[0]);
  return 1.0;
}

// A recording time as the table reports it: whole steps over steps_per_unit.
inline double grid_time(double time, double steps_per_unit) {
  const double steps = detail::in_steps(time, steps_per_unit);
  return steps == std::nearbyint(steps) ? steps / steps_per_unit : time;
}

// The recordings at the times in `wanted`, in recording order and each once;
// every recording when `count` is 0. `time` holds the increasing recording
// times. A time without a recording is an error.
inline std::vector<std::size_t> recordings_at(const double* time, std::size_t times,
                                              const double* wanted, std::size_t count,
                                              double steps_per_unit) {
  if (time == nullptr || times == 0 || (count != 0 && wanted == nullptr) || !(steps_per_unit > 0.0))
    fail("internal: selecting recordings needs the recording times and the steps per unit");
  std::vector<char> selected(times, count == 0 ? 1 : 0);
  for (std::size_t i = 0; i < count; ++i) {
    const double steps = detail::in_steps(wanted[i], steps_per_unit);
    const auto before = [&](double recorded, double value) {
      const double at = detail::in_steps(recorded, steps_per_unit);
      return at < value && !detail::same_steps(at, value);
    };
    const double* found = std::lower_bound(time, time + times, steps, before);
    if (found == time + times ||
        !detail::same_steps(detail::in_steps(*found, steps_per_unit), steps)) {
      fail(
          "`time` %g is not a recording time of this solve, which records every %g from 0 to %g. "
          "Use a recording time, or a shorter `record_interval`.",
          wanted[i], times > 1 ? time[1] - time[0] : 0.0, time[times - 1]);
    }
    selected[static_cast<std::size_t>(found - time)] = 1;
  }
  std::vector<std::size_t> out;
  for (std::size_t r = 0; r < times; ++r) {
    if (selected[r])
      out.push_back(r);
  }
  return out;
}

// Calls `visit(time_index, individual, state, duration, probability)` for each
// row in order, and `poll()` before each individual.
template <class Visit, class Poll>
inline void for_each_row(const Source& source, Visit&& visit, Poll&& poll) {
  detail::check(source);
  const std::vector<double> wanted =
      source.durations.empty()
          ? std::vector<double>()
          : detail::prepare_wanted_durations(source.durations, source.steps_per_unit);
  const detail::AxisSelection ax = detail::select_axes(source);
  for (std::size_t ib = 0; ib < ax.n_b; ++ib) {
    poll();
    const std::size_t b = ax.all_b ? ib : source.individuals_sel[ib];
    for (std::size_t it = 0; it < ax.n_t; ++it) {
      const std::size_t t = ax.all_t ? it : source.recordings[it];
      for (std::size_t is = 0; is < ax.n_s; ++is) {
        const std::size_t s = ax.all_s ? is : source.states_sel[is];
        if (wanted.empty())
          detail::visit_durations(source, t, b, s, visit);
        else
          detail::visit_selected_durations(source, wanted, t, b, s, visit);
      }
    }
  }
}

// The rows of a duration table, checked against `max_rows`.
template <class Poll>
inline std::size_t count_rows(const Source& source, std::size_t max_rows, Poll&& poll) {
  std::size_t rows = 0;
  for_each_row(
      source, [&rows](std::size_t, std::size_t, std::size_t, double, double) { ++rows; }, poll);
  if (rows > max_rows) {
    fail(
        "A table of probabilities by duration would have %.0f rows, more than a column can hold; "
        "use a longer record_interval, duration limits or fewer individuals.",
        static_cast<double>(rows));
  }
  return rows;
}

// Exact row count of a state-level probability frame, checked against `max_rows`.
inline std::size_t state_rows(const StateSource& source, bool portfolio, std::size_t max_rows) {
  detail::check_state(source);
  const detail::AxisSelection ax = detail::select_axes(source);
  constexpr const char* kMessage =
      "A probability table has more rows than a column can hold; select fewer rows.";
  const auto rows = smkov::detail::checked_size_product(ax.n_t, ax.n_s, max_rows, kMessage);
  return portfolio ? rows : smkov::detail::checked_size_product(rows, ax.n_b, max_rows, kMessage);
}

// Write a per-individual state probability frame (occupancy, marginal density,
// or components) in (state, individual, time) order: stride-1 along time.
// Callers may pass `threads > 1` only when `write_id` and `write_state` are
// thread-safe for disjoint `row` indices.
template <class WriteId, class WriteState>
inline void fill_state_frame(const StateSource& source, WriteId&& write_id,
                             WriteState&& write_state, double* time_out, double* value_out,
                             double* point_out = nullptr, int threads = 1) {
  detail::check_state(source);
  const detail::AxisSelection ax = detail::select_axes(source);
  const bool has_point = point_out != nullptr && !source.point.empty();
  const bool weighted = source.weights != nullptr;
  const std::size_t total_pairs = ax.n_s * ax.n_b;
  const std::size_t total_rows = total_pairs * ax.n_t;
  const int team = threading::memory_team(threads, total_rows);
  threading::for_static(team, total_pairs, [&](int, std::size_t p_beg, std::size_t p_end) {
    for (std::size_t pair = p_beg; pair < p_end; ++pair) {
      const std::size_t is = pair / ax.n_b;
      const std::size_t ib = pair % ax.n_b;
      const std::size_t s = ax.all_s ? is : source.states_sel[is];
      const std::size_t b = ax.all_b ? ib : source.individuals_sel[ib];
      const double* col = source.values + source.times * (source.individuals * s + b);
      const double* point_state = has_point ? source.point[s] : nullptr;
      const double w = weighted ? source.weights[source.weight_count == 1 ? 0 : b] : 1.0;
      const std::size_t row = pair * ax.n_t;
      if (ax.all_t) {
        std::memcpy(time_out + row, source.time, ax.n_t * sizeof(double));
        if (!weighted) {
          std::memcpy(value_out + row, col, ax.n_t * sizeof(double));
        } else {
          for (std::size_t t = 0; t < ax.n_t; ++t)
            value_out[row + t] = col[t] * w;
        }
        if (point_out != nullptr) {
          if (point_state != nullptr) {
            const double* pcol = point_state + source.times * b;
            if (!weighted) {
              std::memcpy(point_out + row, pcol, ax.n_t * sizeof(double));
            } else {
              for (std::size_t t = 0; t < ax.n_t; ++t)
                point_out[row + t] = pcol[t] * w;
            }
          } else {
            for (std::size_t t = 0; t < ax.n_t; ++t)
              point_out[row + t] = std::isnan(col[t]) ? col[t] : 0.0;
          }
        }
        for (std::size_t t = 0; t < ax.n_t; ++t) {
          write_id(row + t, b);
          write_state(row + t, s);
        }
      } else {
        const double* pcol = point_state != nullptr ? point_state + source.times * b : nullptr;
        for (std::size_t it = 0; it < ax.n_t; ++it) {
          const std::size_t t = source.recordings[it];
          const double v = col[t];
          time_out[row + it] = source.time[t];
          value_out[row + it] = weighted ? v * w : v;
          if (point_out != nullptr) {
            point_out[row + it] =
                pcol != nullptr ? (weighted ? pcol[t] * w : pcol[t]) : (std::isnan(v) ? v : 0.0);
          }
          write_id(row + it, b);
          write_state(row + it, s);
        }
      }
    }
  });
}

// Write a portfolio-summed state probability frame in (state, time) order,
// treating NaN entries (past individual horizons) as zero. Numeric summation
// runs in parallel across states while `write_state` runs on the calling thread.
template <class WriteState>
inline void fill_portfolio_state_frame(const StateSource& source, WriteState&& write_state,
                                       double* time_out, double* expected_out,
                                       int threads = threading::max_threads()) {
  detail::check_state(source);
  const detail::AxisSelection ax = detail::select_axes(source);
  const bool scalar_w = source.weights != nullptr && source.weight_count == 1;
  const bool per_ind_w = source.weights != nullptr && source.weight_count > 1;
  const double w0 = scalar_w ? source.weights[0] : 1.0;
  for (std::size_t is = 0; is < ax.n_s; ++is) {
    const std::size_t s = ax.all_s ? is : source.states_sel[is];
    const std::size_t base = is * ax.n_t;
    for (std::size_t it = 0; it < ax.n_t; ++it) {
      const std::size_t t = ax.all_t ? it : source.recordings[it];
      time_out[base + it] = source.time[t];
      write_state(base + it, s);
    }
  }
  const std::size_t total_ops = ax.n_s * ax.n_b * ax.n_t;
  const int team = (threads > 1 && ax.n_s >= 2u && total_ops >= threading::kParallelMinValues)
                       ? std::min<int>(threads, static_cast<int>(ax.n_s))
                       : 1;
  threading::for_static(team, ax.n_s, [&](int, std::size_t s_beg, std::size_t s_end) {
    for (std::size_t is = s_beg; is < s_end; ++is) {
      const std::size_t s = ax.all_s ? is : source.states_sel[is];
      const double* state_base = source.values + source.times * source.individuals * s;
      double* dst = expected_out + is * ax.n_t;
      std::fill(dst, dst + ax.n_t, 0.0);
      const auto accum = [&](const double* col, double scale, bool weighted) {
        if (ax.all_t) {
          for (std::size_t t = 0; t < ax.n_t; ++t) {
            const double v = col[t];
            if (!std::isnan(v))
              dst[t] += weighted ? scale * v : v;
          }
        } else {
          for (std::size_t it = 0; it < ax.n_t; ++it) {
            const double v = col[source.recordings[it]];
            if (!std::isnan(v))
              dst[it] += weighted ? scale * v : v;
          }
        }
      };
      if (!per_ind_w) {
        for (std::size_t ib = 0; ib < ax.n_b; ++ib)
          accum(state_base + source.times * (ax.all_b ? ib : source.individuals_sel[ib]), 1.0,
                false);
        if (scalar_w) {
          for (std::size_t it = 0; it < ax.n_t; ++it)
            dst[it] *= w0;
        }
      } else {
        for (std::size_t ib = 0; ib < ax.n_b; ++ib) {
          const std::size_t b = ax.all_b ? ib : source.individuals_sel[ib];
          accum(state_base + source.times * b, source.weights[b], true);
        }
      }
    }
  });
}

}  // namespace prob_frame
}  // namespace smkov

#endif  // SMKOV_MODEL_PROB_FRAME_H
