// Time and duration grids and placement of scheduled events.

#ifndef SMKOV_DETAIL_PLAN_GRID_H
#define SMKOV_DETAIL_PLAN_GRID_H

#include <smkov/base/error.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace smkov {
namespace plan {

namespace detail {

// A product or quotient rounded to double before it is used. A compiler may
// contract a * b + c into one fused multiply-add (GCC does so across
// statements wherever the target has FMA); that changes the last bit, and
// snapping a value to a step turns a last bit into a whole step. The empty
// asm makes the value opaque, so it cannot be fused into what follows.
inline double rounded(double x) {
#if defined(__GNUC__) || defined(__clang__)
  __asm__ volatile("" : "+m"(x));
#endif
  return x;
}

inline double nan() {
  return std::numeric_limits<double>::quiet_NaN();
}

// sqrt(DBL_EPSILON), exactly.
inline double snap_tolerance() {
  return std::ldexp(1.0, -26);
}

inline void check_count(std::size_t n, std::size_t B, const char* what) {
  if (n != 1 && n != B) {
    fail("internal: %s must have length 1 or %.0f, not %.0f", what, static_cast<double>(B),
         static_cast<double>(n));
  }
}

inline void check_index(int i, int n, const char* what) {
  if (i < 0 || i >= n)
    fail("internal: %s index %d out of range [0, %d)", what, i, n);
}

}  // namespace detail

// ---- the grid ---------------------------------------------------------------

// An optional duration limit.
struct Limit {
  bool set = false;
  double value = 0;
};

struct GridInput {
  int horizon = 0;         // time units (used when steps <= 0)
  int steps_per_unit = 0;  // steps per unit of time
  int record_every = 1;    // steps between recorded probabilities
  Limit probability;       // durations at or above it share one tail cell
  Limit intensity;         // intensities see durations clipped at it
  Limit payment;           // payments see durations clipped at it
  int steps = 0;  // optional explicit total step count (overrides horizon * steps_per_unit)
  bool allow_partial_record = false;  // allow N not divisible by record_every
};

// The grid of the scheme: N steps of h; step n runs over [n h, (n + 1) h)
// with left time t_left[n] and mid time t_mid[n]. Duration cells 0 .. Kr - 1
// are regular, with left duration k h and mid duration (k + 1/2) h; under a
// probability limit P with Kr < N a tail cell (index Wt - 1) holds the mass
// with duration at least P and is evaluated at P. d_mid_haz, d_mid_pay and
// d_left_pay are the cells' durations clipped at the intensity and payment
// limits; d_inflow is the duration at which mass entering within a step is
// paid.
struct Grid {
  int N = 0;
  int Kr = 0;
  int Wt = 0;
  int record_every = 1;
  double h = 0;
  bool has_tail = false;
  Limit probability;
  Limit intensity;
  Limit payment;
  std::vector<double> t_left;
  std::vector<double> t_mid;
  std::vector<double> d_mid_haz;
  std::vector<double> d_mid_pay;
  std::vector<double> d_left_pay;
  double d_inflow = 0;
};

// Number of recording intervals covering `n_steps` steps when recording every
// `record_every` steps, computed without adding two values near INT_MAX.
inline int recording_intervals(int n_steps, int record_every) {
  if (n_steps < 0)
    fail("internal: negative step count");
  if (record_every <= 0)
    fail("`record_every` must be a positive integer.");
  if (n_steps == 0)
    return 0;
  return (n_steps - 1) / record_every + 1;
}

// Regular duration cells `Kr` for a grid of `max_steps` steps at
// `steps_per_unit` under an optional probability duration limit.
inline int probability_regular_cells(int max_steps, int steps_per_unit, const Limit& probability) {
  if (max_steps <= 0)
    fail("internal: step count must be positive");
  if (steps_per_unit <= 0)
    fail("`steps_per_unit` must be a positive integer.");
  if (probability.set && !(std::isfinite(probability.value) && probability.value >= 0.0)) {
    fail("`probability_duration_limit` must be a finite non-negative number.");
  }
  const double P = probability.value;
  if (!probability.set || P >= static_cast<double>(max_steps) / steps_per_unit) {
    return max_steps;
  }
  double scaled = detail::rounded(P * steps_per_unit);
  const double nearest = std::nearbyint(scaled);
  if (std::fabs(scaled - nearest) <= 1e-10) {
    scaled = nearest;
  }
  return std::min(max_steps, static_cast<int>(std::floor(scaled)) + 1);
}

// Portfolio planner cap on regular duration cells: 0 when no active
// probability duration limit shrinks below `max_steps`, else `Kr`.
inline int portfolio_max_kr(int max_steps, int steps_per_unit, const Limit& probability) {
  const int kr = probability_regular_cells(max_steps, steps_per_unit, probability);
  return kr >= max_steps ? 0 : kr;
}

// Convert a positive `record_interval` (in model time units) into an exact
// positive integer number of steps, using the shared 1e-8 tolerance.
inline int resolve_record_every(int steps_per_unit, double record_interval) {
  if (steps_per_unit <= 0)
    fail("`steps_per_unit` must be a positive integer.");
  if (!std::isfinite(record_interval) || record_interval <= 0.0) {
    fail("`record_interval` must be a single positive number of time units.");
  }
  const double steps = record_interval * static_cast<double>(steps_per_unit);
  const double every = std::round(steps);
  if (every > static_cast<double>(std::numeric_limits<int>::max())) {
    fail("`record_interval` spans too many steps. Reduce it or `steps_per_unit`.");
  }
  if (every < 1.0 || std::fabs(steps - every) > 1e-8 * std::max(1.0, steps)) {
    fail(
        "`record_interval` (%g) must be a whole number of steps of 1/%d; "
        "for example %g or 1.",
        record_interval, steps_per_unit, 1.0 / static_cast<double>(steps_per_unit));
  }
  return static_cast<int>(every);
}

// Convert positive finite per-individual (or scalar) horizons into integer
// step counts using the shared 1e-8 tolerance, returning one count per individual.
inline std::vector<int> resolve_horizons(const double* horizons, std::size_t len,
                                         int steps_per_unit, std::size_t n) {
  if (n == 0) {
    fail("internal: horizon resolution needs at least one individual");
  }
  if (steps_per_unit <= 0) {
    fail("`steps_per_unit` must be a positive integer.");
  }
  if (horizons == nullptr || len == 0u || (len != 1u && len != n)) {
    fail("`horizon` must have length 1 or %.0f (one per individual).", static_cast<double>(n));
  }
  const double spu = static_cast<double>(steps_per_unit);
  const double max_int = static_cast<double>(std::numeric_limits<int>::max());
  std::vector<int> out(n);
  for (std::size_t i = 0; i < len; ++i) {
    const double h = horizons[i];
    if (!std::isfinite(h)) {
      fail("`horizon` must be a positive finite number or numeric vector without NA.");
    }
    if (h <= 0.0) {
      fail("Every value in `horizon` must be strictly positive.");
    }
    const double raw_steps = h * spu;
    const double rounded = std::round(raw_steps);
    if (rounded > max_int) {
      fail("`horizon`[%.0f] spans too many steps. Reduce it or `steps_per_unit`.",
           static_cast<double>(i + 1u));
    }
    if (rounded < 1.0 || std::fabs(raw_steps - rounded) > 1e-8 * std::max(1.0, raw_steps)) {
      fail("`horizon`[%.0f] (%g) must be a whole positive number of steps of 1/%d.",
           static_cast<double>(i + 1u), h, steps_per_unit);
    }
    out[i] = static_cast<int>(rounded);
  }
  if (len == 1u && n > 1u) {
    std::fill(out.begin() + 1, out.end(), out[0]);
  }
  return out;
}

namespace detail {

template <bool Materialize>
inline Grid create_grid(const GridInput& in) {
  using detail::rounded;
  if (in.steps_per_unit <= 0)
    fail("`steps_per_unit` must be a positive integer.");
  if (in.record_every <= 0)
    fail("`record_every` must be a positive integer.");
  std::int64_t steps = 0;
  if (in.steps > 0) {
    steps = in.steps;
  } else {
    if (in.horizon <= 0)
      fail("`horizon` must be a positive integer.");
    steps = static_cast<std::int64_t>(in.horizon) * in.steps_per_unit;
  }
  if (steps > std::numeric_limits<int>::max()) {
    fail("`horizon` * `steps_per_unit` is %lld, more steps than the solver can index.",
         static_cast<long long>(steps));
  }
  const auto check_limit = [](const Limit& l, const char* what) {
    if (l.set && !(std::isfinite(l.value) && l.value >= 0)) {
      fail("%s must be a finite non-negative number.", what);
    }
  };
  check_limit(in.probability, "`probability_duration_limit`");
  check_limit(in.intensity, "`intensity_duration_limit`");
  check_limit(in.payment, "`payment_duration_limit`");

  Grid g;
  g.N = static_cast<int>(steps);
  if (!in.allow_partial_record && g.N % in.record_every != 0)
    fail("`record_every` must divide horizon * steps_per_unit.");
  g.record_every = in.record_every;
  g.probability = in.probability;
  g.intensity = in.intensity;
  g.payment = in.payment;
  g.h = 1.0 / in.steps_per_unit;

  const double P = in.probability.value;
  g.Kr = probability_regular_cells(g.N, in.steps_per_unit, in.probability);
  g.has_tail = in.probability.set && g.Kr < g.N;
  g.Wt = g.Kr + (g.has_tail ? 1 : 0);

  if constexpr (!Materialize) {
    const double half = 0.5 * g.h;
    g.d_inflow = in.payment.set ? std::min(half, in.payment.value) : half;
    return g;
  }

  // Grid points 0, by, 2 by, ..., horizon with by = horizon / N (the end
  // point exactly), as R's seq(0, horizon, length.out = N + 1) gives them.
  const double total_horizon = (in.steps > 0) ? (static_cast<double>(g.N) / in.steps_per_unit)
                                              : static_cast<double>(in.horizon);
  const double by = total_horizon / g.N;
  const auto point = [&](int i) {
    return i == g.N ? total_horizon : rounded(static_cast<double>(i) * by);
  };
  const auto clip = [](double x, const Limit& l) { return l.set ? std::min(x, l.value) : x; };
  g.d_mid_haz.resize(g.Wt);
  g.d_mid_pay.resize(g.Wt);
  g.d_left_pay.resize(g.Wt);
  double left = point(0);
  for (int k = 0; k < g.Kr; ++k) {
    const double right = point(k + 1);
    const double mid = rounded(0.5 * (left + right));
    g.d_mid_haz[k] = clip(mid, in.intensity);
    g.d_mid_pay[k] = clip(mid, in.payment);
    g.d_left_pay[k] = clip(left, in.payment);
    left = right;
  }
  if (g.has_tail) {
    g.d_mid_haz[g.Kr] = clip(P, in.intensity);
    g.d_mid_pay[g.Kr] = clip(P, in.payment);
    g.d_left_pay[g.Kr] = clip(P, in.payment);
  }

  const double half = 0.5 * g.h;
  g.t_left.resize(g.N);
  g.t_mid.resize(g.N);
  for (int n = 0; n < g.N; ++n) {
    g.t_left[n] = rounded(static_cast<double>(n) * g.h);
    g.t_mid[n] = rounded(g.t_left[n] + half);
  }
  g.d_inflow = in.payment.set ? std::min(half, in.payment.value) : half;
  return g;
}

}  // namespace detail

inline Grid make_grid(const GridInput& in) {
  return detail::create_grid<true>(in);
}

// Validate and size a grid for planning. The five point arrays remain empty.
inline Grid describe_grid(const GridInput& in) {
  return detail::create_grid<false>(in);
}

// ---- events on the grid -------------------------------------------------------

// What placing events needs to know about the grid.
struct EventGrid {
  int N = 0;
  int Kr = 0;
  double h = 0;
  Limit payment;
};

inline EventGrid event_grid(const Grid& g) {
  return EventGrid{g.N, g.Kr, g.h, g.payment};
}

// The step a time x falls on: x / h rounded to the nearest integer when it
// is within sqrt(DBL_EPSILON) of one (so 1/12 * 12 is step 1, not 0), else
// rounded down. NaN when x / h is not finite.
inline double snap(double x, double h) {
  const double y = x / h;
  const double nearest = std::nearbyint(y);
  const double gap = std::fabs(y - nearest);
  if (std::isnan(gap))
    return detail::nan();
  return gap <= detail::snap_tolerance() ? nearest : std::floor(y);
}

// Scheduled events at times when[b] (length 1 or B): step[b] is the step the
// event falls on, -1 when it is negative or at or after the horizon; time[b]
// is that step's left time (step 0 for none). A time too large to place on
// the grid (infinite, or overflowing x / h) is an error naming `label`.
inline void scheduled_steps(const EventGrid& g, const double* when, std::size_t n_when,
                            std::size_t B, const char* label, int* step, double* time) {
  detail::check_count(n_when, B, "event times");
  for (std::size_t b = 0; b < B; ++b) {
    const double et = when[n_when == 1 ? 0 : b];
    if (std::isnan(et))
      fail("%s gave NaN; use a finite time, or a negative one for no event.", label);
    const double idx = snap(et, g.h);
    int s = -1;
    if (et >= 0) {
      if (std::isnan(idx))
        fail("%s gave %g, a time too large to place on the time grid; use a finite time.", label,
             et);
      if (idx < g.N)
        s = static_cast<int>(idx);
    }
    step[b] = s;
    time[b] = detail::rounded(static_cast<double>(std::min(std::max(s, 0), g.N - 1)) * g.h);
  }
}

namespace detail {
struct DurationTarget {
  bool in_horizon;
  double index;
  double effective;
};
inline DurationTarget duration_target(const EventGrid& g, double at, const char* label) {
  if (std::isnan(at))
    fail("%s gave NaN; use a finite duration, or a negative one for no event.", label);
  DurationTarget out;
  out.index = snap(at, g.h);
  out.effective = rounded(out.index * g.h);
  out.in_horizon = false;
  if (at >= 0) {
    if (std::isnan(out.index)) {
      fail("%s gave %g, a duration too large to place on the time grid; use a finite duration.",
           label, at);
    }
    out.in_horizon = out.index < g.N;
  }
  return out;
}
}  // namespace detail

// Duration events with target durations at[b] (length 1 or B): cell[b] is
// the regular duration cell whose mass reaches the target (-1 when the target
// is negative, beyond the regular cells or at or after the horizon), and
// duration[b] the snapped target clipped at the payment limit, the duration
// the event's amount is evaluated at (0 when it cannot be snapped).
inline void duration_targets(const EventGrid& g, const double* at, std::size_t n_at, std::size_t B,
                             const char* label, int* cell, double* duration) {
  detail::check_count(n_at, B, "duration targets");
  for (std::size_t b = 0; b < B; ++b) {
    const auto t = detail::duration_target(g, at[n_at == 1 ? 0 : b], label);
    cell[b] = t.in_horizon && t.index < g.Kr ? static_cast<int>(t.index) : -1;
    const double d = std::isnan(t.effective) ? 0.0 : t.effective;
    duration[b] = g.payment.set ? std::min(d, g.payment.value) : d;
  }
}

// The step at which an initial point mass with duration d0[b] (length 1 or
// B) reaches the target duration at[b]: trig[b], or -1 when the target is
// outside the horizon, already passed at time 0 or reached after it.
inline void duration_triggers(const EventGrid& g, const double* at, std::size_t n_at,
                              const double* d0, std::size_t n_d0, std::size_t B, const char* label,
                              int* trig) {
  detail::check_count(n_at, B, "duration targets");
  detail::check_count(n_d0, B, "initial durations");
  for (std::size_t b = 0; b < B; ++b) {
    const auto t = detail::duration_target(g, at[n_at == 1 ? 0 : b], label);
    int s = -1;
    if (t.in_horizon) {
      const double remaining = t.effective - d0[n_d0 == 1 ? 0 : b];
      const double step = snap(remaining, g.h);
      const bool not_past =
          remaining >= 0 || std::fabs(remaining / g.h) <= detail::snap_tolerance();
      if (not_past && !std::isnan(step) && step < g.N)
        s = static_cast<int>(step);
    }
    trig[b] = s;
  }
}

}  // namespace plan
}  // namespace smkov

#endif  // SMKOV_DETAIL_PLAN_GRID_H
