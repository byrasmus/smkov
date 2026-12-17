// Rows that several functions share: a row group gives the numbers of its rows evaluated one by
// one, and is evaluated once per individual and step by the unified solver.

#include <smkov/cpu/solver.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kIndividuals = 7;
constexpr int kSteps = 24;
constexpr int kCells = 10;  // regular duration cells; durations beyond them share the tail cell
constexpr double kStep = 0.25;

std::atomic<long> group_calls{0};

// The three rows share sin(t * d + x): two intensities and a payment rate.
double shared(double t, double d, double x) {
  return std::sin(t * d + x);
}
double sickness(double t, double d, double x) {
  return 0.05 + 0.03 * shared(t, d, x) * shared(t, d, x);
}
double recovery(double t, double d, double x) {
  return 0.2 + 0.1 * shared(t, d, x) + 0.01 * d;
}
double benefit(double t, double d, double x) {
  return 100.0 * (1.5 + shared(t, d, x));
}

// Duration cells evaluated by the rows one by one.
std::atomic<long> row_points{0};

template <double (*f)(double, double, double)>
void row(double t, const double* d, int n, const double* x, const double*, double* out) {
  row_points += n;
  for (int k = 0; k < n; ++k) {
    out[k] = f(t, d[k], x[0]);
  }
}

void rows(double t, const double* d, int n, const double* x, const double*, double* out,
          int stride) {
  ++group_calls;
  for (int k = 0; k < n; ++k) {
    out[k] = sickness(t, d[k], x[0]);
    out[stride + k] = recovery(t, d[k], x[0]);
    out[2 * stride + k] = benefit(t, d[k], x[0]);
  }
}

struct Model {
  std::vector<double> times;
  std::vector<double> durations;
  std::vector<double> data;
  double par = 0.0;
  double initial[2] = {1.0, 0.0};
  double point_rate = 0.05;  // the intensity of the initial point mass
  double arrival = 150.0;    // the benefit at the duration of arrival
  smkov::ModelSpec spec;

  smkov::ExprSpec compiled(smkov::sm_row_fn fn, int output, bool grouped) {
    smkov::FactorSpec factor;
    factor.fn = fn;
    factor.t = {times.data(), times.size(), 0, 1, 0};
    factor.d = {durations.data(), durations.size(), 0, 0, 1};
    factor.x = data.data();
    factor.x_len = data.size();
    factor.nx = 1;
    factor.par = &par;
    factor.par_len = 1;
    if (grouped) {
      factor.group = 0;
      factor.output = output;
    }
    return {{{factor}}};
  }

  Model(bool grouped, bool track_active, int slots)
      : times(kSteps), durations(kCells + 1), data(kIndividuals) {
    for (int n = 0; n < kSteps; ++n) {
      times[n] = (n + 0.5) * kStep;
    }
    for (int k = 0; k < kCells; ++k) {
      durations[k] = (k + 0.5) * kStep;
    }
    durations[kCells] = kCells * kStep;
    for (int b = 0; b < kIndividuals; ++b) {
      data[b] = 0.3 * b - 0.4;
    }
    spec.B = kIndividuals;
    spec.S = 2;
    spec.N = kSteps;
    spec.Kr = kCells;
    spec.Wt = kCells + 1;
    spec.has_tail = true;
    spec.h = kStep;
    spec.whole = true;
    spec.slots = slots;
    spec.record_every = 4;
    spec.rec_mask = 1;
    spec.need_density = true;
    spec.track_active = track_active;
    spec.point_init = initial;
    spec.point_init_len = 2;
    spec.init_ss = 1;
    spec.states.resize(2);
    spec.states[0].has_point = true;
    spec.states[0].incoming = true;
    smkov::FactorSpec point;
    point.v = &point_rate;
    point.len = 1;
    spec.states[0].exits.push_back({1, compiled(&row<sickness>, 0, grouped), {{{point}}}});
    spec.states[1].incoming = true;
    spec.states[1].exits.push_back({0, compiled(&row<recovery>, 1, grouped), {}});
    smkov::TaskSpec rate;
    rate.kind = 0;
    rate.state = 1;
    rate.grid = compiled(&row<benefit>, 2, grouped);
    smkov::FactorSpec inflow;
    inflow.v = &arrival;
    inflow.len = 1;
    rate.inflow = {{{inflow}}};
    spec.tasks.push_back(std::move(rate));
    spec.atts.push_back({0, false, {}});
    spec.views = {{{}, {}, false, {{0}}}, {{}, {}, true, {{0}}}};
    if (grouped) {
      smkov::RowGroupSpec group;
      group.fn = &rows;
      group.t = {times.data(), times.size(), 0, 1, 0};
      group.d = {durations.data(), durations.size(), 0, 0, 1};
      group.x = data.data();
      group.x_len = data.size();
      group.nx = 1;
      group.par = &par;
      group.par_len = 1;
      group.outputs = 3;
      spec.groups.push_back(group);
    }
  }
};

template <class V>
bool same_bits(const V& a, const V& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

int check(bool track_active, int threads) {
  Model apart(false, track_active, threads);
  Model together(true, track_active, threads);
  smkov::Solver one_by_one(apart.spec);
  smkov::Solver grouped(together.spec);
  smkov::solve_whole(one_by_one, threads, [] {});
  group_calls = 0;
  smkov::solve_whole(grouped, threads, [] {});
  int failures = 0;
  if (!same_bits(one_by_one.rec[0], grouped.rec[0]) ||
      !same_bits(one_by_one.stream_rec, grouped.stream_rec)) {
    std::printf("FAIL: grouped rows differ (track_active %d, threads %d)\n", track_active, threads);
    ++failures;
  }
  // State 0 holds mass at every step, so its intensity asks for the group at every step.
  const long expected = static_cast<long>(kIndividuals) * kSteps;
  if (group_calls != expected) {
    std::printf("FAIL: the group ran %ld times, not once per individual and step (%ld)\n",
                group_calls.load(), expected);
    ++failures;
  }
  return failures;
}

// Track-active support skips cells that hold zero density: with zero point rate
// leaving state 0, track_active evaluates far fewer row cells than full-grid.
int check_support() {
  Model m_tracked(false, true, 1);
  m_tracked.point_rate = 0.0;
  smkov::Solver s_tracked(m_tracked.spec);
  row_points = 0;
  smkov::solve_whole(s_tracked, 1, [] {});
  const long pts_tracked = row_points;

  Model m_full(false, false, 1);
  m_full.point_rate = 0.0;
  smkov::Solver s_full(m_full.spec);
  row_points = 0;
  smkov::solve_whole(s_full, 1, [] {});
  const long pts_full = row_points;

  if (pts_tracked >= pts_full) {
    std::printf("FAIL: track_active evaluated %ld row cells vs %ld full-grid at rate 0\n",
                pts_tracked, pts_full);
    return 1;
  }
  return 0;
}

}  // namespace

int main() {
  int failures = 0;
  for (const bool track_active : {true, false}) {
    for (const int threads : {1, 2}) {
      failures += check(track_active, threads);
    }
  }
  failures += check_support();
  if (failures == 0) {
    std::printf("row_groups: ok\n");
  }
  return failures == 0 ? 0 : 1;
}
